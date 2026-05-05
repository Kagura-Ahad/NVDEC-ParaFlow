"""
Benchmark Comparison: Multiprocessing (DLPack IPC) vs. Multithreading (Roman's Pattern)
========================================================================================

This benchmark compares two pipeline architectures for multi-stream GPU video decode +
YOLO inference using VALI (Video Analytics Library).

Background / Reference
----------------------
This work originates from a GitHub issue raised against the VALI library:
  https://github.com/RomanArzumanyan/VALI/issues/183

The issue explored whether multiprocessing could bypass the Python GIL to improve
throughput for an N-stream → batch-inference pipeline. Roman Arzumanyan (library author)
responded by developing a GIL-releasing multithreading pattern inside the native C++
layer (sample_video_analytics.py / sample_yolo_multiple_sources.ipynb).

What this benchmark measures
-----------------------------
  Pipeline A — Multiprocessing with DLPack IPC (your discovery from the issue):
      • N decoder processes, each owning a CUDA context
      • Frames are shared cross-process via torch.multiprocessing.Queue (CUDA tensor
        shared memory), using the torch.Tensor.share_memory_() mechanism
      • One predictor process collects tensors and runs YOLO batched inference
      • Bypasses GIL entirely, at the cost of CUDA IPC overhead and multiple VRAM
        contexts

  Pipeline B — Multithreading with GIL-releasing C++ ops (Roman's pattern):
      • N reader threads feed compressed packets into per-decoder internal queues
      • One preprocessing thread round-robins decoders, decoding + converting to
        RGB_32F_PLANAR surfaces backed by torch tensors (zero-copy via DLPack)
      • One inference thread batches tensors and calls YOLO
      • GIL is released inside VALI's native C++ decode/convert calls, so threads
        run truly in parallel on NVDEC / CUDA kernels

NVTX Regions
-------------
Both pipelines are annotated with NVTX markers so you can inspect them visually
in Nsight Systems:

  Pipeline A markers:
      [MP] decode_frame       — NvDec decode inside decoder process
      [MP] color_convert      — NV12 → RGB conversion inside decoder process
      [MP] share_tensor       — tensor.share_memory_() + queue.put()
      [MP] get_tensor         — predictor queue.get() across process boundary
      [MP] batch_inference    — YOLO forward pass in predictor process

  Pipeline B markers:
      [MT] read_packet        — compressed packet read (per reader thread)
      [MT] decode_to_tensor   — NvDec decode + color convert + DLPack wrap
      [MT] put_queue          — push (tensor, event) into inference queue
      [MT] batch_assemble     — collect batch_size tensors from queue
      [MT] event_sync         — wait for CUDA events before inference
      [MT] batch_inference    — YOLO forward pass (batched)

Usage
-----
  python benchmark_comparison.py \\
      --source path/to/video.mp4 \\   # or rtsp://... URL
      --model yolo11s-pose.pt \\
      --streams 4 \\                  # number of concurrent streams to simulate
      --batch-size 4 \\
      --duration 30 \\               # seconds per pipeline run
      --gpu 0

  Profile with Nsight Systems:
      nsys profile --trace=cuda,nvtx,osrt \\
          python benchmark_comparison.py --source video.mp4 ...

Requirements
------------
    pip install python-vali torch ultralytics nvtx
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Optional

import nvtx
import torch
import torch.multiprocessing

try:
    import python_vali as vali
except ImportError:
    sys.exit("python_vali is not installed. Run: pip install python-vali")

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics is not installed. Run: pip install ultralytics")

# ──────────────────────────────────────────────────────────────────────────────
# Shared configuration
# ──────────────────────────────────────────────────────────────────────────────

TARGET_W = 640  # inference width
# TARGET_H is derived per-source to preserve aspect ratio (multiple of 32)

SENTINEL = None  # poison-pill value for queues


# ──────────────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    pipeline: str
    num_streams: int
    duration_s: float
    total_frames: int
    total_fps: float
    avg_fps_per_stream: float
    peak_gpu_mem_mb: float
    notes: list[str] = field(default_factory=list)

    def print(self) -> None:
        sep = "─" * 60
        print(f"\n{sep}")
        print(f"  Pipeline : {self.pipeline}")
        print(f"  Streams  : {self.num_streams}")
        print(f"  Duration : {self.duration_s:.1f} s")
        print(f"  Frames   : {self.total_frames}")
        print(f"  Total FPS: {self.total_fps:.1f}")
        print(f"  FPS/str  : {self.avg_fps_per_stream:.1f}")
        print(f"  Peak VRAM: {self.peak_gpu_mem_mb:.1f} MB")
        for note in self.notes:
            print(f"  Note     : {note}")
        print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE A — MULTIPROCESSING with DLPack IPC
#  (your original discovery from VALI issue #183)
# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────

def _mp_decoder_worker(
    worker_id: int,
    source: str,
    gpu_id: int,
    target_h: int,
    decode_queue: torch.multiprocessing.Queue,
    stop_event: mp.Event,
    frame_counter: mp.Value,
    duration_s: float,
) -> None:
    """
    Pipeline A — Decoder subprocess.

    Faithfully replicates the architecture from VALI issue #183 (Jan 16 solution):

      1. Allocate NV12 surface for decoder output.
      2. Create a 2D CUDA uint8 tensor of shape (TARGET_H, TARGET_W * 3)
         — packed RGB layout that Surface.from_dlpack requires.
      3. Wrap it as a VALI RGB surface via from_dlpack (PixelFormat.RGB).
         NOTE: Must be 2D tensor + RGB, NOT 3D + RGB_32F_PLANAR.
         Using a 3D tensor causes "Only 2D tensors are supported" error.
      4. Decode → NV12, convert NV12 → packed RGB into the tensor-backed surface.
      5. synchronize(), clone the tensor, share_memory_(), put on queue.
      6. Predictor is responsible for view/permute/normalize (not decoder).

    On EOF the decoder is re-opened so the benchmark runs for full duration.

    NVTX markers:
        [MP] decode_frame   — NvDec async decode to NV12
        [MP] color_convert  — NV12 → packed RGB uint8 via PySurfaceUD
        [MP] cuda_sync      — synchronize before IPC hand-off
        [MP] share_tensor   — clone + share_memory_() + queue.put()
    """
    try:
        opts: dict = {}

        def _init_decoder():
            dec = vali.PyDecoder(source, opts, gpu_id)
            w, h = dec.Width, dec.Height
            surf = vali.Surface.Make(format=dec.Format, width=w, height=h, gpu_id=gpu_id)
            ud = vali.PySurfaceUD(gpu_id=gpu_id, stream=dec.Stream)
            return dec, w, h, surf, ud

        nv_dec, width, height, surf_nv12, py_ud = _init_decoder()

        # ── Tensor + Surface setup (exact pattern from issue #183) ───────────
        # Shape: 2D (H, W*3), dtype uint8 — packed RGB.
        # surf_rgb is a zero-copy VALI view of this tensor's GPU memory.
        tensor_rgb = torch.empty(
            (target_h, TARGET_W * 3), device="cuda", dtype=torch.uint8
        )
        dlpack_capsule = torch.utils.dlpack.to_dlpack(tensor_rgb)
        surf_rgb = vali.Surface.from_dlpack(dlpack_capsule, vali.PixelFormat.RGB)

        deadline = time.time() + duration_s

        while not stop_event.is_set() and time.time() < deadline:
            # ── Decode to NV12 ───────────────────────────────────────────────
            with nvtx.annotate("[MP] decode_frame", color="blue"):
                success, info = nv_dec.DecodeSingleSurfaceAsync(surf_nv12)
            if not success:
                # EOF — re-open to loop clip for the full benchmark duration
                nv_dec, width, height, surf_nv12, py_ud = _init_decoder()
                continue

            # ── NV12 → packed RGB uint8, written into tensor-backed surface ──
            with nvtx.annotate("[MP] color_convert", color="cyan"):
                ok, info_ud = py_ud.RunAsync(surf_nv12, surf_rgb)
            if not ok:
                print(f"[MP Worker {worker_id}] convert fail: {info_ud}")
                continue

            # ── Sync before cross-process hand-off ───────────────────────────
            with nvtx.annotate("[MP] cuda_sync", color="yellow"):
                torch.cuda.synchronize()

            # ── Push to predictor via PyTorch CUDA IPC ───────────────────────
            # clone() so surf_rgb can be reused immediately on next iteration
            # without racing the predictor's read of the shared tensor.
            with nvtx.annotate("[MP] share_tensor", color="green"):
                shared = tensor_rgb.clone()
                shared.share_memory_()
                try:
                    decode_queue.put(shared, timeout=0.5)
                except Exception:
                    pass  # queue full — predictor slow, drop frame

            with frame_counter.get_lock():
                frame_counter.value += 1

    except Exception as exc:
        print(f"[MP Decoder {worker_id}] crashed: {exc}")

def _mp_predictor_worker(
    decode_queue: torch.multiprocessing.Queue,
    model_path: str,
    gpu_id: int,
    batch_size: int,
    target_h: int,
    stop_event: mp.Event,
    inf_frame_counter: mp.Value,
) -> None:
    """
    Pipeline A — Predictor subprocess.

    Receives raw 2D packed-RGB uint8 tensors from decoders, performs the
    view → permute → normalize that your Jan-16 code does in the predictor,
    assembles a batch, and runs YOLO inference.

    The reshape chain mirrors the Jan-16 solution exactly:
        tensor_rgb  : (H, W*3)         uint8   [packed RGB, from decoder]
        tensor_hwc  : (H, W, 3)        uint8   [view]
        tensor_chw  : (3, H, W)        uint8   [permute]
        final       : (1, 3, H, W)     float32 [unsqueeze + /255]

    NVTX markers:
        [MP] get_tensor      — blocking queue.get() across process boundary
        [MP] reshape_norm    — view + permute + normalize on GPU
        [MP] batch_inference — YOLO forward pass
    """
    try:
        model = YOLO(model_path)
        model.to(f"cuda:{gpu_id}")

        while not stop_event.is_set():
            frames: list[torch.Tensor] = []

            while len(frames) < batch_size:
                try:
                    with nvtx.annotate("[MP] get_tensor", color="orange"):
                        tensor = decode_queue.get(timeout=1.0)
                    if tensor is SENTINEL:
                        stop_event.set()
                        return

                    # Reshape + normalize — exactly as in the Jan-16 predictor
                    with nvtx.annotate("[MP] reshape_norm", color="purple"):
                        t = tensor.cuda()                         # (H, W*3) uint8
                        t = t.view(target_h, TARGET_W, 3)        # (H, W, 3)
                        t = t.permute(2, 0, 1)                   # (3, H, W)
                        t = t.float() / 255.0                    # (3, H, W) float32

                    frames.append(t)
                except Exception:
                    if stop_event.is_set():
                        return
                    break  # timeout — run with partial batch

            if not frames:
                continue

            batch = torch.stack(frames, dim=0)  # (B, 3, H, W)

            with nvtx.annotate("[MP] batch_inference", color="red"):
                with torch.no_grad():
                    _ = model.model(batch)

            with inf_frame_counter.get_lock():
                inf_frame_counter.value += len(frames)

    except Exception as exc:
        print(f"[MP Predictor] crashed: {exc}")

def run_pipeline_a(
    source: str,
    model_path: str,
    num_streams: int,
    batch_size: int,
    duration_s: float,
    gpu_id: int,
) -> BenchmarkResult:
    """
    Run Pipeline A: multiprocessing + DLPack IPC.
    """
    print(f"\n{'='*60}")
    print("  Pipeline A: Multiprocessing + DLPack IPC")
    print(f"  {num_streams} decoder processes → 1 predictor process")
    print(f"{'='*60}")

    torch.multiprocessing.set_start_method("spawn", force=True)

    ctx = mp.get_context("spawn")
    decode_queue: torch.multiprocessing.Queue = ctx.Queue(maxsize=batch_size * 2)
    stop_event = ctx.Event()

    # Shared counters (cross-process)
    decode_counters = [ctx.Value("i", 0) for _ in range(num_streams)]
    inf_counter = ctx.Value("i", 0)

    # Resolve target_h from the first frame of the source
    probe_dec = vali.PyDecoder(source, {}, gpu_id)
    target_h = int(probe_dec.Height / probe_dec.Width * TARGET_W) // 32 * 32
    del probe_dec

    # Initialise CUDA in the main process before querying memory stats.
    # With spawn start-method the main process never touches CUDA otherwise,
    # so torch.cuda.* calls fail with "Invalid device argument".
    torch.cuda.init()
    torch.cuda.set_device(gpu_id)
    torch.cuda.reset_peak_memory_stats(gpu_id)

    # ── Start predictor first so it's ready to drain ─────────────────────
    predictor = ctx.Process(
        target=_mp_predictor_worker,
        args=(decode_queue, model_path, gpu_id, batch_size, target_h, stop_event, inf_counter),
        name="mp_predictor",
        daemon=True,
    )
    predictor.start()

    # ── Start decoder processes ──────────────────────────────────────────
    decoders = []
    for i in range(num_streams):
        p = ctx.Process(
            target=_mp_decoder_worker,
            args=(
                i, source, gpu_id, target_h,
                decode_queue, stop_event,
                decode_counters[i], duration_s,
            ),
            name=f"mp_decoder_{i}",
            daemon=True,
        )
        p.start()
        decoders.append(p)
        time.sleep(0.15)  # stagger to avoid GPU init spike

    t0 = time.time()

    # ── Progress reporting ───────────────────────────────────────────────
    try:
        while time.time() - t0 < duration_s:
            elapsed = time.time() - t0
            dec_total = sum(c.value for c in decode_counters)
            inf_total = inf_counter.value
            print(
                f"\r  [{elapsed:5.1f}s]  decoded={dec_total:6d}  "
                f"inferred={inf_total:6d}  "
                f"dec_fps={dec_total/max(elapsed,1):.1f}  "
                f"inf_fps={inf_total/max(elapsed,1):.1f}  ",
                end="", flush=True,
            )
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass

    stop_event.set()
    elapsed = time.time() - t0

    for p in decoders:
        p.join(timeout=5)
    predictor.join(timeout=10)

    # NOTE: GPU work runs inside subprocesses so the main-process counter reads
    # near-zero. Use nvidia-smi or Nsight Systems for true VRAM figures.
    try:
        peak_mem = torch.cuda.max_memory_allocated(gpu_id) / 1024**2
    except Exception:
        peak_mem = float("nan")

    total_inf = inf_counter.value
    fps = total_inf / elapsed

    print(f"\n  Done in {elapsed:.1f}s")

    return BenchmarkResult(
        pipeline="A — Multiprocessing + DLPack IPC",
        num_streams=num_streams,
        duration_s=elapsed,
        total_frames=total_inf,
        total_fps=fps,
        avg_fps_per_stream=fps / num_streams,
        peak_gpu_mem_mb=peak_mem,
        notes=[
            "Decoder processes each own a CUDA context (+VRAM per process)",
            "Cross-process tensor sharing via torch CUDA IPC / share_memory_()",
            "Overhead: CUDA IPC handshake + process spawn cost",
            "VRAM shown is main-process view only; check nvidia-smi for true total",
            "Ref: https://github.com/RomanArzumanyan/VALI/issues/183",
        ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE B — MULTITHREADING with GIL-releasing C++ ops
#  (Roman's pattern from sample_yolo_multiple_sources.ipynb)
# ══════════════════════════════════════════════════════════════════════════════
# ──────────────────────────────────────────────────────────────────────────────

class _MTReaderContext:
    """
    Pipeline B: reads compressed video packets in a dedicated thread and pushes
    them into the decoder's internal packet queue.

    NVTX marker:  [MT] read_packet
    """

    def __init__(self, py_dec: "vali.PyDecoder", source_id: int):
        self.py_dec = py_dec
        self.source_id = source_id
        self.pkt_count = 0
        self._thread = threading.Thread(
            target=self._run, name=f"reader_{source_id}", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def join(self) -> None:
        self._thread.join()

    def _run(self) -> None:
        while True:
            with nvtx.annotate("[MT] read_packet", color="blue"):
                status = self.py_dec.ReadPacket()
            if status in (vali.DecodeStatus.OVER, vali.DecodeStatus.ERROR):
                return
            self.pkt_count += 1


class _MTPreprocessingContext:
    """
    Pipeline B: decodes one packet to a Surface, color-converts to
    RGB_32F_PLANAR, wraps it zero-copy as a torch tensor via DLPack, and
    pushes (tensor, cuda_event) to the inference queue.

    NVTX markers:
        [MT] decode_to_tensor
        [MT] put_queue
    """

    def __init__(
        self,
        py_dec: "vali.PyDecoder",
        py_ud: "vali.PySurfaceUD",
        source_id: int,
        inf_queue: queue.Queue,
        target_h: int,
    ):
        self.py_dec = py_dec
        self.py_ud = py_ud
        self.source_id = source_id
        self.inf_queue = inf_queue
        self.target_h = target_h
        self.frame_id = 0
        self.active = True
        self.start_time = time.time()

        self.surf_dec = vali.Surface.Make(
            format=py_dec.Format,
            width=py_dec.Width,
            height=py_dec.Height,
            gpu_id=0,
        )
        self.event = vali.CudaStreamEvent(py_dec.Stream, gpu_id=0)

    @nvtx.annotate("[MT] decode_to_tensor", color="cyan")
    def decode_to_tensor(self, surf_inf: "vali.Surface") -> "vali.DecodeStatus":
        status = self.py_dec.DecodePacketToSurfaceAsync(self.surf_dec)
        if status != vali.DecodeStatus.SUCCESS:
            return status

        ok, details = self.py_ud.RunAsync(self.surf_dec, surf_inf)
        if not ok:
            print(f"[MT Preproc {self.source_id}] convert error: {details}")
            return vali.DecodeStatus.ERROR

        self.event.Record()

        # Zero-copy: tensor is a view of surf_inf's GPU memory
        img_tensor = torch.from_dlpack(surf_inf).clamp(0.0, 1.0)
        img_tensor = img_tensor.reshape(3, self.target_h, TARGET_W)

        with nvtx.annotate("[MT] put_queue", color="green"):
            self.inf_queue.put((img_tensor, self.event))

        self.frame_id += 1
        return vali.DecodeStatus.SUCCESS

    @staticmethod
    def process_sources(
        contexts: list["_MTPreprocessingContext"],
        surf_pool: list["vali.Surface"],
        stop_flag: threading.Event,
    ) -> None:
        """Round-robin all active contexts until exhausted or stop requested."""
        while not stop_flag.is_set():
            num_active = sum(1 for c in contexts if c.active)
            if num_active == 0:
                return

            for ctx in contexts:
                if not ctx.active or stop_flag.is_set():
                    continue

                idx = ctx.frame_id % len(surf_pool)
                status = ctx.decode_to_tensor(surf_pool[idx])

                if status in (vali.DecodeStatus.DONE, vali.DecodeStatus.ERROR):
                    ctx.active = False


class _MTInferenceContext:
    """
    Pipeline B: consumes (tensor, event) pairs from the queue and runs batched
    YOLO inference on a dedicated CUDA stream.

    NVTX markers:
        [MT] batch_assemble
        [MT] event_sync
        [MT] batch_inference
    """

    def __init__(self, model: "YOLO", batch_size: int, inf_queue: queue.Queue):
        self.model = model
        self.batch_size = batch_size
        self.inf_queue = inf_queue
        self.stream = torch.cuda.Stream()
        self.total_frames = 0
        self.start_time: Optional[float] = None

    def run(self, stop_flag: threading.Event) -> None:
        self.start_time = time.time()

        while not stop_flag.is_set():
            frames: list[torch.Tensor] = []
            events: list["vali.CudaStreamEvent"] = []

            # ── Assemble batch ──────────────────────────────────────────
            with nvtx.annotate("[MT] batch_assemble", color="orange"):
                while len(frames) < self.batch_size:
                    try:
                        frame, event = self.inf_queue.get(timeout=1.0)
                        frames.append(frame)
                        events.append(event)
                    except queue.Empty:
                        if stop_flag.is_set():
                            return
                        break

            if not frames:
                continue

            # ── Sync CUDA events (posted by preproc thread) ─────────────
            with nvtx.annotate("[MT] event_sync", color="yellow"):
                for event in events:
                    event.Wait()

            # ── Inference ───────────────────────────────────────────────
            with nvtx.annotate("[MT] batch_inference", color="red"):
                batch = torch.stack(frames, dim=0)
                with torch.cuda.stream(self.stream):
                    with torch.no_grad():
                        _ = self.model.model(batch)

            self.total_frames += len(frames)

    @property
    def elapsed(self) -> float:
        return time.time() - (self.start_time or time.time())

    @property
    def fps(self) -> float:
        e = self.elapsed
        return self.total_frames / e if e > 0 else 0.0


def run_pipeline_b(
    source: str,
    model_path: str,
    num_streams: int,
    batch_size: int,
    duration_s: float,
    gpu_id: int,
) -> BenchmarkResult:
    """
    Run Pipeline B: multithreading with GIL-releasing C++ ops (Roman's pattern).
    """
    print(f"\n{'='*60}")
    print("  Pipeline B: Multithreading + GIL-releasing C++ (Roman's pattern)")
    print(f"  {num_streams} reader threads + 1 preproc thread + 1 inference thread")
    print(f"{'='*60}")

    # ── Initialise decoders ──────────────────────────────────────────────
    py_decs: list["vali.PyDecoder"] = []
    for _ in range(num_streams):
        py_decs.append(vali.PyDecoder(source, {}, gpu_id))

    target_h = int(py_decs[0].Height / py_decs[0].Width * TARGET_W) // 32 * 32

    # Single shared PySurfaceUD (VALI recommends sharing across sources)
    py_ud = vali.PySurfaceUD(gpu_id=gpu_id, stream=py_decs[0].Stream)

    # ── Load model ───────────────────────────────────────────────────────
    model = YOLO(model_path)
    model.eval()
    model.to(f"cuda:{gpu_id}")

    inf_queue: queue.Queue = queue.Queue(maxsize=batch_size)

    torch.cuda.reset_peak_memory_stats(gpu_id)

    stop_flag = threading.Event()

    # ── Surface pool for preprocessing ──────────────────────────────────
    pool_size = batch_size + inf_queue.maxsize
    surf_pool = [
        vali.Surface.Make(
            format=vali.PixelFormat.RGB_32F_PLANAR,
            width=TARGET_W,
            height=target_h,
            gpu_id=gpu_id,
        )
        for _ in range(pool_size)
    ]

    # ── Start reader threads ─────────────────────────────────────────────
    readers = [_MTReaderContext(py_decs[i], i) for i in range(num_streams)]
    for r in readers:
        r.start()

    # ── Preprocessing contexts ───────────────────────────────────────────
    preproc_ctxs = [
        _MTPreprocessingContext(py_decs[i], py_ud, i, inf_queue, target_h)
        for i in range(num_streams)
    ]

    preproc_thread = threading.Thread(
        target=_MTPreprocessingContext.process_sources,
        kwargs={"contexts": preproc_ctxs, "surf_pool": surf_pool, "stop_flag": stop_flag},
        name="preproc_thread",
        daemon=True,
    )
    preproc_thread.start()

    # ── Inference context (runs on main thread) ──────────────────────────
    inf_ctx = _MTInferenceContext(model, batch_size, inf_queue)

    inf_thread = threading.Thread(
        target=inf_ctx.run,
        kwargs={"stop_flag": stop_flag},
        name="inference_thread",
        daemon=True,
    )
    inf_thread.start()

    t0 = time.time()

    # ── Progress reporting ───────────────────────────────────────────────
    try:
        while time.time() - t0 < duration_s:
            elapsed = time.time() - t0
            dec_frames = sum(c.frame_id for c in preproc_ctxs)
            inf_frames = inf_ctx.total_frames
            print(
                f"\r  [{elapsed:5.1f}s]  decoded={dec_frames:6d}  "
                f"inferred={inf_frames:6d}  "
                f"dec_fps={dec_frames/max(elapsed,1):.1f}  "
                f"inf_fps={inf_frames/max(elapsed,1):.1f}  ",
                end="", flush=True,
            )
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass

    stop_flag.set()
    elapsed = time.time() - t0

    preproc_thread.join(timeout=5)
    inf_thread.join(timeout=5)
    for r in readers:
        r.join()

    peak_mem = torch.cuda.max_memory_allocated(gpu_id) / 1024**2
    total_inf = inf_ctx.total_frames
    fps = total_inf / elapsed

    print(f"\n  Done in {elapsed:.1f}s")

    return BenchmarkResult(
        pipeline="B — Multithreading + GIL-releasing C++",
        num_streams=num_streams,
        duration_s=elapsed,
        total_frames=total_inf,
        total_fps=fps,
        avg_fps_per_stream=fps / num_streams,
        peak_gpu_mem_mb=peak_mem,
        notes=[
            "Single CUDA context shared across all threads",
            "GIL released inside VALI's C++ decode/convert — true parallelism",
            "Zero-copy: tensor is a view of VALI surface GPU memory via DLPack",
            "Ref: https://github.com/RomanArzumanyan/VALI/issues/183 (Roman's reply Jan 16)",
            "Sample: sample_yolo_multiple_sources.ipynb",
        ],
    )


# ──────────────────────────────────────────────────────────────────────────────
# Summary printer
# ──────────────────────────────────────────────────────────────────────────────

def print_comparison(a: BenchmarkResult, b: BenchmarkResult) -> None:
    print(f"\n{'═'*60}")
    print("  BENCHMARK SUMMARY")
    print(f"{'═'*60}")
    print(f"  {'Metric':<30} {'Pipeline A':>12} {'Pipeline B':>12}")
    print(f"  {'':─<54}")
    print(f"  {'Total FPS':<30} {a.total_fps:>12.1f} {b.total_fps:>12.1f}")
    print(f"  {'FPS per stream':<30} {a.avg_fps_per_stream:>12.1f} {b.avg_fps_per_stream:>12.1f}")
    print(f"  {'Peak VRAM (MB)':<30} {a.peak_gpu_mem_mb:>12.1f} {b.peak_gpu_mem_mb:>12.1f}")
    print(f"  {'Total frames inferred':<30} {a.total_frames:>12d} {b.total_frames:>12d}")
    print(f"{'─'*60}")

    best = "B" if b.total_fps > a.total_fps else "A"
    delta = abs(b.total_fps - a.total_fps)
    pct = delta / max(a.total_fps, 1e-9) * 100
    print(f"\n  Winner: Pipeline {best}  ({delta:.1f} FPS / {pct:.1f}% difference)")
    print(f"\n  Pipeline A (Multiprocessing + DLPack IPC):")
    print(f"    - Each decoder subprocess spawns its own CUDA context.")
    print(f"    - Cross-process tensor sharing adds CUDA IPC overhead.")
    print(f"    - True process isolation; GIL is fully bypassed.")
    print(f"\n  Pipeline B (Multithreading + GIL-releasing C++):")
    print(f"    - One CUDA context; lower VRAM footprint.")
    print(f"    - VALI releases GIL inside C++ decode/convert — threads")
    print(f"      run in parallel on NVDEC / CUDA without GIL contention.")
    print(f"    - Zero-copy DLPack avoids any PCIe transfers.")
    print(f"\n  Background: https://github.com/RomanArzumanyan/VALI/issues/183")
    print(f"{'═'*60}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark: Multiprocessing DLPack IPC vs. Multithreading (Roman's pattern)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--source", required=True,
                        help="Video file path or RTSP/HLS URL")
    parser.add_argument("--model", default="yolo11s-pose.pt",
                        help="YOLO model weights (default: yolo11s-pose.pt)")
    parser.add_argument("--streams", type=int, default=4,
                        help="Number of concurrent streams (default: 4)")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Inference batch size (default: 4)")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Duration per pipeline in seconds (default: 30)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU device ID (default: 0)")
    parser.add_argument(
        "--pipeline", choices=["a", "b", "both"], default="both",
        help="Which pipeline to run (default: both)"
    )
    args = parser.parse_args()

    print(f"\nVALI Multi-stream Benchmark")
    print(f"  Source   : {args.source}")
    print(f"  Model    : {args.model}")
    print(f"  Streams  : {args.streams}")
    print(f"  Batch    : {args.batch_size}")
    print(f"  Duration : {args.duration}s per pipeline")
    print(f"  GPU      : {args.gpu}")
    print(f"  Ref issue: https://github.com/RomanArzumanyan/VALI/issues/183\n")

    result_a: Optional[BenchmarkResult] = None
    result_b: Optional[BenchmarkResult] = None

    if args.pipeline in ("a", "both"):
        result_a = run_pipeline_a(
            source=args.source,
            model_path=args.model,
            num_streams=args.streams,
            batch_size=args.batch_size,
            duration_s=args.duration,
            gpu_id=args.gpu,
        )
        result_a.print()

    if args.pipeline in ("b", "both"):
        result_b = run_pipeline_b(
            source=args.source,
            model_path=args.model,
            num_streams=args.streams,
            batch_size=args.batch_size,
            duration_s=args.duration,
            gpu_id=args.gpu,
        )
        result_b.print()

    if result_a and result_b:
        print_comparison(result_a, result_b)


if __name__ == "__main__":
    main()
