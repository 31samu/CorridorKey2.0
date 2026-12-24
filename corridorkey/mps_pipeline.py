"""Concurrent CPU-AMX Foundations + pipelined GPU Stage 1/2 execution on Apple Silicon.

On Apple Silicon (M1 Pro and newer with >=16 GB unified memory), the CPU's AMX
matrix units run FP32 foundation encoders (C-RADIO, MoGe, RVM) in a separate
process with zero measurable contention against Metal GPU execution. Keeping
Stage 1 and Stage 2 resident on MPS (~1.8 GB combined FP16 weights) lets the
GPU refine frame t while the CPU produces foundation features for frame t+1,
completely hiding foundation latency behind GPU work after frame 0.
"""
from __future__ import annotations

import atexit
from contextlib import nullcontext
import os
from pathlib import Path
import pickle
import platform
import queue
import struct
import subprocess
import sys
import threading
import traceback
import weakref

import numpy as np
import torch
import torch.nn.functional as F


_LIVE_WORKERS: set[weakref.ref] = set()
_HDR_STRUCT = struct.Struct("<Q")


def _write_all(fd: int, data: memoryview | bytes) -> None:
    view = memoryview(data)
    total = len(view)
    sent = 0
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Pipe closed while writing")
        sent += n


def _read_exact(fd: int, n: int) -> bytes | None:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _send_msg(fd: int, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    _write_all(fd, _HDR_STRUCT.pack(len(payload)))
    _write_all(fd, payload)


def _recv_msg(fd: int):
    hdr = _read_exact(fd, _HDR_STRUCT.size)
    if hdr is None:
        return None
    (size,) = _HDR_STRUCT.unpack(hdr)
    payload = _read_exact(fd, size)
    if payload is None:
        return None
    return pickle.loads(payload)


def _cleanup_all_workers() -> None:
    for ref in list(_LIVE_WORKERS):
        worker = ref()
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass


atexit.register(_cleanup_all_workers)


def system_memory_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def cpu_foundations_supported() -> bool:
    if os.environ.get("CORRIDORKEY_MPS_CPU_FOUNDATIONS", "1") == "0":
        return False
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    # Require >=14 GiB unified RAM (16 GB+ Macs) so parent GPU + child CPU fit safely.
    return system_memory_bytes() >= 14 * (1024 ** 3)


def _subprocess_entry() -> None:
    req_fd = int(sys.argv[1])
    res_fd = int(sys.argv[2])
    try:
        cfg = _recv_msg(req_fd)
        if cfg is None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        code_root = str(Path(__file__).resolve().parent.parent)
        pkg_root = str(cfg["package_root"])
        for root in (code_root, pkg_root):
            moge_root = str(Path(root) / "third_party" / "MoGe")
            if Path(moge_root).is_dir() and moge_root not in sys.path:
                sys.path.insert(0, moge_root)
        if code_root not in sys.path:
            sys.path.insert(0, code_root)

        n_cpu = os.cpu_count() or 8
        # Leave 2 cores for Metal command submission, decoding, and EXR writing.
        torch.set_num_threads(max(2, min(6, n_cpu - 2)))
        torch.set_num_interop_threads(1)

        from corridorkey.foundations import FrozenFoundations

        foundations = FrozenFoundations(
            device="cpu",
            use_moge=bool(cfg["use_moge"]),
            use_cradio=bool(cfg["use_cradio"]),
            cradio_repo=cfg["cradio_repo"],
            moge_checkpoint=cfg["moge_checkpoint"],
            rvm_variant=cfg["rvm_variant"],
            rvm_ckpt=cfg["rvm_ckpt"],
            stats_path=cfg["foundation_stats_path"],
            encoder_only=True,
            bf16_weights=False,
            fp16_cradio=False,
        ).eval()

        # Strip unused MoGe prediction heads so CPU RAM stays lean.
        moge = getattr(foundations, "moge", None)
        for name in ("neck", "points_head", "normal_head", "mask_head", "scale_head"):
            if isinstance(getattr(moge, name, None), torch.nn.Module):
                setattr(moge, name, None)

        _send_msg(res_fd, ("READY", None))
        rvm_state = None

        with torch.inference_mode():
            while True:
                msg = _recv_msg(req_fd)
                if msg is None:
                    break
                cmd = msg[0]
                if cmd == "STOP":
                    break
                if cmd == "RESET":
                    rvm_state = None
                    continue
                if cmd == "SET_STATE":
                    _, st_payload = msg
                    if st_payload is None:
                        rvm_state = None
                    elif isinstance(st_payload, (list, tuple)):
                        rvm_state = type(st_payload)(
                            torch.from_numpy(a).float() if a is not None else None
                            for a in st_payload
                        )
                    else:
                        rvm_state = torch.from_numpy(st_payload).float()
                    continue
                if cmd == "RUN":
                    _, clip_id, t0, radio_np, moge_np, rvm_np = msg
                    rgb_radio = torch.from_numpy(radio_np).float() if radio_np is not None else None
                    rgb_moge = torch.from_numpy(moge_np).float() if moge_np is not None else None
                    rgb_rvm = torch.from_numpy(rvm_np).float().unsqueeze(0) if rvm_np is not None else None
                    ff = foundations(
                        rgb_cradio=rgb_radio,
                        rgb_moge=rgb_moge,
                        rgb_rvm=rgb_rvm,
                        rvm_state=rvm_state,
                    )
                    if "rvm_state" in ff:
                        rvm_state = ff["rvm_state"]
                    moge_out = ff["moge"].half().numpy() if "moge" in ff else None
                    cradio_out = ff["cradio"].half().numpy() if "cradio" in ff else None
                    rvm_out = ff["rvm"].half().numpy() if "rvm" in ff else None
                    _send_msg(res_fd, ("RESULT", clip_id, t0, moge_out, cradio_out, rvm_out))
    except BaseException:
        try:
            _send_msg(res_fd, ("ERROR", traceback.format_exc()))
        except Exception:
            pass
    finally:
        for fd in (req_fd, res_fd):
            try:
                os.close(fd)
            except OSError:
                pass


class CPUFoundationsWorker:
    """Persistent subprocess worker running FP32 Foundations on Apple Silicon CPU AMX.

    Uses dedicated OS pipes + subprocess.Popen instead of multiprocessing.spawn so
    callers never suffer __main__ re-import crashes or resource_tracker leaks, and
    unexpected worker exit immediately triggers EOF rather than a 120s timeout.
    """

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        req_r, req_w = os.pipe()
        res_r, res_w = os.pipe()
        code_root = str(Path(__file__).resolve().parent.parent)
        cmd = [
            sys.executable, "-u", "-c",
            f"import sys; sys.path.insert(0, {code_root!r}); "
            "from corridorkey.mps_pipeline import _subprocess_entry; _subprocess_entry()",
            str(req_r), str(res_w),
        ]
        try:
            self._proc = subprocess.Popen(cmd, pass_fds=(req_r, res_w), close_fds=True)
        finally:
            os.close(req_r)
            os.close(res_w)

        self._req_w = req_w
        self._res_r = res_r
        self._send_q: queue.Queue = queue.Queue(maxsize=16)
        self._res_q: queue.Queue = queue.Queue(maxsize=16)
        self._ready = False
        self._closed = False
        self._clip_id = 0

        self._writer_t = threading.Thread(
            target=self._writer_loop, args=(self._req_w, self._send_q), daemon=True)
        self._reader_t = threading.Thread(
            target=self._reader_loop, args=(self._res_r, self._res_q), daemon=True)
        self._writer_t.start()
        self._reader_t.start()
        # Deliver worker configuration as the very first message.
        self._send_q.put(self.cfg)

        _LIVE_WORKERS.add(weakref.ref(self))
        self._finalizer = weakref.finalize(
            self, self._shutdown_static, self._proc, self._send_q)

    @staticmethod
    def _writer_loop(req_w: int, send_q: queue.Queue) -> None:
        try:
            while True:
                item = send_q.get()
                if item is None:
                    break
                _send_msg(req_w, item)
                if isinstance(item, tuple) and item and item[0] == "STOP":
                    break
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                os.close(req_w)
            except OSError:
                pass

    @staticmethod
    def _reader_loop(res_r: int, res_q: queue.Queue) -> None:
        try:
            while True:
                msg = _recv_msg(res_r)
                if msg is None:
                    res_q.put(("EOF", None))
                    break
                res_q.put(msg)
        except OSError:
            res_q.put(("EOF", None))
        finally:
            try:
                os.close(res_r)
            except OSError:
                pass

    @staticmethod
    def _shutdown_static(proc: subprocess.Popen, send_q: queue.Queue) -> None:
        try:
            if proc.poll() is None:
                try:
                    send_q.put_nowait(("STOP",))
                except queue.Full:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
        except Exception:
            pass

    def is_alive(self) -> bool:
        return (not self._closed) and (self._proc.poll() is None)

    @property
    def is_ready(self) -> bool:
        if self._ready:
            return True
        if not self.is_alive():
            return False
        try:
            msg = self._res_q.get_nowait()
        except queue.Empty:
            return False
        if msg[0] == "READY":
            self._ready = True
            return True
        if msg[0] == "ERROR":
            self.close()
            raise RuntimeError(f"CPU foundations worker failed:\n{msg[1]}")
        if msg[0] == "EOF":
            self.close()
            raise RuntimeError("CPU foundations worker exited unexpectedly")
        return False

    def wait_ready(self, timeout: float = 60.0) -> None:
        if self._ready:
            return
        if self._closed:
            raise RuntimeError("CPU foundations worker is closed")
        msg = self._res_q.get(timeout=timeout)
        if msg[0] == "READY":
            self._ready = True
            return
        if msg[0] == "ERROR":
            self.close()
            raise RuntimeError(f"CPU foundations worker failed:\n{msg[1]}")
        if msg[0] == "EOF":
            self.close()
            raise RuntimeError("CPU foundations worker exited unexpectedly")
        raise RuntimeError(f"Unexpected worker message: {msg[0]!r}")

    def begin_clip(self) -> int:
        if self._clip_id > 0:
            self.wait_ready()
            # Drain any stale results from an aborted earlier clip.
            while True:
                try:
                    self._res_q.get_nowait()
                except queue.Empty:
                    break
        self._clip_id += 1
        self._send_q.put(("RESET",))
        return self._clip_id

    def set_rvm_state(self, rvm_state) -> None:
        if rvm_state is None:
            payload = None
        elif isinstance(rvm_state, (list, tuple)):
            payload = type(rvm_state)(
                t.detach().float().cpu().numpy() if t is not None else None
                for t in rvm_state
            )
        else:
            payload = rvm_state.detach().float().cpu().numpy()
        self._send_q.put(("SET_STATE", payload))

    def submit(
        self, clip_id: int, t0: int,
        radio_np: np.ndarray | None,
        moge_np: np.ndarray | None,
        rvm_np: np.ndarray | None,
    ) -> None:
        self._send_q.put(("RUN", clip_id, t0, radio_np, moge_np, rvm_np))

    def recv(self, clip_id: int, timeout: float = 120.0):
        while True:
            msg = self._res_q.get(timeout=timeout)
            if msg[0] == "READY":
                self._ready = True
                continue
            if msg[0] == "ERROR":
                self.close()
                raise RuntimeError(f"CPU foundations worker failed:\n{msg[1]}")
            if msg[0] == "EOF":
                self.close()
                raise RuntimeError("CPU foundations worker exited unexpectedly")
            if msg[0] == "RESULT":
                _, cid, t0, moge_np, cradio_np, rvm_np = msg
                if cid == clip_id:
                    return t0, moge_np, cradio_np, rvm_np

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shutdown_static(self._proc, self._send_q)
        try:
            self._send_q.put_nowait(None)
        except queue.Full:
            pass


def can_use_cpu_foundations_pipeline(
    model, cfg, meta: dict, *, hint_frame_index: int, retry: bool,
) -> bool:
    if retry or hint_frame_index != 0:
        return False
    if not cpu_foundations_supported():
        return False
    if getattr(model, "_mps_stage_dtype", None) != torch.float16:
        return False
    if not hasattr(model, "_foundation_worker_cfg"):
        return False
    H, W = meta["shape_hw"]
    if H * W > 1920 * 1152:
        return False
    T_all = int(meta["num_frames"])
    worker = getattr(model, "_cpu_foundations_worker", None)
    min_frames = 2 if (worker is not None and worker.is_alive()) else 4
    return T_all >= min_frames


def get_or_start_worker(model) -> CPUFoundationsWorker | None:
    cfg = getattr(model, "_foundation_worker_cfg", None)
    if cfg is None or not cpu_foundations_supported():
        return None
    worker = getattr(model, "_cpu_foundations_worker", None)
    if worker is not None and worker.is_alive():
        return worker
    worker = CPUFoundationsWorker(cfg)
    model._cpu_foundations_worker = worker
    return worker


def _resize_foundation_batch_cpu(
    display_batch: torch.Tensor, H: int, W: int, *, need_cradio: bool, need_rvm: bool,
):
    """Resize a (Tc, 3, H, W) BF16/F32 display batch on CPU for C-RADIO, MoGe, RVM."""
    rgb_f32 = display_batch.float()
    h_rad, w_rad = H // 4, W // 4
    h_mog, w_mog = (7 * H) // 32, (7 * W) // 32
    radio_np = (
        F.interpolate(rgb_f32, size=(h_rad, w_rad), mode="area").half().numpy()
        if need_cradio else None
    )
    moge_np = F.interpolate(rgb_f32, size=(h_mog, w_mog), mode="area").half().numpy()
    rvm_np = (
        F.interpolate(rgb_f32, size=(h_rad, w_rad), mode="bilinear", align_corners=False)
         .clamp_(0.0, 1.0).half().numpy()
        if need_rvm else None
    )
    return radio_np, moge_np, rvm_np


@torch.no_grad()
def run_pipelined_mps_clip(
    model,
    source: str,
    meta: dict,
    *,
    reader_kind: str,
    chunk: int,
    stride: int,
    initial_hint,
    initial_hint_quality: float,
    full_hint_video_path: str | None,
    full_hint_quality: float,
    carry_hint_from_aux: bool,
    carry_hint_quality: float,
    on_baton_frames,
    release_stages: bool = False,
) -> None:
    """Stream CPU AMX Foundations in parallel with GPU Stage 1 -> Stage 2."""
    from .device import empty_cache, model_device, synchronize
    from .fast_load import move_packed
    from .runtime import ensure_stages_ready, make_hint_reader, taper_weights, window_starts
    from .video_io import iter_frame_dir_chunks, iter_video_frame_chunks

    device = model_device(model)
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    worker = get_or_start_worker(model)
    if worker is None:
        raise RuntimeError("CPU foundations worker unavailable")

    need_cradio = int(getattr(model.stage1, "cradio_dim", 0)) > 0
    need_rvm = int(getattr(model.stage1, "rvm_dim", 0)) > 0
    use_gpu_f0 = (
        model.foundations is not None
        and os.environ.get("CORRIDORKEY_MPS_GPU_F0", "1") != "0"
    )
    clip_id = worker.begin_clip()

    # Background producer reads frames, resizes for foundations, hands frame 0
    # to GPU (eliminating the ~850 ms CPU startup bubble), then streams frame 1
    # solo and subsequent pairs of 2 to the CPU AMX worker while GPU runs S1/S2.
    model_frames: dict[int, torch.Tensor] = {}
    model_lock = threading.Lock()
    prod_error: list[BaseException] = []
    stop_event = threading.Event()
    inflight_sem = threading.Semaphore(4)
    f0_queue: queue.Queue = queue.Queue(maxsize=1)
    f0_state_ready = threading.Event()
    if not use_gpu_f0:
        f0_state_ready.set()

    read_fn = iter_video_frame_chunks if reader_kind == "video" else iter_frame_dir_chunks

    def _producer() -> None:
        try:
            buf_t0 = None
            buf_disp = []
            target_batch = 1
            for t0_chunk, mod_c, disp_c in read_fn(str(source), meta, chunk_size=2, need_model=True):
                if stop_event.is_set():
                    break
                Tc_c = disp_c.shape[0]
                with model_lock:
                    for j in range(Tc_c):
                        model_frames[t0_chunk + j] = mod_c[j]
                for j in range(Tc_c):
                    t_abs = t0_chunk + j
                    if use_gpu_f0 and t_abs == 0:
                        rad_np, mog_np, rvm_np = _resize_foundation_batch_cpu(
                            disp_c[j:j + 1], H, W, need_cradio=need_cradio, need_rvm=need_rvm)
                        while not stop_event.is_set():
                            try:
                                f0_queue.put((rad_np, mog_np, rvm_np), timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        continue
                    if buf_t0 is None:
                        buf_t0 = t_abs
                    buf_disp.append(disp_c[j])
                    if len(buf_disp) == target_batch:
                        batch = torch.stack(buf_disp, dim=0)
                        rad_np, mog_np, rvm_np = _resize_foundation_batch_cpu(
                            batch, H, W, need_cradio=need_cradio, need_rvm=need_rvm)
                        while not f0_state_ready.wait(timeout=0.05):
                            if stop_event.is_set():
                                return
                        while not inflight_sem.acquire(timeout=0.05):
                            if stop_event.is_set():
                                return
                        if stop_event.is_set():
                            return
                        worker.submit(clip_id, buf_t0, rad_np, mog_np, rvm_np)
                        buf_t0 = None
                        buf_disp.clear()
                        target_batch = 2
            if buf_disp and not stop_event.is_set():
                batch = torch.stack(buf_disp, dim=0)
                rad_np, mog_np, rvm_np = _resize_foundation_batch_cpu(
                    batch, H, W, need_cradio=need_cradio, need_rvm=need_rvm)
                while not f0_state_ready.wait(timeout=0.05):
                    if stop_event.is_set():
                        return
                while not inflight_sem.acquire(timeout=0.05):
                    if stop_event.is_set():
                        return
                if not stop_event.is_set():
                    worker.submit(clip_id, buf_t0, rad_np, mog_np, rvm_np)
        except BaseException as exc:
            prod_error.append(exc)
            try:
                f0_queue.put_nowait(None)
            except queue.Full:
                pass

    feat_cache: dict[int, tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = {}
    next_recv_t = 0
    hint_reader = None
    live_acc: dict[int, np.ndarray] = {}
    live_w: dict[int, float] = {}
    carry_cache: dict[int, torch.Tensor] = {}
    main_exc: BaseException | None = None

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()
    try:
        if use_gpu_f0:
            move_packed(model.foundations, device)
            model.foundations.eval()
            f0_item = f0_queue.get(timeout=120.0)
            if prod_error:
                raise prod_error[0]
            if f0_item is None:
                raise RuntimeError("Producer exited before yielding frame 0")
            rad_np, mog_np, rvm_np = f0_item
            rgb_radio = torch.from_numpy(rad_np).to(device=device, dtype=torch.float16) if rad_np is not None else None
            rgb_moge = torch.from_numpy(mog_np).to(device=device, dtype=torch.float16) if mog_np is not None else None
            rgb_rvm = (
                torch.from_numpy(rvm_np).to(device=device, dtype=torch.float16).unsqueeze(0)
                if rvm_np is not None else None
            )
            ff0 = model.foundations(
                rgb_cradio=rgb_radio, rgb_moge=rgb_moge, rgb_rvm=rgb_rvm, rvm_state=None,
            )
            worker.set_rvm_state(ff0.get("rvm_state"))
            f0_state_ready.set()
            feat_cache[0] = (
                ff0["moge"][0].half().cpu().numpy(),
                ff0["cradio"][0].half().cpu().numpy() if "cradio" in ff0 else None,
                ff0["rvm"][0].half().cpu().numpy() if "rvm" in ff0 else None,
            )
            next_recv_t = 1
            del ff0, rgb_radio, rgb_moge, rgb_rvm
            if release_stages:
                model.foundations = None
                empty_cache(device)

        # Upload Stage 1 and Stage 2 (~1.76 GB FP16) so Stage 2 runs right after Stage 1.
        ensure_stages_ready(model)
        if release_stages and model.foundations is not None:
            model.foundations = None
        elif (not use_gpu_f0) and model.foundations is not None:
            move_packed(model.foundations, "cpu")
        move_packed(model.stage1, device)
        move_packed(model.stage2, device)
        model.stage1.eval()
        model.stage2.eval()
        empty_cache(device)

        def ensure_features_until(t_end: int) -> None:
            nonlocal next_recv_t
            while next_recv_t < t_end:
                if prod_error:
                    raise prod_error[0]
                t0_r, mog_np, rad_np, rvm_np = worker.recv(clip_id)
                inflight_sem.release()
                tc_r = mog_np.shape[0]
                for j in range(tc_r):
                    feat_cache[t0_r + j] = (
                        mog_np[j],
                        rad_np[j] if rad_np is not None else None,
                        rvm_np[j] if rvm_np is not None else None,
                    )
                next_recv_t = max(next_recv_t, t0_r + tc_r)

        starts = window_starts(T_all, chunk, stride)
        overlap = max(0, chunk - stride)
        hint_reader = make_hint_reader(full_hint_video_path, meta)

        def flush_before(t_limit: int) -> None:
            ready = []
            for k in sorted(k for k in live_acc if k < t_limit):
                frame = (live_acc.pop(k) / max(live_w.pop(k), 1e-6)).astype(np.float16)
                with model_lock:
                    mod_f = model_frames.pop(k)
                ready.append((k, frame, mod_f))
            if ready:
                on_baton_frames(ready)

        print(f"    Pipelined MPS (CPU-AMX foundations + GPU S1/S2): "
              f"T={T_all}, chunk={chunk}, stride={stride}, windows={len(starts)}", flush=True)
        if chunk == 1 and stride == 1:
            # Match the CPU worker's batch boundaries: if frame 0 ran on GPU, CPU
            # sends frame 1 solo then pairs [2:4], [4:6], ...; otherwise CPU sends
            # frame 0 solo then pairs [1:3], [3:5], ...
            if use_gpu_f0 and T_all >= 2:
                s1_batches = [(0, 1), (1, 2)]
                t_cur = 2
            else:
                s1_batches = [(0, 1)]
                t_cur = 1
            while t_cur < T_all:
                b_cur = min(2, T_all - t_cur)
                s1_batches.append((t_cur, t_cur + b_cur))
                t_cur += b_cur

            for t0, t1 in s1_batches:
                B_cur = t1 - t0
                ensure_features_until(t1)
                with model_lock:
                    model_chunk = torch.stack([model_frames.pop(t) for t in range(t0, t1)], dim=0)

                hint_cpu = torch.zeros(B_cur, 1, 1, H, W, dtype=torch.float16)
                hint_quality_cpu = torch.full((B_cur, 1), -1.0, dtype=torch.float16)
                if hint_reader is not None:
                    hint_cpu[:, 0] = hint_reader.window(t0, t1).half()
                    hint_quality_cpu.fill_(float(full_hint_quality))
                if initial_hint is not None and t0 == 0:
                    hint_cpu[0, 0] = initial_hint.to(dtype=torch.float16)
                    hint_quality_cpu[0, 0] = float(initial_hint_quality)

                moge_feat = torch.from_numpy(
                    np.stack([feat_cache[t][0] for t in range(t0, t1)], axis=0)
                ).unsqueeze(1).to(device)
                cradio_feat = (
                    torch.from_numpy(
                        np.stack([feat_cache[t][1] for t in range(t0, t1)], axis=0)
                    ).unsqueeze(1).to(device)
                    if need_cradio else None
                )
                rvm_feat = (
                    torch.from_numpy(
                        np.stack([feat_cache[t][2] for t in range(t0, t1)], axis=0)
                    ).unsqueeze(1).to(device)
                    if need_rvm else None
                )
                for t in range(t0, t1):
                    feat_cache.pop(t, None)
                rgb_c = model_chunk.unsqueeze(1).to(device=device, dtype=torch.float16)
                hint_c = hint_cpu.to(device)
                hint_quality_c = hint_quality_cpu.to(device)

                with nullcontext():
                    s1 = model.stage1(
                        rgb_c, hint_c, moge_feat, cradio_feat=cradio_feat,
                        rvm_feat=rvm_feat, t_stride=1.0,
                        hint_quality=hint_quality_c,
                        compute_aux=False,
                        compute_bottleneck=False,
                    )
                baton_batch = s1["baton"][:, 0]
                del s1, moge_feat, cradio_feat, rvm_feat, hint_c, hint_quality_c, model_chunk
                for j in range(B_cur):
                    on_baton_frames([(t0 + j, baton_batch[j], rgb_c[j, 0])])
                    print(f"      window {t0 + j + 1}/{T_all} [{t0 + j}:{t0 + j + 1}]", flush=True)
                del baton_batch, rgb_c
        else:
            for i, t0 in enumerate(starts):
                t1 = min(t0 + chunk, T_all)
                Tc = t1 - t0
                ensure_features_until(t1)
                with model_lock:
                    model_chunk = torch.stack([model_frames[t] for t in range(t0, t1)], dim=0)

                hint_cpu = torch.zeros(1, Tc, 1, H, W, dtype=torch.float16)
                hint_quality_cpu = torch.zeros(1, Tc, dtype=torch.float16)
                hint_present = torch.zeros(1, Tc, dtype=torch.bool)
                if hint_reader is not None:
                    hint_cpu[0] = hint_reader.window(t0, t1).half()
                    hint_quality_cpu.fill_(float(full_hint_quality))
                    hint_present.fill_(True)
                for j, t_abs in enumerate(range(t0, t1)):
                    if t_abs in carry_cache:
                        hint_cpu[0, j] = carry_cache[t_abs]
                        hint_quality_cpu[0, j] = float(carry_hint_quality)
                        hint_present[0, j] = True
                if initial_hint is not None and t0 == 0:
                    hint_cpu[0, 0] = initial_hint.to(dtype=torch.float16)
                    hint_quality_cpu[0, 0] = float(initial_hint_quality)
                    hint_present[0, 0] = True
                if not bool(hint_present.any().item()):
                    hint_quality_cpu.fill_(-1.0)

                moge_feat = torch.from_numpy(
                    np.stack([feat_cache[t][0] for t in range(t0, t1)], axis=0)
                ).unsqueeze(0).to(device)
                cradio_feat = (
                    torch.from_numpy(
                        np.stack([feat_cache[t][1] for t in range(t0, t1)], axis=0)
                    ).unsqueeze(0).to(device)
                    if need_cradio else None
                )
                rvm_feat = (
                    torch.from_numpy(
                        np.stack([feat_cache[t][2] for t in range(t0, t1)], axis=0)
                    ).unsqueeze(0).to(device)
                    if need_rvm else None
                )
                rgb_c = model_chunk.unsqueeze(0).to(device=device, dtype=torch.float16)
                hint_c = hint_cpu.to(device)
                hint_quality_c = hint_quality_cpu.to(device)

                need_aux = bool(carry_hint_from_aux and overlap > 0 and i + 1 < len(starts))
                with nullcontext():
                    s1 = model.stage1(
                        rgb_c, hint_c, moge_feat, cradio_feat=cradio_feat,
                        rvm_feat=rvm_feat, t_stride=1.0,
                        hint_quality=hint_quality_c,
                        compute_aux=need_aux,
                        compute_bottleneck=False,
                    )

                baton_gpu = s1["baton"][0].float()
                if need_aux and s1.get("aux") is not None:
                    aux_alpha = s1["aux"][0, :, 0:1].float()
                    aux_full = F.interpolate(
                        aux_alpha, size=(H, W), mode="bilinear",
                        align_corners=False).clamp(0.0, 1.0)
                    aux_cpu = aux_full.to("cpu", dtype=torch.float16)
                    for j, t_abs in enumerate(range(t0, t1)):
                        carry_cache[t_abs] = aux_cpu[j].clone()
                    next_start = starts[i + 1] if i + 1 < len(starts) else T_all
                    for old_t in [k for k in carry_cache if k < next_start]:
                        del carry_cache[old_t]
                    del aux_alpha, aux_full, aux_cpu
                w = taper_weights(Tc, overlap, is_first=(i == 0),
                                  is_last=(i == len(starts) - 1),
                                  device="cpu", dtype=torch.float32)
                weighted = (baton_gpu * w.to(device).view(Tc, 1, 1, 1)).to("cpu").numpy()
                w_np = w.numpy()
                for j, t_abs in enumerate(range(t0, t1)):
                    if t_abs not in live_acc:
                        live_acc[t_abs] = weighted[j].copy()
                        live_w[t_abs] = float(w_np[j])
                    else:
                        live_acc[t_abs] += weighted[j]
                        live_w[t_abs] += float(w_np[j])
                next_start = starts[i + 1] if i + 1 < len(starts) else T_all
                for old_t in [k for k in feat_cache if k < next_start]:
                    del feat_cache[old_t]
                del s1, baton_gpu, weighted, moge_feat, cradio_feat, rvm_feat
                del rgb_c, hint_c, hint_quality_c, model_chunk
                flush_before(next_start)
                print(f"      window {i + 1}/{len(starts)} [{t0}:{t1}]", flush=True)
            flush_before(T_all + 1)
        synchronize(device)
    except BaseException as exc:
        main_exc = exc
        raise
    finally:
        stop_event.set()
        f0_state_ready.set()
        # Drain f0_queue and release inflight_sem so producer exits immediately.
        try:
            f0_queue.get_nowait()
        except queue.Empty:
            pass
        for _ in range(8):
            try:
                inflight_sem.release()
            except Exception:
                break
        prod_thread.join(timeout=5.0)
        if hint_reader is not None:
            hint_reader.close()
        feat_cache.clear()
        live_acc.clear()
        live_w.clear()
        carry_cache.clear()
        with model_lock:
            model_frames.clear()
        if main_exc is None and prod_error:
            raise prod_error[0]
