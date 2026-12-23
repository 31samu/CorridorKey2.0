"""Fast, low-overhead model loading helpers for CorridorKey v2.

Avoids three startup bottlenecks on Apple Silicon PyTorch 2.9.1:
1. Constructing modules on CPU with skipped random initialization instead of
   `torch.device("meta")`, which avoids lazy imports of sympy, torch._dynamo
   and torch.onnx during meta dispatch.
2. Streaming `.safetensors` files sequentially via `readinto` (with
   `F_NOCACHE` on macOS) into a small reusable buffer and casting on the fly,
   replacing slow demand-paged mmap faults on memory-constrained Macs.
3. Packing large parameters/buffers into 256-byte-aligned flat contiguous
   tensors per dtype so CPU<->MPS transfers execute in a single blit instead
   of hundreds of per-tensor copies.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import threading
from typing import Callable
import weakref

import torch
import torch.nn as nn

_F_NOCACHE = 48

_SKIP_LOCK = threading.Lock()
_SKIP_COUNT = 0
_SKIP_SAVED: list[tuple[object, str, object]] = []
_SKIP_TLS = threading.local()

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def is_skip_init_active() -> bool:
    """Return True when the current thread is inside `skip_param_init()`."""
    return bool(getattr(_SKIP_TLS, "active", False))


def _make_guarded_reset(orig):
    def wrapped(self, *args, **kwargs):
        if is_skip_init_active():
            return None
        return orig(self, *args, **kwargs)
    return wrapped


def _make_guarded_init(orig):
    def wrapped(tensor, *args, **kwargs):
        if is_skip_init_active():
            return tensor
        return orig(tensor, *args, **kwargs)
    return wrapped


@contextmanager
def skip_param_init():
    """Skip expensive parameter initialization on the calling thread.

    Safe to call while weights are about to be assigned from a checkpoint.
    Preserves non-persistent buffers built with `torch.arange` / `sin` / `cos`.
    """
    global _SKIP_COUNT
    prev = getattr(_SKIP_TLS, "active", False)
    _SKIP_TLS.active = True
    with _SKIP_LOCK:
        if _SKIP_COUNT == 0:
            _SKIP_SAVED.clear()
            for cls in (
                nn.Linear,
                nn.Conv1d, nn.Conv2d, nn.Conv3d,
                nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
                nn.LayerNorm, nn.GroupNorm,
            ):
                orig = cls.reset_parameters
                _SKIP_SAVED.append((cls, "reset_parameters", orig))
                cls.reset_parameters = _make_guarded_reset(orig)
            for name in (
                "trunc_normal_", "normal_", "uniform_",
                "kaiming_uniform_", "kaiming_normal_",
                "xavier_uniform_", "xavier_normal_",
                "orthogonal_",
                "zeros_", "ones_", "eye_", "constant_",
            ):
                orig = getattr(nn.init, name, None)
                if orig is not None:
                    _SKIP_SAVED.append((nn.init, name, orig))
                    setattr(nn.init, name, _make_guarded_init(orig))
        _SKIP_COUNT += 1
    try:
        yield
    finally:
        _SKIP_TLS.active = prev
        with _SKIP_LOCK:
            _SKIP_COUNT -= 1
            if _SKIP_COUNT == 0:
                for obj, attr, orig in _SKIP_SAVED:
                    setattr(obj, attr, orig)
                _SKIP_SAVED.clear()


def read_safetensors_header(path: str | os.PathLike) -> tuple[dict, int, list[str]]:
    """Return `(header, data_start_offset, keys_in_file_order)` for a safetensors file."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = int.from_bytes(raw_len, "little")
        header = json.loads(f.read(header_len))
    data_start = 8 + header_len
    ordered = sorted(
        (k for k in header if k != "__metadata__"),
        key=lambda k: header[k]["data_offsets"][0],
    )
    return header, data_start, ordered


def _read_exact_into(fobj, mv: memoryview) -> None:
    """Fill `mv` completely using unbuffered `readinto`."""
    total = len(mv)
    got = 0
    while got < total:
        n = fobj.readinto(mv[got:])
        if not n:
            raise EOFError(f"Unexpected EOF after {got} of {total} bytes")
        got += n


def load_safetensors_streaming(
    path: str | os.PathLike,
    *,
    target_dtype_fn: Callable[[str, torch.dtype], torch.dtype] | None = None,
    skip_keys: set[str] | frozenset[str] | None = None,
    group_fn: Callable[[str, torch.dtype, int], str | None] | None = None,
    prepacked_out: dict[str, list[torch.Tensor]] | None = None,
    use_nocache: bool = True,
    chunk_mb: int = 32,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Stream a `.safetensors` file sequentially with optional on-the-fly casting.

    On macOS with `use_nocache=True`, sets `F_NOCACHE` on the file descriptor
    so reading discarded FP32 weights does not evict the unified buffer cache
    (already-cached pages are still served from RAM). When `group_fn` returns
    a group name for a tensor, it is cast directly into a 256-byte-aligned
    flat buffer stored in `prepacked_out[group]` to avoid a second copy.
    """
    path = Path(path)
    header, data_start, ordered = read_safetensors_header(path)
    metadata = header.get("__metadata__") or {}

    # Plan destination dtypes and optional flat pre-packed buffers up front.
    plan: list[tuple[str, torch.dtype, torch.dtype, tuple[int, ...], int, int]] = []
    bucket_totals: dict[tuple[str, torch.dtype], int] = {}
    bucket_counts: dict[tuple[str, torch.dtype], int] = {}
    key_group: dict[str, str] = {}
    for key in ordered:
        if skip_keys and key in skip_keys:
            continue
        info = header[key]
        src_dtype = _SAFETENSORS_DTYPES.get(info["dtype"])
        if src_dtype is None:
            from safetensors.torch import load_file
            raw = load_file(str(path), device="cpu")
            out: dict[str, torch.Tensor] = {}
            for k in ordered:
                if skip_keys and k in skip_keys:
                    continue
                t = raw[k]
                dst_dt = target_dtype_fn(k, t.dtype) if target_dtype_fn else t.dtype
                out[k] = t.to(dst_dt) if dst_dt != t.dtype else t
            return metadata, out
        dst_dtype = target_dtype_fn(key, src_dtype) if target_dtype_fn else src_dtype
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        nbytes = end - start
        plan.append((key, src_dtype, dst_dtype, shape, start, end))
        if group_fn is not None and nbytes > 0 and dst_dtype.is_floating_point:
            numel = nbytes // src_dtype.itemsize
            grp = group_fn(key, dst_dtype, numel * dst_dtype.itemsize)
            if grp is not None:
                key_group[key] = grp
                align = max(1, 256 // dst_dtype.itemsize)
                bkey = (grp, dst_dtype)
                bucket_counts[bkey] = bucket_counts.get(bkey, 0) + 1
                bucket_totals[bkey] = bucket_totals.get(bkey, 0) + ((numel + align - 1) // align) * align

    flat_bufs: dict[tuple[str, torch.dtype], torch.Tensor] = {}
    flat_pos: dict[tuple[str, torch.dtype], int] = {}
    for bkey, total in bucket_totals.items():
        if bucket_counts[bkey] >= 2:
            buf = torch.empty(total, dtype=bkey[1])
            flat_bufs[bkey] = buf
            flat_pos[bkey] = 0
            if prepacked_out is not None:
                prepacked_out.setdefault(bkey[0], []).append(buf)

    chunk_bytes = max(1, int(chunk_mb)) * 1024 * 1024
    # Align chunk size to 8 bytes so every supported element size divides it.
    chunk_bytes = (chunk_bytes // 8) * 8
    scratch_u8: torch.Tensor | None = None
    scratch_mv: memoryview | None = None

    def get_scratch() -> tuple[torch.Tensor, memoryview]:
        nonlocal scratch_u8, scratch_mv
        if scratch_u8 is None:
            scratch_u8 = torch.empty(chunk_bytes, dtype=torch.uint8)
            scratch_mv = memoryview(scratch_u8.numpy())
        return scratch_u8, scratch_mv

    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        if use_nocache and sys.platform == "darwin":
            try:
                import fcntl
                fcntl.fcntl(fd, _F_NOCACHE, 1)
            except OSError:
                pass
        with os.fdopen(fd, "rb", buffering=0) as fobj:
            fd = -1
            fobj.seek(data_start)
            cur = 0
            state_dict: dict[str, torch.Tensor] = {}
            for key, src_dtype, dst_dtype, shape, start, end in plan:
                nbytes = end - start
                if start != cur:
                    fobj.seek(data_start + start)
                    cur = start
                if nbytes == 0:
                    state_dict[key] = torch.empty(shape, dtype=dst_dtype)
                    continue
                elem_size = src_dtype.itemsize
                numel = nbytes // elem_size
                grp = key_group.get(key)
                bkey = (grp, dst_dtype) if grp is not None else None
                if bkey is not None and bkey in flat_bufs:
                    off = flat_pos[bkey]
                    dst_flat = flat_bufs[bkey][off:off + numel]
                    align = max(1, 256 // dst_dtype.itemsize)
                    flat_pos[bkey] = off + ((numel + align - 1) // align) * align
                else:
                    dst_flat = torch.empty(numel, dtype=dst_dtype)
                if dst_dtype == src_dtype:
                    _read_exact_into(fobj, memoryview(dst_flat.view(torch.uint8).numpy()))
                else:
                    buf_u8, buf_mv = get_scratch()
                    if nbytes <= chunk_bytes:
                        _read_exact_into(fobj, buf_mv[:nbytes])
                        dst_flat.copy_(buf_u8[:nbytes].view(src_dtype))
                    else:
                        step = (chunk_bytes // elem_size) * elem_size
                        pos_b = 0
                        pos_e = 0
                        while pos_b < nbytes:
                            take = min(step, nbytes - pos_b)
                            _read_exact_into(fobj, buf_mv[:take])
                            cnt = take // elem_size
                            dst_flat[pos_e:pos_e + cnt].copy_(buf_u8[:take].view(src_dtype))
                            pos_b += take
                            pos_e += cnt
                state_dict[key] = dst_flat.view(shape)
                cur = end
            return metadata, state_dict
    finally:
        if fd >= 0:
            os.close(fd)


# ---------------------------------------------------------------------------
# Flat contiguous weight packing for fast CPU <-> MPS transfers
# ---------------------------------------------------------------------------

_SKIP_PACK_BUFFERS = frozenset({"_wv", "_wg", "_w_packed"})


class _PackedGroup:
    __slots__ = ("buffer", "entries")

    def __init__(self, buffer: torch.Tensor, entries: list):
        self.buffer = buffer
        # Each entry: (mod, attr, elem_offset, numel, shape, is_param, swiglu_hidden)
        self.entries = entries

    def rebind(self) -> None:
        buf = self.buffer
        for mod_ref, attr, off, numel, shape, is_param, extra in self.entries:
            mod = mod_ref()
            if mod is None:
                continue
            view = buf[off:off + numel].view(shape)
            if is_param:
                mod._parameters[attr] = nn.Parameter(view, requires_grad=False)
            else:
                mod._buffers[attr] = view
                if extra is not None:
                    kind, dim = extra
                    if kind == "swiglu_w":
                        mod.w_gate._parameters["weight"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.w_up._parameters["weight"] = nn.Parameter(
                            view[dim:], requires_grad=False)
                    elif kind == "swiglu_b":
                        mod.w_gate._parameters["bias"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.w_up._parameters["bias"] = nn.Parameter(
                            view[dim:], requires_grad=False)
                    elif kind == "mha_qkv_w":
                        mod.query._parameters["weight"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.key._parameters["weight"] = nn.Parameter(
                            view[dim:2 * dim], requires_grad=False)
                        mod.value._parameters["weight"] = nn.Parameter(
                            view[2 * dim:], requires_grad=False)
                    elif kind == "mha_qkv_b":
                        mod.query._parameters["bias"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.key._parameters["bias"] = nn.Parameter(
                            view[dim:2 * dim], requires_grad=False)
                        mod.value._parameters["bias"] = nn.Parameter(
                            view[2 * dim:], requires_grad=False)
                    elif kind == "down_wt":
                        in_c, kh, kw = dim
                        mod.conv._parameters["weight"] = nn.Parameter(
                            view.t().unflatten(1, (in_c, kh, kw)), requires_grad=False)

    def to(self, device: torch.device) -> None:
        if self.buffer.device == device:
            return
        self.buffer = self.buffer.to(device)
        self.rebind()


class PackedWeights:
    """Holds flat 256-byte-aligned weight buffers attached to an `nn.Module`."""

    __slots__ = ("groups",)

    def __init__(self, groups: list[_PackedGroup]):
        self.groups = groups

    def to(self, device: torch.device) -> None:
        for group in self.groups:
            group.to(device)


def pack_module_weights(
    module: nn.Module | None,
    *,
    min_bytes: int = 0,
    prepacked: list[torch.Tensor] | None = None,
) -> PackedWeights | None:
    """Pack floating-point parameters and fused buffers into flat tensors.

    Fused SwiGLU (`_w_gu`/`_b_gu`) and RVM self-attention (`_w_qkv`/`_b_qkv`)
    buffers keep their constituent weights/biases rebound as zero-copy views
    so they are not duplicated. Tensors already backed by a buffer in
    `prepacked` are adopted without copying.
    """
    if module is None:
        return None
    pre_by_ptr: dict[int, tuple[torch.Tensor, list]] = {}
    if prepacked:
        for buf in prepacked:
            pre_by_ptr[buf.untyped_storage().data_ptr()] = (buf, [])

    # Track modules whose weights/biases share storage with fused buffers.
    swiglu_w_fused: set[int] = set()
    swiglu_b_fused: set[int] = set()
    mha_w_fused: set[int] = set()
    mha_b_fused: set[int] = set()
    down_wt_fused: set[int] = set()
    for mod in module.modules():
        w_gu = mod._buffers.get("_w_gu")
        if (isinstance(w_gu, torch.Tensor)
                and hasattr(mod, "w_gate") and hasattr(mod, "w_up")):
            wg = mod.w_gate._parameters.get("weight")
            wu = mod.w_up._parameters.get("weight")
            if (isinstance(wg, torch.Tensor) and isinstance(wu, torch.Tensor)
                    and wg.untyped_storage().data_ptr() == w_gu.untyped_storage().data_ptr()
                    and wu.untyped_storage().data_ptr() == w_gu.untyped_storage().data_ptr()
                    and wg.shape[0] + wu.shape[0] == w_gu.shape[0]
                    and wg.shape[0] == wu.shape[0]):
                swiglu_w_fused.add(id(mod))
        b_gu = mod._buffers.get("_b_gu")
        if (isinstance(b_gu, torch.Tensor)
                and hasattr(mod, "w_gate") and hasattr(mod, "w_up")):
            bg = mod.w_gate._parameters.get("bias")
            bu = mod.w_up._parameters.get("bias")
            if (isinstance(bg, torch.Tensor) and isinstance(bu, torch.Tensor)
                    and bg.untyped_storage().data_ptr() == b_gu.untyped_storage().data_ptr()
                    and bu.untyped_storage().data_ptr() == b_gu.untyped_storage().data_ptr()
                    and bg.shape[0] + bu.shape[0] == b_gu.shape[0]
                    and bg.shape[0] == bu.shape[0]):
                swiglu_b_fused.add(id(mod))
        w_qkv = mod._buffers.get("_w_qkv")
        if (isinstance(w_qkv, torch.Tensor)
                and hasattr(mod, "query") and hasattr(mod, "key") and hasattr(mod, "value")):
            wq = mod.query._parameters.get("weight")
            wk = mod.key._parameters.get("weight")
            wv = mod.value._parameters.get("weight")
            if (isinstance(wq, torch.Tensor) and isinstance(wk, torch.Tensor) and isinstance(wv, torch.Tensor)
                    and wq.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()
                    and wk.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()
                    and wv.untyped_storage().data_ptr() == w_qkv.untyped_storage().data_ptr()):
                mha_w_fused.add(id(mod))
        b_qkv = mod._buffers.get("_b_qkv")
        if (isinstance(b_qkv, torch.Tensor)
                and hasattr(mod, "query") and hasattr(mod, "key") and hasattr(mod, "value")):
            bq = mod.query._parameters.get("bias")
            bk = mod.key._parameters.get("bias")
            bv = mod.value._parameters.get("bias")
            if (isinstance(bq, torch.Tensor) and isinstance(bk, torch.Tensor) and isinstance(bv, torch.Tensor)
                    and bq.untyped_storage().data_ptr() == b_qkv.untyped_storage().data_ptr()
                    and bk.untyped_storage().data_ptr() == b_qkv.untyped_storage().data_ptr()
                    and bv.untyped_storage().data_ptr() == b_qkv.untyped_storage().data_ptr()):
                mha_b_fused.add(id(mod))
        w_t = mod._buffers.get("_w_t")
        if isinstance(w_t, torch.Tensor) and hasattr(mod, "conv"):
            cw = mod.conv._parameters.get("weight")
            if (isinstance(cw, torch.Tensor)
                    and cw.untyped_storage().data_ptr() == w_t.untyped_storage().data_ptr()):
                down_wt_fused.add(id(mod))

    buckets: dict[tuple[torch.device, torch.dtype], list] = {}
    seen_ids: set[int] = set()

    def _register(mod, attr, tensor, is_param, extra):
        ptr = tensor.untyped_storage().data_ptr()
        if ptr in pre_by_ptr:
            pre_by_ptr[ptr][1].append((
                weakref.ref(mod), attr, tensor.storage_offset(), tensor.numel(),
                tuple(tensor.shape), is_param, extra,
            ))
        else:
            buckets.setdefault((tensor.device, tensor.dtype), []).append(
                (mod, attr, tensor, is_param, extra))

    for mod in module.modules():
        if id(mod) in swiglu_w_fused:
            w_gu = mod._buffers["_w_gu"]
            if (w_gu.is_floating_point() and not w_gu.is_meta
                    and w_gu.is_contiguous()
                    and w_gu.numel() * w_gu.element_size() >= min_bytes):
                hidden = mod.w_gate._parameters["weight"].shape[0]
                _register(mod, "_w_gu", w_gu, False, ("swiglu_w", hidden))
                seen_ids.add(id(mod.w_gate._parameters["weight"]))
                seen_ids.add(id(mod.w_up._parameters["weight"]))
                seen_ids.add(id(w_gu))
        if id(mod) in swiglu_b_fused:
            b_gu = mod._buffers["_b_gu"]
            if (b_gu.is_floating_point() and not b_gu.is_meta
                    and b_gu.is_contiguous()
                    and b_gu.numel() * b_gu.element_size() >= min_bytes):
                hidden = mod.w_gate._parameters["bias"].shape[0]
                _register(mod, "_b_gu", b_gu, False, ("swiglu_b", hidden))
                seen_ids.add(id(mod.w_gate._parameters["bias"]))
                seen_ids.add(id(mod.w_up._parameters["bias"]))
                seen_ids.add(id(b_gu))
        if id(mod) in mha_w_fused:
            w_qkv = mod._buffers["_w_qkv"]
            if (w_qkv.is_floating_point() and not w_qkv.is_meta
                    and w_qkv.is_contiguous()
                    and w_qkv.numel() * w_qkv.element_size() >= min_bytes):
                dim = mod.query._parameters["weight"].shape[0]
                _register(mod, "_w_qkv", w_qkv, False, ("mha_qkv_w", dim))
                seen_ids.add(id(mod.query._parameters["weight"]))
                seen_ids.add(id(mod.key._parameters["weight"]))
                seen_ids.add(id(mod.value._parameters["weight"]))
                seen_ids.add(id(w_qkv))
        if id(mod) in mha_b_fused:
            b_qkv = mod._buffers["_b_qkv"]
            if (b_qkv.is_floating_point() and not b_qkv.is_meta
                    and b_qkv.is_contiguous()
                    and b_qkv.numel() * b_qkv.element_size() >= min_bytes):
                dim = mod.query._parameters["bias"].shape[0]
                _register(mod, "_b_qkv", b_qkv, False, ("mha_qkv_b", dim))
                seen_ids.add(id(mod.query._parameters["bias"]))
                seen_ids.add(id(mod.key._parameters["bias"]))
                seen_ids.add(id(mod.value._parameters["bias"]))
                seen_ids.add(id(b_qkv))
        if id(mod) in down_wt_fused:
            w_t = mod._buffers["_w_t"]
            if (w_t.is_floating_point() and not w_t.is_meta
                    and w_t.is_contiguous()
                    and w_t.numel() * w_t.element_size() >= min_bytes):
                cw = mod.conv._parameters["weight"]
                _register(mod, "_w_t", w_t, False, ("down_wt", tuple(cw.shape[1:])))
                seen_ids.add(id(cw))
                seen_ids.add(id(w_t))

        for name, param in mod._parameters.items():
            if param is None or id(param) in seen_ids:
                continue
            if (param.is_floating_point() and not param.is_meta
                    and param.is_contiguous()
                    and param.numel() * param.element_size() >= min_bytes):
                _register(mod, name, param, True, None)
                seen_ids.add(id(param))

        for name, buf in mod._buffers.items():
            if buf is None or id(buf) in seen_ids:
                continue
            if (buf.is_floating_point() and not buf.is_meta
                    and buf.is_contiguous()
                    and buf.numel() * buf.element_size() >= min_bytes):
                _register(mod, name, buf, False, None)
                seen_ids.add(id(buf))

    groups: list[_PackedGroup] = []
    for buf, entries in pre_by_ptr.values():
        if entries:
            groups.append(_PackedGroup(buf, entries))

    for (device, dtype), items in buckets.items():
        if len(items) < 2:
            continue
        align = max(1, 256 // dtype.itemsize)
        total = 0
        offsets: list[int] = []
        for _, _, tensor, _, _ in items:
            offsets.append(total)
            n = tensor.numel()
            total += ((n + align - 1) // align) * align
        flat = torch.empty(total, dtype=dtype, device=device)
        entries = []
        for idx in range(len(items)):
            mod, attr, tensor, is_param, extra = items[idx]
            off = offsets[idx]
            n = tensor.numel()
            shape = tuple(tensor.shape)
            flat[off:off + n].copy_(tensor.detach().reshape(-1))
            view = flat[off:off + n].view(shape)
            if is_param:
                mod._parameters[attr] = nn.Parameter(view, requires_grad=False)
            else:
                mod._buffers[attr] = view
                if extra is not None:
                    kind, dim = extra
                    if kind == "swiglu_w":
                        mod.w_gate._parameters["weight"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.w_up._parameters["weight"] = nn.Parameter(
                            view[dim:], requires_grad=False)
                    elif kind == "swiglu_b":
                        mod.w_gate._parameters["bias"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.w_up._parameters["bias"] = nn.Parameter(
                            view[dim:], requires_grad=False)
                    elif kind == "mha_qkv_w":
                        mod.query._parameters["weight"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.key._parameters["weight"] = nn.Parameter(
                            view[dim:2 * dim], requires_grad=False)
                        mod.value._parameters["weight"] = nn.Parameter(
                            view[2 * dim:], requires_grad=False)
                    elif kind == "mha_qkv_b":
                        mod.query._parameters["bias"] = nn.Parameter(
                            view[:dim], requires_grad=False)
                        mod.key._parameters["bias"] = nn.Parameter(
                            view[dim:2 * dim], requires_grad=False)
                        mod.value._parameters["bias"] = nn.Parameter(
                            view[2 * dim:], requires_grad=False)
                    elif kind == "down_wt":
                        in_c, kh, kw = dim
                        mod.conv._parameters["weight"] = nn.Parameter(
                            view.t().unflatten(1, (in_c, kh, kw)), requires_grad=False)
            # Release the old tensor immediately to avoid holding two full copies.
            items[idx] = None
            del tensor
            entries.append((weakref.ref(mod), attr, off, n, shape, is_param, extra))
        groups.append(_PackedGroup(flat, entries))

    packed = PackedWeights(groups) if groups else None
    module._packed_weights = packed
    return packed


def move_packed(module: nn.Module | None, device: str | torch.device) -> nn.Module | None:
    """Move `module` to `device`, transferring packed flat buffers first."""
    if module is None:
        return None
    target = torch.device(device)
    if not hasattr(module, "modules"):
        return module.cpu() if target.type == "cpu" else module.to(target)
    for mod in module.modules():
        packed = mod.__dict__.get("_packed_weights")
        if packed is not None:
            packed.to(target)
    # Only move remaining unpacked tensors that are not already on target,
    # and clear any device-specific eval caches (mirrors nn.Module._apply).
    for mod in module.modules():
        for cache_attr in ("_pos_cache", "_posenc_cache", "_eval_cache"):
            cache = mod.__dict__.get(cache_attr)
            if isinstance(cache, dict) and cache:
                cache.clear()
        for name, param in mod._parameters.items():
            if param is not None and param.device != target:
                mod._parameters[name] = nn.Parameter(
                    param.detach().to(target), requires_grad=param.requires_grad)
        for name, buf in mod._buffers.items():
            if buf is not None and buf.device != target:
                mod._buffers[name] = buf.to(target)
    return module
