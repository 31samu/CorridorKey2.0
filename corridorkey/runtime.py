from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
import threading

import numpy as np
import torch
import torch.nn.functional as F

from . import color_utils as cu
from .fast_load import (
    load_safetensors_streaming,
    move_packed,
    pack_module_weights,
    read_safetensors_header,
)
from .model import CorridorKeyV3
from .stage2 import _supports_patch_projection
from .device import area_resize, empty_cache, memory_budget_gb, model_device, synchronize
from .mps_attention import available as native_attention_available
from .video_io import (
    ImageSequenceWriter,
    ThreadedVideoWriter,
    WriterConfig,
    apply_linear_adjust,
    frame_paths,
    has_linear_adjust,
    iter_frame_dir_chunks,
    iter_video_frame_chunks,
    load_initial_hint_frame,
    make_checker,
    make_hint_reader,
    none_path,
    probe_frame_dir_meta,
    probe_video_meta,
    resize_chw_lanczos,
    raw_clip_name,
    safe_remove,
    taper_weights,
    window_starts,
    SequentialFrameDirWindowReader,
    SequentialVideoWindowReader,
)


@dataclass
class RuntimePaths:
    package_root: Path
    weights: Path
    foundation_stats: Path
    rvm_ckpt: Path
    moge_checkpoint: Path
    cradio_dir: Path

    @staticmethod
    def _resolve_user_or_package_path(root: Path, value, default: str) -> Path:
        if value is None:
            return (root / default).resolve()
        path = Path(value)
        if path.is_absolute():
            return path.resolve()
        cwd_path = (Path.cwd() / path).resolve()
        if cwd_path.exists():
            return cwd_path
        return (root / path).resolve()

    @staticmethod
    def _prefer_safetensors(root: Path, stem: str) -> str:
        # Legacy pickle .pt files are still accepted if that is all that is present.
        if not (root / f"{stem}.safetensors").exists() and (root / f"{stem}.pt").exists():
            return f"{stem}.pt"
        return f"{stem}.safetensors"

    @classmethod
    def from_package(cls, package_root: str | os.PathLike,
                     weights: str | os.PathLike | None = None):
        root = Path(package_root).resolve()
        return cls(
            package_root=root,
            weights=cls._resolve_user_or_package_path(
                root, weights, cls._prefer_safetensors(root, "weights/corridorkey_v2")),
            foundation_stats=(
                root / cls._prefer_safetensors(root, "weights/foundation_stats")).resolve(),
            rvm_ckpt=(root / "vfms/rvm/pretrain_rvm_small16_256_204031069.npz").resolve(),
            moge_checkpoint=(root / "vfms/moge/model.pt").resolve(),
            cradio_dir=(root / "vfms/cradio/C-RADIOv4-SO400M").resolve(),
        )

    def validate(self) -> None:
        missing = [
            p for p in (
                self.weights, self.foundation_stats, self.rvm_ckpt,
                self.moge_checkpoint, self.cradio_dir,
            )
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "missing runtime asset(s): " + ", ".join(str(p) for p in missing)
                + "\nRun `python scripts/download_weights.py` to fetch them.")


@dataclass
class InferenceConfig:
    hann_chunk: int = 80
    hann_stride: int = 40
    carry_hint: bool = True
    hint_quality: float = 0.95
    carry_hint_quality: float = 0.95
    shape_quantum: int = 128
    model_scale: float = 1.0
    num_frames: int = -1
    start_mode: str = "begin"
    seed: int = 0
    low_vram: bool = False
    # Pick hann_chunk/hann_stride/low_vram per clip from free GPU memory.
    auto_vram: bool = False
    low_vram_foundation_chunk: int = 4
    low_vram_mlp_chunk_tokens: int = 65536
    low_vram_enc_frame_chunk: int = 1
    low_vram_swin_window_batch: int = 16
    low_vram_full_attn_query_chunk_tokens: int = 2048
    stage2_batch: int = 1
    outputs: set[str] = field(default_factory=lambda: {"alpha", "fg"})
    temp_dir: Path = Path(tempfile.gettempdir()) / "corridorkey_v2"
    linear_brightness: float = 1.0
    linear_contrast: float = 1.0
    linear_contrast_pivot: float = 0.18
    frame_dir_fps: float = 24.0
    frame_dir_linear: bool = False
    cutout_linear: bool = False
    despill_strength: float = 0.5
    output_format: str = "video"
    exr_dtype: str = "half"
    exr_compression: str = "zip"
    png_rgb_bits: int = 16


# Peak GPU memory in GiB by megapixels of model input, measured at each Hann
# chunk size. Keys are low_vram False/True.
_VRAM_PEAK_GB = {
    False: ((8, 24, 48, 80), (
        (0.98, (6.19, 7.52, 9.77, 12.89)),
        (2.21, (7.50, 11.33, 18.66, 24.89)),
        (3.93, (9.06, 14.78, 23.92, 33.19)),
        (8.36, (13.94, 25.96, 45.15, 70.45)),
    )),
    True: ((1, 2, 4, 8, 24, 48, 80), (
        (0.98, (2.71, 2.78, 2.94, 3.25, 4.54, 6.57, 9.50)),
        (2.21, (2.80, 2.97, 3.35, 4.12, 7.69, 13.20, 20.56)),
        (3.93, (2.92, 3.23, 3.85, 5.09, 10.09, 17.57, 27.75)),
        (8.36, (3.25, 3.92, 5.28, 8.38, 20.78, 39.66, 64.65)),
    )),
}
# Intermediate Auto windows use interpolation between measured peaks.
_AUTO_WINDOWS = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80)
_VRAM_MARGIN_SCALE = 1.1
_VRAM_MARGIN_GB = 0.3


def _interp(x: float, points) -> float:
    """Piecewise-linear through (x, y) points, extrapolating past the ends."""
    points = list(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1 or (x1, y1) == points[-1]:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[0][1]


def estimate_peak_vram_gb(megapixels: float, frames: int, low_vram: bool) -> float:
    """Estimated peak GPU memory for a Hann window of `frames` frames."""
    chunks, rows = _VRAM_PEAK_GB[low_vram]
    frames = max(frames, chunks[0])
    per_chunk = [
        max(_interp(megapixels, [(mp, peaks[i]) for mp, peaks in rows]), rows[0][1][i])
        for i in range(len(chunks))
    ]
    return _interp(frames, zip(chunks, per_chunk))


def select_vram_profile(shape_hw, num_frames: int, budget_gb: float):
    """Largest Hann window that fits `budget_gb`, as (chunk, stride, low_vram, estimate).

    Bigger windows give better temporal consistency, and low-VRAM mode is
    exact, so a larger low-VRAM window is preferred over a smaller normal one.
    Falls back to a single-frame window when nothing is estimated to fit.
    """
    megapixels = shape_hw[0] * shape_hw[1] / 1e6
    for chunk in reversed(_AUTO_WINDOWS):
        for low_vram in (False, True):
            if chunk < _VRAM_PEAK_GB[low_vram][0][0]:
                continue
            estimate = estimate_peak_vram_gb(megapixels, min(chunk, num_frames), low_vram)
            if estimate * _VRAM_MARGIN_SCALE + _VRAM_MARGIN_GB <= budget_gb:
                return chunk, max(1, chunk // 2), low_vram, estimate
    return 1, 1, True, estimate


def apply_auto_vram(cfg: InferenceConfig, shape_hw, num_frames: int, device="cuda") -> float:
    budget_gb = memory_budget_gb(device)
    chunk, stride, low_vram, estimate = select_vram_profile(shape_hw, num_frames, budget_gb)
    cfg.hann_chunk, cfg.hann_stride, cfg.low_vram = chunk, stride, low_vram
    if torch.device(device).type == "mps" and low_vram:
        # CUDA-sized batches retain much larger attention intermediates on MPS.
        # This applies only to automatic memory selection. Explicit Hann or
        # low-VRAM mode retains the user's batch settings.
        for name, limit in (
            ("low_vram_full_attn_query_chunk_tokens", 512),
            ("low_vram_swin_window_batch", 4),
            ("low_vram_mlp_chunk_tokens", 16384),
        ):
            current = getattr(cfg, name)
            if current > 0:
                setattr(cfg, name, min(current, limit))
        if budget_gb < 6:
            # Small unified-memory Macs need smaller *spatial* batches too.
            # These controls preserve attention token sets and model precision.
            native_attention = native_attention_available()
            for name, limit in (
                ("low_vram_foundation_chunk", 1),
                ("low_vram_full_attn_query_chunk_tokens", 512 if native_attention else 128),
                ("low_vram_swin_window_batch", 4 if native_attention else 1),
                ("low_vram_mlp_chunk_tokens", 16384 if native_attention else 4096),
            ):
                current = getattr(cfg, name)
                if current > 0:
                    setattr(cfg, name, min(current, limit))
    _report_profile(cfg, shape_hw, device, budget_gb, estimate)
    return budget_gb


def _report_profile(cfg, shape_hw, device, budget_gb, estimate):
    chunk, stride, low_vram = cfg.hann_chunk, cfg.hann_stride, cfg.low_vram
    estimate_label = "CUDA reference peak" if torch.device(device).type == "mps" else "estimated peak"
    print(f"  Auto VRAM: {budget_gb:.1f} GB available at {shape_hw[1]}x{shape_hw[0]} -> "
          f"hann_chunk={chunk}, hann_stride={stride}, low_vram={low_vram} "
          f"({estimate_label} {estimate:.1f} GB)", flush=True)
    if estimate * _VRAM_MARGIN_SCALE + _VRAM_MARGIN_GB > budget_gb:
        print("  [WARNING] Even a single-frame window may not fit this GPU at this "
              "resolution. Inference may run out of memory.")


def prepare_runtime_environment(paths: RuntimePaths) -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    moge_root = paths.package_root / "third_party/MoGe"
    if str(moge_root) not in sys.path:
        sys.path.insert(0, str(moge_root))


def _resolve_package_path(paths: RuntimePaths, value: str | None) -> str | None:
    if value is None:
        return None
    p = Path(value)
    if not p.is_absolute():
        p = paths.package_root / p
    return str(p.resolve())


_ROPE_PERIOD_SUFFIXES = (".periods_t", ".periods_h", ".periods_w")


def load_runtime_checkpoint(path: Path, *, streaming: bool = False,
                            target_dtype_fn=None, group_fn=None,
                            prepacked_out=None) -> dict:
    """Read a runtime checkpoint from .safetensors (preferred) or legacy .pt."""
    path = Path(path)
    if path.suffix == ".safetensors":
        if streaming:
            header, state_dict = load_safetensors_streaming(
                path, target_dtype_fn=target_dtype_fn,
                group_fn=group_fn, prepacked_out=prepacked_out, use_nocache=True)
        else:
            from safetensors import safe_open
            from safetensors.torch import load_file
            with safe_open(str(path), framework="pt") as f:
                header = f.metadata() or {}
            state_dict = load_file(str(path), device="cpu")
        return {
            "format": header.get("format"),
            "model_config": json.loads(header.get("model_config", "{}")),
            "metadata": json.loads(header.get("metadata", "{}")),
            "state_dict": state_dict,
        }
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


class _MPSLinear(torch.nn.Linear):
    """Keep BF16 storage and rounding, using FP32 for large MPS projections."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.numel() // self.in_features
        # Avoid conversion overhead on small inputs. Fall back for large
        # canvases so neither FP32 activation exceeds 128 MiB.
        if (x.device.type != "mps" or self.training or torch.is_grad_enabled()
                or not torch.is_autocast_enabled("mps")
                or torch.get_autocast_dtype("mps") != torch.bfloat16
                or tokens < 512 or tokens * max(self.in_features, self.out_features) > 2**25):
            return super().forward(x)
        with torch.autocast("mps", enabled=False):
            bias = self.bias.float() if self.bias is not None else None
            return F.linear(x.bfloat16().float(), self.weight.float(), bias).bfloat16()


def _prepare_mps_projections(stage: torch.nn.Module) -> None:
    for parent in stage.modules():
        for name, layer in parent.named_children():
            if type(layer) is not torch.nn.Linear or layer.weight.numel() < 500_000:
                continue
            # Reuse the loaded parameters without allocating another weight matrix.
            proj = _MPSLinear(layer.in_features, layer.out_features,
                              bias=layer.bias is not None, device="meta")
            proj.weight, proj.bias = layer.weight, layer.bias
            setattr(parent, name, proj.train(layer.training))


def _prepare_mps_stage_buffers(stage: torch.nn.Module, *, fuse_swiglu: bool) -> None:
    for module in stage.modules():
        cls = module.__class__.__name__
        if cls == "DepthwiseSwiGLU2D" and getattr(module, "kernel_size", 0) == 7:
            wv = module.value.weight.detach().reshape(module.dim, 49).t().contiguous()
            wg = module.gate.weight.detach().reshape(module.dim, 49).t().contiguous()
            module.register_buffer("_wv", wv, persistent=False)
            module.register_buffer("_wg", wg, persistent=False)
        elif cls == "QKVDepthwiseSpatial" and getattr(module, "kernel_size", 0) == 7:
            c3 = 3 * module.dim
            wp = module.dw.weight.detach().reshape(c3, 49).t().contiguous()
            module.register_buffer("_w_packed", wp, persistent=False)
        elif (fuse_swiglu and cls == "Downsample4"
              and module.conv.kernel_size == (8, 8) and module.conv.stride == (4, 4)
              and module.conv.padding == (2, 2) and module.conv.groups == 1
              and module.conv.weight.dtype == torch.float16):
            _, in_c, kh, kw = module.conv.weight.shape
            wt = module.conv.weight.detach().flatten(1).t().contiguous()
            module.register_buffer("_w_t", wt, persistent=False)
            module.conv.weight = torch.nn.Parameter(
                wt.t().unflatten(1, (in_c, kh, kw)), requires_grad=False)
        elif (fuse_swiglu and cls in ("SwiGLU", "FusionLinSwiglu")
              and getattr(module, "dw", None) is None
              and module.w_gate.weight.numel() >= 500_000):
            hidden = module.w_gate.weight.shape[0]
            w_gu = torch.cat((module.w_gate.weight.detach(), module.w_up.weight.detach()), dim=0).contiguous()
            module.register_buffer("_w_gu", w_gu, persistent=False)
            # Rebind w_gate/w_up as zero-copy views so duplicate weights are freed
            # while preserving state_dict keys and CPU fallbacks.
            module.w_gate.weight = torch.nn.Parameter(w_gu[:hidden], requires_grad=False)
            module.w_up.weight = torch.nn.Parameter(w_gu[hidden:], requires_grad=False)
            if module.w_gate.bias is not None and module.w_up.bias is not None:
                b_gu = torch.cat((module.w_gate.bias.detach(), module.w_up.bias.detach()), dim=0).contiguous()
                module.register_buffer("_b_gu", b_gu, persistent=False)
                module.w_gate.bias = torch.nn.Parameter(b_gu[:hidden], requires_grad=False)
                module.w_up.bias = torch.nn.Parameter(b_gu[hidden:], requires_grad=False)


def _convert_linear_conv_bf16(root: torch.nn.Module) -> None:
    # Keep normalization, positional data and other parameters in FP32.
    for module in root.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d,
                               torch.nn.Conv3d, torch.nn.ConvTranspose1d,
                               torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d)):
            for param in module.parameters(recurse=False):
                if param.dtype == torch.float32:
                    param.data = param.detach().bfloat16()


def _clear_foundation_caches(foundations) -> None:
    cradio = getattr(foundations, "cradio", None)
    if cradio is None:
        return
    for module in cradio.modules():
        cache = getattr(module, "_pos_cache", None)
        if isinstance(cache, dict):
            cache.clear()


def _prepare_mps_rvm_buffers(rvm: torch.nn.Module) -> None:
    """Fuse RVM self-attention query/key/value linears into zero-copy QKV views."""
    for mod in rvm.modules():
        if mod.__class__.__name__ != "_MHA":
            continue
        if (hasattr(mod, "query") and hasattr(mod, "key") and hasattr(mod, "value")
                and mod.query.weight.shape == mod.key.weight.shape == mod.value.weight.shape):
            dim = mod.query.weight.shape[0]
            w_qkv = torch.cat((
                mod.query.weight.detach(),
                mod.key.weight.detach(),
                mod.value.weight.detach(),
            ), dim=0).contiguous()
            mod.register_buffer("_w_qkv", w_qkv, persistent=False)
            mod.query.weight = torch.nn.Parameter(w_qkv[:dim], requires_grad=False)
            mod.key.weight = torch.nn.Parameter(w_qkv[dim:2 * dim], requires_grad=False)
            mod.value.weight = torch.nn.Parameter(w_qkv[2 * dim:], requires_grad=False)
            if (mod.query.bias is not None and mod.key.bias is not None
                    and mod.value.bias is not None):
                b_qkv = torch.cat((
                    mod.query.bias.detach(),
                    mod.key.bias.detach(),
                    mod.value.bias.detach(),
                ), dim=0).contiguous()
                mod.register_buffer("_b_qkv", b_qkv, persistent=False)
                mod.query.bias = torch.nn.Parameter(b_qkv[:dim], requires_grad=False)
                mod.key.bias = torch.nn.Parameter(b_qkv[dim:2 * dim], requires_grad=False)
                mod.value.bias = torch.nn.Parameter(b_qkv[2 * dim:], requires_grad=False)


def _prepare_mps_foundations(foundations, *, bf16: bool, fp16: bool = False):
    foundations.requires_grad_(False)
    # FrozenFoundations calls only the MoGe encoder. Avoid moving the
    # depth/normal prediction heads to unified GPU memory on each clip.
    moge = getattr(foundations, "moge", None)
    for name in ("neck", "points_head", "normal_head", "mask_head", "scale_head"):
        if isinstance(getattr(moge, name, None), torch.nn.Module):
            setattr(moge, name, None)
    if fp16 or bf16:
        cradio = getattr(foundations, "cradio", None)
        rvm = getattr(foundations, "rvm", None)
        if fp16:
            # Run all three frozen backbones in native FP16 on MPS (faster and
            # closer to FP32 than BF16 on Apple Silicon), keeping wrapper stats FP32.
            if cradio is not None and not getattr(cradio, "_mps_fp16", False):
                cradio.half()
                cond = getattr(cradio, "input_conditioner", None)
                if cond is not None and hasattr(cond, "dtype"):
                    cond.dtype = torch.float16
                cradio._mps_fp16 = True
            if moge is not None and not getattr(moge, "_mps_fp16", False):
                moge.half()
                moge._mps_fp16 = True
            if rvm is not None and not getattr(rvm, "_mps_fp16", False):
                rvm.half()
                _prepare_mps_rvm_buffers(rvm)
                rvm._mps_fp16 = True
        else:
            _convert_linear_conv_bf16(foundations)
        prepacked = cradio.__dict__.pop("_prepacked_buffers", None) if cradio is not None else None
        pack_module_weights(foundations, prepacked=prepacked)


def _attach_stage2_aux_probe(stage1, stage2) -> None:
    """Copy Stage 1's channel-0 aux_depatchify weight (256 KB) onto Stage 2 for sparse mask probing."""
    aux = getattr(stage1, "aux_depatchify", None)
    deconv = getattr(aux, "deconv", None)
    if (deconv is None or getattr(aux, "fourier", None) is not None
            or not isinstance(deconv, torch.nn.ConvTranspose2d)
            or deconv.kernel_size != (16, 16) or deconv.stride != (8, 8)
            or deconv.padding != (4, 4) or deconv.groups != 1
            or deconv.out_channels < 1 or deconv.bias is None
            or deconv.weight.dtype != torch.float16):
        return
    w0 = deconv.weight.detach()[:, 0, :, :].reshape(deconv.in_channels, 256).contiguous()
    b0 = deconv.bias.detach()[0:1].float().contiguous()
    stage2.register_buffer("_aux_alpha_w0", w0, persistent=False)
    stage2.register_buffer("_aux_alpha_b0", b0, persistent=False)


def _prepare_mps_stage(stage, *, bf16: bool, fp16: bool = False, prepacked=None,
                       enable_kv_pool: bool = False):
    stage.requires_grad_(False)
    if fp16:
        saved_periods = [
            (module, attr, buf.detach().clone())
            for module in stage.modules()
            for attr in ("periods_t", "periods_h", "periods_w")
            if isinstance((buf := getattr(module, attr, None)), torch.Tensor)
        ]
        stage.half()
        for module, attr, buf in saved_periods:
            module.register_buffer(attr, buf.float(), persistent=False)
        _prepare_mps_stage_buffers(stage, fuse_swiglu=True)
        if enable_kv_pool:
            kv_pool = int(os.environ.get("CORRIDORKEY_MPS_KV_POOL", "2"))
            if kv_pool > 1:
                for module in stage.modules():
                    if module.__class__.__name__ == "FullSpatialAttention2D":
                        module.mps_kv_pool = kv_pool
        pack_module_weights(stage, prepacked=prepacked)
    elif bf16:
        _convert_linear_conv_bf16(stage)
        _prepare_mps_projections(stage)
        _prepare_mps_stage_buffers(stage, fuse_swiglu=False)
        pack_module_weights(stage, prepacked=prepacked)


def _collect_stage_stream_plan(stage1, stage2, *, fp16: bool, bf16: bool):
    """Build `(target_dtype_fn, group_fn)` so stages stream straight into flat buffers."""
    bf16_keys: set[str] = set()
    if bf16:
        conv_linear = (
            torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d,
            torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d, torch.nn.ConvTranspose3d,
        )
        for prefix, stage in (("stage1", stage1), ("stage2", stage2)):
            for mname, mod in stage.named_modules():
                if isinstance(mod, conv_linear):
                    for pname, _ in mod.named_parameters(recurse=False):
                        full = f"{prefix}.{mname}.{pname}" if mname else f"{prefix}.{pname}"
                        bf16_keys.add(full)

    fused_keys: set[str] = set()
    if fp16:
        for prefix, stage in (("stage1", stage1), ("stage2", stage2)):
            for mname, mod in stage.named_modules():
                if (mod.__class__.__name__ in ("SwiGLU", "FusionLinSwiglu")
                        and getattr(mod, "dw", None) is None
                        and mod.w_gate.weight.numel() >= 500_000):
                    base = f"{prefix}.{mname}." if mname else f"{prefix}."
                    fused_keys.add(base + "w_gate.weight")
                    fused_keys.add(base + "w_up.weight")
                    if mod.w_gate.bias is not None and mod.w_up.bias is not None:
                        fused_keys.add(base + "w_gate.bias")
                        fused_keys.add(base + "w_up.bias")
                elif (mod.__class__.__name__ == "Downsample4"
                      and mod.conv.kernel_size == (8, 8) and mod.conv.stride == (4, 4)
                      and mod.conv.padding == (2, 2) and mod.conv.groups == 1):
                    base = f"{prefix}.{mname}." if mname else f"{prefix}."
                    fused_keys.add(base + "conv.weight")

    def target_dtype_fn(key: str, src_dtype: torch.dtype) -> torch.dtype:
        if src_dtype != torch.float32:
            return src_dtype
        if fp16:
            return src_dtype if key.endswith(_ROPE_PERIOD_SUFFIXES) else torch.float16
        if bf16 and key in bf16_keys:
            return torch.bfloat16
        return src_dtype

    def group_fn(key: str, dst_dtype: torch.dtype, dst_nbytes: int) -> str | None:
        if dst_nbytes < 16384 or key in fused_keys or key.endswith(_ROPE_PERIOD_SUFFIXES):
            return None
        if key.startswith("stage1."):
            return "stage1"
        if key.startswith("stage2."):
            return "stage2"
        return None

    return target_dtype_fn, group_fn


def _prepare_mps_inference(model, *, bf16: bool, fp16: bool = False,
                           fast_approx: bool = False,
                           prepare_stages: bool = True):
    _prepare_mps_foundations(model.foundations, bf16=bf16, fp16=fp16)
    use_approx = bool(fp16 and fast_approx)
    if prepare_stages:
        s1_kv = use_approx and (os.environ.get("CORRIDORKEY_MPS_S1_KV_POOL", "2") != "1")
        _prepare_mps_stage(model.stage1, bf16=bf16, fp16=fp16, enable_kv_pool=s1_kv)
        if use_approx:
            _attach_stage2_aux_probe(model.stage1, model.stage2)
        if hasattr(model.stage2, "mps_sparse_enabled"):
            model.stage2.mps_sparse_enabled = use_approx
        _prepare_mps_stage(model.stage2, bf16=bf16, fp16=fp16, enable_kv_pool=use_approx)
    if fp16:
        model._mps_stage_dtype = torch.float16
        model._mps_optimized = True
        model._mps_fast_approx = use_approx
    elif bf16:
        model._mps_stage_dtype = None
        model._mps_optimized = True
        model._mps_fast_approx = False


def ensure_stages_ready(model) -> None:
    """Join any background Stage 1/2 loader thread and attach the stages."""
    future = getattr(model, "_stage_future", None)
    if future is None:
        return
    model._stage_future = None
    stage1, stage2, missing_count, fast_recon = future.result()
    model.stage1 = stage1
    model.stage2 = stage2
    print(f"  loaded weights; omitted frozen foundation tensors={missing_count}", flush=True)
    if fast_recon is True:
        print("  Fast MPS reconstruction enabled", flush=True)
    elif fast_recon is False:
        print("  Unsupported output head, using standard reconstruction", flush=True)
    if getattr(model, "_mps_fast_approx", False):
        print("  Fast MPS approximate mode enabled (KV pooling + sparse Stage 2)", flush=True)


def load_model(paths: RuntimePaths, device: str = "cuda", *,
               mps_fast_load=False, mps_bf16=False, mps_fp16=False,
               mps_fast_approx=False,
               mps_fast_reconstruction=False, defer_stages=False) -> CorridorKeyV3:
    paths.validate()
    prepare_runtime_environment(paths)
    is_mps = torch.device(device).type == "mps"
    env_fast_approx = (
        os.environ.get("CORRIDORKEY_MPS_FAST_APPROX", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    mps_fast_approx = (bool(mps_fast_approx) or env_fast_approx) and is_mps
    mps_fp16 = (bool(mps_fp16) or mps_fast_approx) and is_mps
    mps_bf16 = (bool(mps_bf16) or bool(mps_fast_reconstruction)) and not mps_fp16
    optimize = is_mps and (mps_fast_load or mps_bf16 or mps_fp16)
    checkpoint_init = optimize and (mps_bf16 or mps_fp16)
    weights_path = Path(paths.weights)
    is_safetensors = weights_path.suffix == ".safetensors"

    stream_after_build = checkpoint_init and is_safetensors
    if stream_after_build:
        raw_header, _, _ = read_safetensors_header(weights_path)
        header = raw_header.get("__metadata__") or {}
        if header.get("format") != "corridorkey_v2_runtime_checkpoint":
            raise RuntimeError(f"{paths.weights} is not a CorridorKey v2 runtime checkpoint")
        cfg = json.loads(header.get("model_config", "{}"))
        ckpt = None
    else:
        ckpt = load_runtime_checkpoint(paths.weights)
        if ckpt.get("format") != "corridorkey_v2_runtime_checkpoint":
            raise RuntimeError(f"{paths.weights} is not a CorridorKey v2 runtime checkpoint")
        cfg = dict(ckpt["model_config"])

    cfg["cradio_repo"] = str(paths.cradio_dir)
    cfg["moge_checkpoint"] = str(paths.moge_checkpoint)
    cfg["rvm_ckpt"] = str(paths.rvm_ckpt)
    cfg["foundation_stats_path"] = str(paths.foundation_stats)
    cfg["gradient_checkpoint"] = False
    # Convert foundations on CPU before phase 1 transfers them to Metal.
    cfg["checkpoint_init"] = checkpoint_init
    cfg["device"] = "cpu" if checkpoint_init else device
    cfg["stage1_recurrent_64_sites"] = ()
    if checkpoint_init and is_safetensors:
        cfg["bf16_foundations"] = bool(mps_bf16)
        cfg["fp16_cradio"] = bool(mps_fp16)

    print(f"Loading CorridorKey v2 runtime weights: {paths.weights}", flush=True)
    worker_cfg = {
        "package_root": str(paths.package_root),
        "use_moge": bool(cfg.get("use_moge", True)),
        "use_cradio": bool(cfg.get("use_cradio", True)),
        "cradio_repo": str(paths.cradio_dir),
        "moge_checkpoint": str(paths.moge_checkpoint),
        "rvm_variant": cfg.get("rvm_variant", "small"),
        "rvm_ckpt": str(paths.rvm_ckpt),
        "foundation_stats_path": str(paths.foundation_stats),
    }
    if ckpt is None:
        cfg["defer_stages"] = True
        model = CorridorKeyV3(**cfg)
        model._runtime_device = torch.device(device)
        model._foundation_worker_cfg = worker_cfg
        model.eval()
        _prepare_mps_inference(model, bf16=mps_bf16, fp16=mps_fp16,
                               fast_approx=mps_fast_approx, prepare_stages=False)
        if mps_fp16 and defer_stages:
            from .mps_pipeline import get_or_start_worker
            get_or_start_worker(model)
        missing_count = len(model.foundations.state_dict())
        want_fast_recon = bool(mps_fast_reconstruction or mps_fp16)
        future: Future = Future()

        def _load_stages_sync():
            stage1, stage2 = model.build_stages()
            td_fn, grp_fn = _collect_stage_stream_plan(
                stage1, stage2, fp16=mps_fp16, bf16=mps_bf16)
            prepacked: dict[str, list[torch.Tensor]] = {}
            loaded = load_runtime_checkpoint(
                weights_path, streaming=True,
                target_dtype_fn=td_fn, group_fn=grp_fn, prepacked_out=prepacked)
            sd = loaded["state_dict"]
            del loaded
            s1_sd = {}
            s2_sd = {}
            unexpected = []
            for k, v in sd.items():
                if k.startswith("stage1."):
                    s1_sd[k[7:]] = v
                elif k.startswith("stage2."):
                    s2_sd[k[7:]] = v
                elif not k.startswith("foundations."):
                    unexpected.append(k)
            del sd
            m1, u1 = stage1.load_state_dict(s1_sd, strict=False, assign=True)
            m2, u2 = stage2.load_state_dict(s2_sd, strict=False, assign=True)
            del s1_sd, s2_sd
            missing = [f"stage1.{k}" for k in m1] + [f"stage2.{k}" for k in m2]
            unexpected.extend(f"stage1.{k}" for k in u1)
            unexpected.extend(f"stage2.{k}" for k in u2)
            if missing or unexpected:
                raise RuntimeError(
                    "runtime checkpoint did not match model: "
                    f"missing={missing[:8]} unexpected={unexpected[:8]}")
            stage1.eval()
            stage2.eval()
            s1_kv = mps_fast_approx and (os.environ.get("CORRIDORKEY_MPS_S1_KV_POOL", "2") != "1")
            _prepare_mps_stage(stage1, bf16=mps_bf16, fp16=mps_fp16, prepacked=prepacked.get("stage1"),
                               enable_kv_pool=s1_kv)
            if mps_fast_approx:
                _attach_stage2_aux_probe(stage1, stage2)
            stage2.mps_sparse_enabled = bool(mps_fast_approx)
            _prepare_mps_stage(stage2, bf16=mps_bf16, fp16=mps_fp16, prepacked=prepacked.get("stage2"),
                               enable_kv_pool=mps_fast_approx)
            del prepacked
            fast_recon = None
            if want_fast_recon:
                fast_recon = _supports_patch_projection(stage2.depatchify)
                stage2.fast_reconstruction = fast_recon
            return stage1, stage2, missing_count, fast_recon

        if not defer_stages:
            stage1, stage2, missing_count, fast_recon = _load_stages_sync()
            model.stage1 = stage1
            model.stage2 = stage2
            print(f"  loaded weights; omitted frozen foundation tensors={missing_count}", flush=True)
            if fast_recon is True:
                print("  Fast MPS reconstruction enabled", flush=True)
            elif fast_recon is False:
                print("  Unsupported output head, using standard reconstruction", flush=True)
            if mps_fast_approx:
                print("  Fast MPS approximate mode enabled (KV pooling + sparse Stage 2)", flush=True)
            return model

        def _load_stages_bg() -> None:
            try:
                future.set_result(_load_stages_sync())
            except BaseException as exc:
                future.set_exception(exc)

        model._stage_future = future
        threading.Thread(target=_load_stages_bg, name="ck-load-stages", daemon=True).start()
        return model

    model = CorridorKeyV3(**cfg)
    model._runtime_device = torch.device(device)
    # Adopt checkpoint tensors directly instead of copying each into a fresh buffer.
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False, assign=optimize)
    train_missing = [k for k in missing if not k.startswith("foundations.")]
    train_unexpected = [k for k in unexpected if not k.startswith("foundations.")]
    if train_missing or train_unexpected:
        raise RuntimeError(
            "runtime checkpoint did not match model: "
            f"missing={train_missing[:8]} unexpected={train_unexpected[:8]}")
    print(f"  loaded weights; omitted frozen foundation tensors={len(missing)}")
    model.eval()
    del ckpt
    if optimize:
        _prepare_mps_inference(model, bf16=mps_bf16, fp16=mps_fp16,
                               fast_approx=mps_fast_approx)
        if mps_fast_reconstruction or mps_fp16:
            model.stage2.fast_reconstruction = _supports_patch_projection(model.stage2.depatchify)
            if model.stage2.fast_reconstruction:
                print("  Fast MPS reconstruction enabled", flush=True)
            else:
                print("  Unsupported output head, using standard reconstruction", flush=True)
        if mps_fast_approx:
            print("  Fast MPS approximate mode enabled (KV pooling + sparse Stage 2)", flush=True)
    return model


def configure_low_vram_inference(model, cfg: InferenceConfig):
    model.stage1.low_vram_enc_frame_chunk = max(0, int(cfg.low_vram_enc_frame_chunk))
    spatial_batches = model_device(model).type == "mps"
    mps_optimized = spatial_batches and bool(getattr(model, "_mps_optimized", False))
    if spatial_batches and native_attention_available():
        print("  Native MPSGraph attention enabled for Metal layers", flush=True)
    # Allow optimized MPS runs to widen tiny Swin/CSwin window and strip chunks
    # while keeping PyTorch SDPA bounded (64M elems = 128 MiB in FP16/BF16).
    # Full-spatial query chunks are only widened when fused MPSGraph SDPA is
    # active (4x budget) so runs without Xcode avoid memory spikes.
    max_attn_elems = 67_108_864 if mps_optimized else 0
    for module in model.modules():
        name = module.__class__.__name__
        if name in ("SwiGLU", "FusionLinSwiglu"):
            module.inference_chunk_tokens = max(0, int(cfg.low_vram_mlp_chunk_tokens))
        if name == "SwinAttention3D" or (spatial_batches and name == "SwinAttention2D"):
            module.inference_window_batch = max(0, int(cfg.low_vram_swin_window_batch))
            if max_attn_elems:
                module.inference_max_attn_elems = max_attn_elems
        if name == "CSwinAttention3D" or (spatial_batches and name == "CSwinAttention2D"):
            module.inference_strip_batch = max(0, int(cfg.low_vram_swin_window_batch))
            if max_attn_elems:
                module.inference_max_attn_elems = max_attn_elems
        if name in ("FullSpatialAttention2D", "FullAttention3D"):
            module.inference_query_chunk_tokens = max(
                0, int(cfg.low_vram_full_attn_query_chunk_tokens))
            if max_attn_elems:
                module.inference_max_attn_elems = max_attn_elems


def _build_foundation_inputs(rgb_bt: torch.Tensor):
    B, T, _, H, W = rgb_bt.shape
    flat = rgb_bt.reshape(B * T, 3, H, W)
    rgb_radio = area_resize(flat, size=(H // 4, W // 4))
    H_moge, W_moge = (H * 7) // 32, (W * 7) // 32
    rgb_moge = area_resize(flat, size=(H_moge, W_moge))
    return (
        rgb_radio.reshape(B, T, 3, H // 4, W // 4),
        rgb_moge.reshape(B, T, 3, H_moge, W_moge),
    )


def _close_memmap(arr) -> None:
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        try:
            mm.close()
        except OSError:
            pass


def _prepass_batches(chunks, count, rvm_chunk, foundation_chunk, *,
                     H: int = 0, W: int = 0, pre_resize_cpu: bool = False,
                     cached_model_frames: list | None = None):
    """Share decoded frames while retaining both models' original batch boundaries.

    When `pre_resize_cpu=True`, downsamples display frames on CPU inside the
    background worker thread so Metal never uploads full-res display tensors or
    bounces non-divisible MoGe resizes back through CPU.
    """
    sizes = {"rvm": rvm_chunk, "vfm": foundation_chunk}
    active = {name: size for name, size in sizes.items() if size}
    read_size = min(active.values())
    h4, w4 = H // 4, W // 4
    hm, wm = (H * 7) // 32, (W * 7) // 32

    def _prepare_next():
        item = next(chunks, None)
        if item is None:
            return None
        start, model_chunk, display = item
        if cached_model_frames is not None and model_chunk is not None:
            for j in range(model_chunk.shape[0]):
                cached_model_frames[start + j] = model_chunk[j].clone()
        if not pre_resize_cpu:
            return start, display, None, None, None
        disp_f = display.float()
        rvm_small = (
            F.interpolate(disp_f, size=(h4, w4), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            if rvm_chunk else None
        )
        if foundation_chunk:
            radio_small = F.interpolate(disp_f, size=(h4, w4), mode="area")
            moge_small = F.interpolate(disp_f, size=(hm, wm), mode="area")
        else:
            radio_small = moge_small = None
        return start, None, rvm_small, radio_small, moge_small

    pending_rvm = []
    pending_vfm_radio = []
    pending_vfm_moge = []
    pending_display = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_prepare_next)
        while (item := future.result()) is not None:
            future = pool.submit(_prepare_next)
            start, display, rvm_small, radio_small, moge_small = item
            if not pre_resize_cpu:
                for name, size in active.items():
                    if size == read_size:
                        yield name, start, display
                        continue
                    for end, frame in enumerate(display, start + 1):
                        pending_display.append(frame)
                        if len(pending_display) == size or end == count:
                            yield name, end - len(pending_display), torch.stack(pending_display)
                            pending_display.clear()
                continue
            if "vfm" in active:
                size = active["vfm"]
                if size == read_size:
                    yield "vfm", start, (radio_small, moge_small)
                else:
                    for j in range(radio_small.shape[0]):
                        end = start + j + 1
                        pending_vfm_radio.append(radio_small[j])
                        pending_vfm_moge.append(moge_small[j])
                        if len(pending_vfm_radio) == size or end == count:
                            yield "vfm", end - len(pending_vfm_radio), (
                                torch.stack(pending_vfm_radio),
                                torch.stack(pending_vfm_moge),
                            )
                            pending_vfm_radio.clear()
                            pending_vfm_moge.clear()
            if "rvm" in active:
                size = active["rvm"]
                if size == read_size:
                    yield "rvm", start, rvm_small
                else:
                    for j in range(rvm_small.shape[0]):
                        end = start + j + 1
                        pending_rvm.append(rvm_small[j])
                        if len(pending_rvm) == size or end == count:
                            yield "rvm", end - len(pending_rvm), torch.stack(pending_rvm)
                            pending_rvm.clear()


@torch.no_grad()
def precompute_features(model, source, meta, *, reader_kind, rvm_path, rvm_chunk,
                        foundation_prefix, foundation_chunk,
                        cached_model_frames: list | None = None,
                        in_memory: bool = False):
    device = next(model.foundations.parameters()).device
    count = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    h64, w64 = H // 64, W // 64
    paths = None
    rvm_out = moge_out = cradio_out = None
    rvm_tensor = moge_tensor = cradio_tensor = None
    chunks = batches = None
    pre_resize_cpu = device.type == "mps"
    use_rvm_fp16 = device.type == "mps" and getattr(model.foundations.rvm, "_mps_fp16", False)
    try:
        if rvm_path is not None:
            print(f"    RVM continuous prepass: T={count}, chunk={rvm_chunk}")
            dim = model.foundations.rvm.embed_dim
            if in_memory:
                rvm_tensor = torch.empty((count, dim, h64, w64), dtype=torch.float16)
            else:
                rvm_out = np.memmap(rvm_path, dtype=np.float16, mode="w+",
                                    shape=(count, dim, h64, w64))
            mean = model.foundations.rvm_mean.view(1, 1, -1, 1, 1).float().cpu()
            std = model.foundations.rvm_std.view(1, 1, -1, 1, 1).float().cpu().clamp(min=1e-6)
            state = None
        if foundation_prefix is not None:
            print(f"    frozen VFM prepass: T={count}, grid={w64}x{h64}, chunk={foundation_chunk}")
            cradio = int(getattr(model.stage1, "cradio_dim", None) or model.foundations.cradio_dim)
            moge = int(getattr(model.stage1, "moge_dim", None) or model.foundations.moge_dim)
            if moge <= 0:
                raise RuntimeError("MoGe is required for this model")
            if in_memory:
                moge_tensor = torch.empty((count, moge, h64, w64), dtype=torch.float16)
                paths = {"moge_tensor": moge_tensor, "moge_shape": (count, moge, h64, w64)}
                if cradio > 0:
                    cradio_tensor = torch.empty((count, cradio, h64, w64), dtype=torch.float16)
                    paths.update(cradio_tensor=cradio_tensor,
                                 cradio_shape=(count, cradio, h64, w64))
            else:
                paths = {"moge": f"{foundation_prefix}_moge.f32",
                         "moge_shape": (count, moge, h64, w64)}
                moge_out = np.memmap(paths["moge"], dtype=np.float32, mode="w+",
                                     shape=paths["moge_shape"])
                if cradio > 0:
                    paths.update(cradio=f"{foundation_prefix}_cradio.f32",
                                 cradio_shape=(count, cradio, h64, w64))
                    cradio_out = np.memmap(paths["cradio"], dtype=np.float32, mode="w+",
                                           shape=paths["cradio_shape"])
        if rvm_tensor is not None:
            if paths is None:
                paths = {}
            paths["rvm_tensor"] = rvm_tensor

        read = iter_video_frame_chunks if reader_kind == "video" else iter_frame_dir_chunks
        need_rvm = rvm_out is not None or rvm_tensor is not None
        need_vfm = moge_out is not None or moge_tensor is not None
        rvm_chunk = rvm_chunk if need_rvm else 0
        foundation_chunk = foundation_chunk if need_vfm else 0
        chunks = read(str(source), meta, chunk_size=min(n for n in (rvm_chunk, foundation_chunk) if n),
                      need_model=cached_model_frames is not None)
        batches = _prepass_batches(
            chunks, count, rvm_chunk, foundation_chunk,
            H=H, W=W, pre_resize_cpu=pre_resize_cpu,
            cached_model_frames=cached_model_frames,
        )
        for name, t0, payload in batches:
            if name == "rvm":
                if pre_resize_cpu:
                    Tc = payload.shape[0]
                    rgb_rvm = payload.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                else:
                    Tc = payload.shape[0]
                    rgb = payload.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                    rgb_rvm = F.interpolate(
                        rgb.float().reshape(Tc, 3, H, W), size=(H // 4, W // 4),
                        mode="bilinear", align_corners=False,
                    ).reshape(1, Tc, 3, H // 4, W // 4).clamp(0.0, 1.0)
                    del rgb
                if use_rvm_fp16:
                    feats, state = model.foundations.rvm(rgb_rvm.half(), state=state)
                else:
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        feats, state = model.foundations.rvm(rgb_rvm, state=state)
                feats_cpu = (feats.contiguous().float().cpu() - mean) / std
                if rvm_tensor is not None:
                    rvm_tensor[t0:t0 + Tc] = feats_cpu[0].half()
                else:
                    rvm_out[t0:t0 + Tc] = feats_cpu[0].numpy().astype(np.float16)
                del rgb_rvm, feats, feats_cpu
            else:
                if pre_resize_cpu:
                    radio_cpu, moge_cpu = payload
                    Tc = radio_cpu.shape[0]
                    rgb_radio = radio_cpu.to(device, non_blocking=device.type == "cuda")
                    rgb_moge = moge_cpu.to(device, non_blocking=device.type == "cuda")
                else:
                    Tc = payload.shape[0]
                    rgb = payload.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                    rgb_radio, rgb_moge = _build_foundation_inputs(rgb)
                    rgb_radio = rgb_radio.reshape(Tc, 3, *rgb_radio.shape[-2:])
                    rgb_moge = rgb_moge.reshape(Tc, 3, *rgb_moge.shape[-2:])
                    del rgb
                use_vfm_fp16 = (
                    device.type == "mps"
                    and getattr(model.foundations.moge, "_mps_fp16", False)
                    and (model.foundations.cradio is None
                         or getattr(model.foundations.cradio, "_mps_fp16", False))
                )
                ctx = nullcontext() if use_vfm_fp16 else torch.autocast(device.type, dtype=torch.bfloat16)
                with ctx:
                    ff = model.foundations(rgb_cradio=rgb_radio, rgb_moge=rgb_moge)
                if moge_tensor is not None:
                    moge_tensor[t0:t0 + Tc] = ff["moge"].half().cpu()
                    if cradio_tensor is not None:
                        cradio_tensor[t0:t0 + Tc] = ff["cradio"].half().cpu()
                else:
                    moge_out[t0:t0 + Tc] = ff["moge"].float().cpu().numpy()
                    if cradio_out is not None:
                        cradio_out[t0:t0 + Tc] = ff["cradio"].float().cpu().numpy()
                del rgb_radio, rgb_moge, ff
            del payload
        for output in (rvm_out, moge_out, cradio_out):
            if output is not None:
                output.flush()
    finally:
        if batches is not None:
            batches.close()
        if chunks is not None:
            chunks.close()
        for output in (rvm_out, moge_out, cradio_out):
            _close_memmap(output)
    empty_cache(device)
    return paths


def _phase1_setup(model, *, stage1_on_gpu: bool = True):
    device = model_device(model)
    move_packed(model.foundations, device)
    # Low-VRAM mode precomputes foundation features first, so stage 1 waits on CPU.
    if stage1_on_gpu:
        ensure_stages_ready(model)
        move_packed(model.stage1, device)
    elif model.stage1 is not None:
        move_packed(model.stage1, "cpu")
    if model.stage2 is not None:
        move_packed(model.stage2, "cpu")
    empty_cache(device)


def _clear_mps_index_caches() -> None:
    # Drop cached MPS window/region index tensors across stage boundaries so
    # tiny tensors cannot pin otherwise empty Metal heaps during empty_cache().
    from .blocks import _mps_region_index
    from .mps_kernels import _region_buckets
    _mps_region_index.cache_clear()
    _region_buckets.cache_clear()


def _phase2_setup(model, *, release_stages: bool = False):
    device = model_device(model)
    _clear_foundation_caches(model.foundations)
    if release_stages:
        model.foundations = None
        model.stage1 = None
    else:
        move_packed(model.foundations, "cpu")
        move_packed(model.stage1, "cpu")
    if device.type == "mps":
        _clear_mps_index_caches()
    empty_cache(device)
    move_packed(model.stage2, device)
    synchronize(device)


@torch.no_grad()
def hann_stage1_stream(model, source, meta, *, reader_cls, reader_kind: str,
                       chunk: int, stride: int, baton_path: Path,
                       initial_hint, initial_hint_quality: float,
                       full_hint_video_path: str | None,
                       full_hint_quality: float,
                       rvm_path: Path | None,
                       foundation_paths,
                       carry_hint_from_aux: bool,
                       carry_hint_quality: float,
                       on_baton_frames,
                       cached_model_frames: list | None = None,
                       cached_batons: list | np.ndarray | None = None,
                       rvm_dim: int | None = None,
                       window_offset: int = 0, total_windows: int | None = None,
                       allow_single_batch: bool = True):
    device = next(model.stage1.parameters()).device
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    d_16 = model.stage1.d_16
    h16, w16 = H // 16, W // 16
    starts = window_starts(T_all, chunk, stride)
    if total_windows is None:
        total_windows = len(starts)
    overlap = max(0, chunk - stride)
    baton_fp16 = rvm_map = cradio_map = moge_map = None
    rvm_tensor = moge_tensor = cradio_tensor = None
    reader = hint_reader = None
    live_acc = {}
    live_w = {}
    carry_cache = {}
    stage2_frame_cache = {}
    has_vfm_precomputed = (
        foundation_paths is not None
        and ("moge" in foundation_paths or "moge_tensor" in foundation_paths)
    )
    use_predecoded_model = (
        cached_model_frames is not None
        and has_vfm_precomputed
        and all(f is not None for f in cached_model_frames)
    )

    def flush_before(t_limit: int):
        ready = []
        for k in sorted(k for k in live_acc if k < t_limit):
            frame = (live_acc.pop(k) / max(live_w.pop(k), 1e-6)).astype(np.float16)
            if cached_batons is not None:
                cached_batons[k] = frame
            elif on_baton_frames is None:
                baton_fp16[k] = frame
            else:
                model_frame = stage2_frame_cache.pop(k)
                ready.append((k, frame, model_frame))
        if ready:
            on_baton_frames(ready)

    try:
        if on_baton_frames is None and cached_batons is None:
            baton_fp16 = np.memmap(baton_path, dtype=np.float16, mode="w+",
                                   shape=(T_all, d_16, h16, w16))
        print(f"    Hann stage1: chunk={chunk}, stride={stride}, "
              f"windows={len(starts)}, baton_grid={w16}x{h16}")

        if foundation_paths is not None and "rvm_tensor" in foundation_paths:
            rvm_tensor = foundation_paths["rvm_tensor"]
        elif rvm_path is not None:
            D = rvm_dim if rvm_dim is not None else model.foundations.rvm.embed_dim
            rvm_map = np.memmap(rvm_path, dtype=np.float16, mode="r",
                                shape=(T_all, D, H // 64, W // 64))
        if has_vfm_precomputed:
            if "moge_tensor" in foundation_paths:
                moge_tensor = foundation_paths["moge_tensor"]
                cradio_tensor = foundation_paths.get("cradio_tensor")
            else:
                moge_map = np.memmap(foundation_paths["moge"], dtype=np.float32,
                                     mode="r", shape=tuple(foundation_paths["moge_shape"]))
                if model.stage1.cradio_dim > 0:
                    cradio_map = np.memmap(foundation_paths["cradio"], dtype=np.float32,
                                           mode="r", shape=tuple(foundation_paths["cradio_shape"]))

        if not use_predecoded_model:
            reader = (reader_cls(str(source), meta, model_only=True)
                      if reader_kind == "frame_dir" and has_vfm_precomputed
                      else reader_cls(str(source), meta))
        hint_reader = make_hint_reader(full_hint_video_path, meta)
        stage_dtype = getattr(model, "_mps_stage_dtype", None) if device.type == "mps" else None

        # Batch independent single-frame Stage 1 calls along B on MPS at <=720p
        # to amortize weights. At 1080p+, B=1 saves >2 GiB and avoids banded
        # PatchifyConv unfold on the stem.
        s1_single_batch = 1
        if (allow_single_batch and chunk == 1 and stride == 1 and device.type == "mps"
                and getattr(model, "_mps_optimized", False) and has_vfm_precomputed):
            if H * W <= 1280 * 768:
                s1_single_batch = 2

        if s1_single_batch > 1:
            for b_start in range(0, len(starts), s1_single_batch):
                b_end = min(b_start + s1_single_batch, len(starts))
                t0 = starts[b_start]
                t1 = starts[b_end - 1] + 1
                B_cur = b_end - b_start
                if use_predecoded_model:
                    model_chunk = torch.stack([cached_model_frames[t] for t in range(t0, t1)], dim=0)
                    display_chunk = review_chunk = None
                else:
                    model_chunk, display_chunk, review_chunk = reader.window(t0, t1)
                    if cached_model_frames is not None:
                        for j, t_abs in enumerate(range(t0, t1)):
                            if cached_model_frames[t_abs] is None:
                                cached_model_frames[t_abs] = model_chunk[j].clone()
                if on_baton_frames is not None:
                    for j, t_abs in enumerate(range(t0, t1)):
                        stage2_frame_cache[t_abs] = model_chunk[j]

                hint_cpu = torch.zeros(B_cur, 1, 1, H, W, dtype=torch.bfloat16)
                hint_quality_cpu = torch.full((B_cur, 1), -1.0, dtype=torch.bfloat16)
                if hint_reader is not None:
                    hint_cpu[:, 0] = hint_reader.window(t0, t1)
                    hint_quality_cpu.fill_(float(full_hint_quality))
                if initial_hint is not None and t0 == 0:
                    hint_cpu[0, 0] = initial_hint.to(dtype=hint_cpu.dtype)
                    hint_quality_cpu[0, 0] = float(initial_hint_quality)

                rgb_c = model_chunk.unsqueeze(1).to(device)
                hint_c = hint_cpu.to(device)
                hint_quality_c = hint_quality_cpu.to(device)
                if moge_tensor is not None:
                    moge_feat = moge_tensor[t0:t1].unsqueeze(1).to(device)
                    cradio_feat = (
                        cradio_tensor[t0:t1].unsqueeze(1).to(device)
                        if cradio_tensor is not None else None
                    )
                else:
                    moge_feat = torch.from_numpy(np.asarray(moge_map[t0:t1]).copy()).unsqueeze(1).to(device).float()
                    cradio_feat = (
                        torch.from_numpy(np.asarray(cradio_map[t0:t1]).copy()).unsqueeze(1).to(device).float()
                        if cradio_map is not None else None
                    )
                rvm_feat = None
                if rvm_tensor is not None:
                    rvm_feat = rvm_tensor[t0:t1].unsqueeze(1).to(device)
                elif rvm_map is not None:
                    rvm_feat = torch.from_numpy(np.asarray(rvm_map[t0:t1]).copy()).unsqueeze(1).to(device).float()

                if stage_dtype == torch.float16:
                    rgb_c = rgb_c.half()
                    hint_c = hint_c.half()
                    hint_quality_c = hint_quality_c.half()
                    moge_feat = moge_feat.half()
                    if cradio_feat is not None:
                        cradio_feat = cradio_feat.half()
                    if rvm_feat is not None:
                        rvm_feat = rvm_feat.half()
                    stage1_ctx = nullcontext()
                else:
                    moge_feat = moge_feat.float()
                    if cradio_feat is not None:
                        cradio_feat = cradio_feat.float()
                    if rvm_feat is not None:
                        rvm_feat = rvm_feat.float()
                    stage1_ctx = torch.autocast(device.type, dtype=torch.bfloat16)

                with stage1_ctx:
                    s1 = model.stage1(
                        rgb_c, hint_c, moge_feat, cradio_feat=cradio_feat,
                        rvm_feat=rvm_feat, t_stride=1.0,
                        hint_quality=hint_quality_c,
                        compute_aux=False,
                        compute_bottleneck=False,
                    )
                baton_batch = s1["baton"][:, 0].to(device="cpu", dtype=torch.float16).numpy()
                ready = []
                for j in range(B_cur):
                    t_abs = t0 + j
                    frame = baton_batch[j]
                    if cached_batons is not None:
                        cached_batons[t_abs] = frame
                    elif on_baton_frames is None:
                        baton_fp16[t_abs] = frame
                    else:
                        ready.append((t_abs, frame, stage2_frame_cache.pop(t_abs)))
                if ready:
                    on_baton_frames(ready)
                del s1, baton_batch, cradio_feat, moge_feat, rvm_feat
                del rgb_c, hint_c, hint_quality_c, hint_cpu, hint_quality_cpu
                del model_chunk, display_chunk, review_chunk
                if H * W > 1280 * 768:
                    empty_cache(device)
                for i_win in range(b_start, b_end):
                    tw = starts[i_win]
                    print(f"      window {window_offset + i_win + 1}/{total_windows} [{tw}:{tw + 1}]", flush=True)
            synchronize(device)
            if baton_fp16 is not None:
                baton_fp16.flush()
        else:
            for i, t0 in enumerate(starts):
                t1 = min(t0 + chunk, T_all)
                Tc = t1 - t0
                if use_predecoded_model:
                    model_chunk = torch.stack([cached_model_frames[t] for t in range(t0, t1)], dim=0)
                    display_chunk = review_chunk = None
                else:
                    model_chunk, display_chunk, review_chunk = reader.window(t0, t1)
                hint_cpu = torch.zeros(1, Tc, 1, H, W, dtype=torch.bfloat16)
                hint_quality_cpu = torch.zeros(1, Tc, dtype=torch.bfloat16)
                hint_present = torch.zeros(1, Tc, dtype=torch.bool)
                if hint_reader is not None:
                    hint_cpu[0] = hint_reader.window(t0, t1)
                    hint_quality_cpu.fill_(float(full_hint_quality))
                    hint_present.fill_(True)
                for j, t_abs in enumerate(range(t0, t1)):
                    if t_abs in carry_cache:
                        hint_cpu[0, j] = carry_cache[t_abs]
                        hint_quality_cpu[0, j] = float(carry_hint_quality)
                        hint_present[0, j] = True
                if initial_hint is not None and t0 == 0:
                    hint_cpu[0, 0] = initial_hint.to(dtype=hint_cpu.dtype)
                    hint_quality_cpu[0, 0] = float(initial_hint_quality)
                    hint_present[0, 0] = True
                if not bool(hint_present.any().item()):
                    hint_quality_cpu.fill_(-1.0)

                if on_baton_frames is not None:
                    for j, t_abs in enumerate(range(t0, t1)):
                        stage2_frame_cache[t_abs] = model_chunk[j]
                elif cached_model_frames is not None and not use_predecoded_model:
                    for j, t_abs in enumerate(range(t0, t1)):
                        if cached_model_frames[t_abs] is None:
                            # Clone so overlapping chunks do not keep their full tensor storage alive.
                            cached_model_frames[t_abs] = model_chunk[j].clone()

                rgb_c = model_chunk.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                hint_c = hint_cpu.to(device, non_blocking=device.type == "cuda")
                hint_quality_c = hint_quality_cpu.to(device, non_blocking=device.type == "cuda")
                ff = rgb_radio = rgb_moge = None
                if not has_vfm_precomputed:
                    rgb_found = display_chunk.unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                    rgb_radio, rgb_moge = _build_foundation_inputs(rgb_found)
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        ff = model.foundations(
                            rgb_cradio=rgb_radio.reshape(Tc, 3, *rgb_radio.shape[-2:]),
                            rgb_moge=rgb_moge.reshape(Tc, 3, *rgb_moge.shape[-2:]),
                        )
                    cradio_feat = ff["cradio"].reshape(1, Tc, -1, H // 64, W // 64)
                    moge_feat = ff["moge"].reshape(1, Tc, -1, H // 64, W // 64)
                elif moge_tensor is not None:
                    moge_feat = moge_tensor[t0:t1].unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                    cradio_feat = (
                        cradio_tensor[t0:t1].unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                        if cradio_tensor is not None else None
                    )
                else:
                    moge_feat = torch.from_numpy(np.asarray(moge_map[t0:t1]).copy())
                    moge_feat = moge_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
                    cradio_feat = torch.from_numpy(np.asarray(cradio_map[t0:t1]).copy())
                    cradio_feat = cradio_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
                rvm_feat = None
                if rvm_tensor is not None:
                    rvm_feat = rvm_tensor[t0:t1].unsqueeze(0).to(device, non_blocking=device.type == "cuda")
                elif rvm_map is not None:
                    rvm_feat = torch.from_numpy(np.asarray(rvm_map[t0:t1]).copy())
                    rvm_feat = rvm_feat.unsqueeze(0).to(device, non_blocking=device.type == "cuda").float()
                need_aux = bool(carry_hint_from_aux and overlap > 0 and i + 1 < len(starts))
                if stage_dtype == torch.float16:
                    rgb_c = rgb_c.half()
                    hint_c = hint_c.half()
                    hint_quality_c = hint_quality_c.half()
                    moge_feat = moge_feat.half()
                    if cradio_feat is not None:
                        cradio_feat = cradio_feat.half()
                    if rvm_feat is not None:
                        rvm_feat = rvm_feat.half()
                    stage1_ctx = nullcontext()
                else:
                    moge_feat = moge_feat.float()
                    if cradio_feat is not None:
                        cradio_feat = cradio_feat.float()
                    if rvm_feat is not None:
                        rvm_feat = rvm_feat.float()
                    stage1_ctx = torch.autocast(device.type, dtype=torch.bfloat16)
                with stage1_ctx:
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
                    aux_cpu = aux_full.to("cpu", dtype=torch.bfloat16)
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
                del s1, baton_gpu, weighted, ff, cradio_feat, moge_feat, rvm_feat
                del rgb_c, hint_c, hint_quality_c, hint_cpu, hint_quality_cpu
                del model_chunk, display_chunk, review_chunk
                flush_before(next_start)
                if device.type == "mps" and (overlap > 0 or H * W > 1280 * 768):
                    # Release unused Metal buffers between large or overlapping windows.
                    empty_cache(device)
                print(f"      window {window_offset + i + 1}/{total_windows} [{t0}:{t1}]", flush=True)
            synchronize(device)
            flush_before(T_all + 1)
            if baton_fp16 is not None:
                baton_fp16.flush()
    finally:
        if reader is not None:
            reader.close()
        if hint_reader is not None:
            hint_reader.close()
        for mm in (baton_fp16, rvm_map, cradio_map, moge_map):
            _close_memmap(mm)

    del baton_fp16, live_acc, live_w, rvm_map, cradio_map, moge_map
    empty_cache(device)


def _crop_native_torch(x: torch.Tensor, meta: dict) -> torch.Tensor:
    h, w = meta["model_native_hw"]
    pad_l, _, pad_t, _ = meta["pad"]
    return x[..., pad_t:pad_t + h, pad_l:pad_l + w]


def _resize_output_torch(x: torch.Tensor, meta: dict) -> torch.Tensor:
    if tuple(meta["model_native_hw"]) == tuple(meta["output_hw"]):
        return x
    # Finish scaled renders on CPU, where the image writers consume them.
    frames = x.detach().float().cpu().numpy()
    return torch.from_numpy(np.stack([
        resize_chw_lanczos(frame, meta["output_hw"]) for frame in frames
    ]))


def _linear_adjust_inverse_torch(linear: torch.Tensor, meta: dict) -> torch.Tensor:
    gain = float(meta.get("linear_brightness", 1.0))
    contrast = float(meta.get("linear_contrast", 1.0))
    if abs(gain - 1.0) <= 1e-6 and abs(contrast - 1.0) <= 1e-6:
        return linear
    pivot = float(meta.get("linear_contrast_pivot", 0.18))
    return (linear / gain - pivot) / contrast + pivot


def _despill_average_srgb_torch(fg: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    if strength <= 0.0:
        return fg
    r = fg[:, 0:1]
    g = fg[:, 1:2]
    b = fg[:, 2:3]
    spill = (g - (r + b) * 0.5).clamp(min=0.0)
    full = torch.cat([r + spill * 0.5, g - spill, b + spill * 0.5], dim=1)
    if strength >= 1.0:
        return full
    return fg * (1.0 - strength) + full * strength


def _srgb_to_bgr_uint16_cpu(x: torch.Tensor) -> np.ndarray:
    x = x.clamp(0.0, 1.0)
    x = x[:, [2, 1, 0]].permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return (x * 65535.0).astype(np.uint16)


def _srgb_to_bgra_uint16_cpu(rgb: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    rgb = rgb.clamp(0.0, 1.0)
    alpha = alpha.clamp(0.0, 1.0)
    bgra = torch.cat([rgb[:, [2, 1, 0]], alpha], dim=1)
    bgra = bgra.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return (bgra * 65535.0).astype(np.uint16)


def _chw_to_bgr_f32_cpu(x: torch.Tensor) -> np.ndarray:
    return (x[:, [2, 1, 0]].permute(0, 2, 3, 1)
            .contiguous().cpu().numpy().astype(np.float32, copy=False))


def _chw_to_bgra_f32_cpu(rgb: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    bgra = torch.cat([rgb[:, [2, 1, 0]], alpha], dim=1)
    return (bgra.permute(0, 2, 3, 1)
            .contiguous().cpu().numpy().astype(np.float32, copy=False))


def _render_cutout_exr_mps_fast(meta: dict, logits: torch.Tensor) -> torch.Tensor | None:
    if (logits.device.type != "mps" or logits.dtype != torch.float16
            or logits.shape[0] != 1 or meta["model_native_hw"] != meta["output_hw"]):
        return None
    from .mps_kernels import render_cutout_exr_bgra_f32
    pad_l, _, pad_t, _ = meta["pad"]
    h_out, w_out = meta["output_hw"]
    knee = float(cu.HDR_ASINH_KNEE)
    denom = float(np.arcsinh(float(cu.HDR_ASINH_REF) / knee))
    return render_cutout_exr_bgra_f32(
        logits, pad_t, pad_l, h_out, w_out,
        knee=knee, denom=denom,
        despill=float(meta.get("despill_strength", 0.5)),
        gain=float(meta.get("linear_brightness", 1.0)),
        contrast=float(meta.get("linear_contrast", 1.0)),
        pivot=float(meta.get("linear_contrast_pivot", 0.18)),
    )


def _render_predictions_exr_torch(meta: dict, outputs: set[str],
                                  checker: torch.Tensor,
                                  logits: torch.Tensor) -> dict[str, np.ndarray]:
    """Render a stage-2 batch as unclamped scene-linear float32 NHWC arrays.

    HDR contract: `fg`, `cutout`, and `checker` color stays in decoded linear
    light with no [0, 1] clamp and no quantization, so values above 1.0 (and
    negative values the model may emit) survive into the EXR files. Alpha is a
    matte and stays clamped to [0, 1].
    """
    if outputs == {"cutout"}:
        fast = _render_cutout_exr_mps_fast(meta, logits)
        if fast is not None:
            return {"cutout": fast.cpu().numpy()}
    alpha_model = logits[:, 0:1].float()
    pa_model = _crop_native_torch(alpha_model, meta).clamp(0.0, 1.0)
    despill_strength = float(meta.get("despill_strength", 0.5))

    pa = _resize_output_torch(pa_model, meta).clamp(0.0, 1.0)
    rendered: dict[str, np.ndarray] = {}
    if "alpha" in outputs:
        rendered["alpha"] = (pa.permute(0, 2, 3, 1)
                             .contiguous().cpu().numpy()
                             .astype(np.float32, copy=False))
    if not (outputs & {"fg", "cutout", "checker"}):
        return rendered

    fg_model = logits[:, 1:4].float()
    pf_model = _crop_native_torch(fg_model, meta)
    pf_linear = _linear_adjust_inverse_torch(cu.asinh_to_linear(pf_model), meta)
    pf_linear = _resize_output_torch(pf_linear, meta)
    if "fg" in outputs:
        rendered["fg"] = _chw_to_bgr_f32_cpu(pf_linear)
    if "cutout" in outputs:
        pf_linear_despilled = _despill_average_srgb_torch(
            pf_linear, strength=despill_strength)
        rendered["cutout"] = _chw_to_bgra_f32_cpu(pf_linear_despilled, pa)
    if "checker" in outputs:
        checker_b = checker.to(device=pf_linear.device,
                               dtype=pf_linear.dtype).unsqueeze(0)
        bg_lin = cu.srgb_to_linear(checker_b)
        pf_despill = _despill_average_srgb_torch(
            pf_linear, strength=despill_strength)
        comp_lin = pf_despill * pa + bg_lin * (1.0 - pa)
        rendered["checker"] = _chw_to_bgr_f32_cpu(comp_lin)
    return rendered


def _render_predictions_torch(meta: dict, outputs: set[str],
                              checker: torch.Tensor,
                              logits: torch.Tensor) -> dict[str, np.ndarray]:
    """Render a stage-2 batch on GPU, returning uint16 BGR/BGRA NHWC arrays.

    This removes the previous per-frame numpy HDR decode, sRGB encode,
    composition, channel shuffle, and uint8 conversion hot path.
    """
    alpha_model = logits[:, 0:1].float()
    pa_model = _crop_native_torch(alpha_model, meta).clamp(0.0, 1.0)
    despill_strength = float(meta.get("despill_strength", 0.5))

    pa = _resize_output_torch(pa_model, meta).clamp(0.0, 1.0)
    rendered: dict[str, np.ndarray] = {}
    if "alpha" in outputs:
        rendered["alpha"] = _srgb_to_bgr_uint16_cpu(pa.expand(-1, 3, -1, -1))
    if not (outputs & {"fg", "cutout", "checker"}):
        return rendered

    fg_model = logits[:, 1:4].float()
    pf_model = _crop_native_torch(fg_model, meta)
    pf_linear = _linear_adjust_inverse_torch(cu.asinh_to_linear(pf_model), meta)
    pf_linear_pos = pf_linear.clamp(min=0.0)
    pf = _resize_output_torch(cu.linear_to_srgb(pf_linear_pos, non_negative=True), meta).clamp(0.0, 1.0)
    if "fg" in outputs:
        rendered["fg"] = _srgb_to_bgr_uint16_cpu(pf)
    if "cutout" in outputs:
        pf_linear_despilled = _despill_average_srgb_torch(pf_linear_pos, strength=despill_strength)
        if meta.get("cutout_linear", False):
            pf_linear_despilled_resized = _resize_output_torch(pf_linear_despilled, meta).clamp(0.0, 1.0)
            rendered["cutout"] = _srgb_to_bgra_uint16_cpu(pf_linear_despilled_resized, pa)
        else:
            pf_despill = _despill_average_srgb_torch(pf, strength=despill_strength)
            rendered["cutout"] = _srgb_to_bgra_uint16_cpu(pf_despill, pa)
    if "checker" in outputs:
        checker_b = checker.to(device=pf.device, dtype=pf.dtype).unsqueeze(0)
        bg_lin = cu.srgb_to_linear(checker_b)
        alpha = pa
        pf_despill = _despill_average_srgb_torch(pf, strength=despill_strength)
        comp_despill_lin = (
            cu.srgb_to_linear(pf_despill, non_negative=True) * alpha + bg_lin * (1.0 - alpha))
        comp_despill = cu.linear_to_srgb(
            comp_despill_lin.clamp(min=0.0), non_negative=True).clamp(0.0, 1.0)
        rendered["checker"] = _srgb_to_bgr_uint16_cpu(comp_despill)
    return rendered


@dataclass
class _TemporalPass:
    timeline: slice
    meta: dict
    frames: list | None
    prefix: Path
    motion: Path | None
    features: dict | None = None


def _hint_passes(meta, index, initial_hint_path, hint_video_path):
    """Return timeline slices in write order. Forward owns the shared frame."""
    count = int(meta["num_frames"])
    if not 0 <= index < count:
        raise ValueError(f"--hint_frame_index must be in [0, {count - 1}], got {index}")
    if index == 0:
        return [slice(None)]
    if "frame_paths" not in meta:
        raise ValueError("--hint_frame_index requires a frame directory")
    if none_path(initial_hint_path) is None or none_path(hint_video_path) is not None:
        raise ValueError("--hint_frame_index requires --hint_first_frame without --hint_video")
    passes = [slice(index, None, -1)]
    if index < count - 1:
        passes.append(slice(index, None))
    return passes


def _run_temporal_passes(inputs, cached_batons, cached_model_frames, baton_path,
                         shape, model, input_path, **options):
    directional = inputs[0].timeline.step == -1
    if len(inputs) > 1:
        counts = [len(window_starts(part.meta["num_frames"], options["chunk"], options["stride"]))
                  for part in inputs]
        options.update(window_offset=0, total_windows=sum(counts))
    with ExitStack() as storage:
        if directional and cached_batons is None:
            # A reverse view writes directly to the original frame positions.
            ordered = np.memmap(baton_path, dtype=np.float16, mode="w+", shape=shape)
            storage.callback(_close_memmap, ordered)
        for i, segment in enumerate(inputs):
            timeline = segment.timeline
            target = cached_batons
            if directional:
                target = (ordered[timeline] if cached_batons is None
                          else [None] * segment.meta["num_frames"])
                print(f"    Hint pass: {'backward' if timeline.step == -1 else 'forward'}")
            hann_stage1_stream(
                model, input_path, segment.meta, baton_path=baton_path,
                rvm_path=segment.motion, foundation_paths=segment.features,
                cached_model_frames=segment.frames, cached_batons=target, **options)
            if directional:
                if cached_batons is not None:
                    cached_batons[timeline] = target
                if cached_model_frames is not None:
                    cached_model_frames[timeline] = segment.frames
            if len(inputs) > 1:
                options["window_offset"] += counts[i]
            segment.features = None
            segment.frames = None


def run_inference(model, input_path: str, output_dir: str, cfg: InferenceConfig,
                  writer_cfg: WriterConfig, *, initial_hint_path: str | None,
                  hint_video_path: str | None, release_stages: bool = False,
                  hint_frame_index: int = 0):
    device = model_device(model)
    input_path = str(input_path)
    output_dir = str(output_dir)
    cfg.temp_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    is_dir = os.path.isdir(input_path)
    reader_kind = "frame_dir" if is_dir else "video"
    reader_cls = SequentialFrameDirWindowReader if is_dir else SequentialVideoWindowReader
    if is_dir:
        meta = probe_frame_dir_meta(
            input_path, num_frames=cfg.num_frames,
            shape_quantum=cfg.shape_quantum, fps=cfg.frame_dir_fps,
            exr_linear=cfg.frame_dir_linear, model_scale=cfg.model_scale)
        if (not cfg.frame_dir_linear
                and meta["frame_paths"]
                and meta["frame_paths"][0].lower().endswith(".exr")):
            print("  [WARNING] EXR input frames are being treated as "
                  "display-coded and clipped to [0, 1]. For scene-linear HDR "
                  "EXR plates, pass --frame_dir_linear.")
    else:
        meta = probe_video_meta(
            input_path, num_frames=cfg.num_frames,
            shape_quantum=cfg.shape_quantum, native_resolution=True,
            start_mode=cfg.start_mode, seed=cfg.seed,
            model_scale=cfg.model_scale,
            linear_brightness=cfg.linear_brightness,
            linear_contrast=cfg.linear_contrast,
            linear_contrast_pivot=cfg.linear_contrast_pivot)
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    passes = _hint_passes(meta, hint_frame_index, initial_hint_path, hint_video_path)
    longest = max(hint_frame_index + 1, T_all - hint_frame_index)
    auto_mps = cfg.auto_vram and device.type == "mps"
    if cfg.auto_vram:
        budget = apply_auto_vram(cfg, (H, W), T_all, device)
    if hint_frame_index:
        # Stage 2 must wait for chronological batons, even on streaming profiles.
        cfg = replace(cfg, low_vram=True)

    retry = False
    while True:
        effective = min(longest, cfg.hann_chunk)
        can_retry = auto_mps and effective > 1
        try:
            return _run_clip(model, input_path, output_dir, cfg, writer_cfg, meta, passes,
                             reader_kind, reader_cls, initial_hint_path, hint_video_path,
                             hint_frame_index, release_stages and not can_retry, retry)
        except RuntimeError as error:
            if not can_retry or not (isinstance(error, torch.OutOfMemoryError)
                                     or "mps backend out of memory" in str(error).lower()):
                raise
        # The failed attempt has closed all writers and scratch files. Leave the
        # exception scope before collecting cycles so its tensors can be freed.
        gc.collect()
        move_packed(model, "cpu")
        _clear_mps_index_caches()
        empty_cache(device)
        retry = True
        chunk = max(n for n in _AUTO_WINDOWS if n < effective)
        cfg = replace(cfg, hann_chunk=chunk, hann_stride=max(1, chunk // 2),
                      low_vram=True, stage2_batch=1, low_vram_foundation_chunk=1,
                      low_vram_full_attn_query_chunk_tokens=128,
                      low_vram_swin_window_batch=1, low_vram_mlp_chunk_tokens=4096)
        print(f"  Retrying MPS Auto after memory exhaustion: {effective} -> {chunk} frames",
              flush=True)
        _report_profile(cfg, (H, W), device, budget, estimate_peak_vram_gb(H * W / 1e6, chunk, True))


def _run_clip(model, input_path, output_dir, cfg, writer_cfg, meta, passes,
              reader_kind, reader_cls, initial_hint_path, hint_video_path,
              hint_frame_index, release_stages, retry):
    device = model_device(model)
    T_all = int(meta["num_frames"])
    H, W = meta["shape_hw"]
    is_dir = reader_kind == "frame_dir"
    if hint_frame_index:
        longest = max(hint_frame_index + 1, T_all - hint_frame_index)
        if longest > cfg.hann_chunk and (not cfg.carry_hint or cfg.hann_stride >= cfg.hann_chunk):
            print("  [WARNING] The hint only guides the first window in each direction. "
                  "Use overlapping windows and enable carry to propagate it farther.")
    H_out, W_out = meta["output_hw"]
    meta["cutout_linear"] = cfg.cutout_linear
    meta["despill_strength"] = cfg.despill_strength
    fps = float(meta["native_fps"])
    clip_name = raw_clip_name(input_path)
    checker = make_checker(H_out, W_out)
    checker_t = torch.from_numpy(checker)
    writers = {}
    writer_cleanup = ExitStack()
    suffix = {
        "alpha": "alpha",
        "fg": "fg",
        "checker": f"checker_comp_despill{int(cfg.despill_strength * 100):03d}",
        "cutout": "cutout",
    }
    try:
        use_sequence = cfg.output_format in ("exr", "png")
        if not use_sequence and cfg.output_format != "video":
            raise ValueError(f"unsupported output format: {cfg.output_format}")
        for name in sorted(cfg.outputs):
            if name not in suffix:
                raise ValueError(f"unsupported output choice: {name}")
            if use_sequence:
                channels = 4 if name == "cutout" else (1 if name == "alpha" else 3)
                writers[name] = ImageSequenceWriter(
                    os.path.join(output_dir, f"{clip_name}_{suffix[name]}_{cfg.output_format}"),
                    fps, (W_out, H_out), channels=channels,
                    dtype=cfg.exr_dtype, frame_name=suffix[name],
                    compression=cfg.exr_compression, file_format=cfg.output_format,
                    png_rgb_bits=cfg.png_rgb_bits)
            else:
                ext = ".mov" if name == "cutout" else ".mp4"
                channels = 4 if name == "cutout" else 3
                color_trc = "linear" if (name == "cutout" and cfg.cutout_linear) else "iec61966-2-1"
                writers[name] = ThreadedVideoWriter(
                    os.path.join(output_dir, f"{clip_name}_{suffix[name]}{ext}"),
                    fps, (W_out, H_out), writer_cfg, channels=channels, color_trc=color_trc)

            writer_cleanup.callback(writers[name].release)

        # Write settings log file in the output folder
        settings_path = os.path.join(output_dir, f"{clip_name}_settings.txt")
        try:
            with open(settings_path, "w") as sf:
                sf.write(f"CorridorKey v2 Inference Settings Log\n")
                sf.write(f"====================================\n")
                sf.write(f"Input: {input_path}\n")
                sf.write(f"Output Directory: {output_dir}\n")
                sf.write(f"Resolution: {W_out}x{H_out}\n")
                sf.write(f"FPS: {fps}\n")
                sf.write(f"Outputs: {', '.join(sorted(cfg.outputs))}\n")
                sf.write(f"Output Format: {cfg.output_format}\n")
                if cfg.output_format == "png":
                    sf.write(f"PNG RGB precision: {cfg.png_rgb_bits} bits\n")
                if cfg.output_format == "exr":
                    sf.write(f"EXR Compression: {cfg.exr_compression}\n")
                    sf.write(f"EXR Pixel Type: {cfg.exr_dtype}\n")
                sf.write(f"Hint First Frame: {initial_hint_path}\n")
                sf.write(f"Hint Frame Index: {hint_frame_index}\n")
                sf.write(f"Hint Video: {hint_video_path}\n")
                sf.write(f"Hint Quality (Trust): {cfg.hint_quality}\n")
                sf.write(f"Carry Hint: {cfg.carry_hint}\n")
                sf.write(f"Carry Hint Quality: {cfg.carry_hint_quality}\n")
                sf.write(f"Despill Strength: {cfg.despill_strength}\n")
                sf.write(f"Cutout Linear: {cfg.cutout_linear}\n")
                sf.write(f"Frame Dir Linear: {cfg.frame_dir_linear}\n")
                sf.write(f"Hann Chunk: {cfg.hann_chunk}\n")
                sf.write(f"Hann Stride: {cfg.hann_stride}\n")
                sf.write(f"Low VRAM: {cfg.low_vram}\n")
                sf.write(f"Model Scale: {cfg.model_scale}\n")
                sf.write(f"Num Frames: {cfg.num_frames}\n")
                sf.write(f"Start Mode: {cfg.start_mode}\n")
                sf.write(f"Seed: {cfg.seed}\n")
                sf.write(f"Linear Brightness: {cfg.linear_brightness}\n")
                sf.write(f"Linear Contrast: {cfg.linear_contrast}\n")
                sf.write(f"Linear Contrast Pivot: {cfg.linear_contrast_pivot}\n")
        except Exception as e:
            print(f"[WARNING] Failed to write settings file: {e}")

        initial_hint = (
            load_initial_hint_frame(initial_hint_path, meta)
            if none_path(initial_hint_path) is not None else None
        )
        stage2_batch = max(1, int(cfg.stage2_batch))
        stage_dtype = getattr(model, "_mps_stage_dtype", None) if device.type == "mps" else None

        pending_cutout: list[torch.Tensor] = []

        def flush_pending_cutout():
            if pending_cutout:
                gpu_buf = pending_cutout.pop()
                writers["cutout"].write_many(gpu_buf.cpu().numpy())

        def write_prediction_batches(items):
            dev_s2 = next(model.stage2.parameters()).device
            for offset in range(0, len(items), stage2_batch):
                sub = items[offset:offset + stage2_batch]
                if isinstance(sub[0][2], torch.Tensor) and sub[0][2].device == dev_s2:
                    rgb_t = torch.stack([item[2] for item in sub], dim=0).unsqueeze(0)
                else:
                    rgb_t = torch.stack([item[2] for item in sub], dim=0)
                    rgb_t = rgb_t.unsqueeze(0).to(dev_s2, non_blocking=dev_s2.type == "cuda")
                if isinstance(sub[0][1], torch.Tensor) and sub[0][1].device == dev_s2:
                    baton_t = torch.stack([item[1] for item in sub], dim=0).unsqueeze(0)
                    baton_np = None
                else:
                    baton_np = np.stack([item[1] for item in sub], axis=0)
                    baton_t = torch.from_numpy(baton_np).unsqueeze(0)
                    baton_t = baton_t.to(dev_s2, non_blocking=dev_s2.type == "cuda")
                if stage_dtype == torch.float16:
                    if rgb_t.dtype != torch.float16:
                        rgb_t = rgb_t.half()
                    if baton_t.dtype != torch.float16:
                        baton_t = baton_t.half()
                    stage2_ctx = nullcontext()
                else:
                    baton_t = baton_t.float()
                    stage2_ctx = torch.autocast(dev_s2.type, dtype=torch.bfloat16)
                with torch.inference_mode(), stage2_ctx:
                    logits = model.stage2(rgb_t, baton_t)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                if use_sequence and cfg.outputs == {"cutout"}:
                    fast_gpu = _render_cutout_exr_mps_fast(meta, logits[0])
                    if fast_gpu is not None:
                        # Drain the previous frame's GPU->CPU readback only AFTER
                        # submitting this frame's Stage 2 + render work to Metal.
                        flush_pending_cutout()
                        pending_cutout.append(fast_gpu)
                        del logits, baton_t, rgb_t, baton_np
                        continue
                flush_pending_cutout()
                render_fn = (_render_predictions_exr_torch if use_sequence
                             else _render_predictions_torch)
                rendered = render_fn(meta, cfg.outputs, checker_t, logits[0])
                for name, frames in rendered.items():
                    writers[name].write_many(frames)
                del logits, baton_t, rgb_t, baton_np, rendered

        from .mps_pipeline import can_use_cpu_foundations_pipeline, run_pipelined_mps_clip
        if can_use_cpu_foundations_pipeline(
            model, cfg, meta, hint_frame_index=hint_frame_index, retry=retry
        ):
            if cfg.low_vram:
                ensure_stages_ready(model)
                configure_low_vram_inference(model, cfg)
            run_pipelined_mps_clip(
                model, input_path, meta,
                reader_kind=reader_kind,
                chunk=cfg.hann_chunk,
                stride=cfg.hann_stride,
                initial_hint=initial_hint,
                initial_hint_quality=cfg.hint_quality,
                full_hint_video_path=hint_video_path,
                full_hint_quality=cfg.hint_quality,
                carry_hint_from_aux=cfg.carry_hint,
                carry_hint_quality=cfg.carry_hint_quality,
                on_baton_frames=write_prediction_batches,
                release_stages=release_stages,
            )
            flush_pending_cutout()
            if release_stages:
                worker = getattr(model, "_cpu_foundations_worker", None)
                if worker is not None:
                    worker.close()
                    model._cpu_foundations_worker = None
        else:
            _phase1_setup(model, stage1_on_gpu=not cfg.low_vram)
            rvm_path = cfg.temp_dir / f"{clip_name}_rvm_feat.f16"
            baton_path = cfg.temp_dir / f"{clip_name}_baton.f16"
            foundation_prefix = cfg.temp_dir / f"{clip_name}_foundation"
            for p in (
                rvm_path, baton_path, Path(str(foundation_prefix) + "_cradio.f32"),
                Path(str(foundation_prefix) + "_moge.f32"),
            ):
                safe_remove(p)
            mps_opt = device.type == "mps" and bool(getattr(model, "_mps_optimized", False))
            cached_model_frames = None
            if cfg.low_vram and mps_opt and T_all * 3 * H * W * 2 <= 256 * 1024 * 1024:
                cached_model_frames = [None] * T_all

            rvm_dim = None
            rvm_feat_path = None
            if model.foundations.rvm is not None:
                rvm_dim = model.foundations.rvm.embed_dim
                rvm_feat_path = rvm_path
            inputs = []
            for timeline in passes:
                part = meta
                frames = cached_model_frames
                prefix, motion = foundation_prefix, rvm_feat_path
                if hint_frame_index:
                    paths = meta["frame_paths"][timeline]
                    part = dict(meta, frame_paths=paths, num_frames=len(paths))
                    frames = [None] * len(paths) if cached_model_frames is not None else None
                    if timeline.step == -1:
                        scratch = Path(writer_cleanup.enter_context(
                            tempfile.TemporaryDirectory(dir=cfg.temp_dir)))
                        prefix = scratch / foundation_prefix.name
                        motion = scratch / rvm_path.name if rvm_feat_path else None
                inputs.append(_TemporalPass(timeline, part, frames, prefix, motion))
            del frames
            if cfg.low_vram or rvm_feat_path is not None:
                foundation_chunk = max(1, int(cfg.low_vram_foundation_chunk))
                rvm_chunk = max(1, min(int(cfg.hann_chunk), 8))
                if retry:
                    rvm_chunk = 1
                elif mps_opt:
                    if H * W <= 1280 * 768:
                        foundation_chunk = max(foundation_chunk, 4)
                        rvm_chunk = max(rvm_chunk, min(T_all, 16))
                    elif H * W <= 1920 * 1152:
                        foundation_chunk = max(foundation_chunk, 2)
                        rvm_chunk = max(rvm_chunk, min(T_all, 8))
                    else:
                        rvm_chunk = max(rvm_chunk, min(T_all, 4))
                vfm_c = (
                    int(model.foundations.cradio_dim)
                    + int(model.foundations.moge_dim)
                    + int(rvm_dim or 0)
                )
                in_mem_vfm = (
                    mps_opt
                    and getattr(model, "_mps_stage_dtype", None) == torch.float16
                    and T_all * vfm_c * (H // 64) * (W // 64) * 2 <= 128 * 1024 * 1024
                )
                for segment in inputs:
                    segment.features = precompute_features(
                        model, input_path, segment.meta, reader_kind=reader_kind,
                        rvm_path=segment.motion, rvm_chunk=rvm_chunk,
                        foundation_prefix=segment.prefix if cfg.low_vram else None,
                        foundation_chunk=foundation_chunk,
                        cached_model_frames=segment.frames, in_memory=in_mem_vfm)
            if cfg.low_vram:
                _clear_foundation_caches(model.foundations)
                if release_stages:
                    model.foundations = None
                else:
                    move_packed(model.foundations, "cpu")
                ensure_stages_ready(model)
                configure_low_vram_inference(model, cfg)
                move_packed(model.stage2, "cpu")
                # Release foundation device buffers before uploading stage 1.
                empty_cache(device)
                move_packed(model.stage1, device)
            else:
                ensure_stages_ready(model)
                move_packed(model.stage2, device)
                model.stage2.eval()
                empty_cache(device)

            cached_batons = None
            if (cfg.low_vram and mps_opt
                    and T_all * model.stage1.d_16 * (H // 16) * (W // 16) * 2 <= 256 * 1024 * 1024):
                cached_batons = [None] * T_all

            _run_temporal_passes(
                inputs, cached_batons, cached_model_frames, baton_path,
                (T_all, model.stage1.d_16, H // 16, W // 16),
                model, input_path,
                reader_cls=reader_cls,
                allow_single_batch=not retry,
                reader_kind=reader_kind, chunk=cfg.hann_chunk, stride=cfg.hann_stride,
                initial_hint=initial_hint,
                initial_hint_quality=cfg.hint_quality,
                full_hint_video_path=hint_video_path,
                full_hint_quality=cfg.hint_quality,
                carry_hint_from_aux=cfg.carry_hint,
                carry_hint_quality=cfg.carry_hint_quality,
                on_baton_frames=None if cfg.low_vram else write_prediction_batches,
                rvm_dim=rvm_dim)

            if cfg.low_vram:
                d_16 = model.stage1.d_16
                _phase2_setup(model, release_stages=release_stages)
                baton = None
                if cached_batons is None:
                    baton = np.memmap(
                        baton_path, dtype=np.float16, mode="r",
                        shape=(T_all, d_16, H // 16, W // 16))
                use_cached = cached_model_frames is not None and all(f is not None for f in cached_model_frames)
                reader = None
                if not use_cached:
                    reader = (reader_cls(input_path, meta, model_only=True) if is_dir
                              else reader_cls(input_path, meta))
                try:
                    for t0 in range(0, T_all, stage2_batch):
                        t1 = min(T_all, t0 + stage2_batch)
                        if use_cached:
                            items = [
                                (t,
                                 cached_batons[t] if cached_batons is not None else np.asarray(baton[t]).copy(),
                                 cached_model_frames[t])
                                for t in range(t0, t1)
                            ]
                            write_prediction_batches(items)
                            for t in range(t0, t1):
                                cached_model_frames[t] = None
                                if cached_batons is not None:
                                    cached_batons[t] = None
                            del items
                        else:
                            model_chunk, _display_chunk, _review_chunk = reader.window(t0, t1)
                            items = [
                                (t,
                                 cached_batons[t] if cached_batons is not None else np.asarray(baton[t]).copy(),
                                 model_chunk[t - t0])
                                for t in range(t0, t1)
                            ]
                            write_prediction_batches(items)
                            if cached_batons is not None:
                                for t in range(t0, t1):
                                    cached_batons[t] = None
                            del model_chunk, _display_chunk, _review_chunk, items
                finally:
                    if reader is not None:
                        reader.close()
                    _close_memmap(baton)
                    del baton, cached_model_frames, cached_batons
        flush_pending_cutout()
    finally:
        try:
            writer_cleanup.close()
        finally:
            safe_remove(cfg.temp_dir / f"{raw_clip_name(input_path)}_rvm_feat.f16")
            safe_remove(cfg.temp_dir / f"{raw_clip_name(input_path)}_baton.f16")
            safe_remove(cfg.temp_dir / f"{raw_clip_name(input_path)}_foundation_cradio.f32")
            safe_remove(cfg.temp_dir / f"{raw_clip_name(input_path)}_foundation_moge.f32")
            if device.type == "mps":
                _clear_mps_index_caches()
            empty_cache(device)
    print(f"  wrote {len(writers)} output video(s) for {clip_name} "
          f"({T_all} frames @ {W_out}x{H_out})")
