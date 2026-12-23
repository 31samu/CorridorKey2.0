"""Frozen foundation-model wrappers for CorridorKey v2.

Produces per-token features at /64 of the input resolution:
  • C-RADIOv4-SO400M: input (H/4, W/4), patch 16 → /64 grid.
  • MoGe-ViT-B:     input (7H/32, 7W/32), patch 14 → /64 grid.

Outputs are normalized per-channel via precomputed mean/std (loaded via
`load_stats`); when stats aren't loaded, the normalization is pass-through
(mean=0, std=1).

Stats are precomputed and shipped alongside the model weights.
"""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fast_load import load_safetensors_streaming, skip_param_init


# ---------------------------------------------------------------------------
# MoGe loader
# ---------------------------------------------------------------------------


_MOGE_MPS_ATTN_CLASSES: dict[type, type] = {}


def _wrap_moge_mps_attention(moge_model: nn.Module) -> None:
    """Use fused Metal split_qkv + native MPSGraph SDPA inside MoGe's ViT blocks."""
    encoder = getattr(moge_model, "encoder", None)
    backbone = getattr(encoder, "backbone", None)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None:
        return
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is None or getattr(attn, "_mps_fast_wrapped", False):
            continue
        base_cls = attn.__class__
        wrapped_cls = _MOGE_MPS_ATTN_CLASSES.get(base_cls)
        if wrapped_cls is None:
            class _MPSMoGeAttention(base_cls):
                _mps_fast_wrapped = True

                def forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
                    if (attn_bias is None and x.device.type == "mps"
                            and not self.training and not torch.is_grad_enabled()):
                        b, n, c = x.shape
                        head_dim = c // self.num_heads
                        qkv_lin = self.qkv(x)
                        from .mps_kernels import split_qkv
                        fast_qkv = split_qkv(qkv_lin, self.num_heads, head_dim)
                        if fast_qkv is not None:
                            q, k, v = fast_qkv
                        else:
                            qkv = qkv_lin.reshape(b, n, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
                            q, k, v = qkv.unbind(0)
                        from .mps_attention import call as native_call
                        out = native_call(q, k, v)
                        if out is None:
                            out = F.scaled_dot_product_attention(q, k, v)
                        out = out.transpose(1, 2).reshape(b, n, c)
                        return self.proj(out)
                    return super().forward(x, attn_bias)

            wrapped_cls = _MPSMoGeAttention
            _MOGE_MPS_ATTN_CLASSES[base_cls] = wrapped_cls
        attn.__class__ = wrapped_cls


def _load_moge_encoder(checkpoint):
    from moge.model.modules import DINOv2Encoder

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = {k: v for k, v in state["model"].items() if k.startswith("encoder.")}
    model = nn.Module()
    # Skip random init on CPU rather than using torch.device("meta"), which
    # triggers lazy sympy/torch._dynamo/torch.onnx imports in PyTorch 2.9.
    with skip_param_init():
        model.encoder = DINOv2Encoder(**state["model_config"]["encoder"])
    # Assignment preserves checkpoint dtype, unlike the full loader's copy.
    for name, tensor in model.state_dict().items():
        if weights[name].dtype != tensor.dtype:
            raise ValueError(f"Unexpected MoGe dtype for {name}")
    model.load_state_dict(weights, strict=True, assign=True)
    model.encoder.enable_pytorch_native_sdpa()
    _wrap_moge_mps_attention(model)
    return model.eval().requires_grad_(False)


def build_moge_vitb(device='cuda', checkpoint='Ruicheng/moge-2-vitb-normal', *,
                    encoder_only=False):
    if encoder_only:
        try:
            return _load_moge_encoder(checkpoint)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            print(f"Using full MoGe loader: {exc}")

    from moge.model.v2 import MoGeModel
    m = MoGeModel.from_pretrained(checkpoint)
    m = m.to(device).eval()
    try:
        m.enable_pytorch_native_sdpa()
    except Exception:
        pass
    for p in m.parameters():
        p.requires_grad_(False)
    return m


# ---------------------------------------------------------------------------
# C-RADIO loader
# ---------------------------------------------------------------------------


def _load_local_cradio_so400m(repo_path: Path):
    """Load bundled C-RADIO remote-code files without HF dynamic-module cache.

    The exported runtime ships a full local HuggingFace snapshot. Loading the
    class directly avoids any dependency on the user's global
    ~/.cache/huggingface/modules state while still using the official C-RADIO
    implementation and safetensors weights from the snapshot.
    """
    hf_model_path = repo_path / "hf_model.py"
    if not hf_model_path.is_file():
        raise FileNotFoundError(f"C-RADIO snapshot is missing {hf_model_path}")

    package_name = "_corridorkey_cradio_snapshot"
    package = sys.modules.get(package_name)
    if package is None:
        package = types.ModuleType(package_name)
        package.__file__ = str(repo_path / "__init__.py")
        package.__path__ = [str(repo_path)]
        sys.modules[package_name] = package

    module_name = f"{package_name}.hf_model"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, hf_model_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import bundled C-RADIO module at {hf_model_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

    config = module.RADIOConfig.from_pretrained(
        str(repo_path), local_files_only=True,
    )
    return module.RADIOModel.from_pretrained(
        str(repo_path), config=config, local_files_only=True,
    )


class _FastInputConditioner(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dtype = dtype
        self.register_buffer("norm_mean", torch.empty(3, 1, 1))
        self.register_buffer("norm_std", torch.empty(3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = (x - self.norm_mean) / self.norm_std
        return y.to(self.dtype) if self.dtype is not None else y


class _FastClsToken(nn.Module):
    def __init__(self, embed_dim: int, num_tokens: int, num_registers: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.num_registers = num_registers
        self.token = nn.Parameter(torch.empty(num_tokens + num_registers, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.token.unsqueeze(0).expand(x.shape[0], -1, -1)
        return torch.cat((tok, x), dim=1)


class _FastViTPatchGenerator(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int, max_size: int,
                 num_cls_tokens: int, num_registers: int):
        super().__init__()
        self.patch_size = patch_size
        self.num_rows = max_size // patch_size
        self.num_cols = max_size // patch_size
        self.num_cls_tokens = num_cls_tokens
        self.num_skip = num_cls_tokens + num_registers
        self.embedder = nn.Linear(3 * patch_size * patch_size, embed_dim, bias=False)
        self.pos_embed = nn.Parameter(torch.empty(1, self.num_rows * self.num_cols, embed_dim))
        self.cls_token = _FastClsToken(embed_dim, num_cls_tokens, num_registers)
        self._pos_cache: dict[tuple, torch.Tensor] = {}

    def _apply(self, fn, recurse=True):
        self._pos_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _get_pos_embeddings(self, py: int, px: int) -> torch.Tensor:
        if self.num_rows == py and self.num_cols == px:
            return self.pos_embed
        use_cache = not self.training and not torch.is_grad_enabled()
        if use_cache:
            key = (py, px, self.pos_embed.device, self.pos_embed.dtype, self.pos_embed.data_ptr())
            cached = self._pos_cache.get(key)
            if cached is not None:
                return cached
        pos = self.pos_embed.reshape(1, self.num_rows, self.num_cols, -1).permute(0, 3, 1, 2).contiguous()
        max_dim = max(py, px)
        pos = F.interpolate(
            pos.float(), size=(max_dim, max_dim), align_corners=False, mode="bilinear",
        ).to(pos.dtype)
        if py < pos.shape[-2]:
            pos = pos[..., :py, :]
        if px < pos.shape[-1]:
            pos = pos[..., :, :px]
        if pos.shape[-2:] != (py, px):
            pos = F.interpolate(
                pos.float(), size=(py, px), align_corners=False, mode="bilinear",
            ).to(pos.dtype)
        res = pos.flatten(2).permute(0, 2, 1).contiguous()
        if use_cache:
            if len(self._pos_cache) >= 4:
                self._pos_cache.clear()
            self._pos_cache[key] = res
        return res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        py, px = h // p, w // p
        patches = (
            x.reshape(b, c, py, p, px, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, py * px, c * p * p)
        )
        patches = self.embedder(patches) + self._get_pos_embeddings(py, px)
        return self.cls_token(patches)


class _FastViTAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv_lin = self.qkv(x)
        fast_qkv = None
        if qkv_lin.device.type == "mps":
            from .mps_kernels import split_qkv
            fast_qkv = split_qkv(qkv_lin, self.num_heads, self.head_dim)
        if fast_qkv is not None:
            q, k, v = fast_qkv
        else:
            qkv = qkv_lin.reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        attn = None
        if q.device.type == "mps" and not self.training and not torch.is_grad_enabled():
            from .mps_attention import call as native_call
            attn = native_call(q, k, v)
        if attn is None:
            attn = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attn.transpose(1, 2).reshape(b, n, c))


class _FastViTMlp(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _FastViTBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = _FastViTAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = _FastViTMlp(embed_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _FastRADIOModel(nn.Module):
    """Pure-PyTorch C-RADIOv4-SO400M avoiding timm/torchvision/transformers imports."""

    def __init__(self, *, embed_dim: int = 1152, depth: int = 27, num_heads: int = 16,
                 hidden_dim: int = 4304, patch_size: int = 16, max_size: int = 2048,
                 num_cls_tokens: int = 3, num_registers: int = 7,
                 num_summary: int = 2, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.input_conditioner = _FastInputConditioner(dtype=dtype)
        backbone = nn.Module()
        backbone.patch_generator = _FastViTPatchGenerator(
            patch_size, embed_dim, max_size, num_cls_tokens, num_registers)
        backbone.blocks = nn.ModuleList([
            _FastViTBlock(embed_dim, num_heads, hidden_dim) for _ in range(depth)
        ])
        self.model = backbone
        self.register_buffer("summary_idxs", torch.empty(num_summary, dtype=torch.int64))

    def forward(self, x: torch.Tensor, feature_fmt: str = "NLC"):
        x = self.input_conditioner(x)
        y = self.model.patch_generator(x)
        for blk in self.model.blocks:
            y = blk(y)
        pg = self.model.patch_generator
        summary = y[:, :pg.num_cls_tokens][:, self.summary_idxs].flatten(1)
        feat = y[:, pg.num_skip:]
        if feature_fmt == "NCHW":
            feat = feat.reshape(
                feat.shape[0], x.shape[-2] // self.patch_size,
                x.shape[-1] // self.patch_size, feat.shape[2],
            ).permute(0, 3, 1, 2).contiguous()
        elif feature_fmt != "NLC":
            raise ValueError(f'Unsupported feature_fmt: {feature_fmt}')
        return types.SimpleNamespace(summary=summary, features=feat)


_CRADIO_LINEAR_SUFFIXES = (
    ".embedder.weight",
    ".attn.qkv.weight", ".attn.qkv.bias",
    ".attn.proj.weight", ".attn.proj.bias",
    ".mlp.fc1.weight", ".mlp.fc1.bias",
    ".mlp.fc2.weight", ".mlp.fc2.bias",
)


def _load_fast_cradio_so400m(repo_path: Path, *, bf16: bool = False, fp16: bool = False):
    """Load C-RADIOv4-SO400M directly from config.json and model.safetensors."""
    cfg_path = repo_path / "config.json"
    weights_path = repo_path / "model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError("Missing C-RADIO config.json or model.safetensors")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = cfg.get("args") or {}
    if (args.get("model") != "vit_so400m_patch16_224"
            or cfg.get("adaptor_names")
            or cfg.get("adaptor_configs")
            or cfg.get("feature_normalizer_config") is not None
            or cfg.get("inter_feature_normalizer_config") is not None
            or cfg.get("vitdet_window_size") is not None
            or cfg.get("patch_size") != 16
            or args.get("model_norm", False)
            or args.get("in_chans") not in (None, 3)
            or args.get("spectral_reparam", False)
            or args.get("cpe_max_size") is None):
        raise ValueError("Unsupported C-RADIO snapshot configuration for fast loader")

    max_size = int(round(int(args["cpe_max_size"]) / 16) * 16)
    teachers = args.get("teachers") or []
    num_cls = len({t["name"] for t in teachers}) if args.get("cls_token_per_teacher", False) else 1
    reg_mult = args.get("register_multiple")
    num_reg = args.get("cpe_num_registers")
    if not num_reg:
        num_reg = (int(reg_mult) - (num_cls % int(reg_mult))) if reg_mult else 0
    num_summary = sum(1 for t in teachers if t.get("use_summary", True))
    dtype_str = str(args.get("dtype", "float32")).split(".")[-1]
    input_dtype = torch.float16 if fp16 else getattr(torch, dtype_str, torch.float32)

    with skip_param_init():
        model = _FastRADIOModel(
            max_size=max_size, num_cls_tokens=num_cls,
            num_registers=int(num_reg), num_summary=num_summary,
            dtype=input_dtype,
        )

    def target_dtype(key: str, src_dtype: torch.dtype) -> torch.dtype:
        if fp16 and src_dtype == torch.float32:
            return torch.float16
        if bf16 and src_dtype == torch.float32 and key.endswith(_CRADIO_LINEAR_SUFFIXES):
            return torch.bfloat16
        return src_dtype

    prepacked: dict[str, list[torch.Tensor]] = {}

    def group_fn(key: str, dst_dtype: torch.dtype, dst_nbytes: int) -> str | None:
        return "cradio" if dst_nbytes >= 16384 else None

    _, raw = load_safetensors_streaming(
        weights_path, target_dtype_fn=target_dtype,
        group_fn=group_fn if (bf16 or fp16) else None, prepacked_out=prepacked, use_nocache=True)
    prefix = "radio_model."
    state = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in raw.items()}
    del raw
    model.load_state_dict(state, strict=True, assign=True)
    if fp16:
        model._mps_fp16 = True
    if prepacked:
        model._prepacked_buffers = prepacked.get("cradio", [])
    return model


def build_cradio_so400m(repo: str = 'nvidia/C-RADIOv4-SO400M', device='cuda', *,
                        fast: bool = False, bf16: bool = False, fp16: bool = False):
    """Build frozen C-RADIOv4-SO400M.

    C-RADIO's internal input conditioner expects RGB in [0, 1] unless
    `make_preprocessor_external()` has been called. We keep the conditioner
    internal so callers can feed the same range used by the rest of this
    pipeline.
    """
    repo_path = Path(repo)
    m = None
    if fast and repo_path.is_dir():
        try:
            m = _load_fast_cradio_so400m(repo_path, bf16=bf16, fp16=fp16)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            print(f"Using full C-RADIO loader: {exc}")
    if m is None:
        if repo_path.is_dir():
            m = _load_local_cradio_so400m(repo_path)
        else:
            from transformers import AutoModel
            m = AutoModel.from_pretrained(
                repo, trust_remote_code=True, local_files_only=True,
            )
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval().to(device)


# ---------------------------------------------------------------------------
# Unified wrapper
# ---------------------------------------------------------------------------


class FrozenFoundations(nn.Module):
    """Frozen C-RADIO + MoGe/RVM feature extractor producing /64 features.

    Stats normalization: outputs are normalized channel-wise with
        normalized = (x - mean) / std
    using precomputed per-channel buffers (`cradio_mean`, `cradio_std`,
    `moge_mean`, `moge_std`, `rvm_mean`, `rvm_std`). When stats file hasn't been loaded the
    buffers hold (0, 1) so normalization is the identity.
    """

    def __init__(self, device='cuda',
                 use_moge=True,
                 use_cradio: bool = False,
                 cradio_repo: str = 'nvidia/C-RADIOv4-SO400M',
                 moge_checkpoint: str = 'Ruicheng/moge-2-vitb-normal',
                 rvm_variant: str = 'small',
                 rvm_ckpt: str = None,
                 stats_path: str = None, encoder_only: bool = False,
                 bf16_weights: bool = False, fp16_cradio: bool = False):
        super().__init__()
        self.use_moge = use_moge
        self.use_cradio = use_cradio
        self.cradio_repo = cradio_repo if use_cradio else None
        # RVM is implicitly enabled by passing --rvm_ckpt.
        self.use_rvm = rvm_ckpt is not None and os.path.isfile(str(rvm_ckpt))
        self.rvm_variant = rvm_variant if self.use_rvm else None

        self.moge_checkpoint = str(moge_checkpoint) if use_moge else None

        def _load_moge():
            return (
                build_moge_vitb(device=device, checkpoint=self.moge_checkpoint, encoder_only=encoder_only)
                if use_moge else None
            )

        def _load_cradio():
            return (
                build_cradio_so400m(
                    repo=cradio_repo, device=device,
                    fast=encoder_only, bf16=bf16_weights, fp16=fp16_cradio,
                )
                if use_cradio else None
            )

        def _load_rvm():
            if not self.use_rvm:
                return None
            from .rvm import RVMVideoSiamMAE, load_rvm_npz
            if encoder_only:
                with skip_param_init():
                    m = RVMVideoSiamMAE(variant=rvm_variant)
            else:
                m = RVMVideoSiamMAE(variant=rvm_variant).to(device)
            load_rvm_npz(m, rvm_ckpt, strict_load=True, verbose=True)
            if encoder_only and torch.device(device).type != "cpu":
                m = m.to(device)
            for p in m.parameters():
                p.requires_grad_(False)
            return m.eval()

        # Load independent frozen foundation backbones concurrently on CPU.
        if encoder_only and torch.device(device).type == "cpu" and (
                int(use_moge) + int(use_cradio) + int(self.use_rvm) >= 2):
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_moge = pool.submit(_load_moge)
                f_cradio = pool.submit(_load_cradio)
                f_rvm = pool.submit(_load_rvm)
                self.moge = f_moge.result()
                self.cradio = f_cradio.result()
                self.rvm = f_rvm.result()
        else:
            self.moge = _load_moge()
            self.cradio = _load_cradio()
            self.rvm = _load_rvm()

        # Per-channel output stats (buffers for state-dict persistence).
        # Shapes: (C,). Default 0/1 → pass-through.
        moge_c = 768 if use_moge else 0
        cradio_c = self._infer_cradio_dim() if use_cradio else 0
        rvm_c = self.rvm.embed_dim if (self.use_rvm and self.rvm is not None) else 0
        self.register_buffer('moge_mean', torch.zeros(max(moge_c, 1)))
        self.register_buffer('moge_std',  torch.ones(max(moge_c, 1)))
        self.register_buffer('rvm_mean',  torch.zeros(max(rvm_c, 1)))
        self.register_buffer('rvm_std',   torch.ones(max(rvm_c, 1)))
        if use_cradio:
            self.register_buffer('cradio_mean', torch.zeros(cradio_c))
            self.register_buffer('cradio_std',  torch.ones(cradio_c))

        if stats_path is not None and os.path.isfile(stats_path):
            self.load_stats(stats_path)

        # Make sure the wrapper's own buffers land on the right device.
        self.to(device)

    def train(self, mode: bool = True):
        """Keep frozen feature extractors in eval mode at all times."""
        super().train(mode)   # sets self.training = mode
        if self.moge is not None:
            self.moge.eval()
            for p in self.moge.parameters():
                p.requires_grad_(False)
        if self.rvm is not None:
            self.rvm.eval()
            for p in self.rvm.parameters():
                p.requires_grad_(False)
        if self.cradio is not None:
            self.cradio.eval()
            for p in self.cradio.parameters():
                p.requires_grad_(False)
        return self

    def load_stats(self, path: str):
        """Load per-channel mean/std from a .safetensors (or legacy .pt) file.
        File format:
            {'cradio_mean': (C_c,), 'cradio_std': (C_c,),
             'moge_mean': (C_m,), 'moge_std': (C_m,),
             'rvm_mean': (C_r,), 'rvm_std': (C_r,)}
        Silently skips any key we don't have a buffer for."""
        if str(path).endswith('.safetensors'):
            from safetensors.torch import load_file
            stats = load_file(str(path), device='cpu')
        else:
            stats = torch.load(path, map_location='cpu', weights_only=False)
        for key in ('moge_mean', 'moge_std', 'rvm_mean', 'rvm_std',
                    'cradio_mean', 'cradio_std'):
            if key in stats and hasattr(self, key):
                buf = getattr(self, key)
                val = stats[key].to(buf.device, buf.dtype)
                if val.shape != buf.shape:
                    print(f"[FrozenFoundations] {key}: stats shape "
                          f"{tuple(val.shape)} != buffer shape {tuple(buf.shape)} — skipping")
                    continue
                buf.copy_(val)
        print(f"[FrozenFoundations] loaded stats from {path}")

    @torch.no_grad()
    def forward(self, rgb_moge=None, rgb_cradio=None, rgb_rvm=None,
                rvm_state=None):
        """C-RADIO and MoGe consume (B·T, 3, ...) 4D tensors (per-frame IID).
        RVM consumes (B, T, 3, H_rvm, W_rvm) 5D because it is recurrent across T.

        Args:
            rgb_cradio: (B·T, 3, H/4, W/4) — if C-RADIO enabled.
            rgb_moge: (B·T, 3, 7H/32, 7W/32) — if MoGe enabled.
            rgb_rvm:  (B, T, 3, H_rvm, W_rvm) — if RVM enabled. Typically
                      the same H/4 input used by C-RADIO.
            rvm_state: optional (B, 1+N_rvm, D_rvm) carry state for RVM.
                      At training time, pass None (fresh per batch).

        Returns:
            Dict with channel-normalized features:
              'moge':      (B·T, C_m, H/64, W/64)
              'cradio':    (B·T, C_c, H/64, W/64)
              'rvm':       (B·T, C_r, h_rvm, w_rvm)  (grid at RVM input / 16)
              'rvm_state': (B, 1+N_rvm, D_rvm)  final state, for streaming
                           inference across windows (ignored in training).
        """
        out = {}

        if self.cradio is not None:
            assert rgb_cradio is not None, "C-RADIO enabled but rgb_cradio not provided"
            use_cradio_fp16 = (
                rgb_cradio.device.type == "mps"
                and getattr(self.cradio, "_mps_fp16", False)
            )
            if use_cradio_fp16:
                with torch.autocast("mps", enabled=False):
                    rgb_in = rgb_cradio.half()
                    try:
                        cradio_out = self.cradio(rgb_in, feature_fmt='NCHW')
                    except TypeError:
                        cradio_out = self.cradio(rgb_in)
            else:
                try:
                    cradio_out = self.cradio(rgb_cradio, feature_fmt='NCHW')
                except TypeError:
                    cradio_out = self.cradio(rgb_cradio)
            cradio_feat = cradio_out.features
            if cradio_feat.dim() == 3:
                Bc, n_tok, Cc = cradio_feat.shape
                patch = int(getattr(self.cradio, 'patch_size', 16))
                hc, wc = rgb_cradio.shape[-2] // patch, rgb_cradio.shape[-1] // patch
                if n_tok != hc * wc:
                    raise RuntimeError(
                        f"C-RADIO token count {n_tok} != expected grid {hc}x{wc}")
                cradio_feat = cradio_feat.transpose(1, 2).reshape(Bc, Cc, hc, wc)
            # PyTorch 2.9 MPS corrupts .float() on non-contiguous FP16 permuted tensors.
            cradio_feat = cradio_feat.contiguous().float()
            mean = self.cradio_mean.to(
                cradio_feat.device, cradio_feat.dtype,
            ).view(1, -1, 1, 1)
            std = self.cradio_std.to(
                cradio_feat.device, cradio_feat.dtype,
            ).view(1, -1, 1, 1)
            cradio_feat = (cradio_feat - mean) / std.clamp(min=1e-6)
            out['cradio'] = cradio_feat

        if self.moge is not None:
            assert rgb_moge is not None, "MoGe enabled but rgb_moge not provided"
            Bm, _, Hm, Wm = rgb_moge.shape
            base_h, base_w = Hm // 14, Wm // 14
            use_moge_fp16 = (
                rgb_moge.device.type == "mps"
                and getattr(self.moge, "_mps_fp16", False)
            )
            if use_moge_fp16:
                with torch.autocast("mps", enabled=False):
                    moge_feat, _ = self.moge.encoder(
                        rgb_moge.half(), base_h, base_w, return_class_token=True,
                    )
            else:
                moge_feat, _ = self.moge.encoder(
                    rgb_moge, base_h, base_w, return_class_token=True,
                )
            moge_feat = moge_feat.contiguous().float()
            mean = self.moge_mean.to(moge_feat.device, moge_feat.dtype).view(1, -1, 1, 1)
            std  = self.moge_std.to(moge_feat.device, moge_feat.dtype).view(1, -1, 1, 1)
            moge_feat = (moge_feat - mean) / std.clamp(min=1e-6)
            out['moge'] = moge_feat

        # RVM is allowed to be skipped when rgb_rvm is None even if the
        # model is enabled — useful when the caller pre-computes RVM
        # features externally (e.g. inference's full-clip stateful pass)
        # and supplies them to stage1 directly. In that case foundations
        # shouldn't also run RVM inline.
        if self.rvm is not None and rgb_rvm is not None:
            # rgb_rvm: (B, T, 3, H, W). No mean/std norm — RVM wants [0, 1].
            use_rvm_fp16 = (
                rgb_rvm.device.type == "mps"
                and getattr(self.rvm, "_mps_fp16", False)
            )
            if use_rvm_fp16:
                with torch.autocast("mps", enabled=False):
                    rvm_feat, new_state = self.rvm(rgb_rvm.half(), state=rvm_state)
            else:
                rvm_feat, new_state = self.rvm(rgb_rvm, state=rvm_state)   # (B, T, D, h, w)
            B_r, T_r, D_r, h_r, w_r = rvm_feat.shape
            rvm_feat = rvm_feat.reshape(B_r * T_r, D_r, h_r, w_r).contiguous().float()
            mean = self.rvm_mean.to(rvm_feat.device, rvm_feat.dtype).view(1, -1, 1, 1)
            std  = self.rvm_std.to(rvm_feat.device, rvm_feat.dtype).view(1, -1, 1, 1)
            rvm_feat = (rvm_feat - mean) / std.clamp(min=1e-6)
            out['rvm'] = rvm_feat
            out['rvm_state'] = new_state

        return out

    def _infer_cradio_dim(self):
        if self.cradio is None:
            return 0
        for obj in (self.cradio, getattr(self.cradio, 'radio_model', None),
                    getattr(self.cradio, 'model', None)):
            dim = getattr(obj, 'embed_dim', None) if obj is not None else None
            if dim is not None:
                return int(dim)
        raise AttributeError("Unable to infer C-RADIO embed_dim")

    @property
    def moge_dim(self):
        return 768 if self.use_moge else 0

    @property
    def cradio_dim(self):
        if not self.use_cradio:
            return 0
        return self._infer_cradio_dim()

    @property
    def rvm_dim(self):
        if not self.use_rvm or self.rvm is None:
            return 0
        return self.rvm.embed_dim

    @property
    def vfm_dim(self):
        """Concatenated foundation channel count."""
        return self.cradio_dim + self.moge_dim + self.rvm_dim
