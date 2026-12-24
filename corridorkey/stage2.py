"""Stage 2 — pure-transformer refinement at /16, depatchify to /1.

Design:
    • Patchify RGB to 768d at /16.
    • Concatenate stage-1 baton (d=512) with the 768d RGB patch stream:
      features = [baton | rgb_patchify].
    • 8 × mixed FullSpatial/Swin/CSwinBlock2D spatial attention (d=1280):
      full spatial at the first and middle refresh points, plus Swin/CSwin
      local/axial refinement across the four half-window shift phases.
    • In the main training phase, a SECOND zero-inited 768d patchify_2 value
      branch of raw RGB is added one block before the end. A live full-rank
      gate reads the mixed token stream and modulates that zero-init value,
      so the branch is output-neutral at insertion while still becoming
      context-dependent once it starts learning. MAE pretraining omits this
      module; it is introduced zero-init when switching to the main phase.
    • 2 more SwinBlock2D blocks.
    • Depatchify 16× (Linear(d → 4·16²) + PixelShuffle(16)); FG rows are
      initialized as the inverse of the RGB patch basis when the exact 768d
      RGB basis is available, and alpha rows start at zero.

No temporal processing here — stage 1 has done all temporal work. Stage 2
runs per-frame (B·T batched), which also means windowed spatial attention
is the tightest-possible attention shape for a 16K-token-per-frame budget
(256 windows × 64 tokens squared = 1M entries per head per layer).
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (
    PatchifyConv, Depatchify, FullSpatialBlock2D, SwinBlock2D, CSwinBlock2D,
    LayerNorm2d, icnr_init_, init_orthogonal_rgb_passthrough_,
    _padded_region_groups_2d_cached, _shifted_region_groups_2d_cached,
)
from .rope import RoPE2D


def _frontloaded_qkv_kernels(total: int, kernel: int,
                            fraction: float = 1.0) -> list[int]:
    kernel = int(kernel or 0)
    total = int(total)
    if total <= 0 or kernel <= 0:
        return [0 for _ in range(max(total, 0))]
    frac = max(0.0, min(float(fraction), 1.0))
    active = total if frac >= 1.0 else int(round(total * frac))
    active = max(0, min(total, active))
    return [kernel if i < active else 0 for i in range(total)]


def _stage2_qkv_kernels(total: int, kernel: int,
                        fraction: float = 1.0) -> list[int]:
    kernel = int(kernel or 0)
    total = int(total)
    if total <= 0 or kernel <= 0:
        return [0 for _ in range(max(total, 0))]
    frac = max(0.0, min(float(fraction), 1.0))
    if frac <= 0.0:
        return [0 for _ in range(total)]

    if total != 10:
        return _frontloaded_qkv_kernels(total, kernel, frac)

    # Default stage-2 layout with full-spatial refresh blocks:
    #   0 Full, 1 Swin(h,h), 2 CSwin, 3 Swin(h,0),
    #   4 Full, 5 CSwin, 6 Swin(0,0), 7 Swin(h,h),
    #   8 Swin(h,0), 9 Swin(0,h)
    # Prefer QKV-DW on Swin blocks, one pass per shift phase first.
    if abs(frac - 0.25) < 1e-12:
        active = 4
    else:
        active = total if frac >= 1.0 else int(round(total * frac))
    active = max(0, min(total, active))

    priority = [1, 3, 6, 9, 7, 8, 0, 4, 2, 5]
    plan = [0 for _ in range(total)]
    for i in priority[:active]:
        plan[i] = kernel
    return plan


def _qkv_kernel_at(kernels, i: int) -> int:
    if isinstance(kernels, (list, tuple)):
        return int(kernels[i]) if i < len(kernels) else 0
    return int(kernels or 0)


def _stage2_pre_blocks(d, num_heads, window_size, mlp_mult, rope,
                       num_pre_blocks=8,
                       local_mix_kernel=0,
                       local_mix_init_std=None,
                       mlp_dw_kernel=0,
                       qkv_dw_kernel=0):
    """Build the pre-patch2 pattern.

    An earlier layout used 6 blocks: 2 dense → 2 CSwin → 2 dense with orthogonal shifts.
    The current layout uses 8 blocks: 2 dense → CSwin → 2 inserted dense → CSwin → 2 dense.

    The CSwin pair in the middle gives two full-global sweeps (each block
    mixes both H and W axes via parallel head groups), with a local Swin
    refinement pair between those sweeps. Dense Swin shifts are arranged so
    the 8 pre/final dense blocks cover the four half-window phases evenly.
    """
    w = window_size
    hw = w // 2
    if num_pre_blocks == 6:
        specs = [
            ("swin", (0, 0)),
            ("swin", (hw, hw)),
            ("cswin", None),
            ("cswin", None),
            ("swin", (hw, 0)),
            ("swin", (0, hw)),
        ]
    elif num_pre_blocks == 8:
        specs = [
            ("full", None),
            ("swin", (hw, hw)),
            ("cswin", None),
            ("swin", (hw, 0)),
            ("full", None),
            ("cswin", None),
            ("swin", (0, 0)),
            ("swin", (hw, hw)),
        ]
    else:
        raise ValueError(
            f"num_pre_blocks must be 6 or 8 for the fixed CSwin pattern; got {num_pre_blocks}")
    blocks = []
    for i, (kind, shift) in enumerate(specs):
        k = _qkv_kernel_at(qkv_dw_kernel, i)
        if kind == "full":
            blocks.append(
                FullSpatialBlock2D(d, num_heads,
                                   mlp_mult=mlp_mult, rope=rope,
                                   local_mix_kernel=local_mix_kernel,
                                   local_mix_init_std=local_mix_init_std,
                                   mlp_dw_kernel=mlp_dw_kernel,
                                   qkv_dw_kernel=k)
            )
        elif kind == "swin":
            blocks.append(
                SwinBlock2D(d, num_heads, w, shift=shift,
                            mlp_mult=mlp_mult, rope=rope,
                            local_mix_kernel=local_mix_kernel,
                            local_mix_init_std=local_mix_init_std,
                            mlp_dw_kernel=mlp_dw_kernel,
                            qkv_dw_kernel=k)
            )
        else:
            blocks.append(
                CSwinBlock2D(d, num_heads, mlp_mult=mlp_mult, rope=rope,
                             local_mix_kernel=local_mix_kernel,
                             local_mix_init_std=local_mix_init_std,
                             mlp_dw_kernel=mlp_dw_kernel,
                             qkv_dw_kernel=k)
            )
    return blocks


def _stage2_final_blocks(d, num_heads, window_size, mlp_mult, rope,
                         local_mix_kernel=0,
                         local_mix_init_std=None,
                         mlp_dw_kernel=0,
                         qkv_dw_kernel=0):
    """Build the 2-block post-patch2 pattern: dense (w/2,0) → dense (0,w/2).
    Runs AFTER the late zero-init RGB pixel-skip (patchify_2) is added, so
    fresh pixel detail immediately crosses both seam axes."""
    w = window_size
    hw = w // 2
    return [
        SwinBlock2D(d, num_heads, w, shift=(hw, 0),
                    mlp_mult=mlp_mult, rope=rope,
                    local_mix_kernel=local_mix_kernel,
                    local_mix_init_std=local_mix_init_std,
                    mlp_dw_kernel=mlp_dw_kernel,
                    qkv_dw_kernel=_qkv_kernel_at(qkv_dw_kernel, 0)),
        SwinBlock2D(d, num_heads, w, shift=(0, hw),
                    mlp_mult=mlp_mult, rope=rope,
                    local_mix_kernel=local_mix_kernel,
                    local_mix_init_std=local_mix_init_std,
                    mlp_dw_kernel=mlp_dw_kernel,
                    qkv_dw_kernel=_qkv_kernel_at(qkv_dw_kernel, 1)),
    ]


class Refine4ConvNeXtBlock(nn.Module):
    """Small ConvNeXt-style block over /4 feature maps.

    NCHW is kept throughout so cuDNN sees ordinary conv tensors. The branch is
    residual, but not zero-initialized; the enclosing residual-output projection
    is zero-init, so enabling the head is still output-neutral at insertion.
    """

    def __init__(self, width: int, kernel_size: int = 7,
                 expansion: float = 2.0):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError(
                f"kernel_size must be a positive odd integer; got {kernel_size}")
        hidden = int(round(width * float(expansion)))
        self.pad = kernel_size // 2
        self.dw = nn.Conv2d(width, width, kernel_size=kernel_size,
                            padding=0, groups=width, bias=True)
        self.norm = LayerNorm2d(width)
        self.pw1 = nn.Conv2d(width, hidden, kernel_size=1, bias=True)
        self.pw2 = nn.Conv2d(hidden, width, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        if self.pad:
            mode = 'reflect' if x.shape[-2] > self.pad and x.shape[-1] > self.pad else 'replicate'
            y = F.pad(y, (self.pad, self.pad, self.pad, self.pad), mode=mode)
        y = self.dw(y)
        y = self.norm(y)
        y = self.pw2(F.gelu(self.pw1(y), approximate='tanh'))
        return x + y


class Stage2Refine4Head(nn.Module):
    """Optional /4 conv refinement head for the final stage-2 output.

    Inputs:
      * mixed /16 stage-2 tokens after the final transformer block;
      * exact RGB pixel-unshuffle to /4 (3 * 4 * 4 = 48 channels).

    Output is a full-res residual over the normal depatchified stage-2 logits.
    The residual projection is zero-initialized, so the head is an exact no-op
    until it learns.
    """

    def __init__(
        self,
        token_dim: int,
        token_channels: int = 48,
        width: int = 96,
        blocks: int = 2,
        kernel_size: int = 7,
        expansion: float = 2.0,
        gradient_checkpoint: bool = False,
    ):
        super().__init__()
        if token_channels <= 0:
            raise ValueError("token_channels must be positive")
        if width <= 0:
            raise ValueError("width must be positive")
        if blocks <= 0:
            raise ValueError("blocks must be positive")
        self.token_channels = int(token_channels)
        self.rgb_channels = 3 * 4 * 4
        self.width = int(width)
        self.gradient_checkpoint = bool(gradient_checkpoint)

        self.token_up = nn.Conv2d(
            token_dim, self.token_channels * 4 * 4,
            kernel_size=1, bias=True,
        )
        icnr_init_(self.token_up, upscale_factor=4)

        in_channels = self.token_channels + self.rgb_channels
        self.in_proj = (
            nn.Identity() if in_channels == self.width
            else nn.Conv2d(in_channels, self.width, kernel_size=1, bias=True)
        )
        self.blocks = nn.ModuleList([
            Refine4ConvNeXtBlock(
                self.width, kernel_size=kernel_size, expansion=expansion)
            for _ in range(int(blocks))
        ])
        self.out = nn.Conv2d(self.width, 4 * 4 * 4, kernel_size=1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, rgb_flat: torch.Tensor,
                feat_ch_first: torch.Tensor) -> torch.Tensor:
        token = F.pixel_shuffle(self.token_up(feat_ch_first), 4)
        rgb = F.pixel_unshuffle(rgb_flat, 4)
        x = torch.cat([token, rgb], dim=1)
        x = self.in_proj(x)
        for block in self.blocks:
            if self.gradient_checkpoint and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    block, x, use_reentrant=False)
            else:
                x = block(x)
        return F.pixel_shuffle(self.out(x), 4)


def _supports_patch_projection(head: Depatchify) -> bool:
    conv = head.deconv
    return (head.fourier is None and isinstance(conv, nn.ConvTranspose2d)
            and conv.kernel_size == (32, 32) and conv.stride == (16, 16)
            and conv.padding == (8, 8) and conv.output_padding == (0, 0)
            and conv.dilation == (1, 1) and conv.groups == 1
            and conv.out_channels == 4 and conv.bias is not None)


def _erode_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return 1.0 - F.max_pool2d(1.0 - mask, kernel_size=2 * radius + 1, stride=1, padding=radius)


def _dilate_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return F.max_pool2d(mask, kernel_size=2 * radius + 1, stride=1, padding=radius)


class _Int32Packer:
    """Packs many small int32 numpy arrays into one single host->device upload."""

    def __init__(self) -> None:
        self._parts: list[np.ndarray] = []
        self._offset = 0

    def add(self, arr: np.ndarray) -> tuple[int, int, tuple[int, ...]]:
        a = np.ascontiguousarray(arr, dtype=np.int32)
        shape = a.shape
        n = int(a.size)
        off = self._offset
        if n > 0:
            self._parts.append(a.reshape(-1))
            self._offset += n
        return off, n, shape

    def upload(self, device: torch.device):
        if self._offset == 0:
            buf = torch.empty(0, device=device, dtype=torch.int32)
        else:
            flat = np.concatenate(self._parts)
            buf = torch.from_numpy(flat).to(device)

        def resolve(spec: tuple[int, int, tuple[int, ...]]) -> torch.Tensor:
            off, n, shape = spec
            if n == 0:
                return buf.new_empty(shape)
            return buf[off:off + n].reshape(shape)

        return resolve


def _dilate_reflect_bool(mask: np.ndarray, rad: int = 3) -> np.ndarray:
    """Exact 2D dilation of boolean mask matching reflect-padded (2*rad+1) conv."""
    hp, wp = mask.shape
    mh = np.zeros_like(mask)
    ys = np.arange(hp)
    reflect = (hp > rad and wp > rad)
    for dy in range(-rad, rad + 1):
        iy = ys + dy
        if reflect:
            iy = np.where(iy < 0, -iy, np.where(iy >= hp, 2 * hp - 2 - iy, iy))
        else:
            iy = np.clip(iy, 0, hp - 1)
        np.logical_or.at(mh, iy, mask)
    mw = np.zeros_like(mask)
    xs = np.arange(wp)
    for dx in range(-rad, rad + 1):
        ix = xs + dx
        if reflect:
            ix = np.where(ix < 0, -ix, np.where(ix >= wp, 2 * wp - 2 - ix, ix))
        else:
            ix = np.clip(ix, 0, wp - 1)
        np.logical_or.at(mw, (slice(None), ix), mh)
    return mw


def _build_alive_window_plan_specs(
    active_hw_np: np.ndarray, H: int, W: int, w: int, sh: int, sw: int,
    idx_np: np.ndarray, packer: _Int32Packer, *,
    build_dw7: bool = False, build_kv2: bool = False,
) -> dict:
    from collections import defaultdict
    Hp = ((H + w - 1) // w) * w
    Wp = ((W + w - 1) // w) * w
    nH, nW = Hp // w, Wp // w
    nWin = nH * nW
    N = w * w
    pad_a = np.zeros((Hp, Wp), dtype=np.bool_)
    pad_a[:H, :W] = active_hw_np
    if sh:
        pad_a = np.roll(pad_a, -sh, axis=0)
    if sw:
        pad_a = np.roll(pad_a, -sw, axis=1)
    win_a = pad_a.reshape(nH, w, nW, w).transpose(0, 2, 1, 3).reshape(nWin, N)
    win_counts = win_a.sum(axis=1)
    alive_arr = np.flatnonzero(win_counts).astype(np.int32)
    if sh or sw:
        _, full_idx, groups = _shifted_region_groups_2d_cached(H, W, Hp, Wp, w, sh, sw)
    elif Hp != H or Wp != W:
        _, full_idx, groups = _padded_region_groups_2d_cached(H, W, Hp, Wp, w)
    else:
        full_idx, groups = tuple(range(nWin)), ()

    slot_np = np.full(nWin, -1, dtype=np.int32)
    slot_np[alive_arr] = np.arange(alive_arr.size, dtype=np.int32)

    # Precompute active-token -> (alive_slot * N + local_tok) mapping for sparse Q/gate/proj.
    oy = idx_np // W
    ox = idx_np - oy * W
    ry = (oy - sh) % Hp if sh else oy
    rx = (ox - sw) % Wp if sw else ox
    wid_act = (ry // w) * nW + (rx // w)
    tok_act = (ry % w) * w + (rx % w)
    act_slot_tok_spec = packer.add((slot_np[wid_act] * N + tok_act).astype(np.int32))

    # Optional 7x7 depthwise source maps for qkv_dw blocks (pre[6], fin[1]).
    dw7_specs = None
    if build_dw7 and alive_arr.size > 0:
        sy = (np.arange(Hp)[:, None] + sh) % Hp
        sx = (np.arange(Wp)[None, :] + sw) % Wp
        is_real = (sy < H) & (sx < W)
        real_flat = (sy * W + sx)

        q_need = _dilate_reflect_bool(pad_a, 3) & is_real
        q_src_idx = real_flat[q_need].astype(np.int32)
        q_src_map = np.full((Hp, Wp), -1, dtype=np.int32)
        q_src_map[q_need] = np.arange(q_src_idx.size, dtype=np.int32)

        alive_win_grid = np.zeros((nH, nW), dtype=np.bool_)
        alive_win_grid[alive_arr // nW, alive_arr % nW] = True
        alive_rolled = np.repeat(np.repeat(alive_win_grid, w, axis=0), w, axis=1)
        kv_need = _dilate_reflect_bool(alive_rolled, 3) & is_real
        kv_src_idx = real_flat[kv_need].astype(np.int32)
        kv_src_map = np.full((Hp, Wp), -1, dtype=np.int32)
        kv_src_map[kv_need] = np.arange(kv_src_idx.size, dtype=np.int32)

        dw7_specs = {
            "act_ryx": packer.add((ry * Wp + rx).astype(np.int32)),
            "q_src_idx": packer.add(q_src_idx),
            "q_src_map": packer.add(q_src_map.reshape(-1)),
            "kv_src_idx": packer.add(kv_src_idx),
            "kv_src_map": packer.add(kv_src_map.reshape(-1)),
        }

    # Bucket interior full windows by active query count into {64, 128, 256}.
    q_buckets_raw: dict[int, list[tuple[int, np.ndarray | None]]] = defaultdict(list)
    for wid in full_idx:
        slot = int(slot_np[wid])
        if slot < 0:
            continue
        m = int(win_counts[wid])
        if m == 0:
            continue
        if m <= 64:
            q_len = 64
        elif m <= 128:
            q_len = 128
        else:
            q_len = N
        if q_len < N:
            row = win_a[wid]
            act_toks = np.flatnonzero(row).astype(np.int32)
            inact_idx = int(np.argmin(row))
            buf = np.full(q_len, inact_idx, dtype=np.int32)
            buf[:m] = act_toks
            q_buckets_raw[q_len].append((slot, buf))
        else:
            q_buckets_raw[N].append((slot, None))

    q_bucket_specs = []
    for q_len in sorted(q_buckets_raw.keys()):
        items = q_buckets_raw[q_len]
        w_spec = packer.add(np.asarray([s for s, _ in items], dtype=np.int32))
        if q_len == N:
            t_spec = packer.add(np.empty(0, dtype=np.int32))
        else:
            t_spec = packer.add(np.stack([toks for _, toks in items], axis=0))
        q_bucket_specs.append((len(items), q_len, w_spec, t_spec))

    # For border/shifted regions, only run sub-regions that contain >=1 active token!
    border_by_len: dict[int, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
    for tok_t, win_t in groups:
        tok_arr = np.asarray(tok_t, dtype=np.intp)
        for wid in win_t:
            slot = int(slot_np[wid])
            if slot < 0:
                continue
            if win_a[wid, tok_arr].any():
                border_by_len[len(tok_t)].append((slot, tok_t))

    border_specs = []
    border_k_specs = [] if build_kv2 else None
    wh = w // 2
    for tc in sorted(border_by_len.keys()):
        items = border_by_len[tc]
        w_spec = packer.add(np.asarray([s for s, _ in items], dtype=np.int32))
        t_arr = np.asarray([tok for _, tok in items], dtype=np.int32)
        t_spec = packer.add(t_arr)
        border_specs.append((len(items), tc, w_spec, t_spec))
        if build_kv2 and w % 2 == 0 and H % 2 == 0 and W % 2 == 0 and sh % 2 == 0 and sw % 2 == 0:
            # Map each border sub-region's 2x2-aligned tokens to pooled 8x8 indices.
            k_rows = []
            for _, tok in items:
                ta = np.asarray(tok, dtype=np.int32)
                ky = (ta // w) >> 1
                kx = (ta % w) >> 1
                k_rows.append(np.unique(ky * wh + kx).astype(np.int32))
            tk_c = int(k_rows[0].size)
            tk_spec = packer.add(np.stack(k_rows, axis=0))
            border_k_specs.append((tk_c, tk_spec))

    return {
        "alive_ids": packer.add(alive_arr),
        "n_alive": int(alive_arr.size),
        "nWin": nWin,
        "win_slot": packer.add(slot_np),
        "act_slot_tok": act_slot_tok_spec,
        "q_buckets": tuple(q_bucket_specs),
        "border_groups": tuple(border_specs),
        "border_k_groups": tuple(border_k_specs) if border_k_specs is not None else None,
        "kv_pool2": bool(build_kv2 and w % 2 == 0 and H % 2 == 0 and W % 2 == 0 and sh % 2 == 0 and sw % 2 == 0),
        "dw7": dw7_specs,
        "Hp": Hp,
        "Wp": Wp,
    }


def _resolve_alive_window_plan(
    specs: dict, resolve, idx_i32_dev: torch.Tensor,
) -> dict:
    alive_ids = resolve(specs["alive_ids"])
    out = {
        "alive_ids": alive_ids,
        "alive_ids_l": alive_ids.long(),
        "n_alive": specs["n_alive"],
        "nWin": specs["nWin"],
        "win_slot": resolve(specs["win_slot"]),
        "idx_i32": idx_i32_dev,
        "act_slot_tok": resolve(specs["act_slot_tok"]),
        "q_buckets": tuple(
            (n_it, q_len, resolve(w_sp), resolve(t_sp))
            for n_it, q_len, w_sp, t_sp in specs["q_buckets"]
        ),
        "border_groups": tuple(
            (n_it, tc, resolve(w_sp), resolve(t_sp))
            for n_it, tc, w_sp, t_sp in specs["border_groups"]
        ),
        "kv_pool2": bool(specs.get("kv_pool2", False)),
        "Hp": specs["Hp"],
        "Wp": specs["Wp"],
    }
    if specs.get("border_k_groups") is not None:
        out["border_k_groups"] = tuple(
            (tk_c, resolve(tk_sp)) for tk_c, tk_sp in specs["border_k_groups"]
        )
    dw7 = specs.get("dw7")
    if dw7 is not None:
        out["act_ryx"] = resolve(dw7["act_ryx"])
        out["q_src_idx"] = resolve(dw7["q_src_idx"])
        out["q_src_map"] = resolve(dw7["q_src_map"])
        out["kv_src_idx"] = resolve(dw7["kv_src_idx"])
        out["kv_src_map"] = resolve(dw7["kv_src_map"])
    return out


def _build_alive_window_plan(
    active_hw_np: np.ndarray, H: int, W: int, w: int, sh: int, sw: int,
    idx_np: np.ndarray, idx_i32_dev: torch.Tensor, device: torch.device,
    *, build_dw7: bool = False, build_kv2: bool = False,
) -> dict:
    packer = _Int32Packer()
    specs = _build_alive_window_plan_specs(
        active_hw_np, H, W, w, sh, sw, idx_np, packer,
        build_dw7=build_dw7, build_kv2=build_kv2)
    resolve = packer.upload(device)
    return _resolve_alive_window_plan(specs, resolve, idx_i32_dev)


def _project_patches_sparse(
    tokens: torch.Tensor, conv: nn.ConvTranspose2d,
    idx_i32: torch.Tensor, tok_map: torch.Tensor,
) -> torch.Tensor | None:
    if (tokens.device.type != "mps" or tokens.dtype != torch.float16
            or tokens.shape[0] != 1 or conv.weight.dtype != torch.float16):
        return None
    from .mps_kernels import depatch_sparse_overlap_add_fp16, gather_rows_fp16
    _, rows, cols, c = tokens.shape
    t_act = gather_rows_fp16(tokens[0].reshape(rows * cols, c), idx_i32)
    if t_act is None:
        return None
    patches = t_act @ conv.weight.flatten(1)
    out = tokens.new_empty((1, 4, rows * 16, cols * 16), dtype=torch.float16)
    if not depatch_sparse_overlap_add_fp16(
        patches, tok_map, conv.bias.half(), out[0], rows, cols,
    ):
        return None
    return out


def _project_patches(tokens: torch.Tensor, conv: nn.ConvTranspose2d,
                     max_tokens: int = 4096) -> torch.Tensor:
    """Apply the overlapping Stage 2 output head to NHWC tokens, one frame at a time."""
    batch, rows, cols, _ = tokens.shape
    height, width = rows * 16, cols * 16
    out_dtype = torch.float16 if tokens.dtype == torch.float16 else torch.bfloat16
    if (out_dtype == torch.float16 and tokens.device.type == "mps"
            and conv.weight.dtype == torch.float16 and not torch.is_grad_enabled()):
        from .mps_kernels import depatch_overlap_add_fp16
        # FP16 patch buffers are half the size of FP32, so 8,640 tokens (~70 MiB)
        # covers 720p and 1080p in a single pass with zero canvas allocation.
        band_rows = max(1, max(max_tokens, 8640) // cols)
        weight_h = conv.weight.flatten(1)
        bias_h = conv.bias.half()
        result = tokens.new_empty((batch, 4, height, width), dtype=torch.float16)
        ok = True
        for index, frame in enumerate(tokens):
            for r0 in range(0, rows, band_rows):
                r1 = min(r0 + band_rows, rows)
                b_lo = max(0, r0 - 1)
                b_hi = min(rows, r1 + 1)
                patches = frame[b_lo:b_hi] @ weight_h
                y0 = r0 * 16
                y_cnt = (r1 - r0) * 16
                if not depatch_overlap_add_fp16(
                    patches, bias_h, result[index],
                    b_lo, b_hi - b_lo, y0, y_cnt, rows, cols,
                ):
                    ok = False
                    break
                del patches
            if not ok:
                break
        if ok:
            return result
    # Each token writes four 16x16 quadrants. Limit the FP32 projection to
    # about 64 MiB per band, independently of frame height and batch size.
    band_rows = max(1, max_tokens // cols)
    weight = conv.weight.flatten(1).float()
    bias = conv.bias.to(out_dtype)[:, None, None]
    result = tokens.new_empty((batch, 4, height, width), dtype=out_dtype)
    for index, frame in enumerate(tokens):
        canvas = frame.new_zeros((4, height + 16, width + 16), dtype=torch.float32)
        for start in range(0, rows, band_rows):
            band = frame[start:start + band_rows]
            h = band.shape[0]
            patches = (band.float() if out_dtype == torch.float16 else band.bfloat16().float()) @ weight
            patches = patches.view(h, cols, 4, 2, 16, 2, 16)
            for dy in range(2):
                for dx in range(2):
                    tile = patches[:, :, :, dy, :, dx, :].permute(2, 0, 3, 1, 4)
                    y, x = (start + dy) * 16, dx * 16
                    canvas[:, y:y + h * 16, x:x + width].add_(tile.reshape(4, h * 16, width))
            del patches, tile
        # MPS rounds the convolution output to the low-precision dtype before adding bias.
        result[index] = canvas[:, 8:-8, 8:-8].to(out_dtype) + bias
        del canvas
    return result


class Stage2(nn.Module):
    def __init__(
        self,
        d: int = 1280,
        d_baton: int = 512,
        num_heads: int = 16,       # 1280 / 16 = 80 (head_dim)
        num_blocks: int = 10,
        num_final_blocks: int = 2,
        window_size: int = 16,
        mlp_mult: float = 2.5,
        # Per-block gradient checkpointing during training — each Swin-2D
        # block individually wrapped so only one block's activations are
        # resident at a time during backward.
        gradient_checkpoint: bool = False,
        # Overlap patchify/depatchify (see blocks.PatchifyConv / Depatchify).
        # overlap_patchify is a legacy bool alias (True → mult=3).
        # overlap_mult: 1 (no overlap) | 2 (half) | 3 (full, 3×3 neighborhood).
        overlap_patchify: bool = False,
        overlap_mult: int = 2,
        depatch_fourier_features: int = 0,
        depatch_fourier_kernel: int = 3,
        # MAE-style pretraining hooks. Disabled in the normal inference path.
        enable_mae_mask_tokens: bool = False,
        # Optional depthwise local mixer inserted after attention and before
        # MLP in every stage-2 Swin/CSwin block. kernel=0 disables.
        local_mix_kernel: int = 0,
        local_mix_init_std: float | None = None,
        mlp_dw_kernel: int = 0,
        qkv_dw_kernel: int = 0,
        qkv_dw_fraction: float = 1.0,
        refine4_blocks: int = 0,
        refine4_width: int = 96,
        refine4_token_channels: int = 48,
        refine4_kernel: int = 7,
        refine4_expansion: float = 2.0,
        # RoPE augmentations (DINOv3-style) — see rope.py.
        rope_shift_coords: float = None,
        rope_jitter_coords: float = None,
        rope_rescale_coords: float = None,
        rope_base: float = 100.0,
    ):
        super().__init__()
        assert num_blocks >= 2, (
            f"num_blocks={num_blocks} too few — need ≥2 so the zero-init "
            f"pixel-skip can fire at least one block before the end.")
        assert 1 <= num_final_blocks < num_blocks, (
            f"num_final_blocks={num_final_blocks} must be in [1, num_blocks-1]; "
            f"num_blocks={num_blocks}")
        assert 0 < d_baton < d, (
            f"d_baton={d_baton} must be in (0, d={d}) exclusive")
        self.d = d
        self.d_baton = d_baton
        self.d_rgb = d - d_baton
        self.num_blocks = num_blocks
        self.num_final_blocks = num_final_blocks
        self.num_pre_blocks = num_blocks - num_final_blocks
        self.window_size = window_size
        self.gradient_checkpoint = gradient_checkpoint
        self.enable_mae_mask_tokens = bool(enable_mae_mask_tokens)
        self.use_patch_2 = not self.enable_mae_mask_tokens
        self.fast_reconstruction = False
        self.mps_sparse_enabled = False
        self.refine4_enabled = int(refine4_blocks) > 0
        qkv_plan = _stage2_qkv_kernels(
            num_blocks,
            qkv_dw_kernel,
            qkv_dw_fraction,
        )
        qkv_pre = qkv_plan[:self.num_pre_blocks]
        qkv_final = qkv_plan[self.num_pre_blocks:]
        self.qkv_dw_active_blocks = sum(1 for k in qkv_plan if k > 0)
        self.qkv_dw_total_blocks = len(qkv_plan)

        # Patchify_1: 3 → d_rgb at /16, concatenated after the baton.
        self.patch_1 = PatchifyConv(3, self.d_rgb, patch=16,
                                    zero_init_first=0,
                                    overlap=overlap_patchify,
                                    overlap_mult=overlap_mult)

        # Patchify_2 (late pixel skip): main-training only. Pretraining
        # omits it so full-RGB reconstruction cannot lean on a second raw-RGB
        # tokenization path. In phase 2, the value branch starts at zero and
        # a live gate reads the already-mixed token stream directly so token
        # magnitude remains available as a precision/confidence signal.
        if self.use_patch_2:
            self.patch_2 = PatchifyConv(3, self.d_rgb, patch=16,
                                        zero_init_all=True,
                                        overlap=overlap_patchify,
                                        overlap_mult=overlap_mult)
            self.patch_2_gate = nn.Linear(d, self.d_rgb, bias=True)
            nn.init.xavier_uniform_(self.patch_2_gate.weight, gain=0.25)
            nn.init.zeros_(self.patch_2_gate.bias)

        # Shared RoPE across Swin blocks.
        head_dim = d // num_heads
        self.rope = RoPE2D(head_dim,
                           base=rope_base,
                           shift_coords=rope_shift_coords,
                           jitter_coords=rope_jitter_coords,
                           rescale_coords=rope_rescale_coords)

        # Block layout:
        #   pre_blocks (8): full-spatial, dense (w/2,w/2), CSwin,
        #                   inserted dense (w/2,0), full-spatial,
        #                   CSwin, dense (0,0), dense (w/2,w/2)
        #   → patchify_2 zero-init RGB skip added here
        #   final_blocks (2): dense (w/2,0), dense (0,w/2)
        assert self.num_pre_blocks in (6, 8), (
            f"num_pre_blocks must be 6 or 8 for the CSwin-in-the-middle pattern; "
            f"got {self.num_pre_blocks} (num_blocks={num_blocks}, "
            f"num_final_blocks={num_final_blocks})")
        assert num_final_blocks == 2, (
            f"num_final_blocks must be 2 for the 2-phase final stack; "
            f"got {num_final_blocks}")
        self.pre_blocks = nn.ModuleList(
            _stage2_pre_blocks(d, num_heads, window_size, mlp_mult, self.rope,
                               num_pre_blocks=self.num_pre_blocks,
                               local_mix_kernel=local_mix_kernel,
                               local_mix_init_std=local_mix_init_std,
                               mlp_dw_kernel=mlp_dw_kernel,
                               qkv_dw_kernel=qkv_pre)
        )
        self.final_blocks = nn.ModuleList(
            _stage2_final_blocks(d, num_heads, window_size, mlp_mult, self.rope,
                                 local_mix_kernel=local_mix_kernel,
                                 local_mix_init_std=local_mix_init_std,
                                 mlp_dw_kernel=mlp_dw_kernel,
                                 qkv_dw_kernel=qkv_final)
        )

        # Depatchify: d → 4 alpha/RGB channels at /1 via PixelShuffle(16).
        # When dims are the production 768d RGB patch basis, FG rows invert
        # patch_1 exactly and alpha/baton rows do not affect output at init.
        self.depatchify = Depatchify(d, out_channels=4, r=16,
                                     zero_init_all=True, bias=True,
                                     overlap=overlap_patchify,
                                     overlap_mult=overlap_mult,
                                     fourier_features=depatch_fourier_features,
                                     fourier_kernel=depatch_fourier_kernel)
        self.rgb_passthrough_init = init_orthogonal_rgb_passthrough_(
            self.patch_1, self.depatchify,
            token_offset=self.d_baton,
            output_rgb_offset=1,
            downsample=1,
        )
        self.refine4 = (
            Stage2Refine4Head(
                d, token_channels=refine4_token_channels,
                width=refine4_width, blocks=int(refine4_blocks),
                kernel_size=refine4_kernel, expansion=refine4_expansion,
                gradient_checkpoint=gradient_checkpoint,
            )
            if self.refine4_enabled else None
        )
        if self.enable_mae_mask_tokens:
            self.mae_rgb_token = nn.Parameter(torch.zeros(self.d_rgb))

    # -----------------------------------------------------------------

    def _apply_mae_rgb_token(
        self,
        x: torch.Tensor,
        mae_mask_16: torch.Tensor | None,
        B: int,
        T: int,
        name: str,
    ) -> torch.Tensor:
        if mae_mask_16 is None:
            return x
        if not self.enable_mae_mask_tokens:
            raise RuntimeError(f"{name} received an MAE mask but MAE tokens are disabled")
        BT, C, H16, W16 = x.shape
        if C != self.d_rgb:
            raise ValueError(f"{name} channel count {C} != d_rgb {self.d_rgb}")
        expected = (B, T, 1, H16, W16)
        if tuple(mae_mask_16.shape) != expected:
            raise ValueError(
                f"{name} mask shape {tuple(mae_mask_16.shape)} != expected {expected}")
        mask = mae_mask_16.reshape(BT, 1, H16, W16).to(device=x.device,
                                                       dtype=torch.bool)
        token = self.mae_rgb_token.to(device=x.device, dtype=x.dtype).view(1, C, 1, 1)
        return torch.where(mask, token, x)

    def forward(
        self,
        rgb: torch.Tensor,     # (B, T, 3, H, W) signed asinh encoded scene-linear RGB
        baton: torch.Tensor,   # (B, T, d_baton, H/16, W/16) from stage 1
        mae_mask_16: 'torch.Tensor | None' = None,  # (B,T,1,H/16,W/16)
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Returns logits (B, T, 4, H, W), or (refined, base) when refine4 is on."""
        B, T, _, H, W = rgb.shape
        assert H % 16 == 0 and W % 16 == 0, (
            f"Stage2: H,W must be /16-aligned; got {(H, W)}")
        assert baton.shape == (B, T, self.d_baton, H // 16, W // 16), (
            f"baton shape mismatch: got {baton.shape}, "
            f"expected {(B, T, self.d_baton, H // 16, W // 16)}")

        BT = B * T
        rgb_flat = rgb.reshape(BT, 3, H, W)
        baton_flat = baton.reshape(BT, self.d_baton, H // 16, W // 16)

        # Build sparse plan before patch_1 so the tiny aux_alpha_minmax16 kernel
        # completes without stalling behind patch_1's unfold+GEMM on MPS.
        sparse_plan = self._build_mps_sparse_plan(baton_flat, H // 16, W // 16)

        # Patchify_1 (RGB → d_rgb at /16), then concatenate after the baton.
        rgb_feat = self.patch_1(rgb_flat)                     # (BT, d_rgb, H/16, W/16)
        rgb_feat = self._apply_mae_rgb_token(
            rgb_feat, mae_mask_16, B, T, "stage2 patch_1")

        feat = torch.cat([baton_flat, rgb_feat], dim=1)       # (BT, d, H/16, W/16)

        # Swin-2D permute to (BT, H/16, W/16, d)
        x = feat.permute(0, 2, 3, 1).contiguous()

        # Per-block gradient checkpointing: only one block's activations
        # are resident at a time during backward when gradient_checkpoint is on.
        def run_block(blk, x_in, sctx=None):
            if self.gradient_checkpoint and self.training and torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(
                    blk, x_in, use_reentrant=False,
                )
            if sctx is not None:
                return blk(x_in, sparse_ctx=sctx)
            return blk(x_in)

        # Pre-patch_2 blocks (num_pre_blocks).
        # Use a wide active mask (halo=4) on the middle paired global refresh
        # (pre[4] FullSpatial + pre[5] CSwin) and keep early Swin (pre[1], pre[3])
        # attention dense so global/window context stays fresh while skipping
        # far background/interior.
        dense_global_blocks = {4, 5} if self.num_pre_blocks == 8 else {2, 3}
        for bi, blk in enumerate(self.pre_blocks):
            sctx = None
            if sparse_plan is not None:
                if bi in dense_global_blocks:
                    wide = sparse_plan.get("wide")
                    if wide is not None:
                        sctx = {
                            "idx": wide["idx_i32"],
                            "idx_l": wide["idx_l"],
                            "mlp_sparse": True,
                            "attn_sparse": True,
                            "win_plans": None,
                            "cswin_plan": wide.get("cswin_plan") if bi == 5 else None,
                        }
                else:
                    sctx = {
                        "idx": sparse_plan["idx_i32"],
                        "idx_l": sparse_plan["idx_l"],
                        "mlp_sparse": True,
                        "attn_sparse": (bi == 0 or bi >= 6),
                        "win_plans": sparse_plan["win_plans"] if bi >= 6 else None,
                    }
            x = run_block(blk, x, sctx)

        if self.use_patch_2:
            # Late pixel skip: zero-init patchify_2 of raw RGB, modulated by
            # a full-rank gate over the mixed token stream.
            done_sparse_p2 = False
            if (sparse_plan is not None and self.patch_2.conv.kernel_size == (32, 32)
                    and self.patch_2.conv.stride == (16, 16)
                    and self.patch_2.conv.padding == (8, 8)
                    and self.patch_2.conv.groups == 1):
                from .mps_kernels import (
                    gather_rows_fp16,
                    im2col_32x32_s16_p8_sparse_fp16,
                    scatter_add_rows_fp16,
                )
                idx_i32 = sparse_plan["idx_i32"]
                x_flat = x.reshape(-1, self.d)
                cols_act = im2col_32x32_s16_p8_sparse_fp16(rgb_flat, idx_i32)
                x_act = gather_rows_fp16(x_flat, idx_i32) if cols_act is not None else None
                if cols_act is not None and x_act is not None:
                    p2_act = F.linear(
                        cols_act, self.patch_2.conv.weight.flatten(1), self.patch_2.conv.bias)
                    gate_act = F.silu(self.patch_2_gate(x_act))
                    delta_act = F.pad(p2_act * gate_act, (self.d_baton, 0))
                    if scatter_add_rows_fp16(delta_act, idx_i32, x_flat):
                        done_sparse_p2 = True
            if not done_sparse_p2:
                gate = F.silu(self.patch_2_gate(x))                # (BT, H/16, W/16, d_rgb)
                patch2 = self.patch_2(rgb_flat)                    # (BT, d_rgb, H/16, W/16)
                patch2 = patch2.permute(0, 2, 3, 1).contiguous() * gate
                x = x + F.pad(patch2, (self.d_baton, 0))

        # Post-patch_2 final blocks (num_final_blocks) — purely local Swin.
        final_sctx = (
            {
                "idx": sparse_plan["idx_i32"],
                "idx_l": sparse_plan["idx_l"],
                "mlp_sparse": True,
                "attn_sparse": True,
                "win_plans": sparse_plan["win_plans"],
            }
            if sparse_plan is not None else None
        )
        for blk in self.final_blocks:
            x = run_block(blk, x, final_sctx)

        # Depatchify to /1.
        use_fast_recon = (
            self.fast_reconstruction and x.device.type == "mps"
            and not self.training and not torch.is_grad_enabled()
            and (
                (x.dtype == torch.float16 and not torch.is_autocast_enabled("mps"))
                or (torch.is_autocast_enabled("mps") and torch.get_autocast_dtype("mps") == torch.bfloat16)
            )
        )
        if use_fast_recon:
            with torch.autocast("mps", enabled=False):
                out_raw = None
                if sparse_plan is not None:
                    out_raw = _project_patches_sparse(
                        x, self.depatchify.deconv,
                        sparse_plan["idx_i32"], sparse_plan["tok_map"],
                    )
                if out_raw is None:
                    out_raw = _project_patches(x, self.depatchify.deconv)
            feat_ch_first = x.permute(0, 3, 1, 2).contiguous() if self.refine4 is not None else None
        else:
            feat_ch_first = x.permute(0, 3, 1, 2).contiguous()     # (BT, d, H/16, W/16)
            out_raw = self.depatchify(feat_ch_first)
        if sparse_plan is not None:
            out_raw = self._apply_sparse_replacements(out_raw, rgb_flat, sparse_plan)
        if self.refine4 is not None:
            refined = out_raw + self.refine4(rgb_flat, feat_ch_first)
            return refined.reshape(B, T, 4, H, W), out_raw.reshape(B, T, 4, H, W)
        return out_raw.reshape(B, T, 4, H, W)

    def _build_mps_sparse_plan(
        self, baton_flat: torch.Tensor, h16: int, w16: int,
    ) -> dict | None:
        w0 = getattr(self, "_aux_alpha_w0", None)
        b0 = getattr(self, "_aux_alpha_b0", None)
        if (not self.mps_sparse_enabled or w0 is None or b0 is None
                or not self.fast_reconstruction
                or self.training or torch.is_grad_enabled()
                or self.refine4 is not None or baton_flat.device.type != "mps"
                or baton_flat.dtype != torch.float16 or baton_flat.shape[0] != 1
                or h16 * w16 < 2048
                or os.environ.get("CORRIDORKEY_MPS_SPARSE_STAGE2", "1") == "0"):
            return None
        from .mps_kernels import aux_alpha_minmax16_fp16
        dev = baton_flat.device
        b_nhwc = baton_flat[0].permute(1, 2, 0).contiguous().reshape(h16 * w16, self.d_baton)
        patches = b_nhwc @ w0
        mm = aux_alpha_minmax16_fp16(patches, float(b0.item()), h16, w16)
        if mm is None:
            return None
        a_max16, a_min16 = mm
        a_max_cpu = a_max16.cpu().unsqueeze(0).unsqueeze(0)
        a_min_cpu = a_min16.cpu().unsqueeze(0).unsqueeze(0)
        bg_th = float(os.environ.get("CORRIDORKEY_MPS_SPARSE_BG_THRESH", "0.005"))
        fg_th = float(os.environ.get("CORRIDORKEY_MPS_SPARSE_FG_THRESH", "0.995"))
        halo = int(os.environ.get("CORRIDORKEY_MPS_SPARSE_HALO", "1"))
        bg_p = (a_max_cpu < bg_th).float()
        fg_p = (a_min_cpu > fg_th).float() if fg_th <= 1.0 else torch.zeros_like(bg_p)
        safe_bg_rep = _erode_2d(bg_p, 1)
        safe_fg_rep = _erode_2d(fg_p, 1) if fg_th <= 1.0 else torch.zeros_like(bg_p)
        keep16 = (1.0 - safe_bg_rep) * (1.0 - safe_fg_rep)
        active16 = _dilate_2d(keep16, max(1, halo))
        act_2d_np = (active16[0, 0].numpy() > 0.5)
        idx_np = np.flatnonzero(act_2d_np.reshape(-1)).astype(np.int64)
        n_act = int(idx_np.size)
        n_tot = h16 * w16
        if n_act == 0 or n_act >= int(n_tot * 0.85):
            return None
        packer = _Int32Packer()
        idx_spec = packer.add(idx_np.astype(np.int32))
        tok_map_np = np.full(n_tot, -1, dtype=np.int32)
        tok_map_np[idx_np] = np.arange(n_act, dtype=np.int32)
        tok_map_spec = packer.add(tok_map_np)

        bg_np = safe_bg_rep[0, 0].numpy() > 0.5
        fg_np = safe_fg_rep[0, 0].numpy() > 0.5
        has_bg_rep = bool(bg_np.any())
        has_fg_rep = bool(fg_np.any())
        rep_flags_np = np.zeros((h16, w16), dtype=np.int32)
        if has_bg_rep:
            rep_flags_np[bg_np] = 1
        if has_fg_rep:
            rep_flags_np[fg_np] = 2
        rep_flags_spec = packer.add(rep_flags_np.reshape(-1))

        w = self.window_size
        hw = w // 2
        # Build 7x7 depthwise source maps only for shifts that use qkv_dw in sparse blocks
        # (pre[6] has (0,0) and fin[1] has (0,hw) in the 10-block layout).
        dw7_shifts = {
            blk.shift for blk in (list(self.pre_blocks[6:]) + list(self.final_blocks))
            if hasattr(blk, "shift") and getattr(blk.attn, "qkv_dw", None) is not None
        }
        # Enable 2x2-pooled KV only on pre[7] (shift (hw, hw), right before patch_2
        # re-injects full-resolution RGB); keep final_blocks at full 1x1 KV.
        p7_kv2_shift = (
            self.pre_blocks[7].shift
            if (self.num_pre_blocks == 8
                and os.environ.get("CORRIDORKEY_MPS_SWIN_P7_KV2", "1") != "0"
                and hasattr(self.pre_blocks[7], "shift")
                and getattr(self.pre_blocks[7].attn, "qkv_dw", None) is None)
            else None
        )
        win_plan_specs = {
            sh: _build_alive_window_plan_specs(
                act_2d_np, h16, w16, w, sh[0], sh[1], idx_np, packer,
                build_dw7=(sh in dw7_shifts), build_kv2=(sh == p7_kv2_shift))
            for sh in ((0, 0), (hw, hw), (hw, 0), (0, hw))
        }
        wide_halo = int(os.environ.get("CORRIDORKEY_MPS_SPARSE_WIDE_HALO", "3"))
        wide_idx_spec = None
        wide_cswin_specs = None
        if wide_halo > 0:
            wide16 = _dilate_2d(keep16, wide_halo)
            wide_np = (wide16[0, 0].numpy() > 0.5)
            w_idx_np = np.flatnonzero(wide_np.reshape(-1)).astype(np.int32)
            if 0 < int(w_idx_np.size) < int(n_tot * 0.85):
                wide_idx_spec = packer.add(w_idx_np)
                col_any = wide_np.any(axis=0)
                row_any = wide_np.any(axis=1)
                alive_cols = np.flatnonzero(col_any).astype(np.int32)
                alive_rows = np.flatnonzero(row_any).astype(np.int32)
                col_slot = np.full(w16, -1, dtype=np.int32)
                col_slot[alive_cols] = np.arange(alive_cols.size, dtype=np.int32)
                row_slot = np.full(h16, -1, dtype=np.int32)
                row_slot[alive_rows] = np.arange(alive_rows.size, dtype=np.int32)
                kv_need = col_any[None, :] | row_any[:, None]
                kv_idx = np.flatnonzero(kv_need.reshape(-1)).astype(np.int32)
                kv_map = np.full(n_tot, -1, dtype=np.int32)
                kv_map[kv_idx] = np.arange(kv_idx.size, dtype=np.int32)
                wide_cswin_specs = {
                    "alive_cols": packer.add(alive_cols),
                    "alive_rows": packer.add(alive_rows),
                    "col_slot": packer.add(col_slot),
                    "row_slot": packer.add(row_slot),
                    "kv_idx": packer.add(kv_idx),
                    "kv_map": packer.add(kv_map),
                    "n_ac": int(alive_cols.size),
                    "n_ar": int(alive_rows.size),
                }

        resolve = packer.upload(dev)
        idx_i32 = resolve(idx_spec)
        idx_l = idx_i32.long()
        tok_map = resolve(tok_map_spec)
        rep_flags = resolve(rep_flags_spec)
        win_plans = {
            sh: _resolve_alive_window_plan(sp, resolve, idx_i32)
            for sh, sp in win_plan_specs.items()
        }
        wide_plan = None
        if wide_idx_spec is not None:
            w_idx_i32 = resolve(wide_idx_spec)
            cs_plan = None
            if wide_cswin_specs is not None:
                cs_plan = {
                    "idx_i32": w_idx_i32,
                    "alive_cols": resolve(wide_cswin_specs["alive_cols"]),
                    "alive_rows": resolve(wide_cswin_specs["alive_rows"]),
                    "col_slot": resolve(wide_cswin_specs["col_slot"]),
                    "row_slot": resolve(wide_cswin_specs["row_slot"]),
                    "kv_idx": resolve(wide_cswin_specs["kv_idx"]),
                    "kv_map": resolve(wide_cswin_specs["kv_map"]),
                    "n_ac": wide_cswin_specs["n_ac"],
                    "n_ar": wide_cswin_specs["n_ar"],
                }
            wide_plan = {
                "idx_i32": w_idx_i32,
                "idx_l": w_idx_i32.long(),
                "cswin_plan": cs_plan,
            }
        return {
            "idx_i32": idx_i32,
            "idx_l": idx_l,
            "tok_map": tok_map,
            "rep_flags": rep_flags,
            "win_plans": win_plans,
            "wide": wide_plan,
            "safe_bg_rep": safe_bg_rep,
            "safe_fg_rep": safe_fg_rep,
            "has_fg_rep": has_fg_rep,
            "has_bg_rep": has_bg_rep,
        }

    @staticmethod
    def _apply_sparse_replacements(
        out_raw: torch.Tensor, rgb_flat: torch.Tensor, plan: dict,
    ) -> torch.Tensor:
        if not plan["has_bg_rep"] and not plan["has_fg_rep"]:
            return out_raw
        rep_flags = plan.get("rep_flags")
        if rep_flags is not None and out_raw.device.type == "mps":
            from .mps_kernels import apply_sparse_replacements_fp16
            if apply_sparse_replacements_fp16(out_raw, rgb_flat, rep_flags):
                return out_raw
        H, W = out_raw.shape[-2], out_raw.shape[-1]
        dev = out_raw.device
        if plan["has_bg_rep"]:
            bg_px = F.interpolate(
                plan["safe_bg_rep"].to(dev), size=(H, W), mode="nearest").bool()
            out_raw[:, 0:1] = torch.where(bg_px, torch.zeros_like(out_raw[:, 0:1]), out_raw[:, 0:1])
            out_raw[:, 1:4] = torch.where(bg_px, rgb_flat, out_raw[:, 1:4])
        if plan["has_fg_rep"]:
            fg_px = F.interpolate(
                plan["safe_fg_rep"].to(dev), size=(H, W), mode="nearest").bool()
            out_raw[:, 0:1] = torch.where(fg_px, torch.ones_like(out_raw[:, 0:1]), out_raw[:, 0:1])
            out_raw[:, 1:4] = torch.where(fg_px, rgb_flat, out_raw[:, 1:4])
        return out_raw
