"""Custom Metal kernels compiled on demand via torch.mps.compile_shader.

These kernels require no Xcode installation and use Apple's built-in Metal
compiler when running on PyTorch MPS. Every helper returns None when the input
cannot take the fast path so callers fall back to standard PyTorch ops.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import os

import torch

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// One 32-thread SIMD group per row. PyTorch's F.rms_norm is ~12-15x slower on
// MPS when reducing many short rows such as Q/K head dims (64, 80, 96).
template <typename T>
kernel void rms_norm_simd(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    uint base = row * D;
    for (uint i = tid; i < D; i += tg_size) {
        float v = float(x[base + i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    float inv_rms = rsqrt(sum / float(D) + eps);
    for (uint i = tid; i < D; i += tg_size) {
        out[base + i] = T(float(x[base + i]) * inv_rms) * w[i];
    }
}

// Multi-SIMD-group RMSNorm (256 threads = 8 SIMD groups) for hidden dims > 256.
template <typename T>
kernel void rms_norm_multi(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[8];
    float sum = 0.0f;
    uint base = row * D;
    for (uint i = tid; i < D; i += tg_size) {
        float v = float(x[base + i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) {
        partial[simd_id] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint n_sg = tg_size / 32;
        float v = (simd_lane < n_sg) ? partial[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            partial[0] = rsqrt(total / float(D) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];
    for (uint i = tid; i < D; i += tg_size) {
        out[base + i] = T(float(x[base + i]) * inv_rms) * w[i];
    }
}

// Interleaved rotary embedding matching PyTorch's intermediate rounding.
template <typename T>
kernel void rope_fwd(
    device const T* x [[buffer(0)]],
    device const T* cos_t [[buffer(1)]],
    device const T* sin_t [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& half_D [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    uint bh = gid.z;
    if (d >= half_D || n >= N) return;
    uint idx = (bh * N + n) * half_D * 2 + d * 2;
    uint ci = n * half_D + d;
    float x1 = float(x[idx]);
    float x2 = float(x[idx + 1]);
    float c = float(cos_t[ci]);
    float s = float(sin_t[ci]);
    out[idx]     = T(float(T(x1 * c)) - float(T(x2 * s)));
    out[idx + 1] = T(float(T(x1 * s)) + float(T(x2 * c)));
}

// Fused SiLU(gate) * up for concatenated [gate | up] SwiGLU projections.
template <typename T>
kernel void silu_mul_split(
    device const T* gu [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant uint& D [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint r = gid.y;
    if (d >= D) return;
    float g = float(gu[r * 2 * D + d]);
    float u = float(gu[r * 2 * D + D + d]);
    out[r * D + d] = T((g / (1.0f + fast::exp(-g))) * u);
}

// Batched gather from (W_all, H, N, D) -> (G, H, Tc, D) using per-group
// window indices (G,) and token indices (G, Tc).
template <typename T>
kernel void gather_wt_batched(
    device const T* src [[buffer(0)]],
    device const int* win_ids [[buffer(1)]],
    device const int* tok_ids [[buffer(2)]],
    device T* dst [[buffer(3)]],
    constant uint& H [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& G [[buffer(7)]],
    constant uint& Tc [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint gh = gid.z;
    if (d >= D || t >= Tc || gh >= G * H) return;
    uint g = gh / H;
    uint h = gh % H;
    uint sw = uint(win_ids[g]);
    uint st = uint(tok_ids[g * Tc + t]);
    dst[(gh * Tc + t) * D + d] = src[((sw * H + h) * N + st) * D + d];
}

// Inverse of gather_wt_batched: (G, H, Tc, D) -> (W_all, H, N, D).
template <typename T>
kernel void scatter_wt_batched(
    device const T* src [[buffer(0)]],
    device const int* win_ids [[buffer(1)]],
    device const int* tok_ids [[buffer(2)]],
    device T* dst [[buffer(3)]],
    constant uint& H [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& G [[buffer(7)]],
    constant uint& Tc [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint gh = gid.z;
    if (d >= D || t >= Tc || gh >= G * H) return;
    uint g = gh / H;
    uint h = gh % H;
    uint dw = uint(win_ids[g]);
    uint dt = uint(tok_ids[g * Tc + t]);
    dst[((dw * H + h) * N + dt) * D + d] = src[(gh * Tc + t) * D + d];
}

// Fused reflect/replicate-padded 7x7 paired depthwise conv + SiLU + gamma in NHWC.
template <typename T>
kernel void dw_swiglu_7x7(
    device const T* x [[buffer(0)]],
    device const T* wv [[buffer(1)]],
    device const T* wg [[buffer(2)]],
    device const T* bv [[buffer(3)]],
    device const T* bg [[buffer(4)]],
    device const T* gamma [[buffer(5)]],
    device T* out [[buffer(6)]],
    constant int& B [[buffer(7)]],
    constant int& H [[buffer(8)]],
    constant int& W [[buffer(9)]],
    constant int& C [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int ox = int(gid.y);
    int oy = int(gid.z) % H;
    int b = int(gid.z) / H;
    if (c >= C || ox >= W || b >= B) return;
    float acc_v = float(bv[c]);
    float acc_g = float(bg[c]);
    bool reflect = (H > 3 && W > 3);
    int wi = c;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= H) iy = reflect ? (2 * H - 2 - iy) : (H - 1);
        int row_off = (b * H + iy) * W;
        for (int kx = -3; kx <= 3; ++kx) {
            int ix = ox + kx;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= W) ix = reflect ? (2 * W - 2 - ix) : (W - 1);
            float xv = float(x[(row_off + ix) * C + c]);
            acc_v = fma(xv, float(wv[wi]), acc_v);
            acc_g = fma(xv, float(wg[wi]), acc_g);
            wi += C;
        }
    }
    float gv = float(T(acc_g));
    float silu_g = gv / (1.0f + fast::exp(-gv));
    out[((b * H + oy) * W + ox) * C + c] = T(float(T(acc_v)) * silu_g * float(gamma[c]));
}

// Fused reflect/replicate-padded 7x7 depthwise conv in NHWC.
template <typename T>
kernel void dw_conv_7x7_nhwc(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device const T* b [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant int& B [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& W [[buffer(6)]],
    constant int& C [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x);
    int ox = int(gid.y);
    int oy = int(gid.z) % H;
    int bi = int(gid.z) / H;
    if (c >= C || ox >= W || bi >= B) return;
    float acc = float(b[c]);
    bool reflect = (H > 3 && W > 3);
    int wi = c;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= H) iy = reflect ? (2 * H - 2 - iy) : (H - 1);
        int row_off = (bi * H + iy) * W;
        for (int kx = -3; kx <= 3; ++kx) {
            int ix = ox + kx;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= W) ix = reflect ? (2 * W - 2 - ix) : (W - 1);
            acc = fma(float(x[(row_off + ix) * C + c]), float(w[wi]), acc);
            wi += C;
        }
    }
    out[((bi * H + oy) * W + ox) * C + c] = T(acc);
}

// Batched full-window gather from (W_all, H, N, D) -> (G, H, N, D).
// Avoids PyTorch MPS's slow index_select / index_copy_ on large 4D tensors.
template <typename T>
kernel void gather_win(
    device const T* src [[buffer(0)]],
    device const int* win_ids [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& G [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint gh = gid.z;
    if (d >= D || t >= N || gh >= G * H) return;
    uint g = gh / H;
    uint h = gh % H;
    uint sw = uint(win_ids[g]);
    dst[(gh * N + t) * D + d] = src[((sw * H + h) * N + t) * D + d];
}

// Inverse of gather_win: (G, H, N, D) -> (W_all, H, N, D).
template <typename T>
kernel void scatter_win(
    device const T* src [[buffer(0)]],
    device const int* win_ids [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& G [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint gh = gid.z;
    if (d >= D || t >= N || gh >= G * H) return;
    uint g = gh / H;
    uint h = gh % H;
    uint dw = uint(win_ids[g]);
    dst[((dw * H + h) * N + t) * D + d] = src[(gh * N + t) * D + d];
}

// Split fused QKV (B, N, 3*H*D) -> three zero-offset contiguous (B, H, N, D) tensors.
template <typename T>
kernel void split_qkv(
    device const T* src [[buffer(0)]],
    device T* q [[buffer(1)]],
    device T* k [[buffer(2)]],
    device T* v [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& BH [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    uint bh = gid.z;
    if (d >= D || n >= N || bh >= BH) return;
    uint b = bh / H;
    uint h = bh % H;
    uint C = H * D;
    uint in_base = (b * N + n) * 3 * C + h * D + d;
    uint out_idx = (bh * N + n) * D + d;
    q[out_idx] = src[in_base];
    k[out_idx] = src[in_base + C];
    v[out_idx] = src[in_base + 2 * C];
}

// Fused zero-pad (H,W)->(Hp,Wp), cyclic shift (-sh,-sw), and 2D window partition.
// Input: (B, H, W, C). Output: (B * nH * nW, w*w, C).
template <typename T>
kernel void pad_roll_window_partition_2d(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant uint& B [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& Hp [[buffer(5)]],
    constant uint& Wp [[buffer(6)]],
    constant uint& C [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint tok = gid.y;
    uint win_id = gid.z;
    uint nH = Hp / w;
    uint nW = Wp / w;
    uint nWin = nH * nW;
    if (c >= C || tok >= w * w || win_id >= B * nWin) return;
    uint b = win_id / nWin;
    uint rem = win_id % nWin;
    uint ih = rem / nW;
    uint iw = rem % nW;
    uint ry = ih * w + (tok / w);
    uint rx = iw * w + (tok % w);
    uint sy = ry + sh;
    if (sy >= Hp) sy -= Hp;
    uint sx = rx + sw;
    if (sx >= Wp) sx -= Wp;
    T val = T(0);
    if (sy < H && sx < W) {
        val = src[((b * H + sy) * W + sx) * C + c];
    }
    dst[(win_id * (w * w) + tok) * C + c] = val;
}

// Fused zero-pad, 2D window partition, and QKV split for qkv_dw SwinAttention2D.
// Input: (B, Hin, Win, 3*H*D). Output q,k,v: (B * nH * nW, H, w*w, D).
template <typename T>
kernel void window_partition_split_qkv_2d(
    device const T* src [[buffer(0)]],
    device T* q [[buffer(1)]],
    device T* k [[buffer(2)]],
    device T* v [[buffer(3)]],
    constant uint& B [[buffer(4)]],
    constant uint& Hin [[buffer(5)]],
    constant uint& Win [[buffer(6)]],
    constant uint& Hp [[buffer(7)]],
    constant uint& Wp [[buffer(8)]],
    constant uint& w [[buffer(9)]],
    constant uint& H [[buffer(10)]],
    constant uint& D [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint tok = gid.y;
    uint wh = gid.z;
    uint nH = Hp / w;
    uint nW = Wp / w;
    uint nWin = nH * nW;
    uint N = w * w;
    if (d >= D || tok >= N || wh >= B * nWin * H) return;
    uint win_id = wh / H;
    uint h = wh % H;
    uint b = win_id / nWin;
    uint rem = win_id % nWin;
    uint ih = rem / nW;
    uint iw = rem % nW;
    uint sy = ih * w + (tok / w);
    uint sx = iw * w + (tok % w);
    uint out_idx = (wh * N + tok) * D + d;
    if (sy < Hin && sx < Win) {
        uint C = H * D;
        uint in_base = ((b * Hin + sy) * Win + sx) * 3 * C + h * D + d;
        q[out_idx] = src[in_base];
        k[out_idx] = src[in_base + C];
        v[out_idx] = src[in_base + 2 * C];
    } else {
        q[out_idx] = T(0);
        k[out_idx] = T(0);
        v[out_idx] = T(0);
    }
}

// Fused 2D window unpartition, reverse cyclic shift (+sh,+sw), and crop to (B, H, W, C).
// Input: (B * nH * nW, w*w, C). Output: (B, H, W, C).
template <typename T>
kernel void window_unpartition_roll_crop_2d(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant uint& B [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& Hp [[buffer(5)]],
    constant uint& Wp [[buffer(6)]],
    constant uint& C [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint ox = gid.y;
    uint by = gid.z;
    if (c >= C || ox >= W || by >= B * H) return;
    uint b = by / H;
    uint oy = by % H;
    uint ry = (oy >= sh) ? (oy - sh) : (oy + Hp - sh);
    uint rx = (ox >= sw) ? (ox - sw) : (ox + Wp - sw);
    uint nH = Hp / w;
    uint nW = Wp / w;
    uint ih = ry / w;
    uint wy = ry % w;
    uint iw = rx / w;
    uint wx = rx % w;
    uint win_id = (b * nH + ih) * nW + iw;
    uint tok = wy * w + wx;
    dst[(by * W + ox) * C + c] = src[(win_id * (w * w) + tok) * C + c];
}

// Fused headwise sigmoid gate + transpose(1,2).reshape(B, N, H*D).
// attn: (B, H, N, D), logits: (B, N, H). Output: (B, N, H*D).
template <typename T>
kernel void apply_gate_transpose(
    device const T* attn [[buffer(0)]],
    device const T* logits [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& BH [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint n = gid.y;
    uint bh = gid.z;
    if (d >= D || n >= N || bh >= BH) return;
    uint b = bh / H;
    uint h = bh % H;
    float g = float(logits[(b * N + n) * H + h]);
    float sig = float(T(1.0f / (1.0f + fast::exp(-g))));
    float a = float(attn[(bh * N + n) * D + d]);
    out[((b * N + n) * H + h) * D + d] = T(a * sig);
}

#define INST(NAME, FN, T, ...) \
    template [[host_name(NAME)]] kernel void FN<T>(__VA_ARGS__);

INST("rms_bf16", rms_norm_simd, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant float&, uint, uint, uint)
INST("rms_fp16", rms_norm_simd, half, device const half*, device const half*, device half*, constant uint&, constant float&, uint, uint, uint)
INST("rms_multi_bf16", rms_norm_multi, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant float&, uint, uint, uint, uint, uint)
INST("rms_multi_fp16", rms_norm_multi, half, device const half*, device const half*, device half*, constant uint&, constant float&, uint, uint, uint, uint, uint)
INST("rope_bf16", rope_fwd, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, uint3)
INST("rope_fp16", rope_fwd, half, device const half*, device const half*, device const half*, device half*, constant uint&, constant uint&, uint3)
INST("silu_mul_bf16", silu_mul_split, bfloat, device const bfloat*, device bfloat*, constant uint&, uint2)
INST("silu_mul_fp16", silu_mul_split, half, device const half*, device half*, constant uint&, uint2)
INST("gather_bf16", gather_wt_batched, bfloat, device const bfloat*, device const int*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_fp16", gather_wt_batched, half, device const half*, device const int*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_bf16", scatter_wt_batched, bfloat, device const bfloat*, device const int*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_fp16", scatter_wt_batched, half, device const half*, device const int*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_bf16", gather_win, bfloat, device const bfloat*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_fp16", gather_win, half, device const half*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_win_bf16", scatter_win, bfloat, device const bfloat*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_win_fp16", scatter_win, half, device const half*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_qkv_bf16", split_qkv, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_qkv_fp16", split_qkv, half, device const half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_bf16", pad_roll_window_partition_2d, bfloat, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_fp16", pad_roll_window_partition_2d, half, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wp_qkv_bf16", window_partition_split_qkv_2d, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wp_qkv_fp16", window_partition_split_qkv_2d, half, device const half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wunp_roll_crop_bf16", window_unpartition_roll_crop_2d, bfloat, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wunp_roll_crop_fp16", window_unpartition_roll_crop_2d, half, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gate_trans_bf16", apply_gate_transpose, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gate_trans_fp16", apply_gate_transpose, half, device const half*, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("dw_swiglu_bf16", dw_swiglu_7x7, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant int&, constant int&, constant int&, constant int&, uint3)
INST("dw_swiglu_fp16", dw_swiglu_7x7, half, device const half*, device const half*, device const half*, device const half*, device const half*, device const half*, device half*, constant int&, constant int&, constant int&, constant int&, uint3)
INST("dw_conv_bf16", dw_conv_7x7_nhwc, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant int&, constant int&, constant int&, constant int&, uint3)
INST("dw_conv_fp16", dw_conv_7x7_nhwc, half, device const half*, device const half*, device const half*, device half*, constant int&, constant int&, constant int&, constant int&, uint3)
"""


def enabled() -> bool:
    return os.environ.get("CORRIDORKEY_MPS_METAL_KERNELS", "1") != "0"


@lru_cache(maxsize=1)
def _library():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        return torch.mps.compile_shader(_MSL_SOURCE)
    except Exception:
        return None


def _get_lib():
    if not enabled() or torch.is_grad_enabled():
        return None
    return _library()


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    if x.device.type != "mps" or x.dtype not in _SUPPORTED_DTYPES or x.numel() == 0:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    d = x.shape[-1]
    xc = x if x.is_contiguous() else x.contiguous()
    wc = weight if (weight.dtype == xc.dtype and weight.is_contiguous()) else weight.to(xc.dtype).contiguous()
    out = torch.empty_like(xc)
    rows = xc.numel() // d
    if d <= 256:
        fn = lib.rms_bf16 if xc.dtype == torch.bfloat16 else lib.rms_fp16
        fn(xc, wc, out, d, float(eps), threads=(rows * 32, 1, 1), group_size=(32, 1, 1))
    else:
        fn = lib.rms_multi_bf16 if xc.dtype == torch.bfloat16 else lib.rms_multi_fp16
        fn(xc, wc, out, d, float(eps), threads=(rows * 256, 1, 1), group_size=(256, 1, 1))
    return out


def split_qkv(qkv: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if qkv.device.type != "mps" or qkv.dtype not in _SUPPORTED_DTYPES or qkv.numel() == 0:
        return None
    if qkv.dim() < 2 or qkv.shape[-1] != 3 * num_heads * head_dim:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = qkv if qkv.is_contiguous() else qkv.contiguous()
    b_dims = xc.shape[:-2]
    n = xc.shape[-2]
    b = 1
    for dim_sz in b_dims:
        b *= dim_sz
    bh = b * num_heads
    q = xc.new_empty((*b_dims, num_heads, n, head_dim))
    k = xc.new_empty((*b_dims, num_heads, n, head_dim))
    v = xc.new_empty((*b_dims, num_heads, n, head_dim))
    fn = lib.split_qkv_bf16 if xc.dtype == torch.bfloat16 else lib.split_qkv_fp16
    fn(xc, q, k, v, n, num_heads, head_dim, bh,
       threads=(head_dim, n, bh), group_size=(min(32, head_dim), min(8, n), 1))
    return q, k, v


def pad_roll_window_partition_2d(
    x: torch.Tensor, window_size: int, shift_h: int = 0, shift_w: int = 0,
) -> tuple[torch.Tensor, tuple[int, int]] | None:
    if x.device.type != "mps" or x.dtype not in _SUPPORTED_DTYPES or x.numel() == 0 or x.dim() != 4:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    b, h, w_in, c = xc.shape
    w = int(window_size)
    hp = ((h + w - 1) // w) * w
    wp = ((w_in + w - 1) // w) * w
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    n_win = (hp // w) * (wp // w)
    out = xc.new_empty((b * n_win, w * w, c))
    fn = lib.pad_roll_wp_bf16 if xc.dtype == torch.bfloat16 else lib.pad_roll_wp_fp16
    fn(xc, out, b, h, w_in, hp, wp, c, w, sh, sw,
       threads=(c, w * w, b * n_win), group_size=(min(64, c), min(4, w * w), 1))
    return out, (hp, wp)


def window_partition_split_qkv_2d(
    y: torch.Tensor, window_size: int, num_heads: int, head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if y.device.type != "mps" or y.dtype not in _SUPPORTED_DTYPES or y.numel() == 0 or y.dim() != 4:
        return None
    if y.shape[-1] != 3 * num_heads * head_dim:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    yc = y if y.is_contiguous() else y.contiguous()
    b, h_in, w_in, _ = yc.shape
    w = int(window_size)
    hp = ((h_in + w - 1) // w) * w
    wp = ((w_in + w - 1) // w) * w
    nw_total = b * (hp // w) * (wp // w)
    n_tok = w * w
    q = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    k = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    v = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    fn = lib.wp_qkv_bf16 if yc.dtype == torch.bfloat16 else lib.wp_qkv_fp16
    fn(yc, q, k, v, b, h_in, w_in, hp, wp, w, num_heads, head_dim,
       threads=(head_dim, n_tok, nw_total * num_heads),
       group_size=(min(32, head_dim), min(8, n_tok), 1))
    return q, k, v


def window_unpartition_roll_crop_2d(
    windows: torch.Tensor, window_size: int,
    h: int, w_out: int, hp: int, wp: int, b: int,
    shift_h: int = 0, shift_w: int = 0,
) -> torch.Tensor | None:
    if windows.device.type != "mps" or windows.dtype not in _SUPPORTED_DTYPES or windows.numel() == 0:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    wc = windows if windows.is_contiguous() else windows.contiguous()
    c = wc.shape[-1]
    w = int(window_size)
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    out = wc.new_empty((b, h, w_out, c))
    fn = lib.wunp_roll_crop_bf16 if wc.dtype == torch.bfloat16 else lib.wunp_roll_crop_fp16
    fn(wc, out, b, h, w_out, hp, wp, c, w, sh, sw,
       threads=(c, w_out, b * h), group_size=(min(64, c), 1, 1))
    return out


def apply_gate_transpose(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor | None:
    if (attn.device.type != "mps" or attn.dtype not in _SUPPORTED_DTYPES
            or attn.numel() == 0 or attn.dim() != 4 or gate_logits.dim() != 3):
        return None
    b, h, n, d = attn.shape
    if gate_logits.shape != (b, n, h):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    ac = attn if attn.is_contiguous() else attn.contiguous()
    lc = gate_logits if (gate_logits.dtype == ac.dtype and gate_logits.is_contiguous()) else gate_logits.to(ac.dtype).contiguous()
    out = ac.new_empty((b, n, h * d))
    fn = lib.gate_trans_bf16 if ac.dtype == torch.bfloat16 else lib.gate_trans_fp16
    fn(ac, lc, out, h, n, d, b * h,
       threads=(d, n, b * h), group_size=(min(32, d), min(8, n), 1))
    return out


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    if (x.device.type != "mps" or x.dtype not in _SUPPORTED_DTYPES
            or x.numel() == 0 or cos.dim() != 2 or sin.dim() != 2 or x.dim() < 2):
        return None
    n, d = x.shape[-2], x.shape[-1]
    if d % 2 != 0 or cos.shape != (n, d // 2) or sin.shape != (n, d // 2):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    cc = cos if (cos.dtype == xc.dtype and cos.is_contiguous()) else cos.to(xc.dtype).contiguous()
    sc = sin if (sin.dtype == xc.dtype and sin.is_contiguous()) else sin.to(xc.dtype).contiguous()
    half_d = d // 2
    bh = xc.numel() // (n * d)
    out = torch.empty_like(xc)
    fn = lib.rope_bf16 if xc.dtype == torch.bfloat16 else lib.rope_fp16
    fn(xc, cc, sc, out, n, half_d, threads=(half_d, n, bh), group_size=(min(32, half_d), min(8, n), 1))
    return out


def silu_mul_split(gu: torch.Tensor) -> torch.Tensor | None:
    if gu.device.type != "mps" or gu.dtype not in _SUPPORTED_DTYPES or gu.numel() == 0:
        return None
    if gu.shape[-1] % 2 != 0:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    guc = gu if gu.is_contiguous() else gu.contiguous()
    d = guc.shape[-1] // 2
    rows = guc.numel() // (2 * d)
    out = guc.new_empty((*guc.shape[:-1], d))
    fn = lib.silu_mul_bf16 if guc.dtype == torch.bfloat16 else lib.silu_mul_fp16
    fn(guc, out, d, threads=(d, rows), group_size=(min(64, d), min(4, rows)))
    return out


def dw_swiglu_7x7(
    u: torch.Tensor,
    wv: torch.Tensor,
    wg: torch.Tensor,
    bv: torch.Tensor,
    bg: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor | None:
    if u.device.type != "mps" or u.dtype not in _SUPPORTED_DTYPES or u.numel() == 0:
        return None
    if wv.device != u.device or wv.dtype != u.dtype or wg.dtype != u.dtype:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    uc = u if u.is_contiguous() else u.contiguous()
    b, h, w, c = uc.shape
    bvc = bv if bv.dtype == uc.dtype else bv.to(uc.dtype)
    bgc = bg if bg.dtype == uc.dtype else bg.to(uc.dtype)
    gc = gamma if gamma.dtype == uc.dtype else gamma.to(uc.dtype)
    out = torch.empty_like(uc)
    fn = lib.dw_swiglu_bf16 if uc.dtype == torch.bfloat16 else lib.dw_swiglu_fp16
    fn(uc, wv, wg, bvc, bgc, gc, out, b, h, w, c,
       threads=(c, w, b * h), group_size=(min(64, c), 1, 1))
    return out


def dw_conv_7x7_nhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor | None:
    if x.device.type != "mps" or x.dtype not in _SUPPORTED_DTYPES or x.numel() == 0:
        return None
    if weight.device != x.device or weight.dtype != x.dtype:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    b, h, w, c = xc.shape
    bc = bias if bias.dtype == xc.dtype else bias.to(xc.dtype)
    out = torch.empty_like(xc)
    fn = lib.dw_conv_bf16 if xc.dtype == torch.bfloat16 else lib.dw_conv_fp16
    fn(xc, weight, bc, out, b, h, w, c,
       threads=(c, w, b * h), group_size=(min(64, c), 1, 1))
    return out


@lru_cache(maxsize=256)
def _region_buckets(
    num_windows: int,
    batch_windows: int,
    full_idx: tuple[int, ...],
    groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    device: torch.device,
):
    if full_idx:
        if batch_windows == 1:
            full_list = list(full_idx)
        else:
            full_list = [b * num_windows + w for b in range(batch_windows) for w in full_idx]
        fi = (len(full_list), torch.tensor(full_list, device=device, dtype=torch.int32))
    else:
        fi = None

    by_len: dict[int, list[tuple[int, tuple[int, ...]]]] = defaultdict(list)
    for tok_tuple, win_tuple in groups:
        for b in range(batch_windows):
            offset = b * num_windows
            for w in win_tuple:
                by_len[len(tok_tuple)].append((offset + w, tok_tuple))

    buckets = []
    for tc, items in sorted(by_len.items()):
        w_t = torch.tensor([w for w, _ in items], device=device, dtype=torch.int32)
        t_t = torch.tensor([tok for _, tok in items], device=device, dtype=torch.int32).contiguous()
        buckets.append((len(items), tc, w_t, t_t))
    return fi, tuple(buckets)


def sdpa_region_groups_batched(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_windows: int,
    full_idx: tuple[int, ...],
    groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    sdpa_fn,
) -> torch.Tensor | None:
    if (q.device.type != "mps" or q.dtype not in _SUPPORTED_DTYPES
            or k.dtype != q.dtype or v.dtype != q.dtype or q.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    qc = q if q.is_contiguous() else q.contiguous()
    kc = k if k.is_contiguous() else k.contiguous()
    vc = v if v.is_contiguous() else v.contiguous()
    batch_windows = qc.shape[0] // num_windows
    _, h, n, d = qc.shape
    fi, buckets = _region_buckets(num_windows, batch_windows, full_idx, groups, qc.device)
    out = torch.zeros_like(qc)
    if fi is not None:
        f_count, f_ids = fi
        gwfn = lib.gather_win_bf16 if qc.dtype == torch.bfloat16 else lib.gather_win_fp16
        swfn = lib.scatter_win_bf16 if qc.dtype == torch.bfloat16 else lib.scatter_win_fp16
        qf = qc.new_empty((f_count, h, n, d))
        kf = kc.new_empty((f_count, h, n, d))
        vf = vc.new_empty((f_count, h, n, d))
        thr = (d, n, f_count * h)
        gs = (min(32, d), min(8, n), 1)
        gwfn(qc, f_ids, qf, h, n, d, f_count, threads=thr, group_size=gs)
        gwfn(kc, f_ids, kf, h, n, d, f_count, threads=thr, group_size=gs)
        gwfn(vc, f_ids, vf, h, n, d, f_count, threads=thr, group_size=gs)
        attn = sdpa_fn(qf, kf, vf)
        ac = attn if attn.is_contiguous() else attn.contiguous()
        swfn(ac, f_ids, out, h, n, d, f_count, threads=thr, group_size=gs)
    gfn = lib.gather_bf16 if qc.dtype == torch.bfloat16 else lib.gather_fp16
    sfn = lib.scatter_bf16 if qc.dtype == torch.bfloat16 else lib.scatter_fp16
    for g_count, tc, w_t, t_t in buckets:
        qg = qc.new_empty((g_count, h, tc, d))
        kg = kc.new_empty((g_count, h, tc, d))
        vg = vc.new_empty((g_count, h, tc, d))
        thr = (d, tc, g_count * h)
        gs = (min(32, d), min(8, tc), 1)
        gfn(qc, w_t, t_t, qg, h, n, d, g_count, tc, threads=thr, group_size=gs)
        gfn(kc, w_t, t_t, kg, h, n, d, g_count, tc, threads=thr, group_size=gs)
        gfn(vc, w_t, t_t, vg, h, n, d, g_count, tc, threads=thr, group_size=gs)
        attn = sdpa_fn(qg, kg, vg)
        ac = attn if attn.is_contiguous() else attn.contiguous()
        sfn(ac, w_t, t_t, out, h, n, d, g_count, tc, threads=thr, group_size=gs)
    return out
