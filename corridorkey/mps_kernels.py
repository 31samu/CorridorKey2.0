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

// Vectorized half4 multi-SIMD-group RMSNorm for D > 256 and D % 4 == 0.
kernel void rms_norm_multi_v4_fp16(
    device const half4* x [[buffer(0)]],
    device const half4* w [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant uint& D4 [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[8];
    float sum = 0.0f;
    uint base = row * D4;
    for (uint i = tid; i < D4; i += tg_size) {
        float4 v = float4(x[base + i]);
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (simd_lane == 0) {
        partial[simd_id] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        uint n_sg = tg_size >> 5;
        float v = (simd_lane < n_sg) ? partial[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            partial[0] = rsqrt(total / float(D4 * 4) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];
    for (uint i = tid; i < D4; i += tg_size) {
        out[base + i] = half4(float4(x[base + i]) * inv_rms) * w[i];
    }
}

// Fused headwise RMSNorm + interleaved RoPE for D <= 256 (32-thread SIMD group/row).
template <typename T>
kernel void rms_norm_rope(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device const T* cos_t [[buffer(2)]],
    device const T* sin_t [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    uint base = row * D;
    float sum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = float(x[base + i]);
        sum += v * v;
    }
    sum = simd_sum(sum);
    float inv_rms = rsqrt(sum / float(D) + eps);
    uint half_D = D >> 1;
    uint n = row % N;
    uint cbase = n * half_D;
    for (uint d = tid; d < half_D; d += tg_size) {
        uint idx = base + d * 2;
        float x1 = float(T(float(x[idx]) * inv_rms) * w[d * 2]);
        float x2 = float(T(float(x[idx + 1]) * inv_rms) * w[d * 2 + 1]);
        float c = float(cos_t[cbase + d]);
        float s = float(sin_t[cbase + d]);
        out[idx]     = T(float(T(x1 * c)) - float(T(x2 * s)));
        out[idx + 1] = T(float(T(x1 * s)) + float(T(x2 * c)));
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

// Vectorized half4 + 4-pixel horizontal unroll for 7x7 paired DW SwiGLU (C % 4 == 0).
kernel void dw_swiglu_7x7_fast_fp16(
    device const half4* x [[buffer(0)]],
    device const half4* wv [[buffer(1)]],
    device const half4* wg [[buffer(2)]],
    device const half4* bv [[buffer(3)]],
    device const half4* bg [[buffer(4)]],
    device const half4* gamma [[buffer(5)]],
    device half4* out [[buffer(6)]],
    constant int& B [[buffer(7)]],
    constant int& H [[buffer(8)]],
    constant int& W [[buffer(9)]],
    constant int& C4 [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int ox0 = int(gid.y) * 4;
    int oy = int(gid.z) % H;
    int b = int(gid.z) / H;
    if (c4 >= C4 || ox0 >= W || b >= B) return;

    float4 bvf = float4(bv[c4]);
    float4 bgf = float4(bg[c4]);
    float4 acc_v0 = bvf, acc_v1 = bvf, acc_v2 = bvf, acc_v3 = bvf;
    float4 acc_g0 = bgf, acc_g1 = bgf, acc_g2 = bgf, acc_g3 = bgf;

    bool reflect = (H > 3 && W > 3);
    int wi = c4;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= H) iy = reflect ? (2 * H - 2 - iy) : (H - 1);
        int row_off = (b * H + iy) * W;

        float4 xs[10];
        for (int dx = 0; dx < 10; ++dx) {
            int ix = ox0 + dx - 3;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= W) ix = reflect ? (2 * W - 2 - ix) : (W - 1);
            xs[dx] = float4(x[(row_off + ix) * C4 + c4]);
        }
        for (int kx = 0; kx < 7; ++kx) {
            float4 wvf = float4(wv[wi]);
            float4 wgf = float4(wg[wi]);
            acc_v0 = fma(xs[kx + 0], wvf, acc_v0);
            acc_g0 = fma(xs[kx + 0], wgf, acc_g0);
            acc_v1 = fma(xs[kx + 1], wvf, acc_v1);
            acc_g1 = fma(xs[kx + 1], wgf, acc_g1);
            acc_v2 = fma(xs[kx + 2], wvf, acc_v2);
            acc_g2 = fma(xs[kx + 2], wgf, acc_g2);
            acc_v3 = fma(xs[kx + 3], wvf, acc_v3);
            acc_g3 = fma(xs[kx + 3], wgf, acc_g3);
            wi += C4;
        }
    }

    float4 gam = float4(gamma[c4]);
    int out_row = (b * H + oy) * W;
    float4 vs[4] = {acc_v0, acc_v1, acc_v2, acc_v3};
    float4 gs[4] = {acc_g0, acc_g1, acc_g2, acc_g3};
    for (int i = 0; i < 4; ++i) {
        if (ox0 + i < W) {
            float4 gv = float4(half4(gs[i]));
            float4 sg = gv / (1.0f + fast::exp(-gv));
            out[(out_row + ox0 + i) * C4 + c4] = half4(float4(half4(vs[i])) * sg * gam);
        }
    }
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

// Vectorized half4 + 4-pixel horizontal unroll for 7x7 depthwise conv (C % 4 == 0).
kernel void dw_conv_7x7_fast_fp16(
    device const half4* x [[buffer(0)]],
    device const half4* w [[buffer(1)]],
    device const half4* b [[buffer(2)]],
    device half4* out [[buffer(3)]],
    constant int& B [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& W [[buffer(6)]],
    constant int& C4 [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x);
    int ox0 = int(gid.y) * 4;
    int oy = int(gid.z) % H;
    int bi = int(gid.z) / H;
    if (c4 >= C4 || ox0 >= W || bi >= B) return;

    float4 bf = float4(b[c4]);
    float4 acc0 = bf, acc1 = bf, acc2 = bf, acc3 = bf;
    bool reflect = (H > 3 && W > 3);
    int wi = c4;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= H) iy = reflect ? (2 * H - 2 - iy) : (H - 1);
        int row_off = (bi * H + iy) * W;

        float4 xs[10];
        for (int dx = 0; dx < 10; ++dx) {
            int ix = ox0 + dx - 3;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= W) ix = reflect ? (2 * W - 2 - ix) : (W - 1);
            xs[dx] = float4(x[(row_off + ix) * C4 + c4]);
        }
        for (int kx = 0; kx < 7; ++kx) {
            float4 wf = float4(w[wi]);
            acc0 = fma(xs[kx + 0], wf, acc0);
            acc1 = fma(xs[kx + 1], wf, acc1);
            acc2 = fma(xs[kx + 2], wf, acc2);
            acc3 = fma(xs[kx + 3], wf, acc3);
            wi += C4;
        }
    }
    int out_row = (bi * H + oy) * W;
    out[(out_row + ox0 + 0) * C4 + c4] = half4(acc0);
    if (ox0 + 1 < W) out[(out_row + ox0 + 1) * C4 + c4] = half4(acc1);
    if (ox0 + 2 < W) out[(out_row + ox0 + 2) * C4 + c4] = half4(acc2);
    if (ox0 + 3 < W) out[(out_row + ox0 + 3) * C4 + c4] = half4(acc3);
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

// Fused QKV gather for full windows: 3 tensors in one dispatch.
template <typename T>
kernel void gather_win_qkv(
    device const T* qs [[buffer(0)]],
    device const T* ks [[buffer(1)]],
    device const T* vs [[buffer(2)]],
    device const int* win_ids [[buffer(3)]],
    device T* qd [[buffer(4)]],
    device T* kd [[buffer(5)]],
    device T* vd [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& N [[buffer(8)]],
    constant uint& D [[buffer(9)]],
    constant uint& G [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint gh = gid.z;
    if (d >= D || t >= N || gh >= G * H) return;
    uint g = gh / H;
    uint h = gh % H;
    uint sw = uint(win_ids[g]);
    uint si = ((sw * H + h) * N + t) * D + d;
    uint di = (gh * N + t) * D + d;
    qd[di] = qs[si];
    kd[di] = ks[si];
    vd[di] = vs[si];
}

// Fused QKV gather for partial window buckets: 3 tensors in one dispatch.
template <typename T>
kernel void gather_wt_qkv(
    device const T* qs [[buffer(0)]],
    device const T* ks [[buffer(1)]],
    device const T* vs [[buffer(2)]],
    device const int* win_ids [[buffer(3)]],
    device const int* tok_ids [[buffer(4)]],
    device T* qd [[buffer(5)]],
    device T* kd [[buffer(6)]],
    device T* vd [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& N [[buffer(9)]],
    constant uint& D [[buffer(10)]],
    constant uint& G [[buffer(11)]],
    constant uint& Tc [[buffer(12)]],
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
    uint si = ((sw * H + h) * N + st) * D + d;
    uint di = (gh * Tc + t) * D + d;
    qd[di] = qs[si];
    kd[di] = ks[si];
    vd[di] = vs[si];
}

// Fused CSwin 2D QKV split into H-strips (B*W, h_heads, H, D) and W-strips (B*H, w_heads, W, D).
// Input src: (B, H, W, 3*num_heads*D), where num_heads = h_heads + w_heads.
template <typename T>
kernel void cswin_split_qkv_2d(
    device const T* src [[buffer(0)]],
    device T* q_h [[buffer(1)]],
    device T* k_h [[buffer(2)]],
    device T* v_h [[buffer(3)]],
    device T* q_w [[buffer(4)]],
    device T* k_w [[buffer(5)]],
    device T* v_w [[buffer(6)]],
    constant uint& B [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant uint& W [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& h_heads [[buffer(11)]],
    constant uint& D [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint x = gid.y;
    uint by_h = gid.z;
    if (d >= D || x >= W || by_h >= B * H * num_heads) return;
    uint head = by_h % num_heads;
    uint by = by_h / num_heads;
    uint b = by / H;
    uint y = by % H;
    uint C = num_heads * D;
    uint in_base = ((b * H + y) * W + x) * 3 * C + head * D + d;
    T qv = src[in_base];
    T kv = src[in_base + C];
    T vv = src[in_base + 2 * C];
    if (head < h_heads) {
        // (B, W, h_heads, H, D)
        uint out_idx = ((((b * W + x) * h_heads + head) * H + y) * D + d);
        q_h[out_idx] = qv;
        k_h[out_idx] = kv;
        v_h[out_idx] = vv;
    } else {
        uint wh = head - h_heads;
        uint w_heads = num_heads - h_heads;
        // (B, H, w_heads, W, D)
        uint out_idx = ((((b * H + y) * w_heads + wh) * W + x) * D + d);
        q_w[out_idx] = qv;
        k_w[out_idx] = kv;
        v_w[out_idx] = vv;
    }
}

// Fused CSwin 2D unstrip + headwise sigmoid gate -> (B, H, W, num_heads*D).
template <typename T>
kernel void cswin_unstrip_gate_2d(
    device const T* attn_h [[buffer(0)]],
    device const T* attn_w [[buffer(1)]],
    device const T* logits [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant uint& B [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& W [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& h_heads [[buffer(8)]],
    constant uint& D [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint x = gid.y;
    uint by_h = gid.z;
    if (d >= D || x >= W || by_h >= B * H * num_heads) return;
    uint head = by_h % num_heads;
    uint by = by_h / num_heads;
    uint b = by / H;
    uint y = by % H;
    T val;
    if (head < h_heads) {
        val = attn_h[(((b * W + x) * h_heads + head) * H + y) * D + d];
    } else {
        uint wh = head - h_heads;
        uint w_heads = num_heads - h_heads;
        val = attn_w[(((b * H + y) * w_heads + wh) * W + x) * D + d];
    }
    float g = float(logits[(by * W + x) * num_heads + head]);
    float sig = float(T(1.0f / (1.0f + fast::exp(-g))));
    out[((by * W + x) * num_heads + head) * D + d] = T(float(val) * sig);
}

// Direct im2col for Downsample4 k=8, s=4, pad=2: (B, C, H, W) -> (B*Hout*Wout, C*64) half.
kernel void im2col_8x8_s4_p2_fp16(
    device const half* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant int& B [[buffer(2)]],
    constant int& C [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& W [[buffer(5)]],
    constant int& Hout [[buffer(6)]],
    constant int& Wout [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    int k = int(gid.x);
    int c = int(gid.y);
    int bhw = int(gid.z);
    if (k >= 64 || c >= C || bhw >= B * Hout * Wout) return;
    int ow = bhw % Wout;
    int bh = bhw / Wout;
    int oh = bh % Hout;
    int bi = bh / Hout;
    int iy = oh * 4 - 2 + (k >> 3);
    int ix = ow * 4 - 2 + (k & 7);
    half val = half(0);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        val = x[((bi * C + c) * H + iy) * W + ix];
    }
    out[(bhw * C + c) * 64 + k] = val;
}

// Fused overlap-add for Stage 2 FP16 depatchify (kernel=32, stride=16, pad=8).
// patches: (band_r_count, cols, 4, 32, 32) half for token rows [band_r_start, band_r_start + band_r_count).
// Writes output rows [y_start, y_start + y_count) into out: (4, total_h, cols*16) half.
kernel void depatch_overlap_add_fp16(
    device const half* patches [[buffer(0)]],
    device const half* bias [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& band_r_start [[buffer(3)]],
    constant uint& band_r_count [[buffer(4)]],
    constant uint& y_start [[buffer(5)]],
    constant uint& y_count [[buffer(6)]],
    constant uint& total_rows [[buffer(7)]],
    constant uint& cols [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint x = gid.x;
    uint dy = gid.y;
    uint c = gid.z;
    uint W = cols * 16;
    uint total_h = total_rows * 16;
    if (x >= W || dy >= y_count || c >= 4) return;
    uint y = y_start + dy;
    uint cy = y + 8;
    uint cx = x + 8;
    int r_hi = int(cy >> 4);
    int r_lo = r_hi - 1;
    int c_hi = int(cx >> 4);
    int c_lo = c_hi - 1;
    float acc = 0.0f;
    for (int tr = r_lo; tr <= r_hi; ++tr) {
        if (tr < 0 || tr >= int(total_rows)) continue;
        uint lr = uint(tr) - band_r_start;
        if (lr >= band_r_count) continue;
        uint py = cy - uint(tr) * 16;
        for (int tc = c_lo; tc <= c_hi; ++tc) {
            if (tc < 0 || tc >= int(cols)) continue;
            uint px = cx - uint(tc) * 16;
            uint tok = lr * cols + uint(tc);
            acc += float(patches[((tok * 4 + c) * 32 + py) * 32 + px]);
        }
    }
    out[(c * total_h + y) * W + x] = half(acc) + bias[c];
}

// Fused zero-pad, cyclic shift (-sh,-sw), 2D window partition, and QKV split.
// Input: (B, Hin, Win, 3*H*D). Output q,k,v: (B * nH * nW, H, w*w, D).
template <typename T>
kernel void pad_roll_wp_qkv_2d(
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
    constant uint& sh [[buffer(10)]],
    constant uint& sw [[buffer(11)]],
    constant uint& H [[buffer(12)]],
    constant uint& D [[buffer(13)]],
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
    uint ry = ih * w + (tok / w);
    uint rx = iw * w + (tok % w);
    uint sy = ry + sh;
    if (sy >= Hp) sy -= Hp;
    uint sx = rx + sw;
    if (sx >= Wp) sx -= Wp;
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

// Fused 2D window unpartition + headwise sigmoid gate + reverse cyclic shift (+sh,+sw) + crop.
// attn: (B * nH * nW, H, w*w, D), logits: (B, Hout, Wout, H) if gate_shifted==0
// else (B, Hp, Wp, H) in shifted coords. Output: (B, Hout, Wout, H*D).
template <typename T>
kernel void wunp_gate_roll_crop_2d(
    device const T* attn [[buffer(0)]],
    device const T* logits [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    constant uint& Hout [[buffer(4)]],
    constant uint& Wout [[buffer(5)]],
    constant uint& Hp [[buffer(6)]],
    constant uint& Wp [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    constant uint& H [[buffer(11)]],
    constant uint& D [[buffer(12)]],
    constant uint& gate_shifted [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint ox = gid.y;
    uint byh = gid.z;
    if (d >= D || ox >= Wout || byh >= B * Hout * H) return;
    uint h = byh % H;
    uint by = byh / H;
    uint b = by / Hout;
    uint oy = by % Hout;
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
    float a = float(attn[((win_id * H + h) * (w * w) + tok) * D + d]);
    uint g_idx = gate_shifted ? (((b * Hp + ry) * Wp + rx) * H + h) : ((by * Wout + ox) * H + h);
    float g = float(logits[g_idx]);
    float sig = float(T(1.0f / (1.0f + fast::exp(-g))));
    out[((by * Wout + ox) * H + h) * D + d] = T(a * sig);
}

// Vectorized half4 row gather/scatter for sparse token refinement.
kernel void gather_rows_fp16(
    device const half4* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& C4 [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint k = gid.y;
    if (c >= C4 || k >= K) return;
    dst[k * C4 + c] = src[uint(idx[k]) * C4 + c];
}

kernel void scatter_rows_fp16(
    device const half4* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& C4 [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint k = gid.y;
    if (c >= C4 || k >= K) return;
    dst[uint(idx[k]) * C4 + c] = src[k * C4 + c];
}

kernel void scatter_add_rows_fp16(
    device const half4* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& C4 [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint k = gid.y;
    if (c >= C4 || k >= K) return;
    dst[uint(idx[k]) * C4 + c] += src[k * C4 + c];
}

// Partition only alive 2D Swin windows (with pad + cyclic shift) for B==1 FP16.
kernel void pad_roll_partition_alive_2d_fp16(
    device const half4* src [[buffer(0)]],
    device const int* alive_ids [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& Hp [[buffer(5)]],
    constant uint& Wp [[buffer(6)]],
    constant uint& C4 [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    constant uint& n_alive [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint tok = gid.y;
    uint a = gid.z;
    if (c4 >= C4 || tok >= w * w || a >= n_alive) return;
    uint win_id = uint(alive_ids[a]);
    uint nW = Wp / w;
    uint ih = win_id / nW;
    uint iw = win_id % nW;
    uint ry = ih * w + (tok / w);
    uint rx = iw * w + (tok % w);
    uint sy = ry + sh;
    if (sy >= Hp) sy -= Hp;
    uint sx = rx + sw;
    if (sx >= Wp) sx -= Wp;
    half4 val = half4(0);
    if (sy < H && sx < W) {
        val = src[(sy * W + sx) * C4 + c4];
    }
    dst[(a * (w * w) + tok) * C4 + c4] = val;
}

// Unpartition only alive 2D Swin windows (writing 0 to dead windows) for B==1 FP16.
kernel void unpartition_alive_roll_crop_2d_fp16(
    device const half4* src [[buffer(0)]],
    device const int* win_slot [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& Hp [[buffer(5)]],
    constant uint& Wp [[buffer(6)]],
    constant uint& C4 [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint ox = gid.y;
    uint oy = gid.z;
    if (c4 >= C4 || ox >= W || oy >= H) return;
    uint ry = (oy >= sh) ? (oy - sh) : (oy + Hp - sh);
    uint rx = (ox >= sw) ? (ox - sw) : (ox + Wp - sw);
    uint nW = Wp / w;
    uint win_id = (ry / w) * nW + (rx / w);
    int slot = win_slot[win_id];
    half4 val = half4(0);
    if (slot >= 0) {
        uint tok = (ry % w) * w + (rx % w);
        val = src[(uint(slot) * (w * w) + tok) * C4 + c4];
    }
    dst[(oy * W + ox) * C4 + c4] = val;
}

// Sparse im2col for PatchifyConv k=32, s=16, p=8 on B==1 FP16 for active token indices.
kernel void im2col_32x32_s16_p8_sparse_fp16(
    device const half* x [[buffer(0)]],
    device const int* tok_idx [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant int& C [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& W [[buffer(5)]],
    constant int& Wout [[buffer(6)]],
    constant int& M [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    int k = int(gid.x);
    int c = int(gid.y);
    int m = int(gid.z);
    if (k >= 1024 || c >= C || m >= M) return;
    int hw = tok_idx[m];
    int ow = hw % Wout;
    int oh = hw / Wout;
    int iy = oh * 16 - 8 + (k >> 5);
    int ix = ow * 16 - 8 + (k & 31);
    half val = half(0);
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        val = x[(c * H + iy) * W + ix];
    }
    out[(m * C + c) * 1024 + k] = val;
}

// Sparse overlap-add for Stage 2 FP16 depatchify (kernel=32, stride=16, pad=8).
kernel void depatch_sparse_overlap_add_fp16(
    device const half* patches [[buffer(0)]],
    device const int* tok_map [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& total_rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint x = gid.x;
    uint y = gid.y;
    uint c = gid.z;
    uint W = cols * 16;
    uint total_h = total_rows * 16;
    if (x >= W || y >= total_h || c >= 4) return;
    uint cy = y + 8;
    uint cx = x + 8;
    int r_hi = int(cy >> 4);
    int r_lo = r_hi - 1;
    int c_hi = int(cx >> 4);
    int c_lo = c_hi - 1;
    float acc = 0.0f;
    for (int tr = r_lo; tr <= r_hi; ++tr) {
        if (tr < 0 || tr >= int(total_rows)) continue;
        uint py = cy - uint(tr) * 16;
        for (int tc = c_lo; tc <= c_hi; ++tc) {
            if (tc < 0 || tc >= int(cols)) continue;
            int slot = tok_map[uint(tr) * cols + uint(tc)];
            if (slot < 0) continue;
            uint px = cx - uint(tc) * 16;
            acc += float(patches[((uint(slot) * 4 + c) * 32 + py) * 32 + px]);
        }
    }
    out[(c * total_h + y) * W + x] = half(acc) + bias[c];
}

// Fused channel-0 aux_depatchify (k=16, s=8, p=4) overlap-add + 8x8 min/max reduction
// per /16 token. patches: (rows*cols, 256) half -> max_out, min_out: (rows, cols) float.
kernel void aux_alpha_minmax16_fp16(
    device const half* patches [[buffer(0)]],
    device float* max_out [[buffer(1)]],
    device float* min_out [[buffer(2)]],
    constant float& bias0 [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint tc = gid.x;
    uint tr = gid.y;
    if (tc >= cols || tr >= rows) return;
    float vmax = -1e9f;
    float vmin = 1e9f;
    uint y0 = tr * 8;
    uint x0 = tc * 8;
    for (uint dy = 0; dy < 8; ++dy) {
        uint cy = y0 + dy + 4;
        int r_hi = int(cy >> 3);
        int r_lo = r_hi - 1;
        for (uint dx = 0; dx < 8; ++dx) {
            uint cx = x0 + dx + 4;
            int c_hi = int(cx >> 3);
            int c_lo = c_hi - 1;
            float acc = 0.0f;
            for (int ir = r_lo; ir <= r_hi; ++ir) {
                if (ir < 0 || ir >= int(rows)) continue;
                uint ky = cy - uint(ir) * 8;
                uint row_off = uint(ir) * cols;
                for (int ic = c_lo; ic <= c_hi; ++ic) {
                    if (ic < 0 || ic >= int(cols)) continue;
                    uint kx = cx - uint(ic) * 8;
                    acc += float(patches[(row_off + uint(ic)) * 256 + ky * 16 + kx]);
                }
            }
            float val = float(half(acc)) + bias0;
            vmax = max(vmax, val);
            vmin = min(vmin, val);
        }
    }
    uint idx = tr * cols + tc;
    max_out[idx] = vmax;
    min_out[idx] = vmin;
}

// Fused pad + cyclic shift (-sh,-sw) with per-channel constant fill (for unpadded qkv -> qkv_dw).
// Input: (B, Hin, Win, C), fill: (C,). Output: (B, Hp, Wp, C).
template <typename T>
kernel void pad_roll_fill_2d(
    device const T* src [[buffer(0)]],
    device const T* fill [[buffer(1)]],
    device T* dst [[buffer(2)]],
    constant uint& B [[buffer(3)]],
    constant uint& Hin [[buffer(4)]],
    constant uint& Win [[buffer(5)]],
    constant uint& Hp [[buffer(6)]],
    constant uint& Wp [[buffer(7)]],
    constant uint& C [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    constant uint& has_fill [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint rx = gid.y;
    uint bry = gid.z;
    if (c >= C || rx >= Wp || bry >= B * Hp) return;
    uint b = bry / Hp;
    uint ry = bry % Hp;
    uint sy = ry + sh;
    if (sy >= Hp) sy -= Hp;
    uint sx = rx + sw;
    if (sx >= Wp) sx -= Wp;
    T val;
    if (sy < Hin && sx < Win) {
        val = src[((b * Hin + sy) * Win + sx) * C + c];
    } else {
        val = has_fill ? fill[c] : T(0);
    }
    dst[(bry * Wp + rx) * C + c] = val;
}

// Split fused KV (B, N, 2*H*D) -> two zero-offset contiguous (B, H, N, D) tensors.
template <typename T>
kernel void split_kv(
    device const T* src [[buffer(0)]],
    device T* k [[buffer(1)]],
    device T* v [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& H [[buffer(4)]],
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
    uint C = H * D;
    uint in_base = (b * N + n) * 2 * C + h * D + d;
    uint out_idx = (bh * N + n) * D + d;
    k[out_idx] = src[in_base];
    v[out_idx] = src[in_base + C];
}

// Scatter sparse active Q (K_act, H, D) into window Q buffer (n_alive, H, N, D)
// using precomputed slot_tok[m] = slot * N + tok.
kernel void scatter_q_active_fp16(
    device const half* q_act [[buffer(0)]],
    device const int* slot_tok [[buffer(1)]],
    device half* q_win [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    constant uint& H [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint h = gid.y;
    uint m = gid.z;
    if (d >= D || h >= H || m >= K) return;
    uint st = uint(slot_tok[m]);
    uint slot = st / N;
    uint tok = st % N;
    q_win[((slot * H + h) * N + tok) * D + d] = q_act[(m * H + h) * D + d];
}

// Gather sparse active attention outputs from (n_alive, H, N, D), apply headwise
// sigmoid gate from gate_act (K_act, H) -> out_act (K_act, H*D).
kernel void gather_win_active_gate_fp16(
    device const half* attn_win [[buffer(0)]],
    device const half* gate_act [[buffer(1)]],
    device const int* slot_tok [[buffer(2)]],
    device half* out_act [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& D [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint h = gid.y;
    uint m = gid.z;
    if (d >= D || h >= H || m >= K) return;
    uint st = uint(slot_tok[m]);
    uint slot = st / N;
    uint tok = st % N;
    float a = float(attn_win[((slot * H + h) * N + tok) * D + d]);
    float g = float(gate_act[m * H + h]);
    float sig = float(half(1.0f / (1.0f + fast::exp(-g))));
    out_act[(m * H + h) * D + d] = half(a * sig);
}

// In-place sparse replacement on (4, H, W) FP16 logits using (h16, w16) int32 flags:
// 0 = keep computed logit, 1 = safe bg (alpha=0, fg=rgb), 2 = safe fg (alpha=1, fg=rgb).
kernel void apply_sparse_replacements_fp16(
    device half* out_raw [[buffer(0)]],
    device const half* rgb [[buffer(1)]],
    device const int* flags [[buffer(2)]],
    constant uint& H [[buffer(3)]],
    constant uint& W [[buffer(4)]],
    constant uint& w16 [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint x = gid.x;
    uint y = gid.y;
    if (x >= W || y >= H) return;
    int f = flags[(y >> 4) * w16 + (x >> 4)];
    if (f == 0) return;
    uint HW = H * W;
    uint p = y * W + x;
    out_raw[p] = (f == 2) ? half(1.0h) : half(0.0h);
    out_raw[HW + p] = rgb[p];
    out_raw[2 * HW + p] = rgb[HW + p];
    out_raw[3 * HW + p] = rgb[2 * HW + p];
}

// Fused 7x7 depthwise conv on sparse Q + scatter to window Q (n_alive, Hh, N, D).
// Vectorized half4 along head_dim (requires D % 4 == 0).
kernel void dw7x7_q_active_to_win_fp16(
    device const half4* q_src [[buffer(0)]],
    device const int* q_map [[buffer(1)]],
    device const half4* q_bias [[buffer(2)]],
    device const half4* dw_w [[buffer(3)]],
    device const half4* dw_b [[buffer(4)]],
    device const int* slot_tok [[buffer(5)]],
    device const int* act_ryx [[buffer(6)]],
    device half4* q_win [[buffer(7)]],
    constant int& Hp [[buffer(8)]],
    constant int& Wp [[buffer(9)]],
    constant int& K [[buffer(10)]],
    constant int& Hh [[buffer(11)]],
    constant int& N [[buffer(12)]],
    constant int& D4 [[buffer(13)]],
    constant int& has_qbias [[buffer(14)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int h = int(gid.y);
    int m = int(gid.z);
    if (d4 >= D4 || h >= Hh || m >= K) return;
    int C4 = Hh * D4;
    int C3_4 = 3 * C4;
    int ch4 = h * D4 + d4;
    int ryx = act_ryx[m];
    int oy = ryx / Wp;
    int ox = ryx - oy * Wp;
    bool reflect = (Hp > 3 && Wp > 3);
    float4 qb = has_qbias ? float4(q_bias[ch4]) : float4(0.0f);
    float4 acc = float4(dw_b[ch4]);
    int wi = ch4;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= Hp) iy = reflect ? (2 * Hp - 2 - iy) : (Hp - 1);
        int row_off = iy * Wp;
        for (int kx = -3; kx <= 3; ++kx) {
            int ix = ox + kx;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= Wp) ix = reflect ? (2 * Wp - 2 - ix) : (Wp - 1);
            int r = q_map[row_off + ix];
            float4 val = (r >= 0) ? float4(q_src[r * C4 + ch4]) : qb;
            acc = fma(val, float4(dw_w[wi]), acc);
            wi += C3_4;
        }
    }
    int st = slot_tok[m];
    int slot = st / N;
    int tok = st - slot * N;
    q_win[((slot * Hh + h) * N + tok) * D4 + d4] = half4(acc);
}

// Fused 7x7 depthwise conv on sparse KV + alive-window partition + split K/V.
// Vectorized half4 along head_dim (requires D % 4 == 0).
kernel void dw7x7_kv_alive_split_fp16(
    device const half4* kv_src [[buffer(0)]],
    device const int* kv_map [[buffer(1)]],
    device const half4* kv_bias [[buffer(2)]],
    device const half4* dw_w [[buffer(3)]],
    device const half4* dw_b [[buffer(4)]],
    device const int* alive_ids [[buffer(5)]],
    device half4* k_win [[buffer(6)]],
    device half4* v_win [[buffer(7)]],
    constant int& Hp [[buffer(8)]],
    constant int& Wp [[buffer(9)]],
    constant int& w [[buffer(10)]],
    constant int& n_alive [[buffer(11)]],
    constant int& Hh [[buffer(12)]],
    constant int& D4 [[buffer(13)]],
    constant int& has_kvbias [[buffer(14)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int tok = int(gid.y);
    int sh_idx = int(gid.z);
    int N = w * w;
    if (d4 >= D4 || tok >= N || sh_idx >= n_alive * Hh) return;
    int slot = sh_idx / Hh;
    int h = sh_idx - slot * Hh;
    int C4 = Hh * D4;
    int C2_4 = 2 * C4;
    int C3_4 = 3 * C4;
    int ch4 = h * D4 + d4;
    int wid = alive_ids[slot];
    int nW = Wp / w;
    int oy = (wid / nW) * w + (tok / w);
    int ox = (wid - (wid / nW) * nW) * w + (tok - (tok / w) * w);
    bool reflect = (Hp > 3 && Wp > 3);
    float4 kb = has_kvbias ? float4(kv_bias[ch4]) : float4(0.0f);
    float4 vb = has_kvbias ? float4(kv_bias[C4 + ch4]) : float4(0.0f);
    float4 acc_k = float4(dw_b[C4 + ch4]);
    float4 acc_v = float4(dw_b[C2_4 + ch4]);
    int wi_k = C4 + ch4;
    int wi_v = C2_4 + ch4;
    for (int ky = -3; ky <= 3; ++ky) {
        int iy = oy + ky;
        if (iy < 0) iy = reflect ? -iy : 0;
        else if (iy >= Hp) iy = reflect ? (2 * Hp - 2 - iy) : (Hp - 1);
        int row_off = iy * Wp;
        for (int kx = -3; kx <= 3; ++kx) {
            int ix = ox + kx;
            if (ix < 0) ix = reflect ? -ix : 0;
            else if (ix >= Wp) ix = reflect ? (2 * Wp - 2 - ix) : (Wp - 1);
            int r = kv_map[row_off + ix];
            float4 vk = (r >= 0) ? float4(kv_src[r * C2_4 + ch4]) : kb;
            float4 vv = (r >= 0) ? float4(kv_src[r * C2_4 + C4 + ch4]) : vb;
            acc_k = fma(vk, float4(dw_w[wi_k]), acc_k);
            acc_v = fma(vv, float4(dw_w[wi_v]), acc_v);
            wi_k += C3_4;
            wi_v += C3_4;
        }
    }
    int out_idx = (sh_idx * N + tok) * D4 + d4;
    k_win[out_idx] = half4(acc_k);
    v_win[out_idx] = half4(acc_v);
}

// Scatter sparse active CSwin Q (K_act, H_all*D) into q_h (n_ac_pad, h_heads, H, D)
// and q_w (n_ar_pad, w_heads, W, D). Vectorized half4 along D.
kernel void cswin_scatter_q_active_fp16(
    device const half4* q_act [[buffer(0)]],
    device const int* idx_i32 [[buffer(1)]],
    device const int* col_slot [[buffer(2)]],
    device const int* row_slot [[buffer(3)]],
    device half4* q_h [[buffer(4)]],
    device half4* q_w [[buffer(5)]],
    constant int& H [[buffer(6)]],
    constant int& W [[buffer(7)]],
    constant int& h_heads [[buffer(8)]],
    constant int& w_heads [[buffer(9)]],
    constant int& D4 [[buffer(10)]],
    constant int& K [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int head = int(gid.y);
    int m = int(gid.z);
    int num_heads = h_heads + w_heads;
    if (d4 >= D4 || head >= num_heads || m >= K) return;
    int pos = idx_i32[m];
    int oy = pos / W;
    int ox = pos - oy * W;
    half4 val = q_act[(m * num_heads + head) * D4 + d4];
    if (head < h_heads) {
        int cs = col_slot[ox];
        if (cs >= 0) {
            q_h[((cs * h_heads + head) * H + oy) * D4 + d4] = val;
        }
    } else {
        int rs = row_slot[oy];
        if (rs >= 0) {
            int wh = head - h_heads;
            q_w[((rs * w_heads + wh) * W + ox) * D4 + d4] = val;
        }
    }
}

// Split sparse CSwin KV (N_kv, 2*num_heads*D) into alive H-strip K/V (n_ac_pad, h_heads, H, D)
// and alive W-strip K/V (n_ar_pad, w_heads, W, D). Vectorized half4 along D.
kernel void cswin_split_kv_h_alive_fp16(
    device const half4* kv_src [[buffer(0)]],
    device const int* kv_map [[buffer(1)]],
    device const int* alive_cols [[buffer(2)]],
    device half4* k_h [[buffer(3)]],
    device half4* v_h [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& W [[buffer(6)]],
    constant int& num_heads [[buffer(7)]],
    constant int& h_heads [[buffer(8)]],
    constant int& D4 [[buffer(9)]],
    constant int& n_ac [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int oy = int(gid.y);
    int ch_idx = int(gid.z);
    if (d4 >= D4 || oy >= H || ch_idx >= n_ac * h_heads) return;
    int cs = ch_idx / h_heads;
    int h = ch_idx - cs * h_heads;
    int ox = alive_cols[cs];
    int r = kv_map[oy * W + ox];
    int C4 = num_heads * D4;
    int base = r * 2 * C4 + h * D4 + d4;
    int out_idx = (ch_idx * H + oy) * D4 + d4;
    k_h[out_idx] = kv_src[base];
    v_h[out_idx] = kv_src[base + C4];
}

kernel void cswin_split_kv_w_alive_fp16(
    device const half4* kv_src [[buffer(0)]],
    device const int* kv_map [[buffer(1)]],
    device const int* alive_rows [[buffer(2)]],
    device half4* k_w [[buffer(3)]],
    device half4* v_w [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& W [[buffer(6)]],
    constant int& num_heads [[buffer(7)]],
    constant int& h_heads [[buffer(8)]],
    constant int& w_heads [[buffer(9)]],
    constant int& D4 [[buffer(10)]],
    constant int& n_ar [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int ox = int(gid.y);
    int rh_idx = int(gid.z);
    if (d4 >= D4 || ox >= W || rh_idx >= n_ar * w_heads) return;
    int rs = rh_idx / w_heads;
    int wh = rh_idx - rs * w_heads;
    int oy = alive_rows[rs];
    int r = kv_map[oy * W + ox];
    int C4 = num_heads * D4;
    int base = r * 2 * C4 + (h_heads + wh) * D4 + d4;
    int out_idx = (rh_idx * W + ox) * D4 + d4;
    k_w[out_idx] = kv_src[base];
    v_w[out_idx] = kv_src[base + C4];
}

// Gather active CSwin attention outputs from alive H/W strips + apply headwise sigmoid gate.
kernel void cswin_gather_active_gate_fp16(
    device const half4* attn_h [[buffer(0)]],
    device const half4* attn_w [[buffer(1)]],
    device const half* gate_act [[buffer(2)]],
    device const int* idx_i32 [[buffer(3)]],
    device const int* col_slot [[buffer(4)]],
    device const int* row_slot [[buffer(5)]],
    device half4* out_act [[buffer(6)]],
    constant int& H [[buffer(7)]],
    constant int& W [[buffer(8)]],
    constant int& h_heads [[buffer(9)]],
    constant int& w_heads [[buffer(10)]],
    constant int& D4 [[buffer(11)]],
    constant int& K [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int head = int(gid.y);
    int m = int(gid.z);
    int num_heads = h_heads + w_heads;
    if (d4 >= D4 || head >= num_heads || m >= K) return;
    int pos = idx_i32[m];
    int oy = pos / W;
    int ox = pos - oy * W;
    half4 a;
    if (head < h_heads) {
        int cs = col_slot[ox];
        a = attn_h[((cs * h_heads + head) * H + oy) * D4 + d4];
    } else {
        int rs = row_slot[oy];
        int wh = head - h_heads;
        a = attn_w[((rs * w_heads + wh) * W + ox) * D4 + d4];
    }
    float g = float(gate_act[m * num_heads + head]);
    float sig = float(half(1.0f / (1.0f + fast::exp(-g))));
    out_act[(m * num_heads + head) * D4 + d4] = half4(float4(a) * sig);
}

// Fused pad + cyclic shift (-sh,-sw) + alive-window partition + 2x2 spatial avg pool.
// Input: (1, Hin, Win, C) FP16, alive_ids: (n_alive,) int32.
// Output: (n_alive, (w/2)*(w/2), C) FP16. Vectorized half4 along C (C % 4 == 0, w % 2 == 0).
kernel void pad_roll_partition_alive_pool2_2d_fp16(
    device const half4* src [[buffer(0)]],
    device const int* alive_ids [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    constant uint& Hin [[buffer(3)]],
    constant uint& Win [[buffer(4)]],
    constant uint& Hp [[buffer(5)]],
    constant uint& Wp [[buffer(6)]],
    constant uint& C4 [[buffer(7)]],
    constant uint& w [[buffer(8)]],
    constant uint& sh [[buffer(9)]],
    constant uint& sw [[buffer(10)]],
    constant uint& n_alive [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x;
    uint ptok = gid.y;
    uint slot = gid.z;
    uint wh = w >> 1;
    uint Np = wh * wh;
    if (c4 >= C4 || ptok >= Np || slot >= n_alive) return;
    uint wid = uint(alive_ids[slot]);
    uint nW = Wp / w;
    uint py = ptok / wh;
    uint px = ptok - py * wh;
    uint ry0 = (wid / nW) * w + (py << 1);
    uint rx0 = (wid - (wid / nW) * nW) * w + (px << 1);
    float4 acc = float4(0.0f);
    for (uint dy = 0; dy < 2; ++dy) {
        uint sy = ry0 + dy + sh;
        if (sy >= Hp) sy -= Hp;
        if (sy < Hin) {
            uint row_off = sy * Win;
            for (uint dx = 0; dx < 2; ++dx) {
                uint sx = rx0 + dx + sw;
                if (sx >= Wp) sx -= Wp;
                if (sx < Win) {
                    acc += float4(src[(row_off + sx) * C4 + c4]);
                }
            }
        }
    }
    dst[(slot * Np + ptok) * C4 + c4] = half4(acc * 0.25f);
}

// Fused Stage-2 EXR cutout render: crop + asinh_to_linear + inverse linear adjust
// + average linear despill + BGRA NHWC float32 pack in one pass.
kernel void render_cutout_exr_bgra_f32(
    device const half* logits [[buffer(0)]],
    device float* bgra_out [[buffer(1)]],
    constant uint& H [[buffer(2)]],
    constant uint& W [[buffer(3)]],
    constant uint& pad_t [[buffer(4)]],
    constant uint& pad_l [[buffer(5)]],
    constant uint& H_out [[buffer(6)]],
    constant uint& W_out [[buffer(7)]],
    constant float& knee [[buffer(8)]],
    constant float& denom [[buffer(9)]],
    constant float& despill [[buffer(10)]],
    constant float& inv_gain [[buffer(11)]],
    constant float& inv_contrast [[buffer(12)]],
    constant float& pivot [[buffer(13)]],
    constant uint& has_adj [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint x = gid.x;
    uint y = gid.y;
    if (x >= W_out || y >= H_out) return;
    uint HW = H * W;
    uint p = (y + pad_t) * W + (x + pad_l);
    float a = clamp(float(logits[p]), 0.0f, 1.0f);
    float r = sinh(float(logits[HW + p]) * denom) * knee;
    float g = sinh(float(logits[2 * HW + p]) * denom) * knee;
    float b = sinh(float(logits[3 * HW + p]) * denom) * knee;
    if (has_adj) {
        r = (r * inv_gain - pivot) * inv_contrast + pivot;
        g = (g * inv_gain - pivot) * inv_contrast + pivot;
        b = (b * inv_gain - pivot) * inv_contrast + pivot;
    }
    if (despill > 0.0f) {
        float spill = max(0.0f, g - 0.5f * (r + b));
        float s = min(despill, 1.0f);
        r += (0.5f * s) * spill;
        g -= s * spill;
        b += (0.5f * s) * spill;
    }
    uint out_p = (y * W_out + x) * 4;
    bgra_out[out_p] = b;
    bgra_out[out_p + 1] = g;
    bgra_out[out_p + 2] = r;
    bgra_out[out_p + 3] = a;
}

#define INST(NAME, FN, T, ...) \
    template [[host_name(NAME)]] kernel void FN<T>(__VA_ARGS__);

INST("rms_bf16", rms_norm_simd, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant float&, uint, uint, uint)
INST("rms_fp16", rms_norm_simd, half, device const half*, device const half*, device half*, constant uint&, constant float&, uint, uint, uint)
INST("rms_multi_bf16", rms_norm_multi, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant float&, uint, uint, uint, uint, uint)
INST("rms_multi_fp16", rms_norm_multi, half, device const half*, device const half*, device half*, constant uint&, constant float&, uint, uint, uint, uint, uint)
INST("rms_rope_bf16", rms_norm_rope, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant float&, uint, uint, uint)
INST("rms_rope_fp16", rms_norm_rope, half, device const half*, device const half*, device const half*, device const half*, device half*, constant uint&, constant uint&, constant float&, uint, uint, uint)
INST("rope_bf16", rope_fwd, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, uint3)
INST("rope_fp16", rope_fwd, half, device const half*, device const half*, device const half*, device half*, constant uint&, constant uint&, uint3)
INST("silu_mul_bf16", silu_mul_split, bfloat, device const bfloat*, device bfloat*, constant uint&, uint2)
INST("silu_mul_fp16", silu_mul_split, half, device const half*, device half*, constant uint&, uint2)
INST("gather_bf16", gather_wt_batched, bfloat, device const bfloat*, device const int*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_fp16", gather_wt_batched, half, device const half*, device const int*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_qkv_bf16", gather_wt_qkv, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device const int*, device const int*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_qkv_fp16", gather_wt_qkv, half, device const half*, device const half*, device const half*, device const int*, device const int*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_bf16", scatter_wt_batched, bfloat, device const bfloat*, device const int*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_fp16", scatter_wt_batched, half, device const half*, device const int*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_bf16", gather_win, bfloat, device const bfloat*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_fp16", gather_win, half, device const half*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_qkv_bf16", gather_win_qkv, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device const int*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("gather_win_qkv_fp16", gather_win_qkv, half, device const half*, device const half*, device const half*, device const int*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_win_bf16", scatter_win, bfloat, device const bfloat*, device const int*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("scatter_win_fp16", scatter_win, half, device const half*, device const int*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_qkv_bf16", split_qkv, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_qkv_fp16", split_qkv, half, device const half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_kv_bf16", split_kv, bfloat, device const bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("split_kv_fp16", split_kv, half, device const half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("cswin_split_bf16", cswin_split_qkv_2d, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("cswin_split_fp16", cswin_split_qkv_2d, half, device const half*, device half*, device half*, device half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("cswin_unstrip_bf16", cswin_unstrip_gate_2d, bfloat, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("cswin_unstrip_fp16", cswin_unstrip_gate_2d, half, device const half*, device const half*, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_bf16", pad_roll_window_partition_2d, bfloat, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_fp16", pad_roll_window_partition_2d, half, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wp_qkv_bf16", window_partition_split_qkv_2d, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wp_qkv_fp16", window_partition_split_qkv_2d, half, device const half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_qkv_bf16", pad_roll_wp_qkv_2d, bfloat, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_wp_qkv_fp16", pad_roll_wp_qkv_2d, half, device const half*, device half*, device half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wunp_gate_rc_bf16", wunp_gate_roll_crop_2d, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("wunp_gate_rc_fp16", wunp_gate_roll_crop_2d, half, device const half*, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_fill_bf16", pad_roll_fill_2d, bfloat, device const bfloat*, device const bfloat*, device bfloat*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
INST("pad_roll_fill_fp16", pad_roll_fill_2d, half, device const half*, device const half*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint3)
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
    elif xc.dtype == torch.float16 and d % 4 == 0:
        lib.rms_norm_multi_v4_fp16(
            xc, wc, out, d // 4, float(eps), threads=(rows * 256, 1, 1), group_size=(256, 1, 1))
    else:
        fn = lib.rms_multi_bf16 if xc.dtype == torch.bfloat16 else lib.rms_multi_fp16
        fn(xc, wc, out, d, float(eps), threads=(rows * 256, 1, 1), group_size=(256, 1, 1))
    return out


def rms_norm_rope(
    x: torch.Tensor, weight: torch.Tensor, eps: float,
    cos: torch.Tensor, sin: torch.Tensor,
) -> torch.Tensor | None:
    if (x.device.type != "mps" or x.dtype not in _SUPPORTED_DTYPES
            or x.numel() == 0 or x.dim() < 2 or cos.dim() != 2 or sin.dim() != 2):
        return None
    n, d = x.shape[-2], x.shape[-1]
    if d > 256 or d % 2 != 0 or cos.shape != (n, d // 2) or sin.shape != (n, d // 2):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    wc = weight if (weight.dtype == xc.dtype and weight.is_contiguous()) else weight.to(xc.dtype).contiguous()
    cc = cos if (cos.dtype == xc.dtype and cos.is_contiguous()) else cos.to(xc.dtype).contiguous()
    sc = sin if (sin.dtype == xc.dtype and sin.is_contiguous()) else sin.to(xc.dtype).contiguous()
    out = torch.empty_like(xc)
    rows = xc.numel() // d
    fn = lib.rms_rope_bf16 if xc.dtype == torch.bfloat16 else lib.rms_rope_fp16
    fn(xc, wc, cc, sc, out, n, d, float(eps), threads=(rows * 32, 1, 1), group_size=(32, 1, 1))
    return out


def cswin_split_qkv_2d(
    qkv: torch.Tensor, num_heads: int, h_heads: int, head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if (qkv.device.type != "mps" or qkv.dtype not in _SUPPORTED_DTYPES
            or qkv.numel() == 0 or qkv.dim() != 4):
        return None
    b, h, w, c3 = qkv.shape
    if c3 != 3 * num_heads * head_dim or h_heads <= 0 or h_heads >= num_heads:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = qkv if qkv.is_contiguous() else qkv.contiguous()
    w_heads = num_heads - h_heads
    q_h = xc.new_empty((b * w, h_heads, h, head_dim))
    k_h = xc.new_empty((b * w, h_heads, h, head_dim))
    v_h = xc.new_empty((b * w, h_heads, h, head_dim))
    q_w = xc.new_empty((b * h, w_heads, w, head_dim))
    k_w = xc.new_empty((b * h, w_heads, w, head_dim))
    v_w = xc.new_empty((b * h, w_heads, w, head_dim))
    fn = lib.cswin_split_bf16 if xc.dtype == torch.bfloat16 else lib.cswin_split_fp16
    fn(xc, q_h, k_h, v_h, q_w, k_w, v_w, b, h, w, num_heads, h_heads, head_dim,
       threads=(head_dim, w, b * h * num_heads),
       group_size=(min(32, head_dim), min(8, w), 1))
    return q_h, k_h, v_h, q_w, k_w, v_w


def cswin_unstrip_gate_2d(
    attn_h: torch.Tensor, attn_w: torch.Tensor, gate_logits: torch.Tensor,
    b: int, h: int, w: int, num_heads: int, h_heads: int, head_dim: int,
) -> torch.Tensor | None:
    if (attn_h.device.type != "mps" or attn_h.dtype not in _SUPPORTED_DTYPES
            or attn_h.numel() == 0 or attn_w.dtype != attn_h.dtype):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    ah = attn_h if attn_h.is_contiguous() else attn_h.contiguous()
    aw = attn_w if attn_w.is_contiguous() else attn_w.contiguous()
    lc = gate_logits if (gate_logits.dtype == ah.dtype and gate_logits.is_contiguous()) else gate_logits.to(ah.dtype).contiguous()
    out = ah.new_empty((b, h, w, num_heads * head_dim))
    fn = lib.cswin_unstrip_bf16 if ah.dtype == torch.bfloat16 else lib.cswin_unstrip_fp16
    fn(ah, aw, lc, out, b, h, w, num_heads, h_heads, head_dim,
       threads=(head_dim, w, b * h * num_heads),
       group_size=(min(32, head_dim), min(8, w), 1))
    return out


def im2col_8x8_s4_p2(x: torch.Tensor) -> torch.Tensor | None:
    if (x.device.type != "mps" or x.dtype != torch.float16
            or x.numel() == 0 or x.dim() != 4):
        return None
    b, c, h, w = x.shape
    if h % 4 != 0 or w % 4 != 0:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    h_out, w_out = h // 4, w // 4
    bhw = b * h_out * w_out
    out = xc.new_empty((bhw, c * 64))
    lib.im2col_8x8_s4_p2_fp16(
        xc, out, b, c, h, w, h_out, w_out,
        threads=(64, c, bhw), group_size=(64, min(4, c), 1))
    return out


def depatch_overlap_add_fp16(
    patches: torch.Tensor, bias: torch.Tensor, out: torch.Tensor,
    band_r_start: int, band_r_count: int, y_start: int, y_count: int,
    total_rows: int, cols: int,
) -> bool:
    if (patches.device.type != "mps" or patches.dtype != torch.float16
            or out.dtype != torch.float16 or patches.numel() == 0):
        return False
    lib = _get_lib()
    if lib is None:
        return False
    pc = patches if patches.is_contiguous() else patches.contiguous()
    bc = bias if (bias.dtype == torch.float16 and bias.is_contiguous()) else bias.half().contiguous()
    w = cols * 16
    lib.depatch_overlap_add_fp16(
        pc, bc, out, band_r_start, band_r_count, y_start, y_count, total_rows, cols,
        threads=(w, y_count, 4), group_size=(min(16, w), min(16, y_count), 1))
    return True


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
    if uc.dtype == torch.float16 and c % 4 == 0:
        c4 = c // 4
        wx = (w + 3) // 4
        lib.dw_swiglu_7x7_fast_fp16(
            uc, wv, wg, bvc, bgc, gc, out, b, h, w, c4,
            threads=(c4, wx, b * h), group_size=(min(64, c4), min(4, wx), 1))
    else:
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
    if xc.dtype == torch.float16 and c % 4 == 0:
        c4 = c // 4
        wx = (w + 3) // 4
        lib.dw_conv_7x7_fast_fp16(
            xc, weight, bc, out, b, h, w, c4,
            threads=(c4, wx, b * h), group_size=(min(64, c4), min(4, wx), 1))
    else:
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
    covered_per_batch = len(full_idx)
    partial_tokens = 0
    for tc, items in sorted(by_len.items()):
        w_t = torch.tensor([w for w, _ in items], device=device, dtype=torch.int32)
        t_t = torch.tensor([tok for _, tok in items], device=device, dtype=torch.int32).contiguous()
        buckets.append((len(items), tc, w_t, t_t))
        partial_tokens += (len(items) // batch_windows) * tc
    return fi, tuple(buckets), covered_per_batch, partial_tokens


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
    fi, buckets, full_per_batch, partial_tokens = _region_buckets(
        num_windows, batch_windows, full_idx, groups, qc.device)
    fully_covered = (full_per_batch * n + partial_tokens) == (num_windows * n)
    out = torch.empty_like(qc) if fully_covered else torch.zeros_like(qc)
    if fi is not None:
        f_count, f_ids = fi
        gwfn = lib.gather_win_qkv_bf16 if qc.dtype == torch.bfloat16 else lib.gather_win_qkv_fp16
        swfn = lib.scatter_win_bf16 if qc.dtype == torch.bfloat16 else lib.scatter_win_fp16
        qf = qc.new_empty((f_count, h, n, d))
        kf = kc.new_empty((f_count, h, n, d))
        vf = vc.new_empty((f_count, h, n, d))
        thr = (d, n, f_count * h)
        gs = (min(32, d), min(8, n), 1)
        gwfn(qc, kc, vc, f_ids, qf, kf, vf, h, n, d, f_count, threads=thr, group_size=gs)
        attn = sdpa_fn(qf, kf, vf)
        ac = attn if attn.is_contiguous() else attn.contiguous()
        swfn(ac, f_ids, out, h, n, d, f_count, threads=thr, group_size=gs)
    gfn = lib.gather_qkv_bf16 if qc.dtype == torch.bfloat16 else lib.gather_qkv_fp16
    sfn = lib.scatter_bf16 if qc.dtype == torch.bfloat16 else lib.scatter_fp16
    for g_count, tc, w_t, t_t in buckets:
        qg = qc.new_empty((g_count, h, tc, d))
        kg = kc.new_empty((g_count, h, tc, d))
        vg = vc.new_empty((g_count, h, tc, d))
        thr = (d, tc, g_count * h)
        gs = (min(32, d), min(8, tc), 1)
        gfn(qc, kc, vc, w_t, t_t, qg, kg, vg, h, n, d, g_count, tc, threads=thr, group_size=gs)
        attn = sdpa_fn(qg, kg, vg)
        ac = attn if attn.is_contiguous() else attn.contiguous()
        sfn(ac, w_t, t_t, out, h, n, d, g_count, tc, threads=thr, group_size=gs)
    return out


def split_kv(kv: torch.Tensor, num_heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if kv.device.type != "mps" or kv.dtype not in _SUPPORTED_DTYPES or kv.numel() == 0:
        return None
    if kv.dim() < 2 or kv.shape[-1] != 2 * num_heads * head_dim:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = kv if kv.is_contiguous() else kv.contiguous()
    b_dims = xc.shape[:-2]
    n = xc.shape[-2]
    b = 1
    for dim_sz in b_dims:
        b *= dim_sz
    bh = b * num_heads
    k = xc.new_empty((*b_dims, num_heads, n, head_dim))
    v = xc.new_empty((*b_dims, num_heads, n, head_dim))
    fn = lib.split_kv_bf16 if xc.dtype == torch.bfloat16 else lib.split_kv_fp16
    fn(xc, k, v, n, num_heads, head_dim, bh,
       threads=(head_dim, n, bh), group_size=(min(32, head_dim), min(8, n), 1))
    return k, v


def scatter_q_active_fp16(
    q_act: torch.Tensor, slot_tok: torch.Tensor, n_alive: int, n_tok: int,
) -> torch.Tensor | None:
    if (q_act.device.type != "mps" or q_act.dtype != torch.float16 or q_act.dim() != 3
            or slot_tok.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    qc = q_act if q_act.is_contiguous() else q_act.contiguous()
    stc = slot_tok if (slot_tok.dtype == torch.int32 and slot_tok.is_contiguous()) else slot_tok.to(torch.int32).contiguous()
    k_act, num_heads, head_dim = qc.shape
    out = qc.new_zeros((n_alive, num_heads, n_tok, head_dim))
    lib.scatter_q_active_fp16(
        qc, stc, out, k_act, num_heads, n_tok, head_dim,
        threads=(head_dim, num_heads, k_act),
        group_size=(min(32, head_dim), min(8, num_heads), 1))
    return out


def gather_win_active_gate_fp16(
    attn_win: torch.Tensor, gate_act: torch.Tensor, slot_tok: torch.Tensor,
) -> torch.Tensor | None:
    if (attn_win.device.type != "mps" or attn_win.dtype != torch.float16 or attn_win.dim() != 4
            or slot_tok.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    ac = attn_win if attn_win.is_contiguous() else attn_win.contiguous()
    gc = gate_act if (gate_act.dtype == torch.float16 and gate_act.is_contiguous()) else gate_act.half().contiguous()
    stc = slot_tok if (slot_tok.dtype == torch.int32 and slot_tok.is_contiguous()) else slot_tok.to(torch.int32).contiguous()
    _, num_heads, n_tok, head_dim = ac.shape
    k_act = int(stc.shape[0])
    out = ac.new_empty((k_act, num_heads * head_dim))
    lib.gather_win_active_gate_fp16(
        ac, gc, stc, out, k_act, num_heads, n_tok, head_dim,
        threads=(head_dim, num_heads, k_act),
        group_size=(min(32, head_dim), min(8, num_heads), 1))
    return out


def sdpa_sparse_q_windows_fp16(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_buckets: tuple[tuple[int, int, torch.Tensor, torch.Tensor], ...],
    border_groups: tuple[tuple[int, int, torch.Tensor, torch.Tensor], ...],
    sdpa_fn,
    border_k_groups: tuple[tuple[int, torch.Tensor], ...] | None = None,
) -> torch.Tensor | None:
    """Run SDPA for alive Swin windows with bucketed active query counts + border groups."""
    if (q.device.type != "mps" or q.dtype != torch.float16
            or k.dtype != torch.float16 or v.dtype != torch.float16):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    qc = q if q.is_contiguous() else q.contiguous()
    kc = k if k.is_contiguous() else k.contiguous()
    vc = v if v.is_contiguous() else v.contiguous()
    _, h, n, d = qc.shape
    n_k = int(kc.shape[2])
    out = torch.empty_like(qc)
    for g_count, q_len, w_t, t_t in q_buckets:
        # Pad batch dim to multiple of 4 so MPSGraph reuses cached executables across frames.
        g_pad = ((g_count + 3) // 4) * 4
        if q_len == n and n_k == n:
            qg = qc.new_zeros((g_pad, h, n, d))
            kg = kc.new_zeros((g_pad, h, n, d))
            vg = vc.new_zeros((g_pad, h, n, d))
            thr = (d, n, g_count * h)
            gs = (min(32, d), min(8, n), 1)
            lib.gather_win_qkv_fp16(qc, kc, vc, w_t, qg, kg, vg, h, n, d, g_count, threads=thr, group_size=gs)
            attn = sdpa_fn(qg, kg, vg)
            ac = attn[:g_count].contiguous()
            lib.scatter_win_fp16(ac, w_t, out, h, n, d, g_count, threads=thr, group_size=gs)
        elif q_len == n:
            qg = qc.new_zeros((g_pad, h, n, d))
            kg = kc.new_zeros((g_pad, h, n_k, d))
            vg = vc.new_zeros((g_pad, h, n_k, d))
            thr_q = (d, n, g_count * h)
            gs_q = (min(32, d), min(8, n), 1)
            thr_k = (d, n_k, g_count * h)
            gs_k = (min(32, d), min(8, n_k), 1)
            lib.gather_win_fp16(qc, w_t, qg, h, n, d, g_count, threads=thr_q, group_size=gs_q)
            lib.gather_win_fp16(kc, w_t, kg, h, n_k, d, g_count, threads=thr_k, group_size=gs_k)
            lib.gather_win_fp16(vc, w_t, vg, h, n_k, d, g_count, threads=thr_k, group_size=gs_k)
            attn = sdpa_fn(qg, kg, vg)
            ac = attn[:g_count].contiguous()
            lib.scatter_win_fp16(ac, w_t, out, h, n, d, g_count, threads=thr_q, group_size=gs_q)
        else:
            qg = qc.new_zeros((g_pad, h, q_len, d))
            kg = kc.new_zeros((g_pad, h, n_k, d))
            vg = vc.new_zeros((g_pad, h, n_k, d))
            thr_q = (d, q_len, g_count * h)
            gs_q = (min(32, d), min(8, q_len), 1)
            thr_k = (d, n_k, g_count * h)
            gs_k = (min(32, d), min(8, n_k), 1)
            lib.gather_fp16(qc, w_t, t_t, qg, h, n, d, g_count, q_len, threads=thr_q, group_size=gs_q)
            lib.gather_win_fp16(kc, w_t, kg, h, n_k, d, g_count, threads=thr_k, group_size=gs_k)
            lib.gather_win_fp16(vc, w_t, vg, h, n_k, d, g_count, threads=thr_k, group_size=gs_k)
            attn = sdpa_fn(qg, kg, vg)
            ac = attn[:g_count].contiguous()
            lib.scatter_fp16(ac, w_t, t_t, out, h, n, d, g_count, q_len, threads=thr_q, group_size=gs_q)
    for gi, (g_count, tc, w_t, t_t) in enumerate(border_groups):
        g_pad = ((g_count + 3) // 4) * 4
        if n_k == n or border_k_groups is None:
            qg = qc.new_zeros((g_pad, h, tc, d))
            kg = kc.new_zeros((g_pad, h, tc, d))
            vg = vc.new_zeros((g_pad, h, tc, d))
            thr = (d, tc, g_count * h)
            gs = (min(32, d), min(8, tc), 1)
            lib.gather_qkv_fp16(qc, kc, vc, w_t, t_t, qg, kg, vg, h, n, d, g_count, tc, threads=thr, group_size=gs)
            attn = sdpa_fn(qg, kg, vg)
            ac = attn[:g_count].contiguous()
            lib.scatter_fp16(ac, w_t, t_t, out, h, n, d, g_count, tc, threads=thr, group_size=gs)
        else:
            tk_c, tk_t = border_k_groups[gi]
            qg = qc.new_zeros((g_pad, h, tc, d))
            kg = kc.new_zeros((g_pad, h, tk_c, d))
            vg = vc.new_zeros((g_pad, h, tk_c, d))
            thr_q = (d, tc, g_count * h)
            gs_q = (min(32, d), min(8, tc), 1)
            thr_k = (d, tk_c, g_count * h)
            gs_k = (min(32, d), min(8, tk_c), 1)
            lib.gather_fp16(qc, w_t, t_t, qg, h, n, d, g_count, tc, threads=thr_q, group_size=gs_q)
            lib.gather_fp16(kc, w_t, tk_t, kg, h, n_k, d, g_count, tk_c, threads=thr_k, group_size=gs_k)
            lib.gather_fp16(vc, w_t, tk_t, vg, h, n_k, d, g_count, tk_c, threads=thr_k, group_size=gs_k)
            attn = sdpa_fn(qg, kg, vg)
            ac = attn[:g_count].contiguous()
            lib.scatter_fp16(ac, w_t, t_t, out, h, n, d, g_count, tc, threads=thr_q, group_size=gs_q)
    return out


def pad_roll_fill_2d(
    src: torch.Tensor, fill: torch.Tensor | None, hp: int, wp: int,
    shift_h: int = 0, shift_w: int = 0,
) -> torch.Tensor | None:
    if src.device.type != "mps" or src.dtype not in _SUPPORTED_DTYPES or src.numel() == 0 or src.dim() != 4:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    sc = src if src.is_contiguous() else src.contiguous()
    b, h_in, w_in, c = sc.shape
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    if fill is not None:
        fc = fill if (fill.dtype == sc.dtype and fill.is_contiguous()) else fill.to(sc.dtype).contiguous()
        has_fill = 1
    else:
        fc = sc
        has_fill = 0
    out = sc.new_empty((b, hp, wp, c))
    fn = lib.pad_roll_fill_bf16 if sc.dtype == torch.bfloat16 else lib.pad_roll_fill_fp16
    fn(sc, fc, out, b, h_in, w_in, hp, wp, c, sh, sw, has_fill,
       threads=(c, wp, b * hp), group_size=(min(64, c), 1, 1))
    return out


def pad_roll_window_partition_split_qkv_2d(
    y: torch.Tensor, window_size: int, num_heads: int, head_dim: int,
    shift_h: int = 0, shift_w: int = 0,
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
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    nw_total = b * (hp // w) * (wp // w)
    n_tok = w * w
    q = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    k = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    v = yc.new_empty((nw_total, num_heads, n_tok, head_dim))
    fn = lib.pad_roll_wp_qkv_bf16 if yc.dtype == torch.bfloat16 else lib.pad_roll_wp_qkv_fp16
    fn(yc, q, k, v, b, h_in, w_in, hp, wp, w, sh, sw, num_heads, head_dim,
       threads=(head_dim, n_tok, nw_total * num_heads),
       group_size=(min(32, head_dim), min(8, n_tok), 1))
    return q, k, v


def window_unpartition_gate_roll_crop_2d(
    attn: torch.Tensor, gate_logits: torch.Tensor, window_size: int,
    h_out: int, w_out: int, hp: int, wp: int, b: int,
    shift_h: int = 0, shift_w: int = 0, *, gate_shifted: bool = False,
) -> torch.Tensor | None:
    if (attn.device.type != "mps" or attn.dtype not in _SUPPORTED_DTYPES
            or attn.numel() == 0 or attn.dim() != 4):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    ac = attn if attn.is_contiguous() else attn.contiguous()
    lc = (gate_logits if (gate_logits.dtype == ac.dtype and gate_logits.is_contiguous())
          else gate_logits.to(ac.dtype).contiguous())
    _, num_heads, _, head_dim = ac.shape
    w = int(window_size)
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    out = ac.new_empty((b, h_out, w_out, num_heads * head_dim))
    fn = lib.wunp_gate_rc_bf16 if ac.dtype == torch.bfloat16 else lib.wunp_gate_rc_fp16
    fn(ac, lc, out, b, h_out, w_out, hp, wp, w, sh, sw, num_heads, head_dim,
       1 if gate_shifted else 0,
       threads=(head_dim, w_out, b * h_out * num_heads),
       group_size=(min(32, head_dim), min(8, w_out), 1))
    return out


def gather_rows_fp16(x2d: torch.Tensor, idx_i32: torch.Tensor) -> torch.Tensor | None:
    if (x2d.device.type != "mps" or x2d.dtype != torch.float16 or x2d.dim() != 2
            or x2d.shape[1] % 4 != 0 or idx_i32.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x2d if x2d.is_contiguous() else x2d.contiguous()
    ic = idx_i32 if (idx_i32.dtype == torch.int32 and idx_i32.is_contiguous()) else idx_i32.to(torch.int32).contiguous()
    k = int(ic.shape[0])
    c = int(xc.shape[1])
    out = xc.new_empty((k, c))
    lib.gather_rows_fp16(xc, ic, out, c // 4, k,
                         threads=(c // 4, k), group_size=(min(64, c // 4), min(4, k)))
    return out


def scatter_rows_fp16(sub: torch.Tensor, idx_i32: torch.Tensor, total_rows: int) -> torch.Tensor | None:
    if (sub.device.type != "mps" or sub.dtype != torch.float16 or sub.dim() != 2
            or sub.shape[1] % 4 != 0 or idx_i32.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    sc = sub if sub.is_contiguous() else sub.contiguous()
    ic = idx_i32 if (idx_i32.dtype == torch.int32 and idx_i32.is_contiguous()) else idx_i32.to(torch.int32).contiguous()
    k = int(ic.shape[0])
    c = int(sc.shape[1])
    out = sc.new_zeros((int(total_rows), c))
    lib.scatter_rows_fp16(sc, ic, out, c // 4, k,
                          threads=(c // 4, k), group_size=(min(64, c // 4), min(4, k)))
    return out


def scatter_add_rows_fp16(sub: torch.Tensor, idx_i32: torch.Tensor, dst: torch.Tensor) -> bool:
    if (sub.device.type != "mps" or sub.dtype != torch.float16 or dst.dtype != torch.float16
            or sub.dim() != 2 or dst.dim() != 2 or sub.shape[1] != dst.shape[1]
            or sub.shape[1] % 4 != 0 or idx_i32.numel() == 0):
        return False
    lib = _get_lib()
    if lib is None:
        return False
    sc = sub if sub.is_contiguous() else sub.contiguous()
    ic = idx_i32 if (idx_i32.dtype == torch.int32 and idx_i32.is_contiguous()) else idx_i32.to(torch.int32).contiguous()
    k = int(ic.shape[0])
    c = int(sc.shape[1])
    lib.scatter_add_rows_fp16(sc, ic, dst, c // 4, k,
                              threads=(c // 4, k), group_size=(min(64, c // 4), min(4, k)))
    return True


def pad_roll_partition_alive_2d_fp16(
    x: torch.Tensor, alive_ids: torch.Tensor, window_size: int,
    hp: int, wp: int, shift_h: int = 0, shift_w: int = 0,
) -> torch.Tensor | None:
    if (x.device.type != "mps" or x.dtype != torch.float16 or x.dim() != 4
            or x.shape[0] != 1 or x.shape[-1] % 4 != 0 or alive_ids.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    ac = alive_ids if (alive_ids.dtype == torch.int32 and alive_ids.is_contiguous()) else alive_ids.to(torch.int32).contiguous()
    _, h, w_in, c = xc.shape
    w = int(window_size)
    n_alive = int(ac.shape[0])
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    out = xc.new_empty((n_alive, w * w, c))
    lib.pad_roll_partition_alive_2d_fp16(
        xc, ac, out, h, w_in, hp, wp, c // 4, w, sh, sw, n_alive,
        threads=(c // 4, w * w, n_alive), group_size=(min(64, c // 4), min(4, w * w), 1))
    return out


def unpartition_alive_roll_crop_2d_fp16(
    windows: torch.Tensor, win_slot: torch.Tensor, window_size: int,
    h_out: int, w_out: int, hp: int, wp: int, shift_h: int = 0, shift_w: int = 0,
) -> torch.Tensor | None:
    if (windows.device.type != "mps" or windows.dtype != torch.float16
            or windows.shape[-1] % 4 != 0 or windows.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    wc = windows if windows.is_contiguous() else windows.contiguous()
    sc = win_slot if (win_slot.dtype == torch.int32 and win_slot.is_contiguous()) else win_slot.to(torch.int32).contiguous()
    c = int(wc.shape[-1])
    w = int(window_size)
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    out = wc.new_empty((1, h_out, w_out, c))
    lib.unpartition_alive_roll_crop_2d_fp16(
        wc, sc, out[0], h_out, w_out, hp, wp, c // 4, w, sh, sw,
        threads=(c // 4, w_out, h_out), group_size=(min(64, c // 4), 1, 1))
    return out


def im2col_32x32_s16_p8_sparse_fp16(
    x: torch.Tensor, tok_idx: torch.Tensor,
) -> torch.Tensor | None:
    if (x.device.type != "mps" or x.dtype != torch.float16 or x.dim() != 4
            or x.shape[0] != 1 or tok_idx.numel() == 0):
        return None
    _, c, h, w = x.shape
    if h % 16 != 0 or w % 16 != 0:
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    ic = tok_idx if (tok_idx.dtype == torch.int32 and tok_idx.is_contiguous()) else tok_idx.to(torch.int32).contiguous()
    m = int(ic.shape[0])
    w_out = w // 16
    out = xc.new_empty((m, c * 1024))
    lib.im2col_32x32_s16_p8_sparse_fp16(
        xc, ic, out, c, h, w, w_out, m,
        threads=(1024, c, m), group_size=(64, min(4, c), 1))
    return out


def depatch_sparse_overlap_add_fp16(
    patches: torch.Tensor, tok_map: torch.Tensor, bias: torch.Tensor,
    out: torch.Tensor, total_rows: int, cols: int,
) -> bool:
    if (patches.device.type != "mps" or patches.dtype != torch.float16
            or out.dtype != torch.float16 or patches.numel() == 0):
        return False
    lib = _get_lib()
    if lib is None:
        return False
    pc = patches if patches.is_contiguous() else patches.contiguous()
    mc = tok_map if (tok_map.dtype == torch.int32 and tok_map.is_contiguous()) else tok_map.to(torch.int32).contiguous()
    bc = bias if (bias.dtype == torch.float16 and bias.is_contiguous()) else bias.half().contiguous()
    w = cols * 16
    h = total_rows * 16
    lib.depatch_sparse_overlap_add_fp16(
        pc, mc, bc, out, total_rows, cols,
        threads=(w, h, 4), group_size=(min(16, w), min(16, h), 1))
    return True


def aux_alpha_minmax16_fp16(
    patches: torch.Tensor, bias0: float, rows: int, cols: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (patches.device.type != "mps" or patches.dtype != torch.float16
            or patches.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    pc = patches if patches.is_contiguous() else patches.contiguous()
    max_out = patches.new_empty((rows, cols), dtype=torch.float32)
    min_out = patches.new_empty((rows, cols), dtype=torch.float32)
    lib.aux_alpha_minmax16_fp16(
        pc, max_out, min_out, float(bias0), rows, cols,
        threads=(cols, rows), group_size=(min(16, cols), min(16, rows)))
    return max_out, min_out


def apply_sparse_replacements_fp16(
    out_raw: torch.Tensor, rgb_flat: torch.Tensor, rep_flags: torch.Tensor,
) -> bool:
    if (out_raw.device.type != "mps" or out_raw.dtype != torch.float16
            or rgb_flat.dtype != torch.float16 or out_raw.dim() != 4
            or out_raw.shape[0] != 1 or out_raw.shape[1] != 4
            or rgb_flat.shape[0] != 1 or rgb_flat.shape[1] != 3):
        return False
    lib = _get_lib()
    if lib is None:
        return False
    if not out_raw.is_contiguous():
        return False
    rc = rgb_flat if rgb_flat.is_contiguous() else rgb_flat.contiguous()
    fc = rep_flags if (rep_flags.dtype == torch.int32 and rep_flags.is_contiguous()) else rep_flags.to(torch.int32).contiguous()
    h, w = int(out_raw.shape[2]), int(out_raw.shape[3])
    w16 = w // 16
    lib.apply_sparse_replacements_fp16(
        out_raw[0], rc[0], fc, h, w, w16,
        threads=(w, h), group_size=(min(16, w), min(16, h)))
    return True


def dw7x7_q_active_to_win_fp16(
    q_src: torch.Tensor, q_map: torch.Tensor, q_bias: torch.Tensor | None,
    dw_w_packed: torch.Tensor, dw_b: torch.Tensor,
    slot_tok: torch.Tensor, act_ryx: torch.Tensor,
    hp: int, wp: int, n_alive: int, num_heads: int, n_tok: int, head_dim: int,
) -> torch.Tensor | None:
    if (q_src.device.type != "mps" or q_src.dtype != torch.float16
            or dw_w_packed.dtype != torch.float16 or slot_tok.numel() == 0
            or int(head_dim) % 4 != 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    qc = q_src if q_src.is_contiguous() else q_src.contiguous()
    mc = q_map if (q_map.dtype == torch.int32 and q_map.is_contiguous()) else q_map.to(torch.int32).contiguous()
    bc = q_bias.contiguous() if q_bias is not None else qc.new_empty((4,))
    wc = dw_w_packed if dw_w_packed.is_contiguous() else dw_w_packed.contiguous()
    dbc = dw_b if dw_b.is_contiguous() else dw_b.contiguous()
    stc = slot_tok if (slot_tok.dtype == torch.int32 and slot_tok.is_contiguous()) else slot_tok.to(torch.int32).contiguous()
    ryxc = act_ryx if (act_ryx.dtype == torch.int32 and act_ryx.is_contiguous()) else act_ryx.to(torch.int32).contiguous()
    k = int(stc.shape[0])
    d4 = int(head_dim) // 4
    q_win = qc.new_zeros((int(n_alive), int(num_heads), int(n_tok), int(head_dim)))
    lib.dw7x7_q_active_to_win_fp16(
        qc, mc, bc, wc, dbc, stc, ryxc, q_win,
        int(hp), int(wp), k, int(num_heads), int(n_tok), d4,
        1 if q_bias is not None else 0,
        threads=(d4, int(num_heads), k),
        group_size=(min(32, d4), min(8, int(num_heads)), 1))
    return q_win


def dw7x7_kv_alive_split_fp16(
    kv_src: torch.Tensor, kv_map: torch.Tensor, kv_bias: torch.Tensor | None,
    dw_w_packed: torch.Tensor, dw_b: torch.Tensor,
    alive_ids: torch.Tensor,
    hp: int, wp: int, window_size: int, num_heads: int, head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (kv_src.device.type != "mps" or kv_src.dtype != torch.float16
            or dw_w_packed.dtype != torch.float16 or alive_ids.numel() == 0
            or int(head_dim) % 4 != 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    kvc = kv_src if kv_src.is_contiguous() else kv_src.contiguous()
    mc = kv_map if (kv_map.dtype == torch.int32 and kv_map.is_contiguous()) else kv_map.to(torch.int32).contiguous()
    bc = kv_bias.contiguous() if kv_bias is not None else kvc.new_empty((4,))
    wc = dw_w_packed if dw_w_packed.is_contiguous() else dw_w_packed.contiguous()
    dbc = dw_b if dw_b.is_contiguous() else dw_b.contiguous()
    ac = alive_ids if (alive_ids.dtype == torch.int32 and alive_ids.is_contiguous()) else alive_ids.to(torch.int32).contiguous()
    n_alive = int(ac.shape[0])
    w = int(window_size)
    n_tok = w * w
    d4 = int(head_dim) // 4
    k_win = kvc.new_empty((n_alive, int(num_heads), n_tok, int(head_dim)))
    v_win = kvc.new_empty((n_alive, int(num_heads), n_tok, int(head_dim)))
    lib.dw7x7_kv_alive_split_fp16(
        kvc, mc, bc, wc, dbc, ac, k_win, v_win,
        int(hp), int(wp), w, n_alive, int(num_heads), d4,
        1 if kv_bias is not None else 0,
        threads=(d4, n_tok, n_alive * int(num_heads)),
        group_size=(min(32, d4), min(8, n_tok), 1))
    return k_win, v_win


def cswin_scatter_q_active_fp16(
    q_act: torch.Tensor, idx_i32: torch.Tensor,
    col_slot: torch.Tensor, row_slot: torch.Tensor,
    h: int, w: int, h_heads: int, w_heads: int, head_dim: int,
    n_ac_pad: int, n_ar_pad: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (q_act.device.type != "mps" or q_act.dtype != torch.float16
            or int(head_dim) % 4 != 0 or idx_i32.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    qc = q_act if q_act.is_contiguous() else q_act.contiguous()
    ic = idx_i32 if (idx_i32.dtype == torch.int32 and idx_i32.is_contiguous()) else idx_i32.to(torch.int32).contiguous()
    cc = col_slot if (col_slot.dtype == torch.int32 and col_slot.is_contiguous()) else col_slot.to(torch.int32).contiguous()
    rc = row_slot if (row_slot.dtype == torch.int32 and row_slot.is_contiguous()) else row_slot.to(torch.int32).contiguous()
    k = int(ic.shape[0])
    d4 = int(head_dim) // 4
    num_heads = int(h_heads) + int(w_heads)
    q_h = qc.new_zeros((int(n_ac_pad), int(h_heads), int(h), int(head_dim)))
    q_w = qc.new_zeros((int(n_ar_pad), int(w_heads), int(w), int(head_dim)))
    lib.cswin_scatter_q_active_fp16(
        qc, ic, cc, rc, q_h, q_w,
        int(h), int(w), int(h_heads), int(w_heads), d4, k,
        threads=(d4, num_heads, k),
        group_size=(min(32, d4), min(8, num_heads), 1))
    return q_h, q_w


def cswin_split_kv_alive_fp16(
    kv_src: torch.Tensor, kv_map: torch.Tensor,
    alive_cols: torch.Tensor, alive_rows: torch.Tensor,
    h: int, w: int, h_heads: int, w_heads: int, head_dim: int,
    n_ac_pad: int, n_ar_pad: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if (kv_src.device.type != "mps" or kv_src.dtype != torch.float16
            or int(head_dim) % 4 != 0 or alive_cols.numel() == 0 or alive_rows.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    kvc = kv_src if kv_src.is_contiguous() else kv_src.contiguous()
    mc = kv_map if (kv_map.dtype == torch.int32 and kv_map.is_contiguous()) else kv_map.to(torch.int32).contiguous()
    ac = alive_cols if (alive_cols.dtype == torch.int32 and alive_cols.is_contiguous()) else alive_cols.to(torch.int32).contiguous()
    ar = alive_rows if (alive_rows.dtype == torch.int32 and alive_rows.is_contiguous()) else alive_rows.to(torch.int32).contiguous()
    n_ac = int(ac.shape[0])
    n_ar = int(ar.shape[0])
    d4 = int(head_dim) // 4
    num_heads = int(h_heads) + int(w_heads)
    k_h = kvc.new_zeros((int(n_ac_pad), int(h_heads), int(h), int(head_dim)))
    v_h = kvc.new_zeros((int(n_ac_pad), int(h_heads), int(h), int(head_dim)))
    k_w = kvc.new_zeros((int(n_ar_pad), int(w_heads), int(w), int(head_dim)))
    v_w = kvc.new_zeros((int(n_ar_pad), int(w_heads), int(w), int(head_dim)))
    lib.cswin_split_kv_h_alive_fp16(
        kvc, mc, ac, k_h, v_h,
        int(h), int(w), num_heads, int(h_heads), d4, n_ac,
        threads=(d4, int(h), n_ac * int(h_heads)),
        group_size=(min(32, d4), min(8, int(h)), 1))
    lib.cswin_split_kv_w_alive_fp16(
        kvc, mc, ar, k_w, v_w,
        int(h), int(w), num_heads, int(h_heads), int(w_heads), d4, n_ar,
        threads=(d4, int(w), n_ar * int(w_heads)),
        group_size=(min(32, d4), min(8, int(w)), 1))
    return k_h, v_h, k_w, v_w


def cswin_gather_active_gate_fp16(
    attn_h: torch.Tensor, attn_w: torch.Tensor, gate_act: torch.Tensor,
    idx_i32: torch.Tensor, col_slot: torch.Tensor, row_slot: torch.Tensor,
    h: int, w: int, h_heads: int, w_heads: int, head_dim: int,
) -> torch.Tensor | None:
    if (attn_h.device.type != "mps" or attn_h.dtype != torch.float16
            or int(head_dim) % 4 != 0 or idx_i32.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    ah = attn_h if attn_h.is_contiguous() else attn_h.contiguous()
    aw = attn_w if attn_w.is_contiguous() else attn_w.contiguous()
    gc = gate_act if gate_act.is_contiguous() else gate_act.contiguous()
    ic = idx_i32 if (idx_i32.dtype == torch.int32 and idx_i32.is_contiguous()) else idx_i32.to(torch.int32).contiguous()
    cc = col_slot if (col_slot.dtype == torch.int32 and col_slot.is_contiguous()) else col_slot.to(torch.int32).contiguous()
    rc = row_slot if (row_slot.dtype == torch.int32 and row_slot.is_contiguous()) else row_slot.to(torch.int32).contiguous()
    k = int(ic.shape[0])
    d4 = int(head_dim) // 4
    num_heads = int(h_heads) + int(w_heads)
    out_act = ah.new_empty((k, num_heads * int(head_dim)))
    lib.cswin_gather_active_gate_fp16(
        ah, aw, gc, ic, cc, rc, out_act,
        int(h), int(w), int(h_heads), int(w_heads), d4, k,
        threads=(d4, num_heads, k),
        group_size=(min(32, d4), min(8, num_heads), 1))
    return out_act


def pad_roll_partition_alive_pool2_2d_fp16(
    x: torch.Tensor, alive_ids: torch.Tensor, window_size: int,
    hp: int, wp: int, shift_h: int = 0, shift_w: int = 0,
) -> torch.Tensor | None:
    w = int(window_size)
    if (x.device.type != "mps" or x.dtype != torch.float16 or x.dim() != 4
            or x.shape[0] != 1 or x.shape[-1] % 4 != 0 or w % 2 != 0
            or alive_ids.numel() == 0):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    ac = alive_ids if (alive_ids.dtype == torch.int32 and alive_ids.is_contiguous()) else alive_ids.to(torch.int32).contiguous()
    _, h, w_in, c = xc.shape
    n_alive = int(ac.shape[0])
    sh = int(shift_h) % hp
    sw = int(shift_w) % wp
    wh = w // 2
    n_p = wh * wh
    out = xc.new_empty((n_alive, n_p, c))
    lib.pad_roll_partition_alive_pool2_2d_fp16(
        xc, ac, out, h, w_in, hp, wp, c // 4, w, sh, sw, n_alive,
        threads=(c // 4, n_p, n_alive), group_size=(min(64, c // 4), min(4, n_p), 1))
    return out


def render_cutout_exr_bgra_f32(
    logits: torch.Tensor, pad_t: int, pad_l: int, h_out: int, w_out: int,
    *, knee: float, denom: float, despill: float,
    gain: float = 1.0, contrast: float = 1.0, pivot: float = 0.18,
) -> torch.Tensor | None:
    if (logits.device.type != "mps" or logits.dtype != torch.float16
            or logits.dim() != 4 or logits.shape[0] != 1 or logits.shape[1] != 4):
        return None
    lib = _get_lib()
    if lib is None:
        return None
    lc = logits if logits.is_contiguous() else logits.contiguous()
    _, _, h, w = lc.shape
    has_adj = int(abs(gain - 1.0) > 1e-6 or abs(contrast - 1.0) > 1e-6)
    inv_gain = (1.0 / gain) if has_adj else 1.0
    inv_contrast = (1.0 / contrast) if has_adj else 1.0
    out = lc.new_empty((1, int(h_out), int(w_out), 4), dtype=torch.float32)
    lib.render_cutout_exr_bgra_f32(
        lc[0], out[0], int(h), int(w), int(pad_t), int(pad_l),
        int(h_out), int(w_out), float(knee), float(denom), float(despill),
        float(inv_gain), float(inv_contrast), float(pivot), has_adj,
        threads=(int(w_out), int(h_out)),
        group_size=(min(16, int(w_out)), min(16, int(h_out))))
    return out
