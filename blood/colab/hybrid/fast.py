"""Fused NVRTC CUDA kernels, 4/8-bit block dense weights, and launch-ahead Mode-B GPU engine.

Implements the GPU-side decode path for DeepSeek-V4.1-Flash-1214 (blood/engine/layer/layer.blood)
with NVRTC-compiled CUDA kernels (also host-compilable via g++ for CPU unit tests):

- Fused hyper-connection mix (RMS of 4*n, 24 dot products, sigmoid/softmax, Sinkhorn 20 rounds)
- Fused stream gather + RMSNorm + BF16 cast (+ optional int8 activation quantization)
- Fused q_a + kv BF16 GEMV and fused qr norm + kv norm + RoPE + FP16 ring store
- Hand-written BF16 GEMV kernels for K <= 9 with fused epilogues (q_b + RoPE, grouped out_a,
  out_b + hc_post, shared expert gate+up+SiLU-clamp, router)
- Block-quantized dense weights reproducing CPU presets bit-for-bit:
  * fast4 (experts.fast_pack BITS4, 4.25 bits/weight)
  * fast8 (experts.fast_pack BITS8, 8.25 bits/weight)
  * pair4 (pair_dense.blood PAIR4 2D codebook, 4.25 bits/weight)
  * bf16  (selectable unquantized reference)
- Fused attention over window (up to 128) + chosen compressed rows (up to 512) + sink + undo-RoPE
- Fused router scores (sqrt(softplus)) + bias + top-6 (tie-broken by lower index) + weights
  + GPU-side hot/cold routing plan
- Strip-cooperative bit-exact r3 routed expert kernels (HotKernelFast) + fused combine + hc_post
- Launch-ahead 40-layer Mode-B engine (FastEngine) with double-buffered host transfers and
  per-part GPU/host timeline accounting.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from blood.colab import mode_b_bench as mb

HC = 4
MIX = 24
TOP = 6
EPS = 1e-20

# Exact PAIR4 codebook (256 pairs of signed int8) and unit from blood/engine/layer/fake_quant.blood.
PAIR4_TABLE = np.array([
    2, -120, -37, -119, 42, -111, 17, -102, -66, -101, 77, -101, -21, -100, -4, -95, -44, -89, 31, -89,
    54, -88, 10, -84, -25, -83, -7, -79, -87, -77, 78, -77, 24, -75, 42, -75, -62, -74, -39, -71,
    7, -71, -20, -70, 62, -67, -6, -65, 19, -63, 33, -63, 107, -63, -30, -61, 48, -61, -49, -60,
    6, -59, -17, -57, 82, -57, -82, -56, -64, -53, -5, -53, 15, -52, 26, -52, 39, -52, -109, -51,
    -38, -50, 66, -50, -25, -49, 52, -49, 6, -47, -51, -45, -13, -45, -2, -42, 18, -42, 32, -42,
    44, -41, 80, -41, -31, -40, 104, -40, -75, -38, -20, -38, -40, -37, 8, -37, 57, -37, -62, -36,
    -10, -35, -94, -34, 25, -34, -50, -33, 37, -33, 68, -33, 0, -32, 16, -31, -29, -30, -18, -29,
    48, -28, 7, -27, 30, -27, -8, -26, 86, -26, -41, -25, 22, -24, -68, -23, -54, -23, 59, -23,
    -83, -22, 39, -22, -22, -21, 0, -21, 15, -21, -31, -20, -13, -20, 73, -20, -113, -19, 7, -18,
    48, -18, 101, -18, 29, -17, -38, -15, 123, -15, -48, -14, -6, -14, 21, -14, -61, -13, -16, -12,
    3, -12, 38, -12, -25, -11, 56, -11, 68, -11, -75, -10, 12, -10, 86, -9, -92, -8, 29, -8,
    -33, -7, 46, -7, -11, -6, -42, -5, -3, -5, 21, -5, -19, -4, 5, -4, -53, -3, 13, -2,
    37, -2, 62, -2, -64, 0, -27, 0, 53, 0, 29, 1, 74, 1, -11, 2, 103, 2, -3, 3,
    21, 3, -45, 4, -35, 4, 5, 4, 44, 4, -107, 5, -77, 5, -20, 6, 14, 6, -55, 8,
    35, 8, 61, 8, 86, 8, 27, 10, -27, 11, -14, 11, -7, 11, 52, 11, -90, 12, 1, 12,
    9, 12, -66, 13, -43, 13, 18, 13, 72, 14, 42, 15, -34, 16, -20, 16, 26, 18, 34, 18,
    5, 19, -127, 20, -53, 20, -11, 20, -4, 20, 12, 20, 61, 20, 49, 21, 122, 21, -26, 22,
    97, 22, -43, 23, 79, 23, -78, 24, 19, 24, -62, 25, 30, 26, -33, 27, -16, 27, 3, 27,
    40, 27, -100, 29, 12, 29, -6, 30, 53, 31, 22, 32, 67, 32, -53, 33, -42, 33, -24, 33,
    4, 35, -68, 36, 33, 36, -14, 37, 15, 38, 43, 38, 83, 38, -32, 39, -85, 41, -3, 41,
    55, 41, 24, 42, 104, 42, 7, 43, -43, 44, -23, 44, -13, 46, -56, 47, 34, 47, 69, 47,
    15, 49, -69, 50, 45, 50, -32, 51, 4, 51, -6, 53, 58, 54, -105, 55, 24, 55, -45, 56,
    -20, 56, 84, 57, 13, 59, 36, 60, -80, 61, -59, 62, -33, 63, 2, 63, -10, 64, 49, 65,
    67, 66, 24, 67, 108, 67, -21, 69, -46, 72, 11, 72, -3, 74, 38, 75, -65, 79, -32, 79,
    57, 81, 23, 82, -89, 83, -14, 83, 83, 83, 5, 87, -44, 91, 40, 91, -24, 95, 19, 100,
    -5, 101, 63, 104, -60, 106, -29, 115, 37, 118, 4, 124,
], dtype=np.int8)
PAIR4_UNIT_BITS = 1019827988
PAIR4_UNIT = float(np.uint32(PAIR4_UNIT_BITS).view(np.float32))
PAIR4_SIDE = 401

_PAIR4_CELLS_CACHE: np.ndarray | None = None


def pair4_cells() -> np.ndarray:
    """Voronoi cell table [401*401] uint8, exact port of pair_cells(PAIR4) in fake_quant.blood."""
    global _PAIR4_CELLS_CACHE
    if _PAIR4_CELLS_CACHE is not None:
        return _PAIR4_CELLS_CACHE
    table = PAIR4_TABLE.astype(np.int32).reshape(256, 2)
    tx, ty = table[:, 0], table[:, 1]
    cells = np.zeros((PAIR4_SIDE, PAIR4_SIDE), dtype=np.uint8)
    # Vectorized exact tie-breaking (lowest code index on ties): argmin returns first minimum.
    ys = np.arange(-200, 201, dtype=np.int32)
    # For each row x in -200..200, dist^2 = (x - tx)^2 + (y - ty)^2.
    # Evaluate in chunks of rows to keep memory tiny (~8 MB).
    dy2 = (ys[:, None] - ty[None, :]) ** 2  # [401, 256]
    xs = np.arange(-200, 201, dtype=np.int32)
    dx2 = (xs[:, None] - tx[None, :]) ** 2  # [401, 256]
    for r0 in range(0, PAIR4_SIDE, 32):
        r1 = min(r0 + 32, PAIR4_SIDE)
        d2 = dx2[r0:r1, None, :] + dy2[None, :, :]  # [chunk, 401, 256]
        cells[r0:r1] = np.argmin(d2, axis=2).astype(np.uint8)
    _PAIR4_CELLS_CACHE = cells.reshape(-1)
    return _PAIR4_CELLS_CACHE


def make_rope_freqs(
    rot: int,
    base: float = 10000.0,
    yarn: bool = False,
    factor: float = 16.0,
    ctx_orig: int = 65536,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Frequency table [rot//2] float32 and mscale matching Rope.plain / Rope.yarn in num.blood."""
    theta_scale = np.float32(math.pow(base, -2.0 / rot))
    if not yarn:
        freqs = np.empty(rot // 2, dtype=np.float32)
        t = np.float32(1.0)
        for p in range(rot // 2):
            freqs[p] = t
            t = np.float32(t * theta_scale)
        return freqs, 1.0
    pi = np.uint32(0x40490FDB).view(np.float32)

    def corr_dim(r_val: float) -> np.float32:
        return np.float32(
            np.float32(rot) * np.float32(math.log(float(ctx_orig) / (r_val * 2.0 * float(pi))))
            / np.float32(2.0 * math.log(base))
        )

    freq_scale = np.float32(1.0 / factor)
    low = float(max(0.0, math.floor(float(corr_dim(beta_fast)))))
    high = float(min(rot - 1.0, math.ceil(float(corr_dim(beta_slow)))))
    denom = max(0.001, high - low)
    log_inv = math.log(1.0 / float(freq_scale))
    attn = 1.0 / (0.1 * log_inv + 1.0)
    mscale = float(np.float32(attn * (0.1 * log_inv + 1.0)))
    freqs = np.empty(rot // 2, dtype=np.float32)
    t = np.float32(1.0)
    for p in range(rot // 2):
        y = (float(p) - low) / denom
        mix = 1.0 - min(1.0, max(0.0, y))
        freqs[p] = np.float32(float(t) * (float(freq_scale) * (1.0 - mix) + mix))
        t = np.float32(t * theta_scale)
    return freqs, mscale


# ======================================================================================
# CUDA / Host-compilable kernel source
# ======================================================================================
# All core arithmetic lives in FN helpers shared verbatim between CUDA (NVRTC) and
# Host (g++ -O2 -ffp-contract=off). On CUDA, kernels use vectorized 128-bit loads,
# warp butterfly shuffles, shared-memory reductions, and dp4a integer dot products.

FAST_KERNEL = r"""
#ifndef HOST
#define ENTRY extern "C" __global__ void
#define FN static __device__ __forceinline__
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#define ENTRY static void
#define FN static inline
#endif

typedef unsigned char u8;
typedef signed char s8;
typedef unsigned short u16;
typedef short s16;
typedef unsigned int u32;
typedef int s32;
typedef unsigned long long u64;
typedef long long s64;

FN u32 bits_of(float f) { union { float f; u32 u; } c; c.f = f; return c.u; }
FN float float_of(u32 u) { union { float f; u32 u; } c; c.u = u; return c.f; }
FN float bf16_to_f32(u16 h) { return float_of((u32)h << 16); }
FN u16 f32_to_bf16(float f) {
    u32 u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
FN float fp16_to_f32(u16 h) {
#ifndef HOST
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#else
    u32 sign = (u32)(h >> 15) << 31;
    u32 exp = (h >> 10) & 31u;
    u32 mant = h & 1023u;
    if (exp == 0) {
        if (mant == 0) return float_of(sign);
        float v = (float)mant * 5.960464477539063e-8f; // 2^-24
        return sign ? -v : v;
    }
    if (exp == 31) return float_of(sign | 0x7f800000u | (mant << 13));
    return float_of(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}
FN u16 f32_to_fp16(float f) {
#ifndef HOST
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
#else
    u32 u = bits_of(f);
    u32 sign = (u >> 16) & 0x8000u;
    u32 mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return (u16)(sign | 0x7e00u | ((mag >> 13) & 0x01ffu));
    if (mag >= 0x47800000u) return (u16)(sign | 0x7c00u);
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return (u16)sign;
        u32 shift = 113u - (mag >> 23);
        u32 mant = (mag & 0x7fffffu) | 0x800000u;
        u32 q = mant >> (shift + 13u);
        u32 rem = mant & ((1u << (shift + 13u)) - 1u);
        u32 half = 1u << (shift + 12u);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (u16)(sign | q);
    }
    u32 exp = (mag >> 23) - 112u;
    u32 mant = mag & 0x7fffffu;
    u32 q = mant >> 13;
    u32 rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 1024u) { q = 0; exp++; }
    }
    if (exp >= 31u) return (u16)(sign | 0x7c00u);
    return (u16)(sign | (exp << 10) | q);
#endif
}

FN float scale_of_byte(u8 b) { return float_of(((u32)b << 20) + (96u << 23)); }
FN u8 scale_byte(float s, int above) {
    u32 bits = bits_of(s) + (above ? 0xfffffu : 0x80000u);
    if (bits < (96u << 23)) return 0;
    u32 idx = (bits >> 20) - (96u << 3);
    return (u8)(idx > 255u ? 255u : idx);
}

#ifdef HOST
FN int dp4a_ss(u32 a, u32 b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(s8)(a >> (8 * i)) * (int)(s8)(b >> (8 * i));
    return c;
}
FN int dp4a_us(u32 a, u32 b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(u8)(a >> (8 * i)) * (int)(s8)(b >> (8 * i));
    return c;
}
#else
FN int dp4a_ss(u32 a, u32 b, int c) {
    int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
FN int dp4a_us(u32 a, u32 b, int c) {
    int r; asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
FN float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
FN double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        u32 lo = __double2loint(v), hi = __double2hiint(v);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        v += __hiloint2double(hi, lo);
    }
    return v;
}
FN float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
FN int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
#endif

// Exact shared math helpers
FN float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

FN float softplus_exact(float x) {
    if (x > 20.0f) return x;
    return (float)log1p(exp((double)x));
}

FN float silu_clamp_shared(float g, float u) {
    float a = g > 10.0f ? 10.0f : g;
    float b = u > 10.0f ? 10.0f : (u < -10.0f ? -10.0f : u);
    return (a / (1.0f + expf(-a))) * b;
}

// Exact r3 expert activation matching cold_expert.c / mode_b_bench.py bit for bit.
FN float r3_activate(float g, float u, float weight) {
    float a = g > 10.0f ? 10.0f : g;
    float b = u > 10.0f ? 10.0f : (u < -10.0f ? -10.0f : u);
    float x = a < -80.0f ? 80.0f : -a;
    float t = x * 1.4426950408889634f + 12582912.0f;
    float k = t - 12582912.0f;
    float r = (x - k * 0.693359375f) + k * 2.12194440e-4f;
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    float e = float_of(bits_of(p) + (bits_of(t) << 23));
    return a / (1.0f + e) * b * weight;
}

// Exact finish_mix (sigmoid + softmax + Sinkhorn 2*iters - 1 rounds) matching layer.blood lines 603-648.
FN void finish_mix_core(
    const float *raw, const float *base, const float *scale,
    float hc_eps, int sinkhorn_iters,
    float *pre, float *post, float *comb
) {
    float s0 = scale ? scale[0] : 1.0f;
    float s1 = scale ? scale[1] : 1.0f;
    float s2 = scale ? scale[2] : 1.0f;
    for (int s = 0; s < 4; s++) {
        float b0 = base ? base[s] : 0.0f;
        float b1 = base ? base[4 + s] : 0.0f;
        pre[s]  = sigmoid_f(raw[s] * s0 + b0) + hc_eps;
        post[s] = sigmoid_f(raw[4 + s] * s1 + b1) * 2.0f;
    }
    float c[16];
    for (int src = 0; src < 4; src++) {
        float mx = float_of(0xff800000u);
        for (int dst = 0; dst < 4; dst++) {
            int i = dst + 4 * src;
            float b2 = base ? base[8 + i] : 0.0f;
            float v = fmaf(raw[8 + i], s2, b2);
            c[i] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int dst = 0; dst < 4; dst++) {
            int i = dst + 4 * src;
            float e = expf(c[i] - mx);
            c[i] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int dst = 0; dst < 4; dst++) {
            int i = dst + 4 * src;
            c[i] = fmaf(c[i], inv, hc_eps);
        }
    }
    int rounds = sinkhorn_iters > 0 ? (2 * sinkhorn_iters - 1) : 0;
    for (int rd = 0; rd < rounds; rd++) {
        int cols = (rd & 1) == 0;
        for (int a = 0; a < 4; a++) {
            float sum = hc_eps;
            for (int b = 0; b < 4; b++) sum += c[cols ? (a + 4 * b) : (b + 4 * a)];
            float inv = 1.0f / sum;
            for (int b = 0; b < 4; b++) {
                int i = cols ? (a + 4 * b) : (b + 4 * a);
                c[i] = c[i] * inv;
            }
        }
    }
    for (int i = 0; i < 16; i++) comb[i] = c[i];
}

// ======================================================================================
// 1. FUSED HYPER-CONNECTION MIX (RMS of 4*n + 24 BF16 dots + Sinkhorn 20 rounds)
// ======================================================================================
// Stage A (split-K across 192 blocks for K=1): computes partial dots [K, 24, splits] and
// partial sum-of-squares [K, splits]. Stage B (K blocks of 32 threads): reduces partials,
// scales by inv_rms, runs finish_mix_core.
// We also provide a single-launch fused entry using atomic completion counter (hc_mix_fused).

ENTRY hc_mix_fused(
    int K, int wide, int splits,
    const float *streams, const u16 *w_bf16,
    const float *base, const float *scale,
    float eps, float hc_eps, int sinkhorn_iters,
    float *part_dot, double *part_sq, int *done_cnt,
    float *pre_out, float *post_out, float *comb_out
) {
#ifdef HOST
    (void)splits; (void)part_dot; (void)part_sq; (void)done_cnt;
    for (int t = 0; t < K; t++) {
        const float *x = streams + (u64)t * wide;
        double sq = 0.0;
        for (int i = 0; i < wide; i++) sq += (double)x[i] * (double)x[i];
        float inv_rms = 1.0f / sqrtf((float)(sq / (double)wide) + eps);
        float raw[24];
        for (int r = 0; r < 24; r++) {
            const u16 *wr = w_bf16 + (u64)r * wide;
            float acc = 0.0f;
            for (int i = 0; i < wide; i++) acc = fmaf(bf16_to_f32(wr[i]), x[i], acc);
            raw[r] = acc * inv_rms;
        }
        finish_mix_core(raw, base, scale, hc_eps, sinkhorn_iters,
                        pre_out + 4 * t, post_out + 4 * t, comb_out + 16 * t);
    }
#else
    // Grid: (24 * splits, K, 1), Block: (128, 1, 1) = 4 warps
    int bid = blockIdx.x;
    int t = blockIdx.y;
    int r = bid / splits;
    int sp = bid - r * splits;
    int tid = threadIdx.x;
    int chunk = ((wide / 4) + splits - 1) / splits;
    int i0 = sp * chunk;
    int i1 = i0 + chunk;
    if (i1 > wide / 4) i1 = wide / 4;

    const float4 *x4 = (const float4 *)(streams + (u64)t * wide);
    const uint2 *w4 = (const uint2 *)(w_bf16 + (u64)r * wide);
    float acc = 0.0f;
    double sq = 0.0;
    for (int i = i0 + tid; i < i1; i += 128) {
        float4 xv = __ldg(x4 + i);
        uint2 wv = __ldg(w4 + i);
        float w0 = bf16_to_f32((u16)(wv.x & 0xffffu));
        float w1 = bf16_to_f32((u16)(wv.x >> 16));
        float w2 = bf16_to_f32((u16)(wv.y & 0xffffu));
        float w3 = bf16_to_f32((u16)(wv.y >> 16));
        acc = fmaf(w0, xv.x, acc);
        acc = fmaf(w1, xv.y, acc);
        acc = fmaf(w2, xv.z, acc);
        acc = fmaf(w3, xv.w, acc);
        if (r == 0) {
            sq += (double)xv.x * (double)xv.x + (double)xv.y * (double)xv.y
                + (double)xv.z * (double)xv.z + (double)xv.w * (double)xv.w;
        }
    }
    acc = warp_sum_f32(acc);
    if (r == 0) sq = warp_sum_f64(sq);
    __shared__ float s_acc[4];
    __shared__ double s_sq[4];
    if ((tid & 31) == 0) {
        s_acc[tid >> 5] = acc;
        if (r == 0) s_sq[tid >> 5] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float total = s_acc[0] + s_acc[1] + s_acc[2] + s_acc[3];
        part_dot[((u64)t * 24 + r) * splits + sp] = total;
        if (r == 0) part_sq[(u64)t * splits + sp] = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        __threadfence();
        int done = atomicAdd(&done_cnt[t], 1) + 1;
        if (done == 24 * splits) {
            done_cnt[t] = 0;
            double total_sq = 0.0;
            for (int s = 0; s < splits; s++) total_sq += part_sq[(u64)t * splits + s];
            float inv_rms = 1.0f / sqrtf((float)(total_sq / (double)wide) + eps);
            float raw[24];
            for (int rr = 0; rr < 24; rr++) {
                float sum = 0.0f;
                for (int s = 0; s < splits; s++) sum += part_dot[((u64)t * 24 + rr) * splits + s];
                raw[rr] = sum * inv_rms;
            }
            finish_mix_core(raw, base, scale, hc_eps, sinkhorn_iters,
                            pre_out + 4 * t, post_out + 4 * t, comb_out + 16 * t);
        }
    }
#endif
}

// ======================================================================================
// 2. FUSED HC_PRE + RMSNORM + BF16 (+ OPTIONAL INT8 QUANTIZE)
// ======================================================================================
// Also serves standalone RMSNorm when streams_is_hc == 0 (pre == NULL).

ENTRY hc_pre_norm(
    int K, int n, int do_hc_pre,
    const float *in_x, const float *pre, const float *norm_w, float eps,
    u16 *out_bf16, float *out_f32, s8 *out_q, float *out_unit, int *out_sum
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        double sq = 0.0;
        for (int i = 0; i < n; i++) {
            float v;
            if (do_hc_pre) {
                const float *s = in_x + (u64)t * 4 * n;
                const float *p = pre + 4 * t;
                v = fmaf(s[0 * n + i], p[0], 0.0f);
                v = fmaf(s[1 * n + i], p[1], v);
                v = fmaf(s[2 * n + i], p[2], v);
                v = fmaf(s[3 * n + i], p[3], v);
            } else {
                v = in_x[(u64)t * n + i];
            }
            sq += (double)v * (double)v;
        }
        float inv = 1.0f / sqrtf((float)(sq / (double)n) + eps);
        for (int blk = 0; blk < n / 32; blk++) {
            float vals[32];
            float top = 0.0f;
            for (int j = 0; j < 32; j++) {
                int i = 32 * blk + j;
                float v;
                if (do_hc_pre) {
                    const float *s = in_x + (u64)t * 4 * n;
                    const float *p = pre + 4 * t;
                    v = fmaf(s[0 * n + i], p[0], 0.0f);
                    v = fmaf(s[1 * n + i], p[1], v);
                    v = fmaf(s[2 * n + i], p[2], v);
                    v = fmaf(s[3 * n + i], p[3], v);
                } else {
                    v = in_x[(u64)t * n + i];
                }
                float y = v * inv * (norm_w ? norm_w[i] : 1.0f);
                u16 bh = f32_to_bf16(y);
                if (out_bf16) out_bf16[(u64)t * n + i] = bh;
                if (out_f32) out_f32[(u64)t * n + i] = y;
                // Quantize the BF16-rounded value so GPU quantized matmuls match BF16 input.
                float qin = bf16_to_f32(bh);
                vals[j] = qin;
                float a = fabsf(qin);
                if (a > top) top = a;
            }
            if (out_q) {
                float up = top < 1e-30f ? 0.0f : 127.0f / top;
                int total = 0;
                for (int j = 0; j < 32; j++) {
                    s8 qv = (s8)(bits_of(vals[j] * up + 12582912.0f) & 255u);
                    out_q[(u64)t * n + 32 * blk + j] = qv;
                    total += (int)qv;
                }
                out_unit[(u64)t * (n / 32) + blk] = top * (1.0f / 127.0f);
                if (out_sum) out_sum[(u64)t * (n / 32) + blk] = -total;
            }
        }
    }
#else
    // Grid: (K, 1, 1), Block: (512, 1, 1) = 16 warps. Each warp handles 32-element blocks so
    // optional int8 quantization is a pure warp-level reduction with zero shared memory!
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (do_hc_pre) {
        p0 = pre[4 * t + 0]; p1 = pre[4 * t + 1];
        p2 = pre[4 * t + 2]; p3 = pre[4 * t + 3];
    }
    const float *base_x = in_x + (u64)t * (do_hc_pre ? (4 * n) : n);
    double sq = 0.0;
    for (int i = tid; i < n; i += 512) {
        float v;
        if (do_hc_pre) {
            v = fmaf(base_x[i], p0, 0.0f);
            v = fmaf(base_x[n + i], p1, v);
            v = fmaf(base_x[2 * n + i], p2, v);
            v = fmaf(base_x[3 * n + i], p3, v);
        } else {
            v = base_x[i];
        }
        sq += (double)v * (double)v;
    }
    sq = warp_sum_f64(sq);
    __shared__ double s_sq[16];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 16) ? s_sq[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) s_sq[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sqrtf((float)(s_sq[0] / (double)n) + eps);
    int nb = n / 32;
    for (int blk = warp; blk < nb; blk += 16) {
        int i = 32 * blk + lane;
        float v;
        if (do_hc_pre) {
            v = fmaf(base_x[i], p0, 0.0f);
            v = fmaf(base_x[n + i], p1, v);
            v = fmaf(base_x[2 * n + i], p2, v);
            v = fmaf(base_x[3 * n + i], p3, v);
        } else {
            v = base_x[i];
        }
        float y = v * inv * (norm_w ? norm_w[i] : 1.0f);
        u16 bh = f32_to_bf16(y);
        if (out_bf16) out_bf16[(u64)t * n + i] = bh;
        if (out_f32) out_f32[(u64)t * n + i] = y;
        if (out_q) {
            float qin = bf16_to_f32(bh);
            float top = warp_max_f32(fabsf(qin));
            float up = top < 1e-30f ? 0.0f : 127.0f / top;
            s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
            out_q[(u64)t * n + i] = qv;
            int total = warp_sum_i32((int)qv);
            if (lane == 0) {
                out_unit[(u64)t * nb + blk] = top * (1.0f / 127.0f);
                if (out_sum) out_sum[(u64)t * nb + blk] = -total;
            }
        }
    }
#endif
}

// ======================================================================================
// 3. FUSED QR NORM (+ QUANT) AND KV NORM + ROPE + RING STORE (Step 4)
// ======================================================================================

ENTRY qr_kv_norm_rope(
    int K, int rank, int head, int rot, s64 pos0, int ring_len,
    const float *qa, const float *qa_w,
    const float *kv, const float *kv_w,
    const float *rope_freqs, float mscale, float eps, int keys_bf16,
    u16 *qr_bf16, s8 *qr_q, float *qr_unit, int *qr_sum,
    u16 *raw_keys
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        // Block 0: qa -> qr
        double sq = 0.0;
        for (int i = 0; i < rank; i++) sq += (double)qa[(u64)t * rank + i] * (double)qa[(u64)t * rank + i];
        float inv = 1.0f / sqrtf((float)(sq / (double)rank) + eps);
        for (int blk = 0; blk < rank / 32; blk++) {
            float vals[32];
            float top = 0.0f;
            for (int j = 0; j < 32; j++) {
                int i = 32 * blk + j;
                float y = qa[(u64)t * rank + i] * inv * qa_w[i];
                u16 bh = f32_to_bf16(y);
                qr_bf16[(u64)t * rank + i] = bh;
                float qin = bf16_to_f32(bh);
                vals[j] = qin;
                float a = fabsf(qin);
                if (a > top) top = a;
            }
            if (qr_q) {
                float up = top < 1e-30f ? 0.0f : 127.0f / top;
                int total = 0;
                for (int j = 0; j < 32; j++) {
                    s8 qv = (s8)(bits_of(vals[j] * up + 12582912.0f) & 255u);
                    qr_q[(u64)t * rank + 32 * blk + j] = qv;
                    total += (int)qv;
                }
                qr_unit[(u64)t * (rank / 32) + blk] = top * (1.0f / 127.0f);
                if (qr_sum) qr_sum[(u64)t * (rank / 32) + blk] = -total;
            }
        }
        // Block 1: kv -> norm + RoPE -> raw_keys ring
        double ksq = 0.0;
        for (int i = 0; i < head; i++) ksq += (double)kv[(u64)t * head + i] * (double)kv[(u64)t * head + i];
        float kinv = 1.0f / sqrtf((float)(ksq / (double)head) + eps);
        int slot = (int)((pos0 + t) % ring_len);
        u16 *dst = raw_keys + (u64)slot * head;
        int nope = head - rot;
        for (int i = 0; i < nope; i++) {
            float y = kv[(u64)t * head + i] * kinv * kv_w[i];
            dst[i] = keys_bf16 ? f32_to_bf16(y) : f32_to_fp16(y);
        }
        float p_f = (float)(pos0 + t);
        for (int p = 0; p < rot / 2; p++) {
            int i = nope + 2 * p;
            float x0 = kv[(u64)t * head + i] * kinv * kv_w[i];
            float x1 = kv[(u64)t * head + i + 1] * kinv * kv_w[i + 1];
            float ang = p_f * rope_freqs[p];
            float c = cosf(ang) * mscale;
            float s = sinf(ang) * mscale;
            float d0 = fmaf(-x1, s, x0 * c);
            float d1 = fmaf(x0, s, x1 * c);
            dst[i]     = keys_bf16 ? f32_to_bf16(d0) : f32_to_fp16(d0);
            dst[i + 1] = keys_bf16 ? f32_to_bf16(d1) : f32_to_fp16(d1);
        }
    }
#else
    // Grid: (2, K, 1), Block: (256, 1, 1) = 8 warps
    int which = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ double s_sq[8];

    if (which == 0) {
        double sq = 0.0;
        for (int i = tid; i < rank; i += 256) {
            float v = qa[(u64)t * rank + i];
            sq += (double)v * (double)v;
        }
        sq = warp_sum_f64(sq);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? s_sq[lane] : 0.0;
            v = warp_sum_f64(v);
            if (lane == 0) s_sq[0] = v;
        }
        __syncthreads();
        float inv = 1.0f / sqrtf((float)(s_sq[0] / (double)rank) + eps);
        int nb = rank / 32;
        for (int blk = warp; blk < nb; blk += 8) {
            int i = 32 * blk + lane;
            float y = qa[(u64)t * rank + i] * inv * qa_w[i];
            u16 bh = f32_to_bf16(y);
            qr_bf16[(u64)t * rank + i] = bh;
            if (qr_q) {
                float qin = bf16_to_f32(bh);
                float top = warp_max_f32(fabsf(qin));
                float up = top < 1e-30f ? 0.0f : 127.0f / top;
                s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
                qr_q[(u64)t * rank + i] = qv;
                int total = warp_sum_i32((int)qv);
                if (lane == 0) {
                    qr_unit[(u64)t * nb + blk] = top * (1.0f / 127.0f);
                    if (qr_sum) qr_sum[(u64)t * nb + blk] = -total;
                }
            }
        }
    } else {
        double sq = 0.0;
        for (int i = tid; i < head; i += 256) {
            float v = kv[(u64)t * head + i];
            sq += (double)v * (double)v;
        }
        sq = warp_sum_f64(sq);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? s_sq[lane] : 0.0;
            v = warp_sum_f64(v);
            if (lane == 0) s_sq[0] = v;
        }
        __syncthreads();
        float inv = 1.0f / sqrtf((float)(s_sq[0] / (double)head) + eps);
        int slot = (int)((pos0 + t) % ring_len);
        u16 *dst = raw_keys + (u64)slot * head;
        int nope = head - rot;
        float p_f = (float)(pos0 + t);
        for (int i = tid; i < head; i += 256) {
            float y = kv[(u64)t * head + i] * inv * kv_w[i];
            if (rot > 0 && i >= nope) {
                float other = __shfl_xor_sync(0xffffffffu, y, 1);
                int p = (i - nope) >> 1;
                float ang = p_f * rope_freqs[p];
                float c = cosf(ang) * mscale;
                float s = sinf(ang) * mscale;
                if ((i & 1) == 0) y = fmaf(-other, s, y * c);
                else              y = fmaf(other, s, y * c);
            }
            dst[i] = keys_bf16 ? f32_to_bf16(y) : f32_to_fp16(y);
        }
    }
#endif
}

// ======================================================================================
// 4. STANDALONE ROPE / UNDO-ROPE (for tests and model.py indexer/compressor)
// ======================================================================================

ENTRY rope_inplace(
    int K, int heads, int dim, int rot, s64 pos0, int back,
    const float *rope_freqs, float mscale, float *x
) {
#ifdef HOST
    int nope = dim - rot;
    for (int t = 0; t < K; t++) {
        float pf = (float)(pos0 + t);
        for (int h = 0; h < heads; h++) {
            float *v = x + ((u64)t * heads + h) * dim + nope;
            for (int p = 0; p < rot / 2; p++) {
                float ang = pf * rope_freqs[p];
                float c = cosf(ang) * mscale;
                float s = sinf(ang) * mscale;
                if (back) s = -s;
                float x0 = v[2 * p], x1 = v[2 * p + 1];
                v[2 * p]     = fmaf(-x1, s, x0 * c);
                v[2 * p + 1] = fmaf(x0, s, x1 * c);
            }
        }
    }
#else
    // Grid: (K * heads, 1, 1), Block: (rot/2, 1, 1)
    int kh = blockIdx.x;
    int t = kh / heads;
    int p = threadIdx.x;
    if (p >= rot / 2) return;
    int nope = dim - rot;
    float *v = x + (u64)kh * dim + nope;
    float ang = (float)(pos0 + t) * rope_freqs[p];
    float c = cosf(ang) * mscale;
    float s = sinf(ang) * mscale;
    if (back) s = -s;
    float x0 = v[2 * p], x1 = v[2 * p + 1];
    v[2 * p]     = fmaf(-x1, s, x0 * c);
    v[2 * p + 1] = fmaf(x0, s, x1 * c);
#endif
}

// ======================================================================================
// 5. FUSED ATTENTION: WINDOW (<=128) + COMPRESSED (<=512) + SINK + UNDO-ROPE
// ======================================================================================
// Output: out_bf16 [K, heads, head] (and optional out_f32, optional int8 quant for out_a).

ENTRY attention_fused(
    int K, int heads, int head, s64 pos0, int window, int ring_len,
    const float *q, const u16 *raw_keys,
    const u16 *comp_keys, const int *sel, const int *nc_arr, int top_k,
    const float *sinks, const float *rope_freqs, float mscale, int rot,
    int keys_bf16,
    u16 *out_bf16, float *out_f32, s8 *out_q, float *out_unit, int *out_sum
) {
#ifdef HOST
    float scale = 1.0f / sqrtf((float)head);
    int nope = head - rot;
    for (int t = 0; t < K; t++) {
        s64 p = pos0 + t;
        int nk = (int)((p + 1 < window) ? (p + 1) : window);
        int nc = (comp_keys && nc_arr) ? nc_arr[t] : 0;
        for (int h = 0; h < heads; h++) {
            const float *qh = q + ((u64)t * heads + h) * head;
            float top = float_of(0xff800000u);
            float total = 0.0f;
            float acc[1024];
            for (int d = 0; d < head; d++) acc[d] = 0.0f;
            for (int idx = 0; idx < nk + nc; idx++) {
                const u16 *kr;
                if (idx < nk) {
                    int slot = (int)((p + 1 - nk + idx) % ring_len);
                    kr = raw_keys + (u64)slot * head;
                } else {
                    int row = sel[t * top_k + (idx - nk)];
                    kr = comp_keys + (u64)row * head;
                }
                double dot = 0.0;
                for (int d = 0; d < head; d++) {
                    float kv = keys_bf16 ? bf16_to_f32(kr[d]) : fp16_to_f32(kr[d]);
                    dot += (double)kv * (double)qh[d];
                }
                float s = (float)dot * scale;
                float ms = 1.0f, vs = 1.0f;
                if (s > top) {
                    ms = expf(top - s);
                    top = s;
                    for (int d = 0; d < head; d++) acc[d] *= ms;
                } else {
                    vs = expf(s - top);
                }
                for (int d = 0; d < head; d++) {
                    float kv = keys_bf16 ? bf16_to_f32(kr[d]) : fp16_to_f32(kr[d]);
                    acc[d] = fmaf(kv, vs, acc[d]);
                }
                total = fmaf(total, ms, vs);
            }
            if (sinks) {
                float sink = sinks[h];
                float ms = 1.0f, vs = 1.0f;
                if (sink > top) {
                    ms = expf(top - sink);
                    for (int d = 0; d < head; d++) acc[d] *= ms;
                } else {
                    vs = expf(sink - top);
                }
                total = total * ms + vs;
            }
            float inv = total == 0.0f ? 0.0f : (1.0f / total);
            for (int d = 0; d < head; d++) acc[d] *= inv;
            if (rot > 0 && rope_freqs) {
                float pf = (float)p;
                for (int rp = 0; rp < rot / 2; rp++) {
                    int i = nope + 2 * rp;
                    float ang = pf * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = -sinf(ang) * mscale;
                    float x0 = acc[i], x1 = acc[i + 1];
                    acc[i]     = fmaf(-x1, s, x0 * c);
                    acc[i + 1] = fmaf(x0, s, x1 * c);
                }
            }
            u64 base_o = ((u64)t * heads + h) * head;
            for (int blk = 0; blk < head / 32; blk++) {
                float vals[32];
                float mx = 0.0f;
                for (int j = 0; j < 32; j++) {
                    int d = 32 * blk + j;
                    u16 bh = f32_to_bf16(acc[d]);
                    if (out_bf16) out_bf16[base_o + d] = bh;
                    if (out_f32) out_f32[base_o + d] = acc[d];
                    float qin = bf16_to_f32(bh);
                    vals[j] = qin;
                    float a = fabsf(qin);
                    if (a > mx) mx = a;
                }
                if (out_q) {
                    float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
                    int sum = 0;
                    for (int j = 0; j < 32; j++) {
                        s8 qv = (s8)(bits_of(vals[j] * up + 12582912.0f) & 255u);
                        out_q[base_o + 32 * blk + j] = qv;
                        sum += (int)qv;
                    }
                    u64 bidx = ((u64)t * heads + h) * (head / 32) + blk;
                    out_unit[bidx] = mx * (1.0f / 127.0f);
                    if (out_sum) out_sum[bidx] = -sum;
                }
            }
        }
    }
#else
    // Grid: (heads, K, 1), Block: (256, 1, 1) = 8 warps.
    // Fast path for head == 512: each of the 8 warps independently scans 1/8 of the keys
    // with 128-bit uint4 loads (16 dims per lane, ZERO barriers inside the key loop!),
    // then merges across the 8 warps in ONE single __syncthreads() at the end!
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    s64 p = pos0 + t;
    int nk = (int)((p + 1 < window) ? (p + 1) : window);
    int nc = (comp_keys && nc_arr) ? nc_arr[t] : 0;
    int total_k = nk + nc;
    float scale = rsqrtf((float)head);
    const float *qh = q + ((u64)t * heads + h) * head;

    float acc0 = 0.0f, acc1 = 0.0f;
    int two = head > 256;

    if (head == 512) {
        // Each lane holds 16 dims: d0..7 = lane*8..lane*8+7, d8..15 = 256 + lane*8..lane*8+7
        const float4 *q4 = (const float4 *)qh;
        float4 qa0 = __ldg(q4 + lane * 2);
        float4 qa1 = __ldg(q4 + lane * 2 + 1);
        float4 qb0 = __ldg(q4 + 64 + lane * 2);
        float4 qb1 = __ldg(q4 + 64 + lane * 2 + 1);
        float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
        float b0=0,b1=0,b2=0,b3=0,b4=0,b5=0,b6=0,b7=0;
        float top = float_of(0xff800000u);
        float tot = 0.0f;

        for (int idx = warp; idx < total_k; idx += 8) {
            const u16 *kr;
            if (idx < nk) {
                int slot = (int)((p + 1 - nk + idx) % ring_len);
                kr = raw_keys + (u64)slot * 512;
            } else {
                int row = sel[t * top_k + (idx - nk)];
                kr = comp_keys + (u64)row * 512;
            }
            uint4 k0 = __ldg((const uint4 *)kr + lane);
            uint4 k1 = __ldg((const uint4 *)kr + 32 + lane);
            float v0,v1,v2,v3,v4,v5,v6,v7, u0,u1,u2,u3,u4,u5,u6,u7;
            if (keys_bf16) {
                v0 = bf16_to_f32((u16)(k0.x & 0xffffu)); v1 = bf16_to_f32((u16)(k0.x >> 16));
                v2 = bf16_to_f32((u16)(k0.y & 0xffffu)); v3 = bf16_to_f32((u16)(k0.y >> 16));
                v4 = bf16_to_f32((u16)(k0.z & 0xffffu)); v5 = bf16_to_f32((u16)(k0.z >> 16));
                v6 = bf16_to_f32((u16)(k0.w & 0xffffu)); v7 = bf16_to_f32((u16)(k0.w >> 16));
                u0 = bf16_to_f32((u16)(k1.x & 0xffffu)); u1 = bf16_to_f32((u16)(k1.x >> 16));
                u2 = bf16_to_f32((u16)(k1.y & 0xffffu)); u3 = bf16_to_f32((u16)(k1.y >> 16));
                u4 = bf16_to_f32((u16)(k1.z & 0xffffu)); u5 = bf16_to_f32((u16)(k1.z >> 16));
                u6 = bf16_to_f32((u16)(k1.w & 0xffffu)); u7 = bf16_to_f32((u16)(k1.w >> 16));
            } else {
                v0 = fp16_to_f32((u16)(k0.x & 0xffffu)); v1 = fp16_to_f32((u16)(k0.x >> 16));
                v2 = fp16_to_f32((u16)(k0.y & 0xffffu)); v3 = fp16_to_f32((u16)(k0.y >> 16));
                v4 = fp16_to_f32((u16)(k0.z & 0xffffu)); v5 = fp16_to_f32((u16)(k0.z >> 16));
                v6 = fp16_to_f32((u16)(k0.w & 0xffffu)); v7 = fp16_to_f32((u16)(k0.w >> 16));
                u0 = fp16_to_f32((u16)(k1.x & 0xffffu)); u1 = fp16_to_f32((u16)(k1.x >> 16));
                u2 = fp16_to_f32((u16)(k1.y & 0xffffu)); u3 = fp16_to_f32((u16)(k1.y >> 16));
                u4 = fp16_to_f32((u16)(k1.z & 0xffffu)); u5 = fp16_to_f32((u16)(k1.z >> 16));
                u6 = fp16_to_f32((u16)(k1.w & 0xffffu)); u7 = fp16_to_f32((u16)(k1.w >> 16));
            }
            float pd = v0 * qa0.x;
            pd = fmaf(v1, qa0.y, pd); pd = fmaf(v2, qa0.z, pd); pd = fmaf(v3, qa0.w, pd);
            pd = fmaf(v4, qa1.x, pd); pd = fmaf(v5, qa1.y, pd); pd = fmaf(v6, qa1.z, pd); pd = fmaf(v7, qa1.w, pd);
            pd = fmaf(u0, qb0.x, pd); pd = fmaf(u1, qb0.y, pd); pd = fmaf(u2, qb0.z, pd); pd = fmaf(u3, qb0.w, pd);
            pd = fmaf(u4, qb1.x, pd); pd = fmaf(u5, qb1.y, pd); pd = fmaf(u6, qb1.z, pd); pd = fmaf(u7, qb1.w, pd);
            float s = warp_sum_f32(pd) * scale;
            float ms = 1.0f, vs = 1.0f;
            if (s > top) {
                ms = expf(top - s);
                top = s;
                a0 *= ms; a1 *= ms; a2 *= ms; a3 *= ms; a4 *= ms; a5 *= ms; a6 *= ms; a7 *= ms;
                b0 *= ms; b1 *= ms; b2 *= ms; b3 *= ms; b4 *= ms; b5 *= ms; b6 *= ms; b7 *= ms;
            } else {
                vs = expf(s - top);
            }
            a0 = fmaf(v0, vs, a0); a1 = fmaf(v1, vs, a1); a2 = fmaf(v2, vs, a2); a3 = fmaf(v3, vs, a3);
            a4 = fmaf(v4, vs, a4); a5 = fmaf(v5, vs, a5); a6 = fmaf(v6, vs, a6); a7 = fmaf(v7, vs, a7);
            b0 = fmaf(u0, vs, b0); b1 = fmaf(u1, vs, b1); b2 = fmaf(u2, vs, b2); b3 = fmaf(u3, vs, b3);
            b4 = fmaf(u4, vs, b4); b5 = fmaf(u5, vs, b5); b6 = fmaf(u6, vs, b6); b7 = fmaf(u7, vs, b7);
            tot = fmaf(tot, ms, vs);
        }

        __shared__ float s_top[8];
        __shared__ float s_tot[8];
        __shared__ float s_acc[8][512];
        if (lane == 0) { s_top[warp] = top; s_tot[warp] = tot; }
        int dlo = lane * 8;
        s_acc[warp][dlo + 0] = a0; s_acc[warp][dlo + 1] = a1; s_acc[warp][dlo + 2] = a2; s_acc[warp][dlo + 3] = a3;
        s_acc[warp][dlo + 4] = a4; s_acc[warp][dlo + 5] = a5; s_acc[warp][dlo + 6] = a6; s_acc[warp][dlo + 7] = a7;
        int dhi = 256 + dlo;
        s_acc[warp][dhi + 0] = b0; s_acc[warp][dhi + 1] = b1; s_acc[warp][dhi + 2] = b2; s_acc[warp][dhi + 3] = b3;
        s_acc[warp][dhi + 4] = b4; s_acc[warp][dhi + 5] = b5; s_acc[warp][dhi + 6] = b6; s_acc[warp][dhi + 7] = b7;
        __syncthreads();

        float g_top = sinks ? sinks[h] : float_of(0xff800000u);
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            if (s_tot[w] > 0.0f && s_top[w] > g_top) g_top = s_top[w];
        }
        float g_tot = sinks ? expf(sinks[h] - g_top) : 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            if (s_tot[w] > 0.0f) {
                float wt = expf(s_top[w] - g_top);
                g_tot = fmaf(s_tot[w], wt, g_tot);
                acc0 = fmaf(s_acc[w][tid], wt, acc0);
                acc1 = fmaf(s_acc[w][tid + 256], wt, acc1);
            }
        }
        float inv = g_tot == 0.0f ? 0.0f : (1.0f / g_tot);
        acc0 *= inv;
        acc1 *= inv;
    } else {
        float q0 = (tid < head) ? qh[tid] : 0.0f;
        float q1 = (two && (tid + 256) < head) ? qh[tid + 256] : 0.0f;
        float top = float_of(0xff800000u);
        float total = 0.0f;
        __shared__ float s_dot[4][8];
        __shared__ float s_scores[4];
        float kv0[4], kv1[4];
        for (int k0 = 0; k0 < total_k; k0 += 4) {
            int cnt = total_k - k0;
            if (cnt > 4) cnt = 4;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float pd = 0.0f;
                if (j < cnt) {
                    int idx = k0 + j;
                    const u16 *kr;
                    if (idx < nk) {
                        int slot = (int)((p + 1 - nk + idx) % ring_len);
                        kr = raw_keys + (u64)slot * head;
                    } else {
                        int row = sel[t * top_k + (idx - nk)];
                        kr = comp_keys + (u64)row * head;
                    }
                    float v0 = (tid < head) ? (keys_bf16 ? bf16_to_f32(__ldg(kr + tid)) : fp16_to_f32(__ldg(kr + tid))) : 0.0f;
                    float v1 = (two && (tid + 256) < head) ? (keys_bf16 ? bf16_to_f32(__ldg(kr + tid + 256)) : fp16_to_f32(__ldg(kr + tid + 256))) : 0.0f;
                    kv0[j] = v0; kv1[j] = v1;
                    pd = fmaf(v0, q0, v1 * q1);
                }
                pd = warp_sum_f32(pd);
                if (lane == 0) s_dot[j][warp] = pd;
            }
            __syncthreads();
            if (warp == 0 && lane < 4) {
                float s = s_dot[lane][0] + s_dot[lane][1] + s_dot[lane][2] + s_dot[lane][3]
                        + s_dot[lane][4] + s_dot[lane][5] + s_dot[lane][6] + s_dot[lane][7];
                s_scores[lane] = s * scale;
            }
            __syncthreads();
            for (int j = 0; j < cnt; j++) {
                float s = s_scores[j];
                float ms = 1.0f, vs = 1.0f;
                if (s > top) { ms = expf(top - s); top = s; acc0 *= ms; acc1 *= ms; }
                else { vs = expf(s - top); }
                acc0 = fmaf(kv0[j], vs, acc0);
                acc1 = fmaf(kv1[j], vs, acc1);
                total = fmaf(total, ms, vs);
            }
        }
        if (sinks) {
            float sink = sinks[h];
            float ms = 1.0f, vs = 1.0f;
            if (sink > top) { ms = expf(top - sink); acc0 *= ms; acc1 *= ms; }
            else { vs = expf(sink - top); }
            total = total * ms + vs;
        }
        float inv = total == 0.0f ? 0.0f : (1.0f / total);
        acc0 *= inv;
        acc1 *= inv;
    }

    // Undo RoPE in registers via warp shuffle (works when rot <= 256 and even)!
    if (rot > 0 && rope_freqs) {
        int nope = head - rot;
        float pf = (float)p;
        if (tid < head && tid >= nope) {
            float other = __shfl_xor_sync(0xffffffffu, acc0, 1);
            int rp = (tid - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc0 = ((tid & 1) == 0) ? fmaf(-other, s, acc0 * c) : fmaf(other, s, acc0 * c);
        }
        if (two && (tid + 256) < head && (tid + 256) >= nope) {
            float other = __shfl_xor_sync(0xffffffffu, acc1, 1);
            int rp = (tid + 256 - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc1 = (((tid + 256) & 1) == 0) ? fmaf(-other, s, acc1 * c) : fmaf(other, s, acc1 * c);
        }
    }

    u64 base_o = ((u64)t * heads + h) * head;
    if (tid < head) {
        u16 bh0 = f32_to_bf16(acc0);
        if (out_bf16) out_bf16[base_o + tid] = bh0;
        if (out_f32) out_f32[base_o + tid] = acc0;
        if (out_q) {
            float qin = bf16_to_f32(bh0);
            float mx = warp_max_f32(fabsf(qin));
            float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
            s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
            out_q[base_o + tid] = qv;
            int sum = warp_sum_i32((int)qv);
            if (lane == 0) {
                u64 bidx = ((u64)t * heads + h) * (head / 32) + warp;
                out_unit[bidx] = mx * (1.0f / 127.0f);
                if (out_sum) out_sum[bidx] = -sum;
            }
        }
    }
    if (two && (tid + 256) < head) {
        u16 bh1 = f32_to_bf16(acc1);
        if (out_bf16) out_bf16[base_o + tid + 256] = bh1;
        if (out_f32) out_f32[base_o + tid + 256] = acc1;
        if (out_q) {
            float qin = bf16_to_f32(bh1);
            float mx = warp_max_f32(fabsf(qin));
            float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
            s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
            out_q[base_o + tid + 256] = qv;
            int sum = warp_sum_i32((int)qv);
            if (lane == 0) {
                u64 bidx = ((u64)t * heads + h) * (head / 32) + warp + 8;
                out_unit[bidx] = mx * (1.0f / 127.0f);
                if (out_sum) out_sum[bidx] = -sum;
            }
        }
    }
#endif
}

// ======================================================================================
// 6. ROUTER TOP-6 + WEIGHTS + GPU-SIDE HOT PLAN & SORTED ORDER
// ======================================================================================
// If hot_slot != NULL: builds hot plan [rows, tokens, weights_bits] (each stride `most`)
// and sorted order [K, 6] directly on GPU! Also writes hot_count[0] = total hot uses.
// If forced_ids != NULL (synthetic Mode-B bench): uses forced_ids instead of argtop6!

ENTRY router_top6_plan(
    int K, int experts, float w_scale,
    const float *logits, const float *bias, const int *forced_ids,
    const int *hot_slot, int most,
    s16 *ids_out, float *w_out,
    int *plan_out, int *order_out, int *hot_count_out
) {
#ifdef HOST
    int hc = 0;
    for (int t = 0; t < K; t++) {
        const float *lg = logits + (u64)t * experts;
        float score[512];
        for (int i = 0; i < experts; i++) score[i] = sqrtf(softplus_exact(lg[i]));
        int idx[6];
        if (forced_ids) {
            for (int j = 0; j < 6; j++) idx[j] = forced_ids[t * 6 + j];
        } else {
            float key[6];
            for (int j = 0; j < 6; j++) { key[j] = float_of(0xff800000u); idx[j] = 0; }
            for (int i = 0; i < experts; i++) {
                float cand = score[i] + (bias ? bias[i] : 0.0f);
                if (!(cand > key[5])) continue;
                int slot = 5;
                while (slot > 0 && cand > key[slot - 1]) {
                    key[slot] = key[slot - 1];
                    idx[slot] = idx[slot - 1];
                    slot--;
                }
                key[slot] = cand;
                idx[slot] = i;
            }
        }
        float sum = score[idx[0]];
        for (int j = 1; j < 6; j++) sum += score[idx[j]];
        float div = sum + 1e-20f;
        for (int j = 0; j < 6; j++) {
            ids_out[t * 6 + j] = (s16)idx[j];
            w_out[t * 6 + j] = (score[idx[j]] / div) * w_scale;
        }
    }
    if (hot_slot && plan_out && order_out) {
        // Assign hot slots (grouped by expert ID ascending for L2 reuse!) and cold slots [most..].
        int cold_i = 0;
        int place[9 * 6];
        // Sort unique hot experts or simple scan: emit hot uses per (t, j), track place.
        for (int t = 0; t < K; t++) {
            for (int j = 0; j < 6; j++) {
                int e = (int)ids_out[t * 6 + j];
                int hs = hot_slot[e];
                if (hs >= 0) {
                    plan_out[hc] = hs;
                    plan_out[most + hc] = t;
                    plan_out[2 * most + hc] = (int)bits_of(w_out[t * 6 + j]);
                    place[t * 6 + j] = hc;
                    hc++;
                } else {
                    place[t * 6 + j] = most + cold_i;
                    cold_i++;
                }
            }
            // Sort the 6 entries of token t by ascending expert id.
            int ord_e[6], ord_p[6];
            for (int j = 0; j < 6; j++) { ord_e[j] = (int)ids_out[t * 6 + j]; ord_p[j] = place[t * 6 + j]; }
            for (int a = 0; a < 6; a++) {
                for (int b = a + 1; b < 6; b++) {
                    if (ord_e[b] < ord_e[a]) {
                        int te = ord_e[a]; ord_e[a] = ord_e[b]; ord_e[b] = te;
                        int tp = ord_p[a]; ord_p[a] = ord_p[b]; ord_p[b] = tp;
                    }
                }
            }
            for (int j = 0; j < 6; j++) order_out[t * 6 + j] = ord_p[j];
        }
        if (hot_count_out) hot_count_out[0] = hc;
    }
#else
    // Single block of 384 threads handles all K <= 9 tokens in ~2 us!
    int tid = threadIdx.x;
    __shared__ float s_score[512];
    __shared__ float s_cand[512];
    __shared__ int s_idx[9 * 6];
    __shared__ float s_w[9 * 6];
    __shared__ int s_best_i[12];
    __shared__ float s_best_v[12];

    for (int t = 0; t < K; t++) {
        const float *lg = logits + (u64)t * experts;
        for (int i = tid; i < experts; i += blockDim.x) {
            float sc = sqrtf(softplus_exact(lg[i]));
            s_score[i] = sc;
            s_cand[i] = sc + (bias ? bias[i] : 0.0f);
        }
        __syncthreads();
        if (forced_ids) {
            if (tid < 6) s_idx[t * 6 + tid] = forced_ids[t * 6 + tid];
            __syncthreads();
        } else {
            // 6 parallel argmax passes across 384 threads (12 warps), tie-breaking lower index first.
            for (int pick = 0; pick < 6; pick++) {
                float bv = float_of(0xff800000u);
                int bi = experts;
                for (int i = tid; i < experts; i += blockDim.x) {
                    float v = s_cand[i];
                    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if ((tid & 31) == 0) { s_best_v[tid >> 5] = bv; s_best_i[tid >> 5] = bi; }
                __syncthreads();
                if (tid == 0) {
                    int nwarps = (blockDim.x + 31) >> 5;
                    float gv = float_of(0xff800000u);
                    int gi = 0;
                    for (int w = 0; w < nwarps; w++) {
                        if (s_best_v[w] > gv || (s_best_v[w] == gv && s_best_i[w] < gi)) {
                            gv = s_best_v[w]; gi = s_best_i[w];
                        }
                    }
                    s_idx[t * 6 + pick] = gi;
                    s_cand[gi] = float_of(0xff800000u);
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            float sum = s_score[s_idx[t * 6 + 0]];
            for (int j = 1; j < 6; j++) sum += s_score[s_idx[t * 6 + j]];
            float div = sum + 1e-20f;
            for (int j = 0; j < 6; j++) {
                int id = s_idx[t * 6 + j];
                float wt = (s_score[id] / div) * w_scale;
                ids_out[t * 6 + j] = (s16)id;
                w_out[t * 6 + j] = wt;
                s_w[t * 6 + j] = wt;
            }
        }
        __syncthreads();
    }
    if (tid == 0 && hot_slot && plan_out && order_out) {
        int hc = 0, cold_i = 0;
        int place[54];
        for (int t = 0; t < K; t++) {
            for (int j = 0; j < 6; j++) {
                int e = s_idx[t * 6 + j];
                int hs = hot_slot[e];
                if (hs >= 0) {
                    plan_out[hc] = hs;
                    plan_out[most + hc] = t;
                    plan_out[2 * most + hc] = (int)bits_of(s_w[t * 6 + j]);
                    place[t * 6 + j] = hc;
                    hc++;
                } else {
                    place[t * 6 + j] = most + cold_i;
                    cold_i++;
                }
            }
            int oe[6], op[6];
            for (int j = 0; j < 6; j++) { oe[j] = s_idx[t * 6 + j]; op[j] = place[t * 6 + j]; }
            for (int a = 0; a < 6; a++) {
                for (int b = a + 1; b < 6; b++) {
                    if (oe[b] < oe[a]) {
                        int te = oe[a]; oe[a] = oe[b]; oe[b] = te;
                        int tp = op[a]; op[a] = op[b]; op[b] = tp;
                    }
                }
            }
            for (int j = 0; j < 6; j++) order_out[t * 6 + j] = op[j];
        }
        if (hot_count_out) hot_count_out[0] = hc;
    }
#endif
}

// ======================================================================================
// 7. FUSED COMBINE + HC_POST (Step 14) & STANDALONE HC_POST (Step 10)
// ======================================================================================

ENTRY combine_hc_post(
    int K, int n, int top, int do_combine,
    const float *z, const int *order, const float *shared,
    const float *y_direct,
    const float *post, const float *comb,
    float *streams
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        const float *p = post + 4 * t;
        const float *c = comb + 16 * t;
        float *s = streams + (u64)t * 4 * n;
        for (int i = 0; i < n; i++) {
            float yv;
            if (do_combine) {
                float total = 0.0f;
                for (int j = 0; j < top; j++) total += z[(u64)order[t * top + j] * n + i];
                yv = bf16_to_f32(f32_to_bf16(total + shared[(u64)t * n + i]));
            } else {
                yv = y_direct[(u64)t * n + i];
            }
            float s0 = s[i], s1 = s[n + i], s2 = s[2 * n + i], s3 = s[3 * n + i];
            for (int d = 0; d < 4; d++) {
                float sum = yv * p[d];
                sum = fmaf(s0, c[d + 0], sum);
                sum = fmaf(s1, c[d + 4], sum);
                sum = fmaf(s2, c[d + 8], sum);
                sum = fmaf(s3, c[d + 12], sum);
                s[d * n + i] = sum;
            }
        }
    }
#else
    // Grid: ((n + 63) / 64, K, 1), Block: (64, 1, 1) -> 80*K blocks
    int i = blockIdx.x * 64 + threadIdx.x;
    int t = blockIdx.y;
    if (i >= n) return;
    float yv;
    if (do_combine) {
        float total = 0.0f;
        for (int j = 0; j < top; j++) total += z[(u64)order[t * top + j] * n + i];
        yv = bf16_to_f32(f32_to_bf16(total + shared[(u64)t * n + i]));
    } else {
        yv = y_direct[(u64)t * n + i];
    }
    const float *p = post + 4 * t;
    const float *c = comb + 16 * t;
    float *s = streams + (u64)t * 4 * n;
    float s0 = s[i], s1 = s[n + i], s2 = s[2 * n + i], s3 = s[3 * n + i];
    #pragma unroll
    for (int d = 0; d < 4; d++) {
        float sum = yv * p[d];
        sum = fmaf(s0, c[d + 0], sum);
        sum = fmaf(s1, c[d + 4], sum);
        sum = fmaf(s2, c[d + 8], sum);
        sum = fmaf(s3, c[d + 12], sum);
        s[d * n + i] = sum;
    }
#endif
}

// ======================================================================================
// 8. HAND-WRITTEN BF16 GEMV KERNELS FOR K <= 9 (128-bit vectorized, warp-per-row)
// ======================================================================================

ENTRY gemv_bf16(
    int K, int R, int C,
    const u16 *w, const u16 *x, float *out_f32, u16 *out_bf16
) {
#ifdef HOST
    for (int r = 0; r < R; r++) {
        const u16 *wr = w + (u64)r * C;
        for (int t = 0; t < K; t++) {
            const u16 *xt = x + (u64)t * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            if (out_f32) out_f32[(u64)t * R + r] = acc;
            if (out_bf16) out_bf16[(u64)t * R + r] = f32_to_bf16(acc);
        }
    }
#else
    // Variable warps/block (blockDim.x >> 5): 2 warps/block for small R (router=384 -> 192 blocks),
    // 4 warps/block for larger R. Dedicated K==1 register path avoids acc[9] local memory spill!
    int wpb = blockDim.x >> 5;
    int r = blockIdx.x * wpb + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R) return;
    const uint4 *wr = (const uint4 *)(w + (u64)r * C);
    int n8 = C >> 3;
    if (K == 1) {
        const uint4 *xr = (const uint4 *)x;
        float acc = 0.0f;
        for (int i = lane; i < n8; i += 32) {
            uint4 wv = __ldg(wr + i);
            uint4 xv = __ldg(xr + i);
            acc = fmaf(float_of(wv.x << 16),          float_of(xv.x << 16),          acc);
            acc = fmaf(float_of(wv.x & 0xffff0000u),  float_of(xv.x & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.y << 16),          float_of(xv.y << 16),          acc);
            acc = fmaf(float_of(wv.y & 0xffff0000u),  float_of(xv.y & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.z << 16),          float_of(xv.z << 16),          acc);
            acc = fmaf(float_of(wv.z & 0xffff0000u),  float_of(xv.z & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.w << 16),          float_of(xv.w << 16),          acc);
            acc = fmaf(float_of(wv.w & 0xffff0000u),  float_of(xv.w & 0xffff0000u),  acc);
        }
        float s = warp_sum_f32(acc);
        if (lane == 0) {
            if (out_f32) out_f32[r] = s;
            if (out_bf16) out_bf16[r] = f32_to_bf16(s);
        }
        return;
    }
    if (K <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < n8; i += 32) {
            uint4 wv = __ldg(wr + i);
            float w0 = float_of(wv.x << 16), w1 = float_of(wv.x & 0xffff0000u);
            float w2 = float_of(wv.y << 16), w3 = float_of(wv.y & 0xffff0000u);
            float w4 = float_of(wv.z << 16), w5 = float_of(wv.z & 0xffff0000u);
            float w6 = float_of(wv.w << 16), w7 = float_of(wv.w & 0xffff0000u);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
                    acc[t] = fmaf(w0, float_of(xv.x << 16),         acc[t]);
                    acc[t] = fmaf(w1, float_of(xv.x & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(w2, float_of(xv.y << 16),         acc[t]);
                    acc[t] = fmaf(w3, float_of(xv.y & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(w4, float_of(xv.z << 16),         acc[t]);
                    acc[t] = fmaf(w5, float_of(xv.z & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(w6, float_of(xv.w << 16),         acc[t]);
                    acc[t] = fmaf(w7, float_of(xv.w & 0xffff0000u), acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < K) {
                float s = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    if (out_f32) out_f32[(u64)t * R + r] = s;
                    if (out_bf16) out_bf16[(u64)t * R + r] = f32_to_bf16(s);
                }
            }
        }
        return;
    }
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(wr + i);
        float w0 = float_of(wv.x << 16), w1 = float_of(wv.x & 0xffff0000u);
        float w2 = float_of(wv.y << 16), w3 = float_of(wv.y & 0xffff0000u);
        float w4 = float_of(wv.z << 16), w5 = float_of(wv.z & 0xffff0000u);
        float w6 = float_of(wv.w << 16), w7 = float_of(wv.w & 0xffff0000u);
        #pragma unroll
        for (int t = 0; t < 9; t++) {
            if (t < K) {
                uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
                acc[t] = fmaf(w0, float_of(xv.x << 16),         acc[t]);
                acc[t] = fmaf(w1, float_of(xv.x & 0xffff0000u), acc[t]);
                acc[t] = fmaf(w2, float_of(xv.y << 16),         acc[t]);
                acc[t] = fmaf(w3, float_of(xv.y & 0xffff0000u), acc[t]);
                acc[t] = fmaf(w4, float_of(xv.z << 16),         acc[t]);
                acc[t] = fmaf(w5, float_of(xv.z & 0xffff0000u), acc[t]);
                acc[t] = fmaf(w6, float_of(xv.w << 16),         acc[t]);
                acc[t] = fmaf(w7, float_of(xv.w & 0xffff0000u), acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float s = warp_sum_f32(acc[t]);
            if (lane == 0) {
                if (out_f32) out_f32[(u64)t * R + r] = s;
                if (out_bf16) out_bf16[(u64)t * R + r] = f32_to_bf16(s);
            }
        }
    }
#endif
}

// Fused q_a + kv BF16 GEMV (same x [K, C], two weight matrices, two outputs).
ENTRY gemv_bf16_pair(
    int K, int R0, int R1, int C,
    const u16 *w0, const u16 *w1, const u16 *x,
    float *out0, float *out1
) {
#ifdef HOST
    for (int r = 0; r < R0 + R1; r++) {
        const u16 *wr = (r < R0) ? (w0 + (u64)r * C) : (w1 + (u64)(r - R0) * C);
        for (int t = 0; t < K; t++) {
            const u16 *xt = x + (u64)t * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            if (r < R0) out0[(u64)t * R0 + r] = acc;
            else        out1[(u64)t * R1 + (r - R0)] = acc;
        }
    }
#else
    int wpb = blockDim.x >> 5;
    int r = blockIdx.x * wpb + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R0 + R1) return;
    int is1 = (r >= R0);
    int rr = is1 ? (r - R0) : r;
    const uint4 *wr = (const uint4 *)((is1 ? w1 : w0) + (u64)rr * C);
    int n8 = C >> 3;
    if (K == 1) {
        const uint4 *xr = (const uint4 *)x;
        float acc = 0.0f;
        for (int i = lane; i < n8; i += 32) {
            uint4 wv = __ldg(wr + i);
            uint4 xv = __ldg(xr + i);
            acc = fmaf(float_of(wv.x << 16),          float_of(xv.x << 16),          acc);
            acc = fmaf(float_of(wv.x & 0xffff0000u),  float_of(xv.x & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.y << 16),          float_of(xv.y << 16),          acc);
            acc = fmaf(float_of(wv.y & 0xffff0000u),  float_of(xv.y & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.z << 16),          float_of(xv.z << 16),          acc);
            acc = fmaf(float_of(wv.z & 0xffff0000u),  float_of(xv.z & 0xffff0000u),  acc);
            acc = fmaf(float_of(wv.w << 16),          float_of(xv.w << 16),          acc);
            acc = fmaf(float_of(wv.w & 0xffff0000u),  float_of(xv.w & 0xffff0000u),  acc);
        }
        float s = warp_sum_f32(acc);
        if (lane == 0) {
            if (is1) out1[rr] = s;
            else     out0[rr] = s;
        }
        return;
    }
    if (K <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < n8; i += 32) {
            uint4 wv = __ldg(wr + i);
            float a0 = float_of(wv.x << 16), a1 = float_of(wv.x & 0xffff0000u);
            float a2 = float_of(wv.y << 16), a3 = float_of(wv.y & 0xffff0000u);
            float a4 = float_of(wv.z << 16), a5 = float_of(wv.z & 0xffff0000u);
            float a6 = float_of(wv.w << 16), a7 = float_of(wv.w & 0xffff0000u);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
                    acc[t] = fmaf(a0, float_of(xv.x << 16),         acc[t]);
                    acc[t] = fmaf(a1, float_of(xv.x & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(a2, float_of(xv.y << 16),         acc[t]);
                    acc[t] = fmaf(a3, float_of(xv.y & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(a4, float_of(xv.z << 16),         acc[t]);
                    acc[t] = fmaf(a5, float_of(xv.z & 0xffff0000u), acc[t]);
                    acc[t] = fmaf(a6, float_of(xv.w << 16),         acc[t]);
                    acc[t] = fmaf(a7, float_of(xv.w & 0xffff0000u), acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < K) {
                float s = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    if (is1) out1[(u64)t * R1 + rr] = s;
                    else     out0[(u64)t * R0 + rr] = s;
                }
            }
        }
        return;
    }
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(wr + i);
        float a0 = float_of(wv.x << 16), a1 = float_of(wv.x & 0xffff0000u);
        float a2 = float_of(wv.y << 16), a3 = float_of(wv.y & 0xffff0000u);
        float a4 = float_of(wv.z << 16), a5 = float_of(wv.z & 0xffff0000u);
        float a6 = float_of(wv.w << 16), a7 = float_of(wv.w & 0xffff0000u);
        #pragma unroll
        for (int t = 0; t < 9; t++) {
            if (t < K) {
                uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
                acc[t] = fmaf(a0, float_of(xv.x << 16),         acc[t]);
                acc[t] = fmaf(a1, float_of(xv.x & 0xffff0000u), acc[t]);
                acc[t] = fmaf(a2, float_of(xv.y << 16),         acc[t]);
                acc[t] = fmaf(a3, float_of(xv.y & 0xffff0000u), acc[t]);
                acc[t] = fmaf(a4, float_of(xv.z << 16),         acc[t]);
                acc[t] = fmaf(a5, float_of(xv.z & 0xffff0000u), acc[t]);
                acc[t] = fmaf(a6, float_of(xv.w << 16),         acc[t]);
                acc[t] = fmaf(a7, float_of(xv.w & 0xffff0000u), acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float s = warp_sum_f32(acc[t]);
            if (lane == 0) {
                if (is1) out1[(u64)t * R1 + rr] = s;
                else     out0[(u64)t * R0 + rr] = s;
            }
        }
    }
#endif
}

// Grouped BF16 GEMV for out_a: G groups, each [R_g, C_g] * x[K, G, C_g] -> out[K, G, R_g] (BF16).
ENTRY gemv_bf16_grouped(
    int K, int G, int Rg, int Cg,
    const u16 *w, const u16 *x, u16 *out_bf16, float *out_f32
) {
#ifdef HOST
    for (int g = 0; g < G; g++) {
        for (int r = 0; r < Rg; r++) {
            const u16 *wr = w + ((u64)g * Rg + r) * Cg;
            for (int t = 0; t < K; t++) {
                const u16 *xt = x + ((u64)t * G + g) * Cg;
                float acc = 0.0f;
                for (int c = 0; c < Cg; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
                u64 oi = ((u64)t * G + g) * Rg + r;
                if (out_bf16) out_bf16[oi] = f32_to_bf16(acc);
                if (out_f32) out_f32[oi] = acc;
            }
        }
    }
#else
    int gr = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gr >= G * Rg) return;
    int g = gr / Rg;
    int r = gr - g * Rg;
    const uint4 *wr = (const uint4 *)(w + (u64)gr * Cg);
    int n8 = Cg >> 3;
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(wr + i);
        float a0 = bf16_to_f32((u16)(wv.x & 0xffffu)), a1 = bf16_to_f32((u16)(wv.x >> 16));
        float a2 = bf16_to_f32((u16)(wv.y & 0xffffu)), a3 = bf16_to_f32((u16)(wv.y >> 16));
        float a4 = bf16_to_f32((u16)(wv.z & 0xffffu)), a5 = bf16_to_f32((u16)(wv.z >> 16));
        float a6 = bf16_to_f32((u16)(wv.w & 0xffffu)), a7 = bf16_to_f32((u16)(wv.w >> 16));
        for (int t = 0; t < K; t++) {
            uint4 xv = __ldg((const uint4 *)(x + ((u64)t * G + g) * Cg) + i);
            acc[t] = fmaf(a0, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
            acc[t] = fmaf(a1, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
            acc[t] = fmaf(a2, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
            acc[t] = fmaf(a3, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
            acc[t] = fmaf(a4, bf16_to_f32((u16)(xv.z & 0xffffu)), acc[t]);
            acc[t] = fmaf(a5, bf16_to_f32((u16)(xv.z >> 16)),      acc[t]);
            acc[t] = fmaf(a6, bf16_to_f32((u16)(xv.w & 0xffffu)), acc[t]);
            acc[t] = fmaf(a7, bf16_to_f32((u16)(xv.w >> 16)),      acc[t]);
        }
    }
    for (int t = 0; t < K; t++) {
        float s = warp_sum_f32(acc[t]);
        if (lane == 0) {
            u64 oi = ((u64)t * G + g) * Rg + r;
            if (out_bf16) out_bf16[oi] = f32_to_bf16(s);
            if (out_f32) out_f32[oi] = s;
        }
    }
#endif
}

// Fused BF16 out_b + hc_post stream update!
ENTRY gemv_bf16_hc_post(
    int K, int n, int C,
    const u16 *w, const u16 *x,
    const float *post, const float *comb, float *streams
) {
#ifdef HOST
    for (int r = 0; r < n; r++) {
        const u16 *wr = w + (u64)r * C;
        for (int t = 0; t < K; t++) {
            const u16 *xt = x + (u64)t * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            const float *p = post + 4 * t;
            const float *cm = comb + 16 * t;
            float *s = streams + (u64)t * 4 * n;
            float s0 = s[r], s1 = s[n + r], s2 = s[2 * n + r], s3 = s[3 * n + r];
            for (int d = 0; d < 4; d++) {
                float sum = acc * p[d];
                sum = fmaf(s0, cm[d + 0], sum);
                sum = fmaf(s1, cm[d + 4], sum);
                sum = fmaf(s2, cm[d + 8], sum);
                sum = fmaf(s3, cm[d + 12], sum);
                s[d * n + r] = sum;
            }
        }
    }
#else
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= n) return;
    const uint4 *wr = (const uint4 *)(w + (u64)r * C);
    int n8 = C >> 3;
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(wr + i);
        float a0 = bf16_to_f32((u16)(wv.x & 0xffffu)), a1 = bf16_to_f32((u16)(wv.x >> 16));
        float a2 = bf16_to_f32((u16)(wv.y & 0xffffu)), a3 = bf16_to_f32((u16)(wv.y >> 16));
        float a4 = bf16_to_f32((u16)(wv.z & 0xffffu)), a5 = bf16_to_f32((u16)(wv.z >> 16));
        float a6 = bf16_to_f32((u16)(wv.w & 0xffffu)), a7 = bf16_to_f32((u16)(wv.w >> 16));
        for (int t = 0; t < K; t++) {
            uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
            acc[t] = fmaf(a0, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
            acc[t] = fmaf(a1, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
            acc[t] = fmaf(a2, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
            acc[t] = fmaf(a3, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
            acc[t] = fmaf(a4, bf16_to_f32((u16)(xv.z & 0xffffu)), acc[t]);
            acc[t] = fmaf(a5, bf16_to_f32((u16)(xv.z >> 16)),      acc[t]);
            acc[t] = fmaf(a6, bf16_to_f32((u16)(xv.w & 0xffffu)), acc[t]);
            acc[t] = fmaf(a7, bf16_to_f32((u16)(xv.w >> 16)),      acc[t]);
        }
    }
    for (int t = 0; t < K; t++) {
        float yv = warp_sum_f32(acc[t]);
        if (lane == 0) {
            const float *p = post + 4 * t;
            const float *cm = comb + 16 * t;
            float *s = streams + (u64)t * 4 * n;
            float s0 = s[r], s1 = s[n + r], s2 = s[2 * n + r], s3 = s[3 * n + r];
            #pragma unroll
            for (int d = 0; d < 4; d++) {
                float sum = yv * p[d];
                sum = fmaf(s0, cm[d + 0], sum);
                sum = fmaf(s1, cm[d + 4], sum);
                sum = fmaf(s2, cm[d + 8], sum);
                sum = fmaf(s3, cm[d + 12], sum);
                s[d * n + r] = sum;
            }
        }
    }
#endif
}

// Fused BF16 q_b GEMV + forward RoPE in epilogue!
// Uses 16 threads per row (1 warp computes adjacent row pair (2*p, 2*p+1)) -> zero smem for RoPE!
ENTRY gemv_bf16_qb_rope(
    int K, int heads, int head, int C, int rot, s64 pos0,
    const u16 *w, const u16 *x, const float *rope_freqs, float mscale,
    float *out_q
) {
#ifdef HOST
    int R = heads * head;
    int nope = head - rot;
    for (int t = 0; t < K; t++) {
        const u16 *xt = x + (u64)t * C;
        for (int r = 0; r < R; r++) {
            const u16 *wr = w + (u64)r * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            out_q[(u64)t * R + r] = acc;
        }
        if (rot > 0 && rope_freqs) {
            float pf = (float)(pos0 + t);
            for (int h = 0; h < heads; h++) {
                float *v = out_q + ((u64)t * heads + h) * head + nope;
                for (int rp = 0; rp < rot / 2; rp++) {
                    float ang = pf * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = sinf(ang) * mscale;
                    float x0 = v[2 * rp], x1 = v[2 * rp + 1];
                    v[2 * rp]     = fmaf(-x1, s, x0 * c);
                    v[2 * rp + 1] = fmaf(x0, s, x1 * c);
                }
            }
        }
    }
#else
    // Grid: ((heads*head + 7) / 8, 1, 1), Block: (128, 1, 1) = 8 half-warps (16 threads/row).
    int r = blockIdx.x * 8 + (threadIdx.x >> 4);
    int R = heads * head;
    int hlane = threadIdx.x & 15;
    if (r >= R) return;
    const uint4 *wr = (const uint4 *)(w + (u64)r * C);
    int n8 = C >> 3;
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = hlane; i < n8; i += 16) {
        uint4 wv = __ldg(wr + i);
        float a0 = bf16_to_f32((u16)(wv.x & 0xffffu)), a1 = bf16_to_f32((u16)(wv.x >> 16));
        float a2 = bf16_to_f32((u16)(wv.y & 0xffffu)), a3 = bf16_to_f32((u16)(wv.y >> 16));
        float a4 = bf16_to_f32((u16)(wv.z & 0xffffu)), a5 = bf16_to_f32((u16)(wv.z >> 16));
        float a6 = bf16_to_f32((u16)(wv.w & 0xffffu)), a7 = bf16_to_f32((u16)(wv.w >> 16));
        for (int t = 0; t < K; t++) {
            uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
            acc[t] = fmaf(a0, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
            acc[t] = fmaf(a1, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
            acc[t] = fmaf(a2, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
            acc[t] = fmaf(a3, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
            acc[t] = fmaf(a4, bf16_to_f32((u16)(xv.z & 0xffffu)), acc[t]);
            acc[t] = fmaf(a5, bf16_to_f32((u16)(xv.z >> 16)),      acc[t]);
            acc[t] = fmaf(a6, bf16_to_f32((u16)(xv.w & 0xffffu)), acc[t]);
            acc[t] = fmaf(a7, bf16_to_f32((u16)(xv.w >> 16)),      acc[t]);
        }
    }
    int d = r % head;
    int nope = head - rot;
    int do_rope = (rot > 0 && rope_freqs && d >= nope);
    int rp = (d - nope) >> 1;
    for (int t = 0; t < K; t++) {
        float v = acc[t];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (do_rope) {
            // Adjacent row (r^1) is in the other half of the same warp (lane ^ 16)!
            float other = __shfl_xor_sync(0xffffffffu, v, 16);
            if (hlane == 0) {
                float ang = (float)(pos0 + t) * rope_freqs[rp];
                float c = cosf(ang) * mscale;
                float s = sinf(ang) * mscale;
                v = ((d & 1) == 0) ? fmaf(-other, s, v * c) : fmaf(other, s, v * c);
                out_q[(u64)t * R + r] = v;
            }
        } else if (hlane == 0) {
            out_q[(u64)t * R + r] = v;
        }
    }
#endif
}

// Fused BF16 shared expert gate + up + clamp + SiLU -> BF16 (one launch!)
ENTRY shared_gate_up_bf16(
    int K, int ff, int n,
    const u16 *wg, const u16 *wu, const u16 *x, u16 *hid_bf16
) {
#ifdef HOST
    for (int r = 0; r < ff; r++) {
        const u16 *gr = wg + (u64)r * n;
        const u16 *ur = wu + (u64)r * n;
        for (int t = 0; t < K; t++) {
            const u16 *xt = x + (u64)t * n;
            float ag = 0.0f, au = 0.0f;
            for (int c = 0; c < n; c++) {
                float xv = bf16_to_f32(xt[c]);
                ag = fmaf(bf16_to_f32(gr[c]), xv, ag);
                au = fmaf(bf16_to_f32(ur[c]), xv, au);
            }
            hid_bf16[(u64)t * ff + r] = f32_to_bf16(silu_clamp_shared(ag, au));
        }
    }
#else
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= ff) return;
    const uint4 *gr = (const uint4 *)(wg + (u64)r * n);
    const uint4 *ur = (const uint4 *)(wu + (u64)r * n);
    int n8 = n >> 3;
    float ag[9], au[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int i = lane; i < n8; i += 32) {
        uint4 gv = __ldg(gr + i);
        uint4 uv = __ldg(ur + i);
        float g0 = bf16_to_f32((u16)(gv.x & 0xffffu)), g1 = bf16_to_f32((u16)(gv.x >> 16));
        float g2 = bf16_to_f32((u16)(gv.y & 0xffffu)), g3 = bf16_to_f32((u16)(gv.y >> 16));
        float g4 = bf16_to_f32((u16)(gv.z & 0xffffu)), g5 = bf16_to_f32((u16)(gv.z >> 16));
        float g6 = bf16_to_f32((u16)(gv.w & 0xffffu)), g7 = bf16_to_f32((u16)(gv.w >> 16));
        float u0 = bf16_to_f32((u16)(uv.x & 0xffffu)), u1 = bf16_to_f32((u16)(uv.x >> 16));
        float u2 = bf16_to_f32((u16)(uv.y & 0xffffu)), u3 = bf16_to_f32((u16)(uv.y >> 16));
        float u4 = bf16_to_f32((u16)(uv.z & 0xffffu)), u5 = bf16_to_f32((u16)(uv.z >> 16));
        float u6 = bf16_to_f32((u16)(uv.w & 0xffffu)), u7 = bf16_to_f32((u16)(uv.w >> 16));
        for (int t = 0; t < K; t++) {
            uint4 xv = __ldg((const uint4 *)(x + (u64)t * n) + i);
            float x0 = bf16_to_f32((u16)(xv.x & 0xffffu)), x1 = bf16_to_f32((u16)(xv.x >> 16));
            float x2 = bf16_to_f32((u16)(xv.y & 0xffffu)), x3 = bf16_to_f32((u16)(xv.y >> 16));
            float x4 = bf16_to_f32((u16)(xv.z & 0xffffu)), x5 = bf16_to_f32((u16)(xv.z >> 16));
            float x6 = bf16_to_f32((u16)(xv.w & 0xffffu)), x7 = bf16_to_f32((u16)(xv.w >> 16));
            ag[t] = fmaf(g0, x0, ag[t]); ag[t] = fmaf(g1, x1, ag[t]);
            ag[t] = fmaf(g2, x2, ag[t]); ag[t] = fmaf(g3, x3, ag[t]);
            ag[t] = fmaf(g4, x4, ag[t]); ag[t] = fmaf(g5, x5, ag[t]);
            ag[t] = fmaf(g6, x6, ag[t]); ag[t] = fmaf(g7, x7, ag[t]);
            au[t] = fmaf(u0, x0, au[t]); au[t] = fmaf(u1, x1, au[t]);
            au[t] = fmaf(u2, x2, au[t]); au[t] = fmaf(u3, x3, au[t]);
            au[t] = fmaf(u4, x4, au[t]); au[t] = fmaf(u5, x5, au[t]);
            au[t] = fmaf(u6, x6, au[t]); au[t] = fmaf(u7, x7, au[t]);
        }
    }
    for (int t = 0; t < K; t++) {
        float sg = warp_sum_f32(ag[t]);
        float su = warp_sum_f32(au[t]);
        if (lane == 0) hid_bf16[(u64)t * ff + r] = f32_to_bf16(silu_clamp_shared(sg, su));
    }
#endif
}

// ======================================================================================
// 9. BLOCK-QUANTIZED DENSE PACKERS (fast4, fast8, pair4) — EXACT CPU ENGINE VALUES
// ======================================================================================

ENTRY pack_fast4(int rows, int cols, const u16 *w_bf16, u8 *codes, u8 *scales) {
#ifdef HOST
    int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        for (int k = 0; k < nb; k++) {
            const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
            float x[32];
            float top = 0.0f;
            for (int j = 0; j < 32; j++) {
                x[j] = bf16_to_f32(src[j]);
                float a = fabsf(x[j]);
                if (a > top) top = a;
            }
            u8 first = scale_byte(top / 7.5f, 1);
            u8 best = first;
            float least = float_of(0x7f800000u);
            for (int down = 0; down < 9; down++) {
                if (down > (int)first) break;
                u8 b = (u8)(first - down);
                float s = scale_of_byte(b);
                float miss = 0.0f;
                for (int j = 0; j < 32; j++) {
                    float v = floorf(x[j] / s + 0.5f);
                    if (v < -8.0f) v = -8.0f;
                    if (v > 7.0f) v = 7.0f;
                    float e = x[j] - v * s;
                    miss += e * e;
                }
                if (miss < least) { least = miss; best = b; }
            }
            scales[(u64)r * nb + k] = best;
            float s = scale_of_byte(best);
            int q[32];
            for (int j = 0; j < 32; j++) {
                float v = floorf(x[j] / s + 0.5f);
                if (v < -8.0f) v = -8.0f;
                if (v > 7.0f) v = 7.0f;
                q[j] = (int)v;
            }
            u8 *dst = codes + ((u64)r * nb + k) * 16;
            for (int j = 0; j < 16; j++) dst[j] = (u8)((q[j] + 8) | ((q[16 + j] + 8) << 4));
        }
    }
#else
    int nb = cols / 32;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (u64)rows * nb) return;
    int r = (int)(idx / nb);
    int k = (int)(idx - (u64)r * nb);
    const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
    float x[32];
    float top = 0.0f;
    for (int j = 0; j < 32; j++) {
        x[j] = bf16_to_f32(src[j]);
        float a = fabsf(x[j]);
        if (a > top) top = a;
    }
    u8 first = scale_byte(top / 7.5f, 1);
    u8 best = first;
    float least = float_of(0x7f800000u);
    for (int down = 0; down < 9; down++) {
        if (down > (int)first) break;
        u8 b = (u8)(first - down);
        float s = scale_of_byte(b);
        float miss = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = floorf(x[j] / s + 0.5f);
            if (v < -8.0f) v = -8.0f;
            if (v > 7.0f) v = 7.0f;
            float e = x[j] - v * s;
            miss += e * e;
        }
        if (miss < least) { least = miss; best = b; }
    }
    scales[idx] = best;
    float s = scale_of_byte(best);
    int q[32];
    for (int j = 0; j < 32; j++) {
        float v = floorf(x[j] / s + 0.5f);
        if (v < -8.0f) v = -8.0f;
        if (v > 7.0f) v = 7.0f;
        q[j] = (int)v;
    }
    u8 *dst = codes + idx * 16;
    for (int j = 0; j < 16; j++) dst[j] = (u8)((q[j] + 8) | ((q[16 + j] + 8) << 4));
#endif
}

ENTRY pack_fast8(int rows, int cols, const u16 *w_bf16, s8 *codes, u8 *scales) {
#ifdef HOST
    int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        for (int k = 0; k < nb; k++) {
            const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
            float x[32];
            float top = 0.0f;
            for (int j = 0; j < 32; j++) {
                x[j] = bf16_to_f32(src[j]);
                float a = fabsf(x[j]);
                if (a > top) top = a;
            }
            u8 best = scale_byte(top / 127.0f, 1);
            scales[(u64)r * nb + k] = best;
            float s = scale_of_byte(best);
            s8 *dst = codes + ((u64)r * nb + k) * 32;
            for (int j = 0; j < 32; j++) {
                float v = floorf(x[j] / s + 0.5f);
                if (v < -128.0f) v = -128.0f;
                if (v > 127.0f) v = 127.0f;
                dst[j] = (s8)(int)v;
            }
        }
    }
#else
    int nb = cols / 32;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (u64)rows * nb) return;
    int r = (int)(idx / nb);
    int k = (int)(idx - (u64)r * nb);
    const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
    float x[32];
    float top = 0.0f;
    for (int j = 0; j < 32; j++) {
        x[j] = bf16_to_f32(src[j]);
        float a = fabsf(x[j]);
        if (a > top) top = a;
    }
    u8 best = scale_byte(top / 127.0f, 1);
    scales[idx] = best;
    float s = scale_of_byte(best);
    s8 *dst = codes + idx * 32;
    for (int j = 0; j < 32; j++) {
        float v = floorf(x[j] / s + 0.5f);
        if (v < -128.0f) v = -128.0f;
        if (v > 127.0f) v = 127.0f;
        dst[j] = (s8)(int)v;
    }
#endif
}

FN float whole_200(float x) {
    float y = x > 200.0f ? 200.0f : (x < -200.0f ? -200.0f : x);
    return (y + 12582912.0f) - 12582912.0f;
}

ENTRY pack_pair4(
    int rows, int cols, const u16 *w_bf16,
    const s8 *pair_table, const u8 *cells, float unit,
    u8 *codes, u8 *scales
) {
#ifdef HOST
    int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        for (int k = 0; k < nb; k++) {
            const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
            float p[16], q[16];
            float sq = 0.0f;
            for (int i = 0; i < 16; i++) {
                p[i] = bf16_to_f32(src[2 * i]);
                q[i] = bf16_to_f32(src[2 * i + 1]);
                sq += p[i] * p[i] + q[i] * q[i];
            }
            s64 first = (((s64)bits_of(sqrtf(sq / 32.0f) * unit) + 0x80000LL) >> 20) - 768LL;
            float best = float_of(0x7f800000u);
            u8 best_b = 0;
            u8 best_c[16];
            for (int d = 0; d < 5; d++) {
                s64 bb = first + d - 2;
                if (bb < 0) bb = 0;
                if (bb > 255) bb = 255;
                u8 b = (u8)bb;
                float s = scale_of_byte(b);
                u8 trial[16];
                float miss = 0.0f;
                for (int i = 0; i < 16; i++) {
                    int xi = (int)whole_200(p[i] / s) + 200;
                    int yi = (int)whole_200(q[i] / s) + 200;
                    u8 code = cells[xi * 401 + yi];
                    trial[i] = code;
                    float e = p[i] - (float)pair_table[2 * code] * s;
                    float f = q[i] - (float)pair_table[2 * code + 1] * s;
                    miss += e * e + f * f;
                }
                if (miss < best) {
                    best = miss;
                    best_b = b;
                    for (int i = 0; i < 16; i++) best_c[i] = trial[i];
                }
            }
            scales[(u64)r * nb + k] = best_b;
            u8 *dst = codes + ((u64)r * nb + k) * 16;
            for (int i = 0; i < 16; i++) dst[i] = best_c[i];
        }
    }
#else
    int nb = cols / 32;
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (u64)rows * nb) return;
    int r = (int)(idx / nb);
    int k = (int)(idx - (u64)r * nb);
    const u16 *src = w_bf16 + (u64)r * cols + 32 * k;
    float p[16], q[16];
    float sq = 0.0f;
    for (int i = 0; i < 16; i++) {
        p[i] = bf16_to_f32(src[2 * i]);
        q[i] = bf16_to_f32(src[2 * i + 1]);
        sq += p[i] * p[i] + q[i] * q[i];
    }
    s64 first = (((s64)bits_of(sqrtf(sq / 32.0f) * unit) + 0x80000LL) >> 20) - 768LL;
    float best = float_of(0x7f800000u);
    u8 best_b = 0;
    u8 best_c[16];
    for (int d = 0; d < 5; d++) {
        s64 bb = first + d - 2;
        if (bb < 0) bb = 0;
        if (bb > 255) bb = 255;
        u8 b = (u8)bb;
        float s = scale_of_byte(b);
        u8 trial[16];
        float miss = 0.0f;
        for (int i = 0; i < 16; i++) {
            int xi = (int)whole_200(p[i] / s) + 200;
            int yi = (int)whole_200(q[i] / s) + 200;
            u8 code = __ldg(cells + xi * 401 + yi);
            trial[i] = code;
            float e = p[i] - (float)pair_table[2 * code] * s;
            float f = q[i] - (float)pair_table[2 * code + 1] * s;
            miss += e * e + f * f;
        }
        if (miss < best) {
            best = miss;
            best_b = b;
            for (int i = 0; i < 16; i++) best_c[i] = trial[i];
        }
    }
    scales[idx] = best_b;
    u8 *dst = codes + idx * 16;
    for (int i = 0; i < 16; i++) dst[i] = best_c[i];
#endif
}

// ======================================================================================
// 10. BLOCK-QUANTIZED DENSE GEMVs (fast4=0, fast8=1, pair4=2) WITH FUSED EPILOGUES
// ======================================================================================
// Unified block dot helper: computes integer dot product for 1 block of 32 cols.
// fmt: 0 = fast4, 1 = fast8, 2 = pair4.

FN int quant_block_dot(
    int fmt, const u8 *codes_blk, const u16 *pair_lut,
    const u32 *qx_blk, int qsum_blk
) {
    if (fmt == 0) {
        // fast4: 16 bytes -> low nibbles cols 0..15, high nibbles cols 16..31.
        // Using dp4a.u32.s32 + bias correction (qsum_blk == -sum(qx))!
        const u32 *c = (const u32 *)codes_blk;
        int dot = qsum_blk * 8;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 w = c[j];
            dot = dp4a_us(w & 0x0f0f0f0fu, qx_blk[j], dot);
            dot = dp4a_us((w >> 4) & 0x0f0f0f0fu, qx_blk[4 + j], dot);
        }
        return dot;
    } else if (fmt == 1) {
        // fast8: 32 signed int8 bytes -> 8 dp4a.s32.s32!
        const u32 *c = (const u32 *)codes_blk;
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) dot = dp4a_ss(c[j], qx_blk[j], dot);
        return dot;
    } else {
        // pair4: 16 pair codes -> lookup (e, o) in pair_lut[256] (512 B smem)!
        const u32 *c = (const u32 *)codes_blk;
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 w = c[j];
            u32 w01 = (u32)pair_lut[w & 255u] | ((u32)pair_lut[(w >> 8) & 255u] << 16);
            u32 w23 = (u32)pair_lut[(w >> 16) & 255u] | ((u32)pair_lut[w >> 24] << 16);
            dot = dp4a_ss(w01, qx_blk[2 * j], dot);
            dot = dp4a_ss(w23, qx_blk[2 * j + 1], dot);
        }
        return dot;
    }
}

// General quantized GEMV (also used for shared down, standalone tests, etc.)
// epilogue: 0 = plain (out_f32/out_bf16), 1 = hc_post, 2 = grouped out_a (+ optional quant)
ENTRY gemv_quant(
    int fmt, int K, int G, int Rg, int Cg,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *out_f32, u16 *out_bf16,
    const float *post, const float *comb, float *streams
) {
    int nb = Cg / 32;
    int blk_bytes = (fmt == 1) ? 32 : 16;
#ifdef HOST
    for (int g = 0; g < G; g++) {
        for (int r = 0; r < Rg; r++) {
            u64 gr = (u64)g * Rg + r;
            for (int t = 0; t < K; t++) {
                float acc = 0.0f;
                for (int k = 0; k < nb; k++) {
                    u64 cidx = gr * nb + k;
                    u64 xblk = ((u64)t * G + g) * nb + k;
                    int dot = quant_block_dot(fmt, codes + cidx * blk_bytes, pair_lut_g,
                                              (const u32 *)(qx + xblk * 32), qsum ? qsum[xblk] : 0);
                    acc = fmaf((float)dot * qunit[xblk], scale_of_byte(scales[cidx]), acc);
                }
                u64 oi = ((u64)t * G + g) * Rg + r;
                if (streams) {
                    const float *p = post + 4 * t;
                    const float *cm = comb + 16 * t;
                    float *s = streams + (u64)t * 4 * Rg;
                    float s0 = s[r], s1 = s[Rg + r], s2 = s[2 * Rg + r], s3 = s[3 * Rg + r];
                    for (int d = 0; d < 4; d++) {
                        float sum = acc * p[d];
                        sum = fmaf(s0, cm[d + 0], sum);
                        sum = fmaf(s1, cm[d + 4], sum);
                        sum = fmaf(s2, cm[d + 8], sum);
                        sum = fmaf(s3, cm[d + 12], sum);
                        s[d * Rg + r] = sum;
                    }
                } else {
                    if (out_f32) out_f32[oi] = acc;
                    if (out_bf16) out_bf16[oi] = f32_to_bf16(acc);
                }
            }
        }
    }
#else
    // Grid: ((G*Rg + 3) / 4, 1, 1), Block: (128, 1, 1) = 4 warps (1 warp per row).
    __shared__ u16 s_lut[256];
    if (fmt == 2) {
        s_lut[threadIdx.x] = pair_lut_g[threadIdx.x];
        s_lut[threadIdx.x + 128] = pair_lut_g[threadIdx.x + 128];
        __syncthreads();
    }
    int gr = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gr >= G * Rg) return;
    int g = gr / Rg;
    int r = gr - g * Rg;
    u64 row_blk = (u64)gr * nb;
    if (K == 1) {
        float acc = 0.0f;
        for (int k = lane; k < nb; k += 32) {
            float sc = scale_of_byte(__ldg(scales + row_blk + k));
            u64 xblk = (u64)g * nb + k;
            const uint4 *xp = (const uint4 *)(qx + xblk * 32);
            uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            int dot;
            if (fmt == 0) {
                uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
                dot = __ldg(qsum + xblk) * 8;
                dot = dp4a_us(cv.x & 0x0f0f0f0fu, x0.x, dot); dot = dp4a_us((cv.x >> 4) & 0x0f0f0f0fu, x1.x, dot);
                dot = dp4a_us(cv.y & 0x0f0f0f0fu, x0.y, dot); dot = dp4a_us((cv.y >> 4) & 0x0f0f0f0fu, x1.y, dot);
                dot = dp4a_us(cv.z & 0x0f0f0f0fu, x0.z, dot); dot = dp4a_us((cv.z >> 4) & 0x0f0f0f0fu, x1.z, dot);
                dot = dp4a_us(cv.w & 0x0f0f0f0fu, x0.w, dot); dot = dp4a_us((cv.w >> 4) & 0x0f0f0f0fu, x1.w, dot);
            } else if (fmt == 1) {
                const uint4 *cp = (const uint4 *)(codes + (row_blk + k) * 32);
                uint4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
                dot = 0;
                dot = dp4a_ss(c0.x, x0.x, dot); dot = dp4a_ss(c0.y, x0.y, dot);
                dot = dp4a_ss(c0.z, x0.z, dot); dot = dp4a_ss(c0.w, x0.w, dot);
                dot = dp4a_ss(c1.x, x1.x, dot); dot = dp4a_ss(c1.y, x1.y, dot);
                dot = dp4a_ss(c1.z, x1.z, dot); dot = dp4a_ss(c1.w, x1.w, dot);
            } else {
                uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
                dot = 0;
                dot = dp4a_ss((u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16), x0.x, dot);
                dot = dp4a_ss((u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16), x0.y, dot);
                dot = dp4a_ss((u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16), x0.z, dot);
                dot = dp4a_ss((u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16), x0.w, dot);
                dot = dp4a_ss((u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16), x1.x, dot);
                dot = dp4a_ss((u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16), x1.y, dot);
                dot = dp4a_ss((u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16), x1.z, dot);
                dot = dp4a_ss((u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16), x1.w, dot);
            }
            acc = fmaf((float)dot * __ldg(qunit + xblk), sc, acc);
        }
        float yv = warp_sum_f32(acc);
        if (lane == 0) {
            if (streams) {
                float s0 = streams[r], s1 = streams[Rg + r], s2 = streams[2 * Rg + r], s3 = streams[3 * Rg + r];
                #pragma unroll
                for (int d = 0; d < 4; d++) {
                    float sum = yv * post[d];
                    sum = fmaf(s0, comb[d + 0], sum);
                    sum = fmaf(s1, comb[d + 4], sum);
                    sum = fmaf(s2, comb[d + 8], sum);
                    sum = fmaf(s3, comb[d + 12], sum);
                    streams[d * Rg + r] = sum;
                }
            } else {
                u64 oi = (u64)g * Rg + r;
                if (out_f32) out_f32[oi] = yv;
                if (out_bf16) out_bf16[oi] = f32_to_bf16(yv);
            }
        }
        return;
    }
    if (fmt == 2 && K <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = lane; k < nb; k += 32) {
            float sc = scale_of_byte(__ldg(scales + row_blk + k));
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16);
            u32 w2 = (u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16);
            u32 w4 = (u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16);
            u32 w6 = (u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    u64 xblk = ((u64)t * G + g) * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dot = 0;
                    dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                    dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                    dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                    dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                    acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < K) {
                float yv = warp_sum_f32(acc[t]);
                if (lane == 0) {
                    if (streams) {
                        const float *p = post + 4 * t;
                        const float *cm = comb + 16 * t;
                        float *s = streams + (u64)t * 4 * Rg;
                        float s0 = s[r], s1 = s[Rg + r], s2 = s[2 * Rg + r], s3 = s[3 * Rg + r];
                        #pragma unroll
                        for (int d = 0; d < 4; d++) {
                            float sum = yv * p[d];
                            sum = fmaf(s0, cm[d + 0], sum);
                            sum = fmaf(s1, cm[d + 4], sum);
                            sum = fmaf(s2, cm[d + 8], sum);
                            sum = fmaf(s3, cm[d + 12], sum);
                            s[d * Rg + r] = sum;
                        }
                    } else {
                        u64 oi = ((u64)t * G + g) * Rg + r;
                        if (out_f32) out_f32[oi] = yv;
                        if (out_bf16) out_bf16[oi] = f32_to_bf16(yv);
                    }
                }
            }
        }
        return;
    }
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;

    for (int k = lane; k < nb; k += 32) {
        float sc = scale_of_byte(__ldg(scales + row_blk + k));
        if (fmt == 0) {
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 c0 = cv.x, c1 = cv.y, c2 = cv.z, c3 = cv.w;
            u32 l0 = c0 & 0x0f0f0f0fu, h0 = (c0 >> 4) & 0x0f0f0f0fu;
            u32 l1 = c1 & 0x0f0f0f0fu, h1 = (c1 >> 4) & 0x0f0f0f0fu;
            u32 l2 = c2 & 0x0f0f0f0fu, h2 = (c2 >> 4) & 0x0f0f0f0fu;
            u32 l3 = c3 & 0x0f0f0f0fu, h3 = (c3 >> 4) & 0x0f0f0f0fu;
            for (int t = 0; t < K; t++) {
                u64 xblk = ((u64)t * G + g) * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = __ldg(qsum + xblk) * 8;
                dot = dp4a_us(l0, x0.x, dot); dot = dp4a_us(l1, x0.y, dot);
                dot = dp4a_us(l2, x0.z, dot); dot = dp4a_us(l3, x0.w, dot);
                dot = dp4a_us(h0, x1.x, dot); dot = dp4a_us(h1, x1.y, dot);
                dot = dp4a_us(h2, x1.z, dot); dot = dp4a_us(h3, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        } else if (fmt == 1) {
            const uint4 *cp = (const uint4 *)(codes + (row_blk + k) * 32);
            uint4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
            for (int t = 0; t < K; t++) {
                u64 xblk = ((u64)t * G + g) * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = 0;
                dot = dp4a_ss(c0.x, x0.x, dot); dot = dp4a_ss(c0.y, x0.y, dot);
                dot = dp4a_ss(c0.z, x0.z, dot); dot = dp4a_ss(c0.w, x0.w, dot);
                dot = dp4a_ss(c1.x, x1.x, dot); dot = dp4a_ss(c1.y, x1.y, dot);
                dot = dp4a_ss(c1.z, x1.z, dot); dot = dp4a_ss(c1.w, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        } else {
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16);
            u32 w2 = (u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16);
            u32 w4 = (u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16);
            u32 w6 = (u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    u64 xblk = ((u64)t * G + g) * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dot = 0;
                    dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                    dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                    dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                    dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                    acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float yv = warp_sum_f32(acc[t]);
            if (lane == 0) {
                if (streams) {
                    const float *p = post + 4 * t;
                    const float *cm = comb + 16 * t;
                    float *s = streams + (u64)t * 4 * Rg;
                    float s0 = s[r], s1 = s[Rg + r], s2 = s[2 * Rg + r], s3 = s[3 * Rg + r];
                    #pragma unroll
                    for (int d = 0; d < 4; d++) {
                        float sum = yv * p[d];
                        sum = fmaf(s0, cm[d + 0], sum);
                        sum = fmaf(s1, cm[d + 4], sum);
                        sum = fmaf(s2, cm[d + 8], sum);
                        sum = fmaf(s3, cm[d + 12], sum);
                        s[d * Rg + r] = sum;
                    }
                } else {
                    u64 oi = ((u64)t * G + g) * Rg + r;
                    if (out_f32) out_f32[oi] = yv;
                    if (out_bf16) out_bf16[oi] = f32_to_bf16(yv);
                }
            }
        }
    }
#endif
}

// Quantized q_b GEMV + fused forward RoPE! Uses 8 threads per row (nb=40 -> 5 blocks/thread, 4 rows/warp!).
ENTRY gemv_quant_qb_rope(
    int fmt, int K, int heads, int head, int C, int rot, s64 pos0,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    const float *rope_freqs, float mscale,
    float *out_q
) {
    int R = heads * head;
    int nb = C / 32;
    int blk_bytes = (fmt == 1) ? 32 : 16;
#ifdef HOST
    int nope = head - rot;
    for (int t = 0; t < K; t++) {
        for (int r = 0; r < R; r++) {
            float acc = 0.0f;
            for (int k = 0; k < nb; k++) {
                u64 cidx = (u64)r * nb + k;
                u64 xblk = (u64)t * nb + k;
                int dot = quant_block_dot(fmt, codes + cidx * blk_bytes, pair_lut_g,
                                          (const u32 *)(qx + xblk * 32), qsum ? qsum[xblk] : 0);
                acc = fmaf((float)dot * qunit[xblk], scale_of_byte(scales[cidx]), acc);
            }
            out_q[(u64)t * R + r] = acc;
        }
        if (rot > 0 && rope_freqs) {
            float pf = (float)(pos0 + t);
            for (int h = 0; h < heads; h++) {
                float *v = out_q + ((u64)t * heads + h) * head + nope;
                for (int rp = 0; rp < rot / 2; rp++) {
                    float ang = pf * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = sinf(ang) * mscale;
                    float x0 = v[2 * rp], x1 = v[2 * rp + 1];
                    v[2 * rp]     = fmaf(-x1, s, x0 * c);
                    v[2 * rp + 1] = fmaf(x0, s, x1 * c);
                }
            }
        }
    }
#else
    // Grid: ((R + 15) / 16, 1, 1), Block: (128, 1, 1) = 16 groups of 8 threads (4 rows/warp).
    __shared__ u16 s_lut[256];
    if (fmt == 2) {
        s_lut[threadIdx.x] = pair_lut_g[threadIdx.x];
        s_lut[threadIdx.x + 128] = pair_lut_g[threadIdx.x + 128];
        __syncthreads();
    }
    int r = blockIdx.x * 16 + (threadIdx.x >> 3);
    int glane = threadIdx.x & 7;
    if (r >= R) return;
    int d = r % head;
    int nope = head - rot;
    int do_rope = (rot > 0 && rope_freqs && d >= nope);
    int rp = (d - nope) >> 1;
    u64 row_blk = (u64)r * nb;
    if (K == 1) {
        float acc = 0.0f;
        for (int k = glane; k < nb; k += 8) {
            float sc = scale_of_byte(__ldg(scales + row_blk + k));
            const uint4 *xp = (const uint4 *)(qx + (u64)k * 32);
            uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            int dot;
            if (fmt == 0) {
                uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
                dot = __ldg(qsum + k) * 8;
                dot = dp4a_us(cv.x & 0x0f0f0f0fu, x0.x, dot); dot = dp4a_us((cv.x >> 4) & 0x0f0f0f0fu, x1.x, dot);
                dot = dp4a_us(cv.y & 0x0f0f0f0fu, x0.y, dot); dot = dp4a_us((cv.y >> 4) & 0x0f0f0f0fu, x1.y, dot);
                dot = dp4a_us(cv.z & 0x0f0f0f0fu, x0.z, dot); dot = dp4a_us((cv.z >> 4) & 0x0f0f0f0fu, x1.z, dot);
                dot = dp4a_us(cv.w & 0x0f0f0f0fu, x0.w, dot); dot = dp4a_us((cv.w >> 4) & 0x0f0f0f0fu, x1.w, dot);
            } else if (fmt == 1) {
                const uint4 *cp = (const uint4 *)(codes + (row_blk + k) * 32);
                uint4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
                dot = 0;
                dot = dp4a_ss(c0.x, x0.x, dot); dot = dp4a_ss(c0.y, x0.y, dot);
                dot = dp4a_ss(c0.z, x0.z, dot); dot = dp4a_ss(c0.w, x0.w, dot);
                dot = dp4a_ss(c1.x, x1.x, dot); dot = dp4a_ss(c1.y, x1.y, dot);
                dot = dp4a_ss(c1.z, x1.z, dot); dot = dp4a_ss(c1.w, x1.w, dot);
            } else {
                uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
                dot = 0;
                dot = dp4a_ss((u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16), x0.x, dot);
                dot = dp4a_ss((u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16), x0.y, dot);
                dot = dp4a_ss((u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16), x0.z, dot);
                dot = dp4a_ss((u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16), x0.w, dot);
                dot = dp4a_ss((u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16), x1.x, dot);
                dot = dp4a_ss((u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16), x1.y, dot);
                dot = dp4a_ss((u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16), x1.z, dot);
                dot = dp4a_ss((u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16), x1.w, dot);
            }
            acc = fmaf((float)dot * __ldg(qunit + k), sc, acc);
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (do_rope) {
            float other = __shfl_xor_sync(0xffffffffu, acc, 8);
            if (glane == 0) {
                float ang = (float)pos0 * rope_freqs[rp];
                float c = cosf(ang) * mscale;
                float s = sinf(ang) * mscale;
                acc = ((d & 1) == 0) ? fmaf(-other, s, acc * c) : fmaf(other, s, acc * c);
                out_q[r] = acc;
            }
        } else if (glane == 0) {
            out_q[r] = acc;
        }
        return;
    }
    if (fmt == 2 && K <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = glane; k < nb; k += 8) {
            float sc = scale_of_byte(__ldg(scales + row_blk + k));
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16);
            u32 w2 = (u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16);
            u32 w4 = (u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16);
            u32 w6 = (u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dot = 0;
                    dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                    dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                    dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                    dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                    acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < K) {
                float v = acc[t];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (do_rope) {
                    float other = __shfl_xor_sync(0xffffffffu, v, 8);
                    if (glane == 0) {
                        float ang = (float)(pos0 + t) * rope_freqs[rp];
                        float c = cosf(ang) * mscale;
                        float s = sinf(ang) * mscale;
                        v = ((d & 1) == 0) ? fmaf(-other, s, v * c) : fmaf(other, s, v * c);
                        out_q[(u64)t * R + r] = v;
                    }
                } else if (glane == 0) {
                    out_q[(u64)t * R + r] = v;
                }
            }
        }
        return;
    }
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;

    for (int k = glane; k < nb; k += 8) {
        float sc = scale_of_byte(__ldg(scales + row_blk + k));
        if (fmt == 0) {
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 l0 = cv.x & 0x0f0f0f0fu, h0 = (cv.x >> 4) & 0x0f0f0f0fu;
            u32 l1 = cv.y & 0x0f0f0f0fu, h1 = (cv.y >> 4) & 0x0f0f0f0fu;
            u32 l2 = cv.z & 0x0f0f0f0fu, h2 = (cv.z >> 4) & 0x0f0f0f0fu;
            u32 l3 = cv.w & 0x0f0f0f0fu, h3 = (cv.w >> 4) & 0x0f0f0f0fu;
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = __ldg(qsum + xblk) * 8;
                dot = dp4a_us(l0, x0.x, dot); dot = dp4a_us(l1, x0.y, dot);
                dot = dp4a_us(l2, x0.z, dot); dot = dp4a_us(l3, x0.w, dot);
                dot = dp4a_us(h0, x1.x, dot); dot = dp4a_us(h1, x1.y, dot);
                dot = dp4a_us(h2, x1.z, dot); dot = dp4a_us(h3, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        } else if (fmt == 1) {
            const uint4 *cp = (const uint4 *)(codes + (row_blk + k) * 32);
            uint4 c0 = __ldg(cp), c1 = __ldg(cp + 1);
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = 0;
                dot = dp4a_ss(c0.x, x0.x, dot); dot = dp4a_ss(c0.y, x0.y, dot);
                dot = dp4a_ss(c0.z, x0.z, dot); dot = dp4a_ss(c0.w, x0.w, dot);
                dot = dp4a_ss(c1.x, x1.x, dot); dot = dp4a_ss(c1.y, x1.y, dot);
                dot = dp4a_ss(c1.z, x1.z, dot); dot = dp4a_ss(c1.w, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        } else {
            uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[cv.x & 255u] | ((u32)s_lut[(cv.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(cv.x >> 16) & 255u] | ((u32)s_lut[cv.x >> 24] << 16);
            u32 w2 = (u32)s_lut[cv.y & 255u] | ((u32)s_lut[(cv.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(cv.y >> 16) & 255u] | ((u32)s_lut[cv.y >> 24] << 16);
            u32 w4 = (u32)s_lut[cv.z & 255u] | ((u32)s_lut[(cv.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(cv.z >> 16) & 255u] | ((u32)s_lut[cv.z >> 24] << 16);
            u32 w6 = (u32)s_lut[cv.w & 255u] | ((u32)s_lut[(cv.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(cv.w >> 16) & 255u] | ((u32)s_lut[cv.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dot = 0;
                    dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                    dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                    dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                    dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                    acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float v = acc[t];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (do_rope) {
                // Adjacent row (r ^ 1) is 8 lanes away in the same warp!
                float other = __shfl_xor_sync(0xffffffffu, v, 8);
                if (glane == 0) {
                    float ang = (float)(pos0 + t) * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = sinf(ang) * mscale;
                    v = ((d & 1) == 0) ? fmaf(-other, s, v * c) : fmaf(other, s, v * c);
                    out_q[(u64)t * R + r] = v;
                }
            } else if (glane == 0) {
                out_q[(u64)t * R + r] = v;
            }
        }
    }
#endif
}

// Quantize a BF16/F32 buffer [K, C] -> int8 q [K, C], float unit [K, C/32], int sum [K, C/32].
ENTRY quantize_vec(
    int count, int is_bf16, const void *x, s8 *q, float *unit, int *qsum
) {
#ifdef HOST
    for (int b = 0; b < count; b++) {
        float v[32];
        float top = 0.0f;
        for (int j = 0; j < 32; j++) {
            v[j] = is_bf16 ? bf16_to_f32(((const u16 *)x)[32 * b + j]) : ((const float *)x)[32 * b + j];
            float a = fabsf(v[j]);
            if (a > top) top = a;
        }
        float up = top < 1e-30f ? 0.0f : 127.0f / top;
        int total = 0;
        for (int j = 0; j < 32; j++) {
            s8 qv = (s8)(bits_of(v[j] * up + 12582912.0f) & 255u);
            q[32 * b + j] = qv;
            total += (int)qv;
        }
        unit[b] = top * (1.0f / 127.0f);
        if (qsum) qsum[b] = -total;
    }
#else
    // Grid: ((count + 7) / 8, 1, 1), Block: (256, 1, 1) = 8 warps (1 warp per 32-elem block).
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= count) return;
    float v = is_bf16 ? bf16_to_f32(((const u16 *)x)[32 * b + lane]) : ((const float *)x)[32 * b + lane];
    float top = warp_max_f32(fabsf(v));
    float up = top < 1e-30f ? 0.0f : 127.0f / top;
    s8 qv = (s8)(bits_of(v * up + 12582912.0f) & 255u);
    q[32 * b + lane] = qv;
    int total = warp_sum_i32((int)qv);
    if (lane == 0) {
        unit[b] = top * (1.0f / 127.0f);
        if (qsum) qsum[b] = -total;
    }
#endif
}

// Fused quantized shared expert gate + up + clamp + SiLU + int8 quantize (for shared_down)!
ENTRY shared_gate_up_quant(
    int fmt, int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    s8 *hq, float *hu, int *hsum
) {
    int nb = n / 32;
    int blk_bytes = (fmt == 1) ? 32 : 16;
#ifdef HOST
    for (int t = 0; t < K; t++) {
        for (int b = 0; b < ff / 32; b++) {
            float vals[32];
            float top = 0.0f;
            for (int j = 0; j < 32; j++) {
                int r = 32 * b + j;
                float ag = 0.0f, au = 0.0f;
                for (int k = 0; k < nb; k++) {
                    u64 cidx = (u64)r * nb + k;
                    u64 xblk = (u64)t * nb + k;
                    const u32 *xp = (const u32 *)(qx + xblk * 32);
                    int qs = qsum ? qsum[xblk] : 0;
                    int dg = quant_block_dot(fmt, g_codes + cidx * blk_bytes, pair_lut_g, xp, qs);
                    int du = quant_block_dot(fmt, u_codes + cidx * blk_bytes, pair_lut_g, xp, qs);
                    ag = fmaf((float)dg * qunit[xblk], scale_of_byte(g_scales[cidx]), ag);
                    au = fmaf((float)du * qunit[xblk], scale_of_byte(u_scales[cidx]), au);
                }
                float y = silu_clamp_shared(ag, au);
                vals[j] = y;
                float a = fabsf(y);
                if (a > top) top = a;
            }
            float up = top < 1e-30f ? 0.0f : 127.0f / top;
            int total = 0;
            for (int j = 0; j < 32; j++) {
                s8 qv = (s8)(bits_of(vals[j] * up + 12582912.0f) & 255u);
                hq[(u64)t * ff + 32 * b + j] = qv;
                total += (int)qv;
            }
            hu[(u64)t * (ff / 32) + b] = top * (1.0f / 127.0f);
            if (hsum) hsum[(u64)t * (ff / 32) + b] = -total;
        }
    }
#else
    // Grid: (ff / 32, 1, 1) -> wait: 72 blocks is < 188 SMs!
    // Instead: Grid: (ff / 4, 1, 1) = 576 blocks of 4 warps (1 warp per row) writing float hid,
    // OR Grid: (ff / 32, 1, 1) with 32 warps? 72 blocks * 1024 threads = 72 blocks on 188 SMs.
    // Wait: we want >= 188 blocks! So Grid: ((ff + 3) / 4, 1, 1) = 576 blocks of 128 threads,
    // writing to float hid (only 9*2304*4 = 80 KB in L2!), or block of 16 rows (144 blocks)?
    // Actually: 1 block per 32 rows with 8 threads/row = 256 threads/block -> 72 blocks;
    // OR 1 block per 4 rows (576 blocks -> 3 blocks/SM) writing hid_f32 (or if K=1, 32-row blocks:
    // wait, let's use 576 blocks of 4 warps -> write float into `hu`? No, keep hq/hu/hsum clean:
    // 1 block of 128 threads = 32 rows x 4 k-workers? Still 72 blocks!
    // Wait: for K=1, 2304 rows * 5120 * 0.53125 B * 2 = 12.5 MB! At 72 blocks on 188 SMs we'd
    // only get 38% of SMs! With 576 blocks (4 rows/block), we get 100% of 188 SMs!
    // So let's write hid_bf16/f32 in 576 blocks OR pass a separate scratch + 1 tiny quantize_vec!
    // Wait: we can pass `hq` as `(s8*)` and if `hsum == NULL` treat `hq` as `float*`! Even cleaner:
    // let's make `shared_gate_up_quant` do 32 rows/block ONLY when ff/32 >= 188, else let's have
    // a dedicated `shared_gate_up_quant_f32` (576 blocks -> writes f32 hid) + 1-us `quantize_vec`!
    // Here we implement the 32-row fused block version (works for any ff % 32 == 0) AND below we
    // also provide `shared_gate_up_quant_wide` (4 rows/block -> writes f32 hid) so we can benchmark both!
    __shared__ u16 s_lut[256];
    if (fmt == 2) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = pair_lut_g[i];
        __syncthreads();
    }
    // Block: (256, 1, 1) = 32 rows x 8 k-workers!
    int blk32 = blockIdx.x;
    int r_in = threadIdx.x >> 3;  // 0..31
    int kw = threadIdx.x & 7;     // 0..7
    int r = blk32 * 32 + r_in;
    if (r >= ff) return;
    float ag[9], au[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    u64 row_blk = (u64)r * nb;
    for (int k = kw; k < nb; k += 8) {
        float scg = scale_of_byte(__ldg(g_scales + row_blk + k));
        float scu = scale_of_byte(__ldg(u_scales + row_blk + k));
        if (fmt == 0) {
            uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
            uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int qs8 = __ldg(qsum + xblk) * 8;
                float un = __ldg(qunit + xblk);
                int dg = qs8;
                dg = dp4a_us(gc.x & 0x0f0f0f0fu, x0.x, dg); dg = dp4a_us((gc.x >> 4) & 0x0f0f0f0fu, x1.x, dg);
                dg = dp4a_us(gc.y & 0x0f0f0f0fu, x0.y, dg); dg = dp4a_us((gc.y >> 4) & 0x0f0f0f0fu, x1.y, dg);
                dg = dp4a_us(gc.z & 0x0f0f0f0fu, x0.z, dg); dg = dp4a_us((gc.z >> 4) & 0x0f0f0f0fu, x1.z, dg);
                dg = dp4a_us(gc.w & 0x0f0f0f0fu, x0.w, dg); dg = dp4a_us((gc.w >> 4) & 0x0f0f0f0fu, x1.w, dg);
                int du = qs8;
                du = dp4a_us(uc.x & 0x0f0f0f0fu, x0.x, du); du = dp4a_us((uc.x >> 4) & 0x0f0f0f0fu, x1.x, du);
                du = dp4a_us(uc.y & 0x0f0f0f0fu, x0.y, du); du = dp4a_us((uc.y >> 4) & 0x0f0f0f0fu, x1.y, du);
                du = dp4a_us(uc.z & 0x0f0f0f0fu, x0.z, du); du = dp4a_us((uc.z >> 4) & 0x0f0f0f0fu, x1.z, du);
                du = dp4a_us(uc.w & 0x0f0f0f0fu, x0.w, du); du = dp4a_us((uc.w >> 4) & 0x0f0f0f0fu, x1.w, du);
                ag[t] = fmaf((float)dg * un, scg, ag[t]);
                au[t] = fmaf((float)du * un, scu, au[t]);
            }
        } else if (fmt == 1) {
            const uint4 *gcp = (const uint4 *)(g_codes + (row_blk + k) * 32);
            const uint4 *ucp = (const uint4 *)(u_codes + (row_blk + k) * 32);
            uint4 g0 = __ldg(gcp), g1 = __ldg(gcp + 1);
            uint4 u0 = __ldg(ucp), u1 = __ldg(ucp + 1);
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                float un = __ldg(qunit + xblk);
                int dg = 0, du = 0;
                dg = dp4a_ss(g0.x, x0.x, dg); dg = dp4a_ss(g0.y, x0.y, dg);
                dg = dp4a_ss(g0.z, x0.z, dg); dg = dp4a_ss(g0.w, x0.w, dg);
                dg = dp4a_ss(g1.x, x1.x, dg); dg = dp4a_ss(g1.y, x1.y, dg);
                dg = dp4a_ss(g1.z, x1.z, dg); dg = dp4a_ss(g1.w, x1.w, dg);
                du = dp4a_ss(u0.x, x0.x, du); du = dp4a_ss(u0.y, x0.y, du);
                du = dp4a_ss(u0.z, x0.z, du); du = dp4a_ss(u0.w, x0.w, du);
                du = dp4a_ss(u1.x, x1.x, du); du = dp4a_ss(u1.y, x1.y, du);
                du = dp4a_ss(u1.z, x1.z, du); du = dp4a_ss(u1.w, x1.w, du);
                ag[t] = fmaf((float)dg * un, scg, ag[t]);
                au[t] = fmaf((float)du * un, scu, au[t]);
            }
        } else {
            uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
            uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
            u32 gw0 = (u32)s_lut[gc.x & 255u] | ((u32)s_lut[(gc.x >> 8) & 255u] << 16);
            u32 gw1 = (u32)s_lut[(gc.x >> 16) & 255u] | ((u32)s_lut[gc.x >> 24] << 16);
            u32 gw2 = (u32)s_lut[gc.y & 255u] | ((u32)s_lut[(gc.y >> 8) & 255u] << 16);
            u32 gw3 = (u32)s_lut[(gc.y >> 16) & 255u] | ((u32)s_lut[gc.y >> 24] << 16);
            u32 gw4 = (u32)s_lut[gc.z & 255u] | ((u32)s_lut[(gc.z >> 8) & 255u] << 16);
            u32 gw5 = (u32)s_lut[(gc.z >> 16) & 255u] | ((u32)s_lut[gc.z >> 24] << 16);
            u32 gw6 = (u32)s_lut[gc.w & 255u] | ((u32)s_lut[(gc.w >> 8) & 255u] << 16);
            u32 gw7 = (u32)s_lut[(gc.w >> 16) & 255u] | ((u32)s_lut[gc.w >> 24] << 16);
            u32 uw0 = (u32)s_lut[uc.x & 255u] | ((u32)s_lut[(uc.x >> 8) & 255u] << 16);
            u32 uw1 = (u32)s_lut[(uc.x >> 16) & 255u] | ((u32)s_lut[uc.x >> 24] << 16);
            u32 uw2 = (u32)s_lut[uc.y & 255u] | ((u32)s_lut[(uc.y >> 8) & 255u] << 16);
            u32 uw3 = (u32)s_lut[(uc.y >> 16) & 255u] | ((u32)s_lut[uc.y >> 24] << 16);
            u32 uw4 = (u32)s_lut[uc.z & 255u] | ((u32)s_lut[(uc.z >> 8) & 255u] << 16);
            u32 uw5 = (u32)s_lut[(uc.z >> 16) & 255u] | ((u32)s_lut[uc.z >> 24] << 16);
            u32 uw6 = (u32)s_lut[uc.w & 255u] | ((u32)s_lut[(uc.w >> 8) & 255u] << 16);
            u32 uw7 = (u32)s_lut[(uc.w >> 16) & 255u] | ((u32)s_lut[uc.w >> 24] << 16);
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                float un = __ldg(qunit + xblk);
                int dg = 0, du = 0;
                dg = dp4a_ss(gw0, x0.x, dg); dg = dp4a_ss(gw1, x0.y, dg);
                dg = dp4a_ss(gw2, x0.z, dg); dg = dp4a_ss(gw3, x0.w, dg);
                dg = dp4a_ss(gw4, x1.x, dg); dg = dp4a_ss(gw5, x1.y, dg);
                dg = dp4a_ss(gw6, x1.z, dg); dg = dp4a_ss(gw7, x1.w, dg);
                du = dp4a_ss(uw0, x0.x, du); du = dp4a_ss(uw1, x0.y, du);
                du = dp4a_ss(uw2, x0.z, du); du = dp4a_ss(uw3, x0.w, du);
                du = dp4a_ss(uw4, x1.x, du); du = dp4a_ss(uw5, x1.y, du);
                du = dp4a_ss(uw6, x1.z, du); du = dp4a_ss(uw7, x1.w, du);
                ag[t] = fmaf((float)dg * un, scg, ag[t]);
                au[t] = fmaf((float)du * un, scu, au[t]);
            }
        }
    }
    __shared__ float s_hid[32];
    for (int t = 0; t < K; t++) {
        float sg = ag[t], su = au[t];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sg += __shfl_xor_sync(0xffffffffu, sg, off);
            su += __shfl_xor_sync(0xffffffffu, su, off);
        }
        if (kw == 0) s_hid[r_in] = silu_clamp_shared(sg, su);
        __syncthreads();
        if (threadIdx.x < 32) {
            float y = s_hid[threadIdx.x];
            float top = warp_max_f32(fabsf(y));
            float up = top < 1e-30f ? 0.0f : 127.0f / top;
            s8 qv = (s8)(bits_of(y * up + 12582912.0f) & 255u);
            hq[(u64)t * ff + blk32 * 32 + threadIdx.x] = qv;
            int total = warp_sum_i32((int)qv);
            if (threadIdx.x == 0) {
                hu[(u64)t * (ff / 32) + blk32] = top * (1.0f / 127.0f);
                if (hsum) hsum[(u64)t * (ff / 32) + blk32] = -total;
            }
        }
        __syncthreads();
    }
#endif
}

// Wide quantized shared expert gate + up + clamp + SiLU -> float32 hid [K, ff].
// Uses 1 warp per row (4 warps/block -> 576 blocks for ff=2304, saturating 188 SMs!),
// followed by a 2-us quantize_vec!
ENTRY shared_gate_up_quant_wide(
    int fmt, int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *hid_f32
) {
    int nb = n / 32;
    int blk_bytes = (fmt == 1) ? 32 : 16;
#ifdef HOST
    for (int t = 0; t < K; t++) {
        for (int r = 0; r < ff; r++) {
            float ag = 0.0f, au = 0.0f;
            for (int k = 0; k < nb; k++) {
                u64 cidx = (u64)r * nb + k;
                u64 xblk = (u64)t * nb + k;
                const u32 *xp = (const u32 *)(qx + xblk * 32);
                int qs = qsum ? qsum[xblk] : 0;
                int dg = quant_block_dot(fmt, g_codes + cidx * blk_bytes, pair_lut_g, xp, qs);
                int du = quant_block_dot(fmt, u_codes + cidx * blk_bytes, pair_lut_g, xp, qs);
                ag = fmaf((float)dg * qunit[xblk], scale_of_byte(g_scales[cidx]), ag);
                au = fmaf((float)du * qunit[xblk], scale_of_byte(u_scales[cidx]), au);
            }
            hid_f32[(u64)t * ff + r] = silu_clamp_shared(ag, au);
        }
    }
#else
    __shared__ u16 s_lut[256];
    if (fmt == 2) {
        s_lut[threadIdx.x] = pair_lut_g[threadIdx.x];
        s_lut[threadIdx.x + 128] = pair_lut_g[threadIdx.x + 128];
        __syncthreads();
    }
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= ff) return;
    u64 row_blk = (u64)r * nb;
    if (K == 1) {
        float ag = 0.0f, au = 0.0f;
        for (int k = lane; k < nb; k += 32) {
            float scg = scale_of_byte(__ldg(g_scales + row_blk + k));
            float scu = scale_of_byte(__ldg(u_scales + row_blk + k));
            const uint4 *xp = (const uint4 *)(qx + (u64)k * 32);
            uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
            float un = __ldg(qunit + k);
            int dg, du;
            if (fmt == 0) {
                uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
                uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
                int qs8 = __ldg(qsum + k) * 8;
                dg = qs8;
                dg = dp4a_us(gc.x & 0x0f0f0f0fu, x0.x, dg); dg = dp4a_us((gc.x >> 4) & 0x0f0f0f0fu, x1.x, dg);
                dg = dp4a_us(gc.y & 0x0f0f0f0fu, x0.y, dg); dg = dp4a_us((gc.y >> 4) & 0x0f0f0f0fu, x1.y, dg);
                dg = dp4a_us(gc.z & 0x0f0f0f0fu, x0.z, dg); dg = dp4a_us((gc.z >> 4) & 0x0f0f0f0fu, x1.z, dg);
                dg = dp4a_us(gc.w & 0x0f0f0f0fu, x0.w, dg); dg = dp4a_us((gc.w >> 4) & 0x0f0f0f0fu, x1.w, dg);
                du = qs8;
                du = dp4a_us(uc.x & 0x0f0f0f0fu, x0.x, du); du = dp4a_us((uc.x >> 4) & 0x0f0f0f0fu, x1.x, du);
                du = dp4a_us(uc.y & 0x0f0f0f0fu, x0.y, du); du = dp4a_us((uc.y >> 4) & 0x0f0f0f0fu, x1.y, du);
                du = dp4a_us(uc.z & 0x0f0f0f0fu, x0.z, du); du = dp4a_us((uc.z >> 4) & 0x0f0f0f0fu, x1.z, du);
                du = dp4a_us(uc.w & 0x0f0f0f0fu, x0.w, du); du = dp4a_us((uc.w >> 4) & 0x0f0f0f0fu, x1.w, du);
            } else if (fmt == 1) {
                const uint4 *gcp = (const uint4 *)(g_codes + (row_blk + k) * 32);
                const uint4 *ucp = (const uint4 *)(u_codes + (row_blk + k) * 32);
                uint4 g0 = __ldg(gcp), g1 = __ldg(gcp + 1);
                uint4 u0 = __ldg(ucp), u1 = __ldg(ucp + 1);
                dg = 0; du = 0;
                dg = dp4a_ss(g0.x, x0.x, dg); dg = dp4a_ss(g0.y, x0.y, dg);
                dg = dp4a_ss(g0.z, x0.z, dg); dg = dp4a_ss(g0.w, x0.w, dg);
                dg = dp4a_ss(g1.x, x1.x, dg); dg = dp4a_ss(g1.y, x1.y, dg);
                dg = dp4a_ss(g1.z, x1.z, dg); dg = dp4a_ss(g1.w, x1.w, dg);
                du = dp4a_ss(u0.x, x0.x, du); du = dp4a_ss(u0.y, x0.y, du);
                du = dp4a_ss(u0.z, x0.z, du); du = dp4a_ss(u0.w, x0.w, du);
                du = dp4a_ss(u1.x, x1.x, du); du = dp4a_ss(u1.y, x1.y, du);
                du = dp4a_ss(u1.z, x1.z, du); du = dp4a_ss(u1.w, x1.w, du);
            } else {
                uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
                uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
                dg = 0; du = 0;
                dg = dp4a_ss((u32)s_lut[gc.x & 255u] | ((u32)s_lut[(gc.x >> 8) & 255u] << 16), x0.x, dg);
                dg = dp4a_ss((u32)s_lut[(gc.x >> 16) & 255u] | ((u32)s_lut[gc.x >> 24] << 16), x0.y, dg);
                dg = dp4a_ss((u32)s_lut[gc.y & 255u] | ((u32)s_lut[(gc.y >> 8) & 255u] << 16), x0.z, dg);
                dg = dp4a_ss((u32)s_lut[(gc.y >> 16) & 255u] | ((u32)s_lut[gc.y >> 24] << 16), x0.w, dg);
                dg = dp4a_ss((u32)s_lut[gc.z & 255u] | ((u32)s_lut[(gc.z >> 8) & 255u] << 16), x1.x, dg);
                dg = dp4a_ss((u32)s_lut[(gc.z >> 16) & 255u] | ((u32)s_lut[gc.z >> 24] << 16), x1.y, dg);
                dg = dp4a_ss((u32)s_lut[gc.w & 255u] | ((u32)s_lut[(gc.w >> 8) & 255u] << 16), x1.z, dg);
                dg = dp4a_ss((u32)s_lut[(gc.w >> 16) & 255u] | ((u32)s_lut[gc.w >> 24] << 16), x1.w, dg);
                du = dp4a_ss((u32)s_lut[uc.x & 255u] | ((u32)s_lut[(uc.x >> 8) & 255u] << 16), x0.x, du);
                du = dp4a_ss((u32)s_lut[(uc.x >> 16) & 255u] | ((u32)s_lut[uc.x >> 24] << 16), x0.y, du);
                du = dp4a_ss((u32)s_lut[uc.y & 255u] | ((u32)s_lut[(uc.y >> 8) & 255u] << 16), x0.z, du);
                du = dp4a_ss((u32)s_lut[(uc.y >> 16) & 255u] | ((u32)s_lut[uc.y >> 24] << 16), x0.w, du);
                du = dp4a_ss((u32)s_lut[uc.z & 255u] | ((u32)s_lut[(uc.z >> 8) & 255u] << 16), x1.x, du);
                du = dp4a_ss((u32)s_lut[(uc.z >> 16) & 255u] | ((u32)s_lut[uc.z >> 24] << 16), x1.y, du);
                du = dp4a_ss((u32)s_lut[uc.w & 255u] | ((u32)s_lut[(uc.w >> 8) & 255u] << 16), x1.z, du);
                du = dp4a_ss((u32)s_lut[(uc.w >> 16) & 255u] | ((u32)s_lut[uc.w >> 24] << 16), x1.w, du);
            }
            ag = fmaf((float)dg * un, scg, ag);
            au = fmaf((float)du * un, scu, au);
        }
        float sg = warp_sum_f32(ag), su = warp_sum_f32(au);
        if (lane == 0) hid_f32[r] = silu_clamp_shared(sg, su);
        return;
    }
    if (fmt == 2 && K <= 4) {
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = lane; k < nb; k += 32) {
            float scg = scale_of_byte(__ldg(g_scales + row_blk + k));
            float scu = scale_of_byte(__ldg(u_scales + row_blk + k));
            uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[gc.x & 255u] | ((u32)s_lut[(gc.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(gc.x >> 16) & 255u] | ((u32)s_lut[gc.x >> 24] << 16);
            u32 w2 = (u32)s_lut[gc.y & 255u] | ((u32)s_lut[(gc.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(gc.y >> 16) & 255u] | ((u32)s_lut[gc.y >> 24] << 16);
            u32 w4 = (u32)s_lut[gc.z & 255u] | ((u32)s_lut[(gc.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(gc.z >> 16) & 255u] | ((u32)s_lut[gc.z >> 24] << 16);
            u32 w6 = (u32)s_lut[gc.w & 255u] | ((u32)s_lut[(gc.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(gc.w >> 16) & 255u] | ((u32)s_lut[gc.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dg = 0;
                    dg = dp4a_ss(w0, x0.x, dg); dg = dp4a_ss(w1, x0.y, dg);
                    dg = dp4a_ss(w2, x0.z, dg); dg = dp4a_ss(w3, x0.w, dg);
                    dg = dp4a_ss(w4, x1.x, dg); dg = dp4a_ss(w5, x1.y, dg);
                    dg = dp4a_ss(w6, x1.z, dg); dg = dp4a_ss(w7, x1.w, dg);
                    ag[t] = fmaf((float)dg * __ldg(qunit + xblk), scg, ag[t]);
                }
            }
            uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
            w0 = (u32)s_lut[uc.x & 255u] | ((u32)s_lut[(uc.x >> 8) & 255u] << 16);
            w1 = (u32)s_lut[(uc.x >> 16) & 255u] | ((u32)s_lut[uc.x >> 24] << 16);
            w2 = (u32)s_lut[uc.y & 255u] | ((u32)s_lut[(uc.y >> 8) & 255u] << 16);
            w3 = (u32)s_lut[(uc.y >> 16) & 255u] | ((u32)s_lut[uc.y >> 24] << 16);
            w4 = (u32)s_lut[uc.z & 255u] | ((u32)s_lut[(uc.z >> 8) & 255u] << 16);
            w5 = (u32)s_lut[(uc.z >> 16) & 255u] | ((u32)s_lut[uc.z >> 24] << 16);
            w6 = (u32)s_lut[uc.w & 255u] | ((u32)s_lut[(uc.w >> 8) & 255u] << 16);
            w7 = (u32)s_lut[(uc.w >> 16) & 255u] | ((u32)s_lut[uc.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int du = 0;
                    du = dp4a_ss(w0, x0.x, du); du = dp4a_ss(w1, x0.y, du);
                    du = dp4a_ss(w2, x0.z, du); du = dp4a_ss(w3, x0.w, du);
                    du = dp4a_ss(w4, x1.x, du); du = dp4a_ss(w5, x1.y, du);
                    du = dp4a_ss(w6, x1.z, du); du = dp4a_ss(w7, x1.w, du);
                    au[t] = fmaf((float)du * __ldg(qunit + xblk), scu, au[t]);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            if (t < K) {
                float sg = warp_sum_f32(ag[t]), su = warp_sum_f32(au[t]);
                if (lane == 0) hid_f32[(u64)t * ff + r] = silu_clamp_shared(sg, su);
            }
        }
        return;
    }
    float ag[9], au[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) { ag[t] = 0.0f; au[t] = 0.0f; }
    for (int k = lane; k < nb; k += 32) {
        float scg = scale_of_byte(__ldg(g_scales + row_blk + k));
        float scu = scale_of_byte(__ldg(u_scales + row_blk + k));
        if (fmt == 0) {
            uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
            uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int qs8 = __ldg(qsum + xblk) * 8;
                float un = __ldg(qunit + xblk);
                int dg = qs8, du = qs8;
                dg = dp4a_us(gc.x & 0x0f0f0f0fu, x0.x, dg); dg = dp4a_us((gc.x >> 4) & 0x0f0f0f0fu, x1.x, dg);
                dg = dp4a_us(gc.y & 0x0f0f0f0fu, x0.y, dg); dg = dp4a_us((gc.y >> 4) & 0x0f0f0f0fu, x1.y, dg);
                dg = dp4a_us(gc.z & 0x0f0f0f0fu, x0.z, dg); dg = dp4a_us((gc.z >> 4) & 0x0f0f0f0fu, x1.z, dg);
                dg = dp4a_us(gc.w & 0x0f0f0f0fu, x0.w, dg); dg = dp4a_us((gc.w >> 4) & 0x0f0f0f0fu, x1.w, dg);
                du = dp4a_us(uc.x & 0x0f0f0f0fu, x0.x, du); du = dp4a_us((uc.x >> 4) & 0x0f0f0f0fu, x1.x, du);
                du = dp4a_us(uc.y & 0x0f0f0f0fu, x0.y, du); du = dp4a_us((uc.y >> 4) & 0x0f0f0f0fu, x1.y, du);
                du = dp4a_us(uc.z & 0x0f0f0f0fu, x0.z, du); du = dp4a_us((uc.z >> 4) & 0x0f0f0f0fu, x1.z, du);
                du = dp4a_us(uc.w & 0x0f0f0f0fu, x0.w, du); du = dp4a_us((uc.w >> 4) & 0x0f0f0f0fu, x1.w, du);
                ag[t] = fmaf((float)dg * un, scg, ag[t]);
                au[t] = fmaf((float)du * un, scu, au[t]);
            }
        } else if (fmt == 1) {
            const uint4 *gcp = (const uint4 *)(g_codes + (row_blk + k) * 32);
            const uint4 *ucp = (const uint4 *)(u_codes + (row_blk + k) * 32);
            uint4 g0 = __ldg(gcp), g1 = __ldg(gcp + 1);
            uint4 u0 = __ldg(ucp), u1 = __ldg(ucp + 1);
            for (int t = 0; t < K; t++) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                float un = __ldg(qunit + xblk);
                int dg = 0, du = 0;
                dg = dp4a_ss(g0.x, x0.x, dg); dg = dp4a_ss(g0.y, x0.y, dg);
                dg = dp4a_ss(g0.z, x0.z, dg); dg = dp4a_ss(g0.w, x0.w, dg);
                dg = dp4a_ss(g1.x, x1.x, dg); dg = dp4a_ss(g1.y, x1.y, dg);
                dg = dp4a_ss(g1.z, x1.z, dg); dg = dp4a_ss(g1.w, x1.w, dg);
                du = dp4a_ss(u0.x, x0.x, du); du = dp4a_ss(u0.y, x0.y, du);
                du = dp4a_ss(u0.z, x0.z, du); du = dp4a_ss(u0.w, x0.w, du);
                du = dp4a_ss(u1.x, x1.x, du); du = dp4a_ss(u1.y, x1.y, du);
                du = dp4a_ss(u1.z, x1.z, du); du = dp4a_ss(u1.w, x1.w, du);
                ag[t] = fmaf((float)dg * un, scg, ag[t]);
                au[t] = fmaf((float)du * un, scu, au[t]);
            }
        } else {
            uint4 gc = __ldg((const uint4 *)(g_codes + (row_blk + k) * 16));
            u32 w0 = (u32)s_lut[gc.x & 255u] | ((u32)s_lut[(gc.x >> 8) & 255u] << 16);
            u32 w1 = (u32)s_lut[(gc.x >> 16) & 255u] | ((u32)s_lut[gc.x >> 24] << 16);
            u32 w2 = (u32)s_lut[gc.y & 255u] | ((u32)s_lut[(gc.y >> 8) & 255u] << 16);
            u32 w3 = (u32)s_lut[(gc.y >> 16) & 255u] | ((u32)s_lut[gc.y >> 24] << 16);
            u32 w4 = (u32)s_lut[gc.z & 255u] | ((u32)s_lut[(gc.z >> 8) & 255u] << 16);
            u32 w5 = (u32)s_lut[(gc.z >> 16) & 255u] | ((u32)s_lut[gc.z >> 24] << 16);
            u32 w6 = (u32)s_lut[gc.w & 255u] | ((u32)s_lut[(gc.w >> 8) & 255u] << 16);
            u32 w7 = (u32)s_lut[(gc.w >> 16) & 255u] | ((u32)s_lut[gc.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int dg = 0;
                    dg = dp4a_ss(w0, x0.x, dg); dg = dp4a_ss(w1, x0.y, dg);
                    dg = dp4a_ss(w2, x0.z, dg); dg = dp4a_ss(w3, x0.w, dg);
                    dg = dp4a_ss(w4, x1.x, dg); dg = dp4a_ss(w5, x1.y, dg);
                    dg = dp4a_ss(w6, x1.z, dg); dg = dp4a_ss(w7, x1.w, dg);
                    ag[t] = fmaf((float)dg * __ldg(qunit + xblk), scg, ag[t]);
                }
            }
            uint4 uc = __ldg((const uint4 *)(u_codes + (row_blk + k) * 16));
            w0 = (u32)s_lut[uc.x & 255u] | ((u32)s_lut[(uc.x >> 8) & 255u] << 16);
            w1 = (u32)s_lut[(uc.x >> 16) & 255u] | ((u32)s_lut[uc.x >> 24] << 16);
            w2 = (u32)s_lut[uc.y & 255u] | ((u32)s_lut[(uc.y >> 8) & 255u] << 16);
            w3 = (u32)s_lut[(uc.y >> 16) & 255u] | ((u32)s_lut[uc.y >> 24] << 16);
            w4 = (u32)s_lut[uc.z & 255u] | ((u32)s_lut[(uc.z >> 8) & 255u] << 16);
            w5 = (u32)s_lut[(uc.z >> 16) & 255u] | ((u32)s_lut[uc.z >> 24] << 16);
            w6 = (u32)s_lut[uc.w & 255u] | ((u32)s_lut[(uc.w >> 8) & 255u] << 16);
            w7 = (u32)s_lut[(uc.w >> 16) & 255u] | ((u32)s_lut[uc.w >> 24] << 16);
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    u64 xblk = (u64)t * nb + k;
                    const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int du = 0;
                    du = dp4a_ss(w0, x0.x, du); du = dp4a_ss(w1, x0.y, du);
                    du = dp4a_ss(w2, x0.z, du); du = dp4a_ss(w3, x0.w, du);
                    du = dp4a_ss(w4, x1.x, du); du = dp4a_ss(w5, x1.y, du);
                    du = dp4a_ss(w6, x1.z, du); du = dp4a_ss(w7, x1.w, du);
                    au[t] = fmaf((float)du * __ldg(qunit + xblk), scu, au[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float sg = warp_sum_f32(ag[t]), su = warp_sum_f32(au[t]);
            if (lane == 0) hid_f32[(u64)t * ff + r] = silu_clamp_shared(sg, su);
        }
    }
#endif
}

// ======================================================================================
// 11. STRIP-COOPERATIVE BIT-EXACT R3 ROUTED EXPERT KERNELS (HotKernelFast)
// ======================================================================================
// Reproduces cold_expert.c / mode_b_bench.py HotKernel BIT FOR BIT while saturating 188 SMs!

FN u32 r3_weights(u32 low, u32 high) {
    u32 l = low & 0x03030303u, s = high & 0x01010101u;
    u32 m = 0x01010101u + 3u * l + ((l & (l >> 1) & 0x01010101u) << 1);
    return (m ^ (s * 255u)) + s;
}

FN int r3_block(const u8 *strip, int k, int r, const s8 *q) {
    const u32 *b = (const u32 *)(strip + 192 * k + 4 * r);
    const u32 *x = (const u32 *)(q + 32 * k);
#ifndef HOST
    u32 l0 = __ldg(b + 0), l1 = __ldg(b + 16), h = __ldg(b + 32);
#else
    u32 l0 = b[0], l1 = b[16], h = b[32];
#endif
    int a = 0;
    #pragma unroll
    for (int v = 0; v < 4; v++) a = dp4a_ss(r3_weights(l0 >> (2 * v), h >> v), x[v], a);
    #pragma unroll
    for (int v = 0; v < 4; v++) a = dp4a_ss(r3_weights(l1 >> (2 * v), h >> (v + 4)), x[v + 4], a);
    return a;
}

// Bit-exact grouped warp-shuffle r3 gate+up+activate+quantize!
// 1 block = 32 rows (2 strips of 16) x 2 matrices (gate, up) = 4 warps (128 threads).
// Each warp = 16 rows (rr=0..15) x 2 k-workers (kw=0,1), ZERO __syncthreads() in the k loop!
// Groups all uses sharing the same expert row so each 14.38 MB expert is read ONCE for K=2..9!
ENTRY r3_gate_up_quant(
    int nu_max, const int *hot_count_ptr,
    const int *g_start, const int *g_cnt,
    const u8 *hot, u64 bytes, u64 up_off, const int *plan, int most,
    const s8 *q, const float *unit, int n, int ff,
    s8 *hq, float *hu
) {
    int blocks = n / 32;
#ifdef HOST
    int ng = hot_count_ptr ? hot_count_ptr[0] : nu_max;
    for (int g = 0; g < ng; g++) {
        int u0 = g_start ? g_start[g] : g;
        int cnt = g_cnt ? g_cnt[g] : 1;
        for (int m = 0; m < cnt; m++) {
            int use = u0 + m;
            int erow = plan[use];
            if (erow < 0) continue;
            int token = plan[most + use];
            float wt = float_of((u32)plan[2 * most + use]);
            const u8 *eg = hot + bytes * (u64)erow;
            const u8 *eu = eg + up_off;
            const s8 *x = q + (u64)token * n;
            const float *s = unit + (u64)token * blocks;
            for (int b32 = 0; b32 < ff / 32; b32++) {
                float vals[32];
                float top = 0.0f;
                for (int j = 0; j < 32; j++) {
                    int row = 32 * b32 + j;
                    const u8 *sg = eg + (u64)(row / 16) * 208 * blocks;
                    const u8 *su = eu + (u64)(row / 16) * 208 * blocks;
                    int rr = row % 16;
                    float ag = 0.0f, au = 0.0f;
                    for (int k = 0; k < blocks; k++) {
                        float scg = scale_of_byte(sg[192 * blocks + 16 * k + rr]);
                        float scu = scale_of_byte(su[192 * blocks + 16 * k + rr]);
                        ag = fmaf((float)r3_block(sg, k, rr, x) * s[k], scg, ag);
                        au = fmaf((float)r3_block(su, k, rr, x) * s[k], scu, au);
                    }
                    float y = r3_activate(ag, au, wt);
                    vals[j] = y;
                    float a = fabsf(y);
                    if (a > top) top = a;
                }
                float up = top < 1e-30f ? 0.0f : 127.0f / top;
                for (int j = 0; j < 32; j++) {
                    hq[(u64)use * ff + 32 * b32 + j] = (s8)(bits_of(vals[j] * up + 12582912.0f) & 255u);
                }
                hu[(u64)use * (ff / 32) + b32] = top * (1.0f / 127.0f);
            }
        }
    }
#else
    // Grid: (ff / 32, nu_max, 1), Block: (256, 1, 1) = 32 rows (2 strips) x 8 k-workers!
    // Double-buffered smem: ONLY 1 __syncthreads() per 8 k-blocks (20 barriers total vs 40),
    // grouped unique-expert reads in chunks of <=2 (tiny register count, full occupancy!).
    int g = blockIdx.y;
    int ng = hot_count_ptr ? hot_count_ptr[0] : nu_max;
    if (g >= ng) return;
    int u0 = g_start ? g_start[g] : g;
    int cnt = g_cnt ? g_cnt[g] : 1;
    if (cnt <= 0) return;
    int erow = plan[u0];
    if (erow < 0) return;

    int b32 = blockIdx.x;
    int r_in = threadIdx.x & 31;
    int kw = threadIdx.x >> 5;
    int rr = r_in & 15;
    int strip_id = b32 * 2 + (r_in >> 4);

    const u8 *eg = hot + bytes * (u64)erow;
    const u8 *sg = eg + (u64)strip_id * 208 * blocks;
    const u8 *su = eg + up_off + (u64)strip_id * 208 * blocks;
    const u8 *sg_sc = sg + 192 * blocks;
    const u8 *su_sc = su + 192 * blocks;

    __shared__ float sm_sg[2][8][32], sm_su[2][8][32];
    __shared__ float sm_tg[2][2][8][32], sm_tu[2][2][8][32];

    for (int m0 = 0; m0 < cnt; m0 += 2) {
        int mcnt = cnt - m0;
        if (mcnt > 2) mcnt = 2;
        int buf = 0;
        if (mcnt == 1) {
            int use = u0 + m0;
            int tok = plan[most + use];
            float wt = float_of((u32)plan[2 * most + use]);
            const s8 *x = q + (u64)tok * n;
            const float *s = unit + (u64)tok * blocks;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (int k0 = 0; k0 < blocks; k0 += 8) {
                int k = k0 + kw;
                if (k < blocks) {
                    const uint4 *xp = (const uint4 *)(x + 32 * k);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    float uval = __ldg(s + k);
                    const u32 *bg = (const u32 *)(sg + 192 * k + 4 * rr);
                    u32 gl0 = __ldg(bg + 0), gl1 = __ldg(bg + 16), gh = __ldg(bg + 32);
                    int ag = 0;
                    ag = dp4a_ss(r3_weights(gl0,      gh),      x0.x, ag);
                    ag = dp4a_ss(r3_weights(gl0 >> 2, gh >> 1), x0.y, ag);
                    ag = dp4a_ss(r3_weights(gl0 >> 4, gh >> 2), x0.z, ag);
                    ag = dp4a_ss(r3_weights(gl0 >> 6, gh >> 3), x0.w, ag);
                    ag = dp4a_ss(r3_weights(gl1,      gh >> 4), x1.x, ag);
                    ag = dp4a_ss(r3_weights(gl1 >> 2, gh >> 5), x1.y, ag);
                    ag = dp4a_ss(r3_weights(gl1 >> 4, gh >> 6), x1.z, ag);
                    ag = dp4a_ss(r3_weights(gl1 >> 6, gh >> 7), x1.w, ag);
                    sm_tg[buf][0][kw][r_in] = (float)ag * uval;
                    sm_sg[buf][kw][r_in] = scale_of_byte(__ldg(sg_sc + 16 * k + rr));

                    const u32 *bu = (const u32 *)(su + 192 * k + 4 * rr);
                    u32 ul0 = __ldg(bu + 0), ul1 = __ldg(bu + 16), uh = __ldg(bu + 32);
                    int au = 0;
                    au = dp4a_ss(r3_weights(ul0,      uh),      x0.x, au);
                    au = dp4a_ss(r3_weights(ul0 >> 2, uh >> 1), x0.y, au);
                    au = dp4a_ss(r3_weights(ul0 >> 4, uh >> 2), x0.z, au);
                    au = dp4a_ss(r3_weights(ul0 >> 6, uh >> 3), x0.w, au);
                    au = dp4a_ss(r3_weights(ul1,      uh >> 4), x1.x, au);
                    au = dp4a_ss(r3_weights(ul1 >> 2, uh >> 5), x1.y, au);
                    au = dp4a_ss(r3_weights(ul1 >> 4, uh >> 6), x1.z, au);
                    au = dp4a_ss(r3_weights(ul1 >> 6, uh >> 7), x1.w, au);
                    sm_tu[buf][0][kw][r_in] = (float)au * uval;
                    sm_su[buf][kw][r_in] = scale_of_byte(__ldg(su_sc + 16 * k + rr));
                }
                __syncthreads();
                int lim = blocks - k0;
                if (lim > 8) lim = 8;
                if (kw == 0) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) acc_g = fmaf(sm_tg[buf][0][j][r_in], sm_sg[buf][j][r_in], acc_g);
                    }
                } else if (kw == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) acc_u = fmaf(sm_tu[buf][0][j][r_in], sm_su[buf][j][r_in], acc_u);
                    }
                }
                buf ^= 1;
            }
            if (kw == 1) sm_tu[0][0][0][r_in] = acc_u;
            __syncthreads();
            if (kw == 0) {
                float y = r3_activate(acc_g, sm_tu[0][0][0][r_in], wt);
                float top = warp_max_f32(fabsf(y));
                float up = top < 1e-30f ? 0.0f : 127.0f / top;
                hq[(u64)use * ff + 32 * b32 + r_in] = (s8)(bits_of(y * up + 12582912.0f) & 255u);
                if (r_in == 0) hu[(u64)use * (ff / 32) + b32] = top * (1.0f / 127.0f);
            }
            if (m0 + 2 < cnt) __syncthreads();
        } else {
            int use0 = u0 + m0, use1 = use0 + 1;
            int tok0 = plan[most + use0], tok1 = plan[most + use1];
            float wt0 = float_of((u32)plan[2 * most + use0]);
            float wt1 = float_of((u32)plan[2 * most + use1]);
            const s8 *qx0 = q + (u64)tok0 * n, *qx1 = q + (u64)tok1 * n;
            const float *su0 = unit + (u64)tok0 * blocks, *su1 = unit + (u64)tok1 * blocks;
            float acc_g0 = 0.0f, acc_g1 = 0.0f;
            float acc_u0 = 0.0f, acc_u1 = 0.0f;
            for (int k0 = 0; k0 < blocks; k0 += 8) {
                int k = k0 + kw;
                if (k < blocks) {
                    const uint4 *xp0 = (const uint4 *)(qx0 + 32 * k);
                    uint4 a0 = __ldg(xp0), a1 = __ldg(xp0 + 1);
                    float uv0 = __ldg(su0 + k);
                    const uint4 *xp1 = (const uint4 *)(qx1 + 32 * k);
                    uint4 b0 = __ldg(xp1), b1 = __ldg(xp1 + 1);
                    float uv1 = __ldg(su1 + k);

                    const u32 *bg = (const u32 *)(sg + 192 * k + 4 * rr);
                    u32 gl0 = __ldg(bg + 0), gl1 = __ldg(bg + 16), gh = __ldg(bg + 32);
                    int ag0 = 0, ag1 = 0;
                    { u32 w = r3_weights(gl0,      gh);      ag0 = dp4a_ss(w, a0.x, ag0); ag1 = dp4a_ss(w, b0.x, ag1); }
                    { u32 w = r3_weights(gl0 >> 2, gh >> 1); ag0 = dp4a_ss(w, a0.y, ag0); ag1 = dp4a_ss(w, b0.y, ag1); }
                    { u32 w = r3_weights(gl0 >> 4, gh >> 2); ag0 = dp4a_ss(w, a0.z, ag0); ag1 = dp4a_ss(w, b0.z, ag1); }
                    { u32 w = r3_weights(gl0 >> 6, gh >> 3); ag0 = dp4a_ss(w, a0.w, ag0); ag1 = dp4a_ss(w, b0.w, ag1); }
                    { u32 w = r3_weights(gl1,      gh >> 4); ag0 = dp4a_ss(w, a1.x, ag0); ag1 = dp4a_ss(w, b1.x, ag1); }
                    { u32 w = r3_weights(gl1 >> 2, gh >> 5); ag0 = dp4a_ss(w, a1.y, ag0); ag1 = dp4a_ss(w, b1.y, ag1); }
                    { u32 w = r3_weights(gl1 >> 4, gh >> 6); ag0 = dp4a_ss(w, a1.z, ag0); ag1 = dp4a_ss(w, b1.z, ag1); }
                    { u32 w = r3_weights(gl1 >> 6, gh >> 7); ag0 = dp4a_ss(w, a1.w, ag0); ag1 = dp4a_ss(w, b1.w, ag1); }
                    sm_tg[buf][0][kw][r_in] = (float)ag0 * uv0;
                    sm_tg[buf][1][kw][r_in] = (float)ag1 * uv1;
                    sm_sg[buf][kw][r_in] = scale_of_byte(__ldg(sg_sc + 16 * k + rr));

                    const u32 *bu = (const u32 *)(su + 192 * k + 4 * rr);
                    u32 ul0 = __ldg(bu + 0), ul1 = __ldg(bu + 16), uh = __ldg(bu + 32);
                    int au0 = 0, au1 = 0;
                    { u32 w = r3_weights(ul0,      uh);      au0 = dp4a_ss(w, a0.x, au0); au1 = dp4a_ss(w, b0.x, au1); }
                    { u32 w = r3_weights(ul0 >> 2, uh >> 1); au0 = dp4a_ss(w, a0.y, au0); au1 = dp4a_ss(w, b0.y, au1); }
                    { u32 w = r3_weights(ul0 >> 4, uh >> 2); au0 = dp4a_ss(w, a0.z, au0); au1 = dp4a_ss(w, b0.z, au1); }
                    { u32 w = r3_weights(ul0 >> 6, uh >> 3); au0 = dp4a_ss(w, a0.w, au0); au1 = dp4a_ss(w, b0.w, au1); }
                    { u32 w = r3_weights(ul1,      uh >> 4); au0 = dp4a_ss(w, a1.x, au0); au1 = dp4a_ss(w, b1.x, au1); }
                    { u32 w = r3_weights(ul1 >> 2, uh >> 5); au0 = dp4a_ss(w, a1.y, au0); au1 = dp4a_ss(w, b1.y, au1); }
                    { u32 w = r3_weights(ul1 >> 4, uh >> 6); au0 = dp4a_ss(w, a1.z, au0); au1 = dp4a_ss(w, b1.z, au1); }
                    { u32 w = r3_weights(ul1 >> 6, uh >> 7); au0 = dp4a_ss(w, a1.w, au0); au1 = dp4a_ss(w, b1.w, au1); }
                    sm_tu[buf][0][kw][r_in] = (float)au0 * uv0;
                    sm_tu[buf][1][kw][r_in] = (float)au1 * uv1;
                    sm_su[buf][kw][r_in] = scale_of_byte(__ldg(su_sc + 16 * k + rr));
                }
                __syncthreads();
                int lim = blocks - k0;
                if (lim > 8) lim = 8;
                if (kw == 0) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) {
                            float sc = sm_sg[buf][j][r_in];
                            acc_g0 = fmaf(sm_tg[buf][0][j][r_in], sc, acc_g0);
                            acc_g1 = fmaf(sm_tg[buf][1][j][r_in], sc, acc_g1);
                        }
                    }
                } else if (kw == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) {
                            float sc = sm_su[buf][j][r_in];
                            acc_u0 = fmaf(sm_tu[buf][0][j][r_in], sc, acc_u0);
                            acc_u1 = fmaf(sm_tu[buf][1][j][r_in], sc, acc_u1);
                        }
                    }
                }
                buf ^= 1;
            }
            if (kw == 1) {
                sm_tu[0][0][0][r_in] = acc_u0;
                sm_tu[0][1][0][r_in] = acc_u1;
            }
            __syncthreads();
            if (kw == 0) {
                float y0 = r3_activate(acc_g0, sm_tu[0][0][0][r_in], wt0);
                float top0 = warp_max_f32(fabsf(y0));
                float up0 = top0 < 1e-30f ? 0.0f : 127.0f / top0;
                hq[(u64)use0 * ff + 32 * b32 + r_in] = (s8)(bits_of(y0 * up0 + 12582912.0f) & 255u);
                if (r_in == 0) hu[(u64)use0 * (ff / 32) + b32] = top0 * (1.0f / 127.0f);

                float y1 = r3_activate(acc_g1, sm_tu[0][1][0][r_in], wt1);
                float top1 = warp_max_f32(fabsf(y1));
                float up1 = top1 < 1e-30f ? 0.0f : 127.0f / top1;
                hq[(u64)use1 * ff + 32 * b32 + r_in] = (s8)(bits_of(y1 * up1 + 12582912.0f) & 255u);
                if (r_in == 0) hu[(u64)use1 * (ff / 32) + b32] = top1 * (1.0f / 127.0f);
            }
            if (m0 + 2 < cnt) __syncthreads();
        }
    }
#endif
}

// Bit-exact grouped warp-shuffle r3 down!
// 1 block = 4 warps = 4 strips of 16 rows (64 rows/block), ZERO shared memory, ZERO __syncthreads()!
// Groups all uses sharing the same expert row so each down matrix (4.79 MB) is read ONCE!
ENTRY r3_down(
    int nu_max, const int *hot_count_ptr,
    const int *g_start, const int *g_cnt,
    const u8 *hot, u64 bytes, u64 at_off, const int *plan,
    const s8 *hq, const float *hu, int n, int ff,
    float *out
) {
    int blocks = ff / 32;
#ifdef HOST
    int ng = hot_count_ptr ? hot_count_ptr[0] : nu_max;
    for (int g = 0; g < ng; g++) {
        int u0 = g_start ? g_start[g] : g;
        int cnt = g_cnt ? g_cnt[g] : 1;
        for (int m = 0; m < cnt; m++) {
            int use = u0 + m;
            int erow = plan[use];
            if (erow < 0) continue;
            const u8 *ed = hot + bytes * (u64)erow + at_off;
            const s8 *x = hq + (u64)use * ff;
            const float *s = hu + (u64)use * blocks;
            for (int row = 0; row < n; row++) {
                const u8 *sd = ed + (u64)(row / 16) * 208 * blocks;
                int rr = row % 16;
                float acc = 0.0f;
                for (int k = 0; k < blocks; k++) {
                    float sc = scale_of_byte(sd[192 * blocks + 16 * k + rr]);
                    acc = fmaf((float)r3_block(sd, k, rr, x) * s[k], sc, acc);
                }
                out[(u64)use * n + row] = acc;
            }
        }
    }
#else
    // Grid: (n / 16, nu_max, 1), Block: (128, 1, 1) = 1 strip of 16 rows x 8 k-workers!
    // Double-buffered smem: ONLY 1 __syncthreads() per 8 k-blocks (9 barriers total for ff=2304),
    // 1920 blocks at K=1 (zero wave tail on 188 SMs), grouped unique-expert reads in chunks of <=4!
    int g = blockIdx.y;
    int ng = hot_count_ptr ? hot_count_ptr[0] : nu_max;
    if (g >= ng) return;
    int u0 = g_start ? g_start[g] : g;
    int cnt = g_cnt ? g_cnt[g] : 1;
    if (cnt <= 0) return;
    int erow = plan[u0];
    if (erow < 0) return;

    int strip_id = blockIdx.x;
    int rr = threadIdx.x & 15;
    int kw = threadIdx.x >> 4;

    const u8 *sd = hot + bytes * (u64)erow + at_off + (u64)strip_id * 208 * blocks;
    const u8 *sc_base = sd + 192 * blocks;

    __shared__ float sm_s[2][8][16];
    __shared__ float sm_t[2][2][8][16];

    for (int m0 = 0; m0 < cnt; m0 += 2) {
        int mcnt = cnt - m0;
        if (mcnt > 2) mcnt = 2;
        int buf = 0;
        if (mcnt == 1) {
            int use = u0 + m0;
            const s8 *x = hq + (u64)use * ff;
            const float *s = hu + (u64)use * blocks;
            float acc = 0.0f;
            for (int k0 = 0; k0 < blocks; k0 += 8) {
                int k = k0 + kw;
                if (k < blocks) {
                    const u32 *b = (const u32 *)(sd + 192 * k + 4 * rr);
                    u32 l0 = __ldg(b + 0), l1 = __ldg(b + 16), h = __ldg(b + 32);
                    const uint4 *xp = (const uint4 *)(x + 32 * k);
                    uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                    int a = 0;
                    a = dp4a_ss(r3_weights(l0,      h),      x0.x, a);
                    a = dp4a_ss(r3_weights(l0 >> 2, h >> 1), x0.y, a);
                    a = dp4a_ss(r3_weights(l0 >> 4, h >> 2), x0.z, a);
                    a = dp4a_ss(r3_weights(l0 >> 6, h >> 3), x0.w, a);
                    a = dp4a_ss(r3_weights(l1,      h >> 4), x1.x, a);
                    a = dp4a_ss(r3_weights(l1 >> 2, h >> 5), x1.y, a);
                    a = dp4a_ss(r3_weights(l1 >> 4, h >> 6), x1.z, a);
                    a = dp4a_ss(r3_weights(l1 >> 6, h >> 7), x1.w, a);
                    sm_t[buf][0][kw][rr] = (float)a * __ldg(s + k);
                    sm_s[buf][kw][rr] = scale_of_byte(__ldg(sc_base + 16 * k + rr));
                }
                __syncthreads();
                if (kw == 0) {
                    int lim = blocks - k0;
                    if (lim > 8) lim = 8;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) acc = fmaf(sm_t[buf][0][j][rr], sm_s[buf][j][rr], acc);
                    }
                }
                buf ^= 1;
            }
            if (kw == 0) out[(u64)use * n + strip_id * 16 + rr] = acc;
            if (m0 + 2 < cnt) __syncthreads();
        } else {
            int use0 = u0 + m0, use1 = use0 + 1;
            const s8 *qx0 = hq + (u64)use0 * ff, *qx1 = hq + (u64)use1 * ff;
            const float *su0 = hu + (u64)use0 * blocks, *su1 = hu + (u64)use1 * blocks;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int k0 = 0; k0 < blocks; k0 += 8) {
                int k = k0 + kw;
                if (k < blocks) {
                    const u32 *b = (const u32 *)(sd + 192 * k + 4 * rr);
                    u32 l0 = __ldg(b + 0), l1 = __ldg(b + 16), h = __ldg(b + 32);
                    const uint4 *xp0 = (const uint4 *)(qx0 + 32 * k);
                    uint4 a0 = __ldg(xp0), a1 = __ldg(xp0 + 1);
                    const uint4 *xp1 = (const uint4 *)(qx1 + 32 * k);
                    uint4 b0 = __ldg(xp1), b1 = __ldg(xp1 + 1);
                    int d0 = 0, d1 = 0;
                    { u32 w = r3_weights(l0,      h);      d0 = dp4a_ss(w, a0.x, d0); d1 = dp4a_ss(w, b0.x, d1); }
                    { u32 w = r3_weights(l0 >> 2, h >> 1); d0 = dp4a_ss(w, a0.y, d0); d1 = dp4a_ss(w, b0.y, d1); }
                    { u32 w = r3_weights(l0 >> 4, h >> 2); d0 = dp4a_ss(w, a0.z, d0); d1 = dp4a_ss(w, b0.z, d1); }
                    { u32 w = r3_weights(l0 >> 6, h >> 3); d0 = dp4a_ss(w, a0.w, d0); d1 = dp4a_ss(w, b0.w, d1); }
                    { u32 w = r3_weights(l1,      h >> 4); d0 = dp4a_ss(w, a1.x, d0); d1 = dp4a_ss(w, b1.x, d1); }
                    { u32 w = r3_weights(l1 >> 2, h >> 5); d0 = dp4a_ss(w, a1.y, d0); d1 = dp4a_ss(w, b1.y, d1); }
                    { u32 w = r3_weights(l1 >> 4, h >> 6); d0 = dp4a_ss(w, a1.z, d0); d1 = dp4a_ss(w, b1.z, d1); }
                    { u32 w = r3_weights(l1 >> 6, h >> 7); d0 = dp4a_ss(w, a1.w, d0); d1 = dp4a_ss(w, b1.w, d1); }
                    sm_t[buf][0][kw][rr] = (float)d0 * __ldg(su0 + k);
                    sm_t[buf][1][kw][rr] = (float)d1 * __ldg(su1 + k);
                    sm_s[buf][kw][rr] = scale_of_byte(__ldg(sc_base + 16 * k + rr));
                }
                __syncthreads();
                if (kw == 0) {
                    int lim = blocks - k0;
                    if (lim > 8) lim = 8;
                    #pragma unroll
                    for (int j = 0; j < 8; j++) {
                        if (j < lim) {
                            float sv = sm_s[buf][j][rr];
                            acc0 = fmaf(sm_t[buf][0][j][rr], sv, acc0);
                            acc1 = fmaf(sm_t[buf][1][j][rr], sv, acc1);
                        }
                    }
                }
                buf ^= 1;
            }
            if (kw == 0) {
                out[(u64)use0 * n + strip_id * 16 + rr] = acc0;
                out[(u64)use1 * n + strip_id * 16 + rr] = acc1;
            }
            if (m0 + 2 < cnt) __syncthreads();
        }
    }
#endif
}

// ======================================================================================
// Dedicated low-register PAIR4 specializations (k1, k4, k6) + split gate/up shared expert!
// Separate __global__ entry points avoid acc[9] register bloat and use 32-bit bank-aligned s_lut.
// ======================================================================================

#ifndef HOST
template <int TK>
__device__ __forceinline__ void gemv_quant_p4_impl(
    int K, int G, int Rg, int Cg,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit,
    float *out_f32, u16 *out_bf16,
    const float *post, const float *comb, float *streams
) {
    __shared__ u32 s_lut[256];
    s_lut[threadIdx.x] = (u32)pair_lut_g[threadIdx.x];
    s_lut[threadIdx.x + 128] = (u32)pair_lut_g[threadIdx.x + 128];
    __syncthreads();

    int gr = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (gr >= G * Rg) return;
    int g = (G == 1) ? 0 : (gr / Rg);
    int r = (G == 1) ? gr : (gr - g * Rg);
    int nb = Cg >> 5;
    u64 row_blk = (u64)gr * nb;

    float acc[TK];
    #pragma unroll
    for (int t = 0; t < TK; t++) acc[t] = 0.0f;

    for (int k = lane; k < nb; k += 32) {
        float sc = scale_of_byte(__ldg(scales + row_blk + k));
        uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
        u32 w0 = s_lut[cv.x & 255u] | (s_lut[(cv.x >> 8) & 255u] << 16);
        u32 w1 = s_lut[(cv.x >> 16) & 255u] | (s_lut[cv.x >> 24] << 16);
        u32 w2 = s_lut[cv.y & 255u] | (s_lut[(cv.y >> 8) & 255u] << 16);
        u32 w3 = s_lut[(cv.y >> 16) & 255u] | (s_lut[cv.y >> 24] << 16);
        u32 w4 = s_lut[cv.z & 255u] | (s_lut[(cv.z >> 8) & 255u] << 16);
        u32 w5 = s_lut[(cv.z >> 16) & 255u] | (s_lut[cv.z >> 24] << 16);
        u32 w6 = s_lut[cv.w & 255u] | (s_lut[(cv.w >> 8) & 255u] << 16);
        u32 w7 = s_lut[(cv.w >> 16) & 255u] | (s_lut[cv.w >> 24] << 16);
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            if (TK == 1 || t < K) {
                u64 xblk = ((u64)t * G + g) * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = 0;
                dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TK; t++) {
        if (TK == 1 || t < K) {
            float yv = warp_sum_f32(acc[t]);
            if (lane == 0) {
                if (streams) {
                    const float *p = post + 4 * t;
                    const float *cm = comb + 16 * t;
                    float *s = streams + (u64)t * 4 * Rg;
                    float s0 = s[r], s1 = s[Rg + r], s2 = s[2 * Rg + r], s3 = s[3 * Rg + r];
                    #pragma unroll
                    for (int d = 0; d < 4; d++) {
                        float sum = yv * p[d];
                        sum = fmaf(s0, cm[d + 0], sum);
                        sum = fmaf(s1, cm[d + 4], sum);
                        sum = fmaf(s2, cm[d + 8], sum);
                        sum = fmaf(s3, cm[d + 12], sum);
                        s[d * Rg + r] = sum;
                    }
                } else {
                    u64 oi = ((u64)t * G + g) * Rg + r;
                    if (out_f32) out_f32[oi] = yv;
                    if (out_bf16) out_bf16[oi] = f32_to_bf16(yv);
                }
            }
        }
    }
}

template <int TK>
__device__ __forceinline__ void gemv_quant_qb_rope_p4_impl(
    int K, int heads, int head, int C, int rot, s64 pos0,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit,
    const float *rope_freqs, float mscale, float *out_q
) {
    __shared__ u32 s_lut[256];
    s_lut[threadIdx.x] = (u32)pair_lut_g[threadIdx.x];
    s_lut[threadIdx.x + 128] = (u32)pair_lut_g[threadIdx.x + 128];
    __syncthreads();

    int R = heads * head;
    int r = blockIdx.x * 16 + (threadIdx.x >> 3);
    int glane = threadIdx.x & 7;
    if (r >= R) return;
    int nb = C >> 5;
    int d = r % head;
    int nope = head - rot;
    int do_rope = (rot > 0 && rope_freqs && d >= nope);
    int rp = (d - nope) >> 1;
    u64 row_blk = (u64)r * nb;

    float acc[TK];
    #pragma unroll
    for (int t = 0; t < TK; t++) acc[t] = 0.0f;

    for (int k = glane; k < nb; k += 8) {
        float sc = scale_of_byte(__ldg(scales + row_blk + k));
        uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
        u32 w0 = s_lut[cv.x & 255u] | (s_lut[(cv.x >> 8) & 255u] << 16);
        u32 w1 = s_lut[(cv.x >> 16) & 255u] | (s_lut[cv.x >> 24] << 16);
        u32 w2 = s_lut[cv.y & 255u] | (s_lut[(cv.y >> 8) & 255u] << 16);
        u32 w3 = s_lut[(cv.y >> 16) & 255u] | (s_lut[cv.y >> 24] << 16);
        u32 w4 = s_lut[cv.z & 255u] | (s_lut[(cv.z >> 8) & 255u] << 16);
        u32 w5 = s_lut[(cv.z >> 16) & 255u] | (s_lut[cv.z >> 24] << 16);
        u32 w6 = s_lut[cv.w & 255u] | (s_lut[(cv.w >> 8) & 255u] << 16);
        u32 w7 = s_lut[(cv.w >> 16) & 255u] | (s_lut[cv.w >> 24] << 16);
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            if (TK == 1 || t < K) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = 0;
                dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TK; t++) {
        if (TK == 1 || t < K) {
            float v = acc[t];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (do_rope) {
                float other = __shfl_xor_sync(0xffffffffu, v, 8);
                if (glane == 0) {
                    float ang = (float)(pos0 + t) * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = sinf(ang) * mscale;
                    v = ((d & 1) == 0) ? fmaf(-other, s, v * c) : fmaf(other, s, v * c);
                    out_q[(u64)t * R + r] = v;
                }
            } else if (glane == 0) {
                out_q[(u64)t * R + r] = v;
            }
        }
    }
}

template <int TK>
__device__ __forceinline__ void shared_gu_p4_impl(
    int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit,
    float *hid_f32
) {
    // Grid: ((ff + 1) / 2, 1, 1) = 1152 blocks, Block: (128, 1, 1) = 4 warps:
    // warp 0: row 0 gate, warp 1: row 0 up, warp 2: row 1 gate, warp 3: row 1 up!
    __shared__ u32 s_lut[256];
    __shared__ float s_g[2][TK];
    s_lut[threadIdx.x] = (u32)pair_lut_g[threadIdx.x];
    s_lut[threadIdx.x + 128] = (u32)pair_lut_g[threadIdx.x + 128];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_loc = warp >> 1;
    int is_up = warp & 1;
    int r = blockIdx.x * 2 + r_loc;
    if (r >= ff) return;

    int nb = n >> 5;
    u64 row_blk = (u64)r * nb;
    const u8 *codes = is_up ? u_codes : g_codes;
    const u8 *scales = is_up ? u_scales : g_scales;

    float acc[TK];
    #pragma unroll
    for (int t = 0; t < TK; t++) acc[t] = 0.0f;

    for (int k = lane; k < nb; k += 32) {
        float sc = scale_of_byte(__ldg(scales + row_blk + k));
        uint4 cv = __ldg((const uint4 *)(codes + (row_blk + k) * 16));
        u32 w0 = s_lut[cv.x & 255u] | (s_lut[(cv.x >> 8) & 255u] << 16);
        u32 w1 = s_lut[(cv.x >> 16) & 255u] | (s_lut[cv.x >> 24] << 16);
        u32 w2 = s_lut[cv.y & 255u] | (s_lut[(cv.y >> 8) & 255u] << 16);
        u32 w3 = s_lut[(cv.y >> 16) & 255u] | (s_lut[cv.y >> 24] << 16);
        u32 w4 = s_lut[cv.z & 255u] | (s_lut[(cv.z >> 8) & 255u] << 16);
        u32 w5 = s_lut[(cv.z >> 16) & 255u] | (s_lut[cv.z >> 24] << 16);
        u32 w6 = s_lut[cv.w & 255u] | (s_lut[(cv.w >> 8) & 255u] << 16);
        u32 w7 = s_lut[(cv.w >> 16) & 255u] | (s_lut[cv.w >> 24] << 16);
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            if (TK == 1 || t < K) {
                u64 xblk = (u64)t * nb + k;
                const uint4 *xp = (const uint4 *)(qx + xblk * 32);
                uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                int dot = 0;
                dot = dp4a_ss(w0, x0.x, dot); dot = dp4a_ss(w1, x0.y, dot);
                dot = dp4a_ss(w2, x0.z, dot); dot = dp4a_ss(w3, x0.w, dot);
                dot = dp4a_ss(w4, x1.x, dot); dot = dp4a_ss(w5, x1.y, dot);
                dot = dp4a_ss(w6, x1.z, dot); dot = dp4a_ss(w7, x1.w, dot);
                acc[t] = fmaf((float)dot * __ldg(qunit + xblk), sc, acc[t]);
            }
        }
    }
    float res[TK];
    #pragma unroll
    for (int t = 0; t < TK; t++) {
        res[t] = (TK == 1 || t < K) ? warp_sum_f32(acc[t]) : 0.0f;
    }
    if (!is_up && lane == 0) {
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            if (TK == 1 || t < K) s_g[r_loc][t] = res[t];
        }
    }
    __syncthreads();
    if (is_up && lane == 0) {
        #pragma unroll
        for (int t = 0; t < TK; t++) {
            if (TK == 1 || t < K) hid_f32[(u64)t * ff + r] = silu_clamp_shared(s_g[r_loc][t], res[t]);
        }
    }
}
#endif

ENTRY gemv_quant_p4_k1(
    int fmt, int K, int G, int Rg, int Cg,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *out_f32, u16 *out_bf16,
    const float *post, const float *comb, float *streams
) {
#ifdef HOST
    gemv_quant(fmt, K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, qsum, out_f32, out_bf16, post, comb, streams);
#else
    (void)fmt; (void)qsum;
    gemv_quant_p4_impl<1>(K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, out_f32, out_bf16, post, comb, streams);
#endif
}

ENTRY gemv_quant_p4_k4(
    int fmt, int K, int G, int Rg, int Cg,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *out_f32, u16 *out_bf16,
    const float *post, const float *comb, float *streams
) {
#ifdef HOST
    gemv_quant(fmt, K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, qsum, out_f32, out_bf16, post, comb, streams);
#else
    (void)fmt; (void)qsum;
    gemv_quant_p4_impl<4>(K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, out_f32, out_bf16, post, comb, streams);
#endif
}

ENTRY gemv_quant_p4_k6(
    int fmt, int K, int G, int Rg, int Cg,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *out_f32, u16 *out_bf16,
    const float *post, const float *comb, float *streams
) {
#ifdef HOST
    gemv_quant(fmt, K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, qsum, out_f32, out_bf16, post, comb, streams);
#else
    (void)fmt; (void)qsum;
    gemv_quant_p4_impl<6>(K, G, Rg, Cg, codes, scales, pair_lut_g, qx, qunit, out_f32, out_bf16, post, comb, streams);
#endif
}

ENTRY gemv_quant_qb_rope_p4_k1(
    int fmt, int K, int heads, int head, int C, int rot, s64 pos0,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    const float *rope_freqs, float mscale, float *out_q
) {
#ifdef HOST
    gemv_quant_qb_rope(fmt, K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, qsum, rope_freqs, mscale, out_q);
#else
    (void)fmt; (void)qsum;
    gemv_quant_qb_rope_p4_impl<1>(K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, rope_freqs, mscale, out_q);
#endif
}

ENTRY gemv_quant_qb_rope_p4_k4(
    int fmt, int K, int heads, int head, int C, int rot, s64 pos0,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    const float *rope_freqs, float mscale, float *out_q
) {
#ifdef HOST
    gemv_quant_qb_rope(fmt, K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, qsum, rope_freqs, mscale, out_q);
#else
    (void)fmt; (void)qsum;
    gemv_quant_qb_rope_p4_impl<4>(K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, rope_freqs, mscale, out_q);
#endif
}

ENTRY gemv_quant_qb_rope_p4_k6(
    int fmt, int K, int heads, int head, int C, int rot, s64 pos0,
    const u8 *codes, const u8 *scales, const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    const float *rope_freqs, float mscale, float *out_q
) {
#ifdef HOST
    gemv_quant_qb_rope(fmt, K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, qsum, rope_freqs, mscale, out_q);
#else
    (void)fmt; (void)qsum;
    gemv_quant_qb_rope_p4_impl<6>(K, heads, head, C, rot, pos0, codes, scales, pair_lut_g, qx, qunit, rope_freqs, mscale, out_q);
#endif
}

ENTRY shared_gu_p4_k1(
    int fmt, int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *hid_f32
) {
#ifdef HOST
    shared_gate_up_quant_wide(fmt, K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, qsum, hid_f32);
#else
    (void)fmt; (void)qsum;
    shared_gu_p4_impl<1>(K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, hid_f32);
#endif
}

ENTRY shared_gu_p4_k4(
    int fmt, int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *hid_f32
) {
#ifdef HOST
    shared_gate_up_quant_wide(fmt, K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, qsum, hid_f32);
#else
    (void)fmt; (void)qsum;
    shared_gu_p4_impl<4>(K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, hid_f32);
#endif
}

ENTRY shared_gu_p4_k6(
    int fmt, int K, int ff, int n,
    const u8 *g_codes, const u8 *g_scales,
    const u8 *u_codes, const u8 *u_scales,
    const u16 *pair_lut_g,
    const s8 *qx, const float *qunit, const int *qsum,
    float *hid_f32
) {
#ifdef HOST
    shared_gate_up_quant_wide(fmt, K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, qsum, hid_f32);
#else
    (void)fmt; (void)qsum;
    shared_gu_p4_impl<6>(K, ff, n, g_codes, g_scales, u_codes, u_scales, pair_lut_g, qx, qunit, hid_f32);
#endif
}
"""

FAST_ENTRIES = (
    "hc_mix_fused",
    "hc_pre_norm",
    "qr_kv_norm_rope",
    "rope_inplace",
    "attention_fused",
    "router_top6_plan",
    "combine_hc_post",
    "gemv_bf16",
    "gemv_bf16_pair",
    "gemv_bf16_grouped",
    "gemv_bf16_hc_post",
    "gemv_bf16_qb_rope",
    "shared_gate_up_bf16",
    "pack_fast4",
    "pack_fast8",
    "pack_pair4",
    "gemv_quant",
    "gemv_quant_p4_k1",
    "gemv_quant_p4_k4",
    "gemv_quant_p4_k6",
    "gemv_quant_qb_rope",
    "gemv_quant_qb_rope_p4_k1",
    "gemv_quant_qb_rope_p4_k4",
    "gemv_quant_qb_rope_p4_k6",
    "quantize_vec",
    "shared_gate_up_quant",
    "shared_gate_up_quant_wide",
    "shared_gu_p4_k1",
    "shared_gu_p4_k4",
    "shared_gu_p4_k6",
    "r3_gate_up_quant",
    "r3_down",
)


def _compile_fast_ptx(arch: str | None = None) -> bytes:
    """Compile FAST_KERNEL to PTX via NVRTC with strict FP rounding (--fmad=false)."""
    lib = mb.nvrtc_library()
    prog = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(prog), FAST_KERNEL.encode(), b"fast.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    if arch is None:
        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            arch = f"compute_{maj}{mn}"
        else:
            arch = "compute_75"
    # Note: --fmad=false keeps r3_activate & fmaf bit-exact with CPU while explicit fmaf() calls
    # still emit fused FMA instructions on Blackwell (sm_120).
    options = [f"--gpu-architecture={arch}".encode(), b"--fmad=false", b"--prec-div=true", b"--ftz=false"]
    code = lib.nvrtcCompileProgram(prog, len(options), (ctypes.c_char_p * len(options))(*options))
    size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
    log = ctypes.create_string_buffer(max(size.value, 1))
    lib.nvrtcGetProgramLog(prog, log)
    if code:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError("nvrtc fast.cu: " + log.value.decode())
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value


class FastGpuLaunch:
    """NVRTC-compiled FAST_KERNEL launched directly via libcuda cuLaunchKernel."""

    def __init__(self, arch: str | None = None):
        torch.zeros(1, device="cuda")
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        ptx = _compile_fast_ptx(arch)
        self.check(self.driver.cuModuleLoadData(ctypes.byref(self.module), ptx))
        self.entry: dict[str, ctypes.c_void_p] = {}
        for name in FAST_ENTRIES:
            fn = ctypes.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode()))
            self.entry[name] = fn

    @staticmethod
    def check(code: int) -> None:
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], *args, stream=None) -> None:
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        s_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream if stream is None else stream.cuda_stream)
        self.check(self.driver.cuLaunchKernel(
            self.entry[name],
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            0, s_ptr, params, None,
        ))


class FastHostLaunch:
    """Host-compiled FAST_KERNEL (g++ -O2 -ffp-contract=off) for CPU unit tests of the exact source."""

    def __init__(self):
        body = "#define HOST\n" + FAST_KERNEL + '\nextern "C" {\n'
        for name in FAST_ENTRIES:
            m = re.search(rf"ENTRY {name}\((.*?)\)\s*\{{", FAST_KERNEL, re.S)
            if m is None:
                raise RuntimeError(f"ENTRY {name} not found in FAST_KERNEL")
            sig = " ".join(m.group(1).split())
            arg_names = ", ".join(re.findall(r"(\w+)\s*(?:,|$)", sig))
            body += f"void run_{name}({sig}) {{ {name}({arg_names}); }}\n"
        body += "}\n"
        tag = hashlib.sha256(body.encode()).hexdigest()[:16]
        from blood.colab import stage
        home = Path(tempfile.gettempdir()) / f"fast_host_{os.getuid()}"
        home.mkdir(mode=0o700, exist_ok=True)
        stage._verify_private_dir(str(home))
        so = home / f"fast_{tag}.so"
        if not so.exists():
            src = home / f"fast_{tag}.{os.getpid()}.cpp"
            part = home / f"fast_{tag}.{os.getpid()}.so"
            src.write_text(body)
            subprocess.run(
                ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-fno-strict-aliasing",
                 str(src), "-o", str(part), "-lm"],
                check=True,
            )
            part.replace(so)
            src.unlink(missing_ok=True)
        self.lib = ctypes.CDLL(str(so))

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], *args, stream=None) -> None:
        getattr(self.lib, "run_" + name)(*args)


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if t is None else t.data_ptr())


# ======================================================================================
# Quantized dense matrix container & packer (bf16, fast8, fast4, pair4)
# ======================================================================================

FMT_ID = {"fast4": 0, "fast8": 1, "pair4": 2}
QUANT_TARGETS = (
    "attn_q_b.weight",
    "attn_output_a.weight",
    "attn_output_b.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
)


@dataclass
class QuantMatrix:
    """A dense weight matrix in bf16, fast8, fast4, or pair4."""
    fmt: str
    rows: int
    cols: int
    groups: int = 1
    bf16: torch.Tensor | None = None
    codes: torch.Tensor | None = None
    scales: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        if self.fmt == "bf16":
            return int(self.bf16.numel() * self.bf16.element_size())
        return int(self.codes.numel() * self.codes.element_size() + self.scales.numel() * self.scales.element_size())


class FastKernels:
    """High-level wrapper around FAST_KERNEL for both model.py and FastEngine."""

    def __init__(self, device: str = "cuda", launch: FastGpuLaunch | FastHostLaunch | None = None, max_k: int = 9):
        self.device = device
        self.launch = launch or (FastGpuLaunch() if device == "cuda" else FastHostLaunch())
        self.max_k = max_k
        self.hc_splits = 8 if device == "cuda" else 1
        self._part_dot = torch.empty((max_k, MIX, self.hc_splits), dtype=torch.float32, device=device)
        self._part_sq = torch.empty((max_k, self.hc_splits), dtype=torch.float64, device=device)
        self._done_cnt = torch.zeros((max_k,), dtype=torch.int32, device=device)
        # PAIR4 lookup tables on device
        self._pair4_lut = torch.from_numpy(PAIR4_TABLE.view(np.uint16).copy()).to(device)
        self._pair4_i8 = torch.from_numpy(PAIR4_TABLE.copy()).to(device)
        self._pair4_cells: torch.Tensor | None = None

    def _get_pair4_cells(self) -> torch.Tensor:
        if self._pair4_cells is None:
            self._pair4_cells = torch.from_numpy(pair4_cells().copy()).to(self.device)
        return self._pair4_cells

    # ---- Packing & exact dequantization ----

    def pack_dense(self, w_bf16: torch.Tensor, fmt: str) -> QuantMatrix:
        """Pack a BF16 weight matrix [rows, cols] or [G, Rg, Cg] into bf16, fast8, fast4, or pair4."""
        assert w_bf16.dtype == torch.bfloat16 and w_bf16.is_contiguous()
        if w_bf16.ndim == 3:
            groups, rg, cols = w_bf16.shape
            rows = groups * rg
            flat = w_bf16.reshape(rows, cols)
        else:
            groups = 1
            rows, cols = w_bf16.shape
            flat = w_bf16
        if fmt == "bf16":
            return QuantMatrix(fmt="bf16", rows=rows, cols=cols, groups=groups, bf16=w_bf16)
        assert cols % 32 == 0, f"cols={cols} must be a multiple of 32"
        nb = cols // 32
        scales = torch.empty((rows, nb), dtype=torch.uint8, device=w_bf16.device)
        total_blks = rows * nb
        grid = ((total_blks + 255) // 256, 1, 1)
        if fmt == "fast4":
            codes = torch.empty((rows, nb, 16), dtype=torch.uint8, device=w_bf16.device)
            self.launch.launch(
                "pack_fast4", grid, (256, 1, 1),
                ctypes.c_int(rows), ctypes.c_int(cols), _ptr(flat), _ptr(codes), _ptr(scales),
            )
        elif fmt == "fast8":
            codes = torch.empty((rows, nb, 32), dtype=torch.int8, device=w_bf16.device)
            self.launch.launch(
                "pack_fast8", grid, (256, 1, 1),
                ctypes.c_int(rows), ctypes.c_int(cols), _ptr(flat), _ptr(codes), _ptr(scales),
            )
        elif fmt == "pair4":
            codes = torch.empty((rows, nb, 16), dtype=torch.uint8, device=w_bf16.device)
            cells = self._get_pair4_cells()
            self.launch.launch(
                "pack_pair4", grid, (256, 1, 1),
                ctypes.c_int(rows), ctypes.c_int(cols), _ptr(flat),
                _ptr(self._pair4_i8), _ptr(cells), ctypes.c_float(PAIR4_UNIT),
                _ptr(codes), _ptr(scales),
            )
        else:
            raise ValueError(f"unknown dense format {fmt!r}")
        return QuantMatrix(fmt=fmt, rows=rows, cols=cols, groups=groups, codes=codes, scales=scales)

    @staticmethod
    def dequant_dense(qm: QuantMatrix) -> torch.Tensor:
        """Exact float32 dequantized weight matrix [rows, cols] (or [G, Rg, Cg]) for verification."""
        if qm.fmt == "bf16":
            return qm.bf16.float()
        s = ((qm.scales.to(torch.int32) << 20) + (96 << 23)).view(torch.float32)  # [rows, nb]
        if qm.fmt == "fast4":
            c = qm.codes.to(torch.int32)
            lo = (c & 15) - 8
            hi = ((c >> 4) & 15) - 8
            w = torch.cat([lo, hi], dim=2).float() * s[..., None]
        elif qm.fmt == "fast8":
            w = qm.codes.float() * s[..., None]
        elif qm.fmt == "pair4":
            tbl = torch.from_numpy(PAIR4_TABLE.reshape(256, 2).astype(np.float32)).to(qm.codes.device)
            w = tbl[qm.codes.long()].reshape(qm.rows, qm.cols // 32, 32) * s[..., None]
        else:
            raise ValueError(qm.fmt)
        out = w.reshape(qm.rows, qm.cols)
        return out.reshape(qm.groups, qm.rows // qm.groups, qm.cols) if qm.groups > 1 else out

    # ---- Fused non-GEMV ops ----

    def hc_mix(
        self,
        streams: torch.Tensor,
        weight: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        base: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        eps: float = EPS,
        hc_eps: float = 0.0,
        sinkhorn: int = 0,
        stream=None,
    ) -> None:
        K = streams.shape[0]
        wide = streams.numel() // K
        sp = self.hc_splits
        self.launch.launch(
            "hc_mix_fused", (MIX * sp, K, 1), (128, 1, 1),
            ctypes.c_int(K), ctypes.c_int(wide), ctypes.c_int(sp),
            _ptr(streams), _ptr(weight), _ptr(base), _ptr(scale),
            ctypes.c_float(eps), ctypes.c_float(hc_eps), ctypes.c_int(sinkhorn),
            _ptr(self._part_dot), _ptr(self._part_sq), _ptr(self._done_cnt),
            _ptr(pre), _ptr(post), _ptr(comb),
            stream=stream,
        )

    def hc_pre_norm(
        self,
        in_x: torch.Tensor,
        pre: torch.Tensor | None,
        norm_w: torch.Tensor | None,
        out_bf16: torch.Tensor | None,
        eps: float = EPS,
        out_f32: torch.Tensor | None = None,
        out_q: torch.Tensor | None = None,
        out_unit: torch.Tensor | None = None,
        out_sum: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K = in_x.shape[0]
        do_hc = 1 if pre is not None else 0
        n = in_x.shape[-1]
        self.launch.launch(
            "hc_pre_norm", (K, 1, 1), (512, 1, 1),
            ctypes.c_int(K), ctypes.c_int(n), ctypes.c_int(do_hc),
            _ptr(in_x), _ptr(pre), _ptr(norm_w), ctypes.c_float(eps),
            _ptr(out_bf16), _ptr(out_f32), _ptr(out_q), _ptr(out_unit), _ptr(out_sum),
            stream=stream,
        )

    def qr_kv_norm_rope(
        self,
        qa: torch.Tensor,
        qa_w: torch.Tensor,
        kv: torch.Tensor,
        kv_w: torch.Tensor,
        raw_keys: torch.Tensor,
        pos0: int,
        ring_len: int,
        rope_freqs: torch.Tensor | None,
        mscale: float,
        rot: int,
        qr_bf16: torch.Tensor,
        eps: float = EPS,
        qr_q: torch.Tensor | None = None,
        qr_unit: torch.Tensor | None = None,
        qr_sum: torch.Tensor | None = None,
        keys_bf16: bool = False,
        stream=None,
    ) -> None:
        K, rank = qa.shape
        head = kv.shape[1]
        self.launch.launch(
            "qr_kv_norm_rope", (2, K, 1), (256, 1, 1),
            ctypes.c_int(K), ctypes.c_int(rank), ctypes.c_int(head), ctypes.c_int(rot),
            ctypes.c_int64(pos0), ctypes.c_int(ring_len),
            _ptr(qa), _ptr(qa_w), _ptr(kv), _ptr(kv_w),
            _ptr(rope_freqs), ctypes.c_float(mscale), ctypes.c_float(eps), ctypes.c_int(1 if keys_bf16 else 0),
            _ptr(qr_bf16), _ptr(qr_q), _ptr(qr_unit), _ptr(qr_sum),
            _ptr(raw_keys),
            stream=stream,
        )

    def rope_inplace(
        self,
        x: torch.Tensor,
        pos0: int,
        rope_freqs: torch.Tensor,
        mscale: float,
        rot: int,
        back: bool = False,
        stream=None,
    ) -> None:
        if x.ndim == 2:
            K, dim = x.shape
            heads = 1
        else:
            K, heads, dim = x.shape
        self.launch.launch(
            "rope_inplace", (K * heads, 1, 1), (max(32, rot // 2), 1, 1),
            ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(dim), ctypes.c_int(rot),
            ctypes.c_int64(pos0), ctypes.c_int(1 if back else 0),
            _ptr(rope_freqs), ctypes.c_float(mscale), _ptr(x),
            stream=stream,
        )

    def attention(
        self,
        q: torch.Tensor,
        raw_keys: torch.Tensor,
        pos0: int,
        window: int,
        ring_len: int,
        out_bf16: torch.Tensor | None,
        comp_keys: torch.Tensor | None = None,
        sel: torch.Tensor | None = None,
        nc: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        rope_freqs: torch.Tensor | None = None,
        mscale: float = 1.0,
        rot: int = 0,
        out_f32: torch.Tensor | None = None,
        out_q: torch.Tensor | None = None,
        out_unit: torch.Tensor | None = None,
        out_sum: torch.Tensor | None = None,
        keys_bf16: bool = False,
        stream=None,
    ) -> None:
        K, heads, head = q.shape
        top_k = 0 if sel is None else sel.shape[1]
        self.launch.launch(
            "attention_fused", (heads, K, 1), (256, 1, 1),
            ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(head),
            ctypes.c_int64(pos0), ctypes.c_int(window), ctypes.c_int(ring_len),
            _ptr(q), _ptr(raw_keys),
            _ptr(comp_keys), _ptr(sel), _ptr(nc), ctypes.c_int(top_k),
            _ptr(sinks), _ptr(rope_freqs), ctypes.c_float(mscale), ctypes.c_int(rot),
            ctypes.c_int(1 if keys_bf16 else 0),
            _ptr(out_bf16), _ptr(out_f32), _ptr(out_q), _ptr(out_unit), _ptr(out_sum),
            stream=stream,
        )

    def router_top6(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        ids_out: torch.Tensor,
        w_out: torch.Tensor,
        w_scale: float = 1.5,
        forced_ids: torch.Tensor | None = None,
        hot_slot: torch.Tensor | None = None,
        most: int = 0,
        plan_out: torch.Tensor | None = None,
        order_out: torch.Tensor | None = None,
        hot_count_out: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K, experts = logits.shape
        blk = min(512, max(32, ((experts + 31) // 32) * 32))
        self.launch.launch(
            "router_top6_plan", (1, 1, 1), (blk, 1, 1),
            ctypes.c_int(K), ctypes.c_int(experts), ctypes.c_float(w_scale),
            _ptr(logits), _ptr(bias), _ptr(forced_ids),
            _ptr(hot_slot), ctypes.c_int(most),
            _ptr(ids_out), _ptr(w_out),
            _ptr(plan_out), _ptr(order_out), _ptr(hot_count_out),
            stream=stream,
        )

    def combine_hc_post(
        self,
        streams: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        z: torch.Tensor | None = None,
        order: torch.Tensor | None = None,
        shared: torch.Tensor | None = None,
        y_direct: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K, _, n = streams.shape
        do_comb = 1 if z is not None else 0
        top = 0 if order is None else order.shape[1]
        self.launch.launch(
            "combine_hc_post", ((n + 63) // 64, K, 1), (64, 1, 1),
            ctypes.c_int(K), ctypes.c_int(n), ctypes.c_int(top), ctypes.c_int(do_comb),
            _ptr(z), _ptr(order), _ptr(shared), _ptr(y_direct),
            _ptr(post), _ptr(comb), _ptr(streams),
            stream=stream,
        )

    def quantize_vec(
        self, x: torch.Tensor, q: torch.Tensor, unit: torch.Tensor, qsum: torch.Tensor | None = None, stream=None
    ) -> None:
        count = x.numel() // 32
        is_bf16 = 1 if x.dtype == torch.bfloat16 else 0
        self.launch.launch(
            "quantize_vec", ((count + 7) // 8, 1, 1), (256, 1, 1),
            ctypes.c_int(count), ctypes.c_int(is_bf16), _ptr(x), _ptr(q), _ptr(unit), _ptr(qsum),
            stream=stream,
        )

    # ---- Hand-written BF16 and quantized GEMVs ----

    def gemv_bf16(
        self, w: torch.Tensor, x: torch.Tensor, out_f32: torch.Tensor | None = None,
        out_bf16: torch.Tensor | None = None, stream=None,
    ) -> None:
        K, C = x.shape
        R = w.shape[0]
        wpb = 2 if R <= 1024 else 4
        self.launch.launch(
            "gemv_bf16", ((R + wpb - 1) // wpb, 1, 1), (wpb * 32, 1, 1),
            ctypes.c_int(K), ctypes.c_int(R), ctypes.c_int(C),
            _ptr(w), _ptr(x), _ptr(out_f32), _ptr(out_bf16),
            stream=stream,
        )

    def gemv_bf16_pair(
        self, w0: torch.Tensor, w1: torch.Tensor, x: torch.Tensor,
        out0: torch.Tensor, out1: torch.Tensor, stream=None,
    ) -> None:
        K, C = x.shape
        R0, R1 = w0.shape[0], w1.shape[0]
        wpb = 2 if (R0 + R1) <= 2048 else 4
        self.launch.launch(
            "gemv_bf16_pair", ((R0 + R1 + wpb - 1) // wpb, 1, 1), (wpb * 32, 1, 1),
            ctypes.c_int(K), ctypes.c_int(R0), ctypes.c_int(R1), ctypes.c_int(C),
            _ptr(w0), _ptr(w1), _ptr(x), _ptr(out0), _ptr(out1),
            stream=stream,
        )

    def gemv_qb_rope(
        self,
        qm: QuantMatrix,
        x_bf16: torch.Tensor,
        out_q: torch.Tensor,
        heads: int,
        head: int,
        rot: int,
        pos0: int,
        rope_freqs: torch.Tensor | None,
        mscale: float,
        qx: torch.Tensor | None = None,
        qunit: torch.Tensor | None = None,
        qsum: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K, C = x_bf16.shape
        R = heads * head
        if qm.fmt == "bf16":
            self.launch.launch(
                "gemv_bf16_qb_rope", ((R + 7) // 8, 1, 1), (128, 1, 1),
                ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(head), ctypes.c_int(C),
                ctypes.c_int(rot), ctypes.c_int64(pos0),
                _ptr(qm.bf16), _ptr(x_bf16), _ptr(rope_freqs), ctypes.c_float(mscale),
                _ptr(out_q),
                stream=stream,
            )
        else:
            kname = ("gemv_quant_qb_rope_p4_k1" if K == 1 else
                     "gemv_quant_qb_rope_p4_k4" if K <= 4 else
                     "gemv_quant_qb_rope_p4_k6" if K <= 6 else
                     "gemv_quant_qb_rope") if qm.fmt == "pair4" else "gemv_quant_qb_rope"
            self.launch.launch(
                kname, ((R + 15) // 16, 1, 1), (128, 1, 1),
                ctypes.c_int(FMT_ID[qm.fmt]), ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(head),
                ctypes.c_int(C), ctypes.c_int(rot), ctypes.c_int64(pos0),
                _ptr(qm.codes), _ptr(qm.scales), _ptr(self._pair4_lut),
                _ptr(qx), _ptr(qunit), _ptr(qsum),
                _ptr(rope_freqs), ctypes.c_float(mscale), _ptr(out_q),
                stream=stream,
            )

    def gemv_out_a(
        self,
        qm: QuantMatrix,
        x_bf16: torch.Tensor,
        out_bf16: torch.Tensor | None = None,
        out_f32: torch.Tensor | None = None,
        qx: torch.Tensor | None = None,
        qunit: torch.Tensor | None = None,
        qsum: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K = x_bf16.shape[0]
        G = qm.groups
        Rg = qm.rows // G
        Cg = qm.cols
        if qm.fmt == "bf16":
            self.launch.launch(
                "gemv_bf16_grouped", ((G * Rg + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(K), ctypes.c_int(G), ctypes.c_int(Rg), ctypes.c_int(Cg),
                _ptr(qm.bf16), _ptr(x_bf16), _ptr(out_bf16), _ptr(out_f32),
                stream=stream,
            )
        else:
            kname = ("gemv_quant_p4_k1" if K == 1 else
                     "gemv_quant_p4_k4" if K <= 4 else
                     "gemv_quant_p4_k6" if K <= 6 else
                     "gemv_quant") if qm.fmt == "pair4" else "gemv_quant"
            self.launch.launch(
                kname, ((G * Rg + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(FMT_ID[qm.fmt]), ctypes.c_int(K), ctypes.c_int(G), ctypes.c_int(Rg), ctypes.c_int(Cg),
                _ptr(qm.codes), _ptr(qm.scales), _ptr(self._pair4_lut),
                _ptr(qx), _ptr(qunit), _ptr(qsum),
                _ptr(out_f32), _ptr(out_bf16),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                stream=stream,
            )

    def gemv_out_b_hc_post(
        self,
        qm: QuantMatrix,
        x_bf16: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        streams: torch.Tensor,
        qx: torch.Tensor | None = None,
        qunit: torch.Tensor | None = None,
        qsum: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K = streams.shape[0]
        n = qm.rows
        C = qm.cols
        if qm.fmt == "bf16":
            self.launch.launch(
                "gemv_bf16_hc_post", ((n + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(K), ctypes.c_int(n), ctypes.c_int(C),
                _ptr(qm.bf16), _ptr(x_bf16), _ptr(post), _ptr(comb), _ptr(streams),
                stream=stream,
            )
        else:
            kname = ("gemv_quant_p4_k1" if K == 1 else
                     "gemv_quant_p4_k4" if K <= 4 else
                     "gemv_quant_p4_k6" if K <= 6 else
                     "gemv_quant") if qm.fmt == "pair4" else "gemv_quant"
            self.launch.launch(
                kname, ((n + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(FMT_ID[qm.fmt]), ctypes.c_int(K), ctypes.c_int(1), ctypes.c_int(n), ctypes.c_int(C),
                _ptr(qm.codes), _ptr(qm.scales), _ptr(self._pair4_lut),
                _ptr(qx), _ptr(qunit), _ptr(qsum),
                ctypes.c_void_p(0), ctypes.c_void_p(0),
                _ptr(post), _ptr(comb), _ptr(streams),
                stream=stream,
            )

    def shared_expert(
        self,
        wg: QuantMatrix,
        wu: QuantMatrix,
        wd: QuantMatrix,
        x_bf16: torch.Tensor,
        out_f32: torch.Tensor,
        hid_bf16: torch.Tensor,
        qx: torch.Tensor | None = None,
        qunit: torch.Tensor | None = None,
        qsum: torch.Tensor | None = None,
        hq: torch.Tensor | None = None,
        hu: torch.Tensor | None = None,
        hsum: torch.Tensor | None = None,
        hid_f32: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        K, n = x_bf16.shape
        ff = wg.rows
        if wg.fmt == "bf16":
            self.launch.launch(
                "shared_gate_up_bf16", ((ff + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(K), ctypes.c_int(ff), ctypes.c_int(n),
                _ptr(wg.bf16), _ptr(wu.bf16), _ptr(x_bf16), _ptr(hid_bf16),
                stream=stream,
            )
            self.gemv_bf16(wd.bf16, hid_bf16, out_f32=out_f32, stream=stream)
        else:
            if hid_f32 is not None:
                if wg.fmt == "pair4" and K <= 6:
                    # 1152-block split gate/up warps (2x SM blocks, half registers!)
                    gname = "shared_gu_p4_k1" if K == 1 else ("shared_gu_p4_k4" if K <= 4 else "shared_gu_p4_k6")
                    self.launch.launch(
                        gname, ((ff + 1) // 2, 1, 1), (128, 1, 1),
                        ctypes.c_int(FMT_ID[wg.fmt]), ctypes.c_int(K), ctypes.c_int(ff), ctypes.c_int(n),
                        _ptr(wg.codes), _ptr(wg.scales), _ptr(wu.codes), _ptr(wu.scales),
                        _ptr(self._pair4_lut), _ptr(qx), _ptr(qunit), _ptr(qsum),
                        _ptr(hid_f32),
                        stream=stream,
                    )
                else:
                    # 576-block wide kernel saturates all 188 SMs!
                    self.launch.launch(
                        "shared_gate_up_quant_wide", ((ff + 3) // 4, 1, 1), (128, 1, 1),
                        ctypes.c_int(FMT_ID[wg.fmt]), ctypes.c_int(K), ctypes.c_int(ff), ctypes.c_int(n),
                        _ptr(wg.codes), _ptr(wg.scales), _ptr(wu.codes), _ptr(wu.scales),
                        _ptr(self._pair4_lut), _ptr(qx), _ptr(qunit), _ptr(qsum),
                        _ptr(hid_f32),
                        stream=stream,
                    )
                self.quantize_vec(hid_f32[:K], hq, hu, hsum, stream=stream)
            else:
                self.launch.launch(
                    "shared_gate_up_quant", (ff // 32, 1, 1), (256, 1, 1),
                    ctypes.c_int(FMT_ID[wg.fmt]), ctypes.c_int(K), ctypes.c_int(ff), ctypes.c_int(n),
                    _ptr(wg.codes), _ptr(wg.scales), _ptr(wu.codes), _ptr(wu.scales),
                    _ptr(self._pair4_lut), _ptr(qx), _ptr(qunit), _ptr(qsum),
                    _ptr(hq), _ptr(hu), _ptr(hsum),
                    stream=stream,
                )
            dname = ("gemv_quant_p4_k1" if K == 1 else
                     "gemv_quant_p4_k4" if K <= 4 else
                     "gemv_quant_p4_k6" if K <= 6 else
                     "gemv_quant") if wd.fmt == "pair4" else "gemv_quant"
            self.launch.launch(
                dname, ((n + 3) // 4, 1, 1), (128, 1, 1),
                ctypes.c_int(FMT_ID[wd.fmt]), ctypes.c_int(K), ctypes.c_int(1), ctypes.c_int(n), ctypes.c_int(ff),
                _ptr(wd.codes), _ptr(wd.scales), _ptr(self._pair4_lut),
                _ptr(hq), _ptr(hu), _ptr(hsum),
                _ptr(out_f32), ctypes.c_void_p(0),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                stream=stream,
            )


# ======================================================================================
# Strip-cooperative bit-exact r3 routed experts (drop-in for mode_b_bench.HotKernel)
# ======================================================================================

class HotKernelFast:
    """Bit-exact r3 routed experts using 32x8 gate_up_quant and 16x8 down strip kernels."""

    def __init__(self, n: int, ff: int, most: int, device: str, fk: FastKernels):
        self.n, self.ff, self.most, self.fk = n, ff, most, fk
        self.name = "fast_r3_gpu" if isinstance(fk.launch, FastGpuLaunch) else "fast_r3_host"
        self.hq = torch.empty((most, ff), dtype=torch.int8, device=device)
        self.hu = torch.empty((most, ff // 32), dtype=torch.float32, device=device)
        self.q = torch.empty((most, n), dtype=torch.int8, device=device)
        self.unit = torch.empty((most, n // 32), dtype=torch.float32, device=device)

    def run_quantized(
        self,
        hot: torch.Tensor,
        nu_max: int,
        hot_count_dev: torch.Tensor | None,
        plan: torch.Tensor,
        qx: torch.Tensor,
        qunit: torch.Tensor,
        out: torch.Tensor,
        g_start: torch.Tensor | None = None,
        g_cnt: torch.Tensor | None = None,
        stream=None,
    ) -> None:
        if nu_max == 0:
            return
        n, ff = self.n, self.ff
        size = mb.expert_size(n, ff)
        down_off = mb.r3_size(ff, n)
        up_off = down_off + mb.r3_size(n, ff)
        self.fk.launch.launch(
            "r3_gate_up_quant", (ff // 32, nu_max, 1), (256, 1, 1),
            ctypes.c_int(nu_max), _ptr(hot_count_dev),
            _ptr(g_start), _ptr(g_cnt),
            _ptr(hot), ctypes.c_uint64(size), ctypes.c_uint64(up_off), _ptr(plan), ctypes.c_int(self.most),
            _ptr(qx), _ptr(qunit), ctypes.c_int(n), ctypes.c_int(ff),
            _ptr(self.hq), _ptr(self.hu),
            stream=stream,
        )
        self.fk.launch.launch(
            "r3_down", (n // 16, nu_max, 1), (128, 1, 1),
            ctypes.c_int(nu_max), _ptr(hot_count_dev),
            _ptr(g_start), _ptr(g_cnt),
            _ptr(hot), ctypes.c_uint64(size), ctypes.c_uint64(down_off), _ptr(plan),
            _ptr(self.hq), _ptr(self.hu), ctypes.c_int(n), ctypes.c_int(ff),
            _ptr(out),
            stream=stream,
        )

    def run(self, hot: torch.Tensor, uses: list, plan: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
        """Drop-in interface compatible with mode_b_bench.HotKernel.run."""
        self.fk.quantize_vec(x, self.q[: x.shape[0]], self.unit[: x.shape[0]])
        self.run_quantized(hot, len(uses), None, plan, self.q, self.unit, out)


# ======================================================================================
# Dense layer weight binding helper (used by FastDenseOps)
# ======================================================================================

def bind_dense(layout, fk: FastKernels, dense_format: str = "bf16"):
    """Bind & pack dense weights for all layers; returns (params, total_bytes_layer, quant_target_bytes_layer).

    Accepts pre-packed ("PAIR4", original_shape, QuantMatrix) entries directly without second packing
    (raises ValueError if dense_format != "pair4").
    """
    m = layout.meta
    params = []
    seen_raw: dict[tuple[int, str, str], QuantMatrix | torch.Tensor] = {}
    layer0_total = 0
    layer0_quant = 0
    for l in range(m["layers"]):
        p = {}
        for name in mb.dense_shapes(m["n"], m["ff"], m["experts"]):
            kind, shape, given = layout.dense[f"blk.{l}.{name}"]
            if kind == "PAIR4":
                if dense_format != "pair4":
                    raise ValueError(
                        f"blk.{l}.{name} is pre-packed PAIR4; requires dense_format='pair4', got {dense_format!r}"
                    )
                if not isinstance(given, QuantMatrix):
                    raise TypeError(
                        f"blk.{l}.{name} has kind 'PAIR4' but value is {type(given).__name__}, expected QuantMatrix"
                    )
                p[name] = given
            else:
                cols, rows = shape if len(shape) == 2 else (shape[0], 1)
                key = (given.data_ptr(), name, dense_format)
                if key in seen_raw:
                    p[name] = seen_raw[key]
                else:
                    t = given
                    if t.dtype == torch.uint8:
                        t = t.view({"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[kind])
                    t = t.reshape(rows, cols).to(fk.device)
                    if rows == 1:
                        obj = t[0].float().contiguous()
                    else:
                        t = t.bfloat16().contiguous()
                        if name == "attn_output_a.weight":
                            qb_rows = layout.dense[f"blk.{l}.attn_q_b.weight"][1][1]
                            t = t.reshape(qb_rows // cols, -1, cols).contiguous()
                        if name in QUANT_TARGETS:
                            obj = fk.pack_dense(t, dense_format)
                        else:
                            obj = t
                    seen_raw[key] = obj
                    p[name] = obj
            if l == 0:
                b = p[name].nbytes if isinstance(p[name], QuantMatrix) else p[name].numel() * p[name].element_size()
                layer0_total += b
                if name in QUANT_TARGETS:
                    layer0_quant += b
        params.append(p)
    return params, layer0_total, layer0_quant


# ======================================================================================
# Drop-in modules for experts.py (Moe) and model.py
# ======================================================================================

class SharedExpertFast:
    """Drop-in fast shared expert callable from experts.py (Moe.begin) or model.py.

    Reads layout.dense['blk.{L}.ffn_{gate,up,down}_shexp.weight'] WITHOUT mutating the
    attached tensors. Supports dense_format in {'bf16', 'fast8', 'fast4', 'pair4'}.
    """

    def __init__(self, layout, dense_format: str = "bf16", fk: FastKernels | None = None, max_k: int = 9):
        m = layout.meta
        self.n, self.ff, self.layers = m["n"], m["ff"], m["layers"]
        self.dense_format = dense_format
        dev = layout.hot[0].device.type if layout.hot else "cuda"
        self.fk = fk or FastKernels(device=dev, max_k=max_k)
        self.device = self.fk.device
        self.max_k = max_k
        self.weights: list[tuple[QuantMatrix, QuantMatrix, QuantMatrix]] = []
        seen: dict[tuple[int, str], QuantMatrix] = {}
        for l in range(self.layers):
            mats = []
            for part, cols in (("gate", self.n), ("up", self.n), ("down", self.ff)):
                kind, _, given = layout.dense[f"blk.{l}.ffn_{part}_shexp.weight"]
                if kind == "PAIR4":
                    if dense_format != "pair4":
                        raise ValueError(
                            f"blk.{l}.ffn_{part}_shexp.weight is pre-packed PAIR4; "
                            f"requires dense_format='pair4', got {dense_format!r}"
                        )
                    if not isinstance(given, QuantMatrix):
                        raise TypeError(
                            f"blk.{l}.ffn_{part}_shexp.weight has kind 'PAIR4' but value is "
                            f"{type(given).__name__}, expected QuantMatrix"
                        )
                    key = (id(given), part)
                    seen[key] = given
                    mats.append(given)
                    continue
                key = (given.data_ptr(), part)
                if key not in seen:
                    t = given.view(torch.bfloat16) if given.dtype == torch.uint8 else given
                    t = t.bfloat16().reshape(-1, cols).contiguous().to(self.device)
                    seen[key] = self.fk.pack_dense(t, dense_format)
                mats.append(seen[key])
            self.weights.append(tuple(mats))
        self.bytes_per_layer = sum(w.nbytes for w in self.weights[0])
        self.total_bytes = sum(w.nbytes for w in seen.values())
        d = self.device
        self.hid_bf16 = torch.empty((max_k, self.ff), dtype=torch.bfloat16, device=d)
        self.hid_f32 = torch.empty((max_k, self.ff), dtype=torch.float32, device=d)
        self.qx = torch.empty((max_k, self.n), dtype=torch.int8, device=d)
        self.qu = torch.empty((max_k, self.n // 32), dtype=torch.float32, device=d)
        self.qs = torch.empty((max_k, self.n // 32), dtype=torch.int32, device=d)
        self.hq = torch.empty((max_k, self.ff), dtype=torch.int8, device=d)
        self.hu = torch.empty((max_k, self.ff // 32), dtype=torch.float32, device=d)
        self.hs = torch.empty((max_k, self.ff // 32), dtype=torch.int32, device=d)

    def forward(self, layer: int, x_bf16: torch.Tensor, out: torch.Tensor | None = None, stream=None) -> torch.Tensor:
        """Compute shared expert output [K, n] float32 from x_bf16 [K, n] bfloat16 (K <= max_k)."""
        k = x_bf16.shape[0]
        if out is None:
            out = torch.empty((k, self.n), dtype=torch.float32, device=self.device)
        wg, wu, wd = self.weights[layer]
        quant = self.dense_format != "bf16"
        if quant:
            self.fk.quantize_vec(x_bf16, self.qx[:k], self.qu[:k], self.qs[:k], stream=stream)
        self.fk.shared_expert(
            wg, wu, wd, x_bf16, out, self.hid_bf16[:k],
            qx=self.qx[:k] if quant else None,
            qunit=self.qu[:k] if quant else None,
            qsum=self.qs[:k] if quant else None,
            hq=self.hq[:k] if quant else None,
            hu=self.hu[:k] if quant else None,
            hsum=self.hs[:k] if quant else None,
            hid_f32=self.hid_f32 if quant else None,
            stream=stream,
        )
        return out


class FastDenseOps:
    """Read-only fast dense + attention + router layer ops for model.py.

    Never mutates attached tensors from holder.attach(). Uses BF16 in-place (0 extra VRAM)
    or packs only q_b, out_a, out_b (and optionally shared expert) to fast8/fast4/pair4.
    """

    def __init__(
        self,
        layout,
        dense_format: str = "bf16",
        fk: FastKernels | None = None,
        max_k: int = 9,
        include_shared: bool = True,
    ):
        m = layout.meta
        self.n, self.ff, self.layers, self.experts = m["n"], m["ff"], m["layers"], m["experts"]
        self.dense_format = dense_format
        dev = layout.hot[0].device.type if layout.hot else "cuda"
        self.fk = fk or FastKernels(device=dev, max_k=max_k)
        self.device = self.fk.device
        self.max_k = max_k
        self.params, self.dense_bytes_per_layer, self.quant_bytes_per_layer = bind_dense(layout, self.fk, dense_format)
        p0 = self.params[0]
        self.rank = p0["attn_q_a.weight"].shape[0]
        self.head = p0["attn_kv.weight"].shape[0]
        self.heads = p0["attn_q_b.weight"].rows // self.head
        self.groups = p0["attn_output_a.weight"].groups
        self.out_rank = p0["attn_output_a.weight"].rows // self.groups
        self.shared = SharedExpertFast(layout, dense_format=dense_format, fk=self.fk, max_k=max_k) if include_shared else None
        # Scratch buffers
        d, k = self.device, max_k
        self.x_bf16 = torch.empty((k, self.n), dtype=torch.bfloat16, device=d)
        self.qa = torch.empty((k, self.rank), dtype=torch.float32, device=d)
        self.kv = torch.empty((k, self.head), dtype=torch.float32, device=d)
        self.qr_bf16 = torch.empty((k, self.rank), dtype=torch.bfloat16, device=d)
        self.qr_q = torch.empty((k, self.rank), dtype=torch.int8, device=d)
        self.qr_u = torch.empty((k, self.rank // 32), dtype=torch.float32, device=d)
        self.qr_s = torch.empty((k, self.rank // 32), dtype=torch.int32, device=d)
        self.q = torch.empty((k, self.heads, self.head), dtype=torch.float32, device=d)
        self.att_bf16 = torch.empty((k, self.heads, self.head), dtype=torch.bfloat16, device=d)
        self.att_q = torch.empty((k, self.heads * self.head), dtype=torch.int8, device=d)
        self.att_u = torch.empty((k, self.heads * self.head // 32), dtype=torch.float32, device=d)
        self.att_s = torch.empty((k, self.heads * self.head // 32), dtype=torch.int32, device=d)
        self.oa_bf16 = torch.empty((k, self.groups * self.out_rank), dtype=torch.bfloat16, device=d)
        self.oa_q = torch.empty((k, self.groups * self.out_rank), dtype=torch.int8, device=d)
        self.oa_u = torch.empty((k, self.groups * self.out_rank // 32), dtype=torch.float32, device=d)
        self.oa_s = torch.empty((k, self.groups * self.out_rank // 32), dtype=torch.int32, device=d)
        self.logits = torch.empty((k, self.experts), dtype=torch.float32, device=d)

    def attention_half(
        self,
        layer: int,
        streams: torch.Tensor,
        pre_prev: torch.Tensor,
        raw_keys: torch.Tensor,
        pos0: int,
        window: int,
        ring_len: int,
        rope_freqs: torch.Tensor,
        mscale: float,
        rot: int = 64,
        sinks: torch.Tensor | None = None,
        comp_keys: torch.Tensor | None = None,
        sel: torch.Tensor | None = None,
        nc: torch.Tensor | None = None,
        hc_base: torch.Tensor | None = None,
        hc_scale: torch.Tensor | None = None,
        eps: float = EPS,
        hc_eps: float = 1e-6,
        sinkhorn: int = 20,
        stream=None,
    ) -> torch.Tensor:
        """Runs steps 1-10 in-place on streams [K, 4, n] and returns pre_attn [K, 4]."""
        fk, p, k = self.fk, self.params[layer], streams.shape[0]
        quant = self.dense_format != "bf16"
        pre = torch.empty((k, HC), dtype=torch.float32, device=self.device)
        post = torch.empty((k, HC), dtype=torch.float32, device=self.device)
        comb = torch.empty((k, HC, HC), dtype=torch.float32, device=self.device)
        fk.hc_mix(streams, p["hc_attn_fn.weight"], pre, post, comb, base=hc_base, scale=hc_scale,
                  eps=eps, hc_eps=hc_eps, sinkhorn=sinkhorn, stream=stream)
        fk.hc_pre_norm(streams, pre_prev, p["attn_norm.weight"], self.x_bf16[:k], eps=eps, stream=stream)
        fk.gemv_bf16_pair(p["attn_q_a.weight"], p["attn_kv.weight"], self.x_bf16[:k], self.qa[:k], self.kv[:k], stream=stream)
        fk.qr_kv_norm_rope(
            self.qa[:k], p["attn_q_a_norm.weight"], self.kv[:k], p["attn_kv_a_norm.weight"],
            raw_keys, pos0, ring_len, rope_freqs, mscale, rot, self.qr_bf16[:k], eps=eps,
            qr_q=self.qr_q[:k] if quant else None, qr_unit=self.qr_u[:k] if quant else None,
            qr_sum=self.qr_s[:k] if quant else None, stream=stream,
        )
        fk.gemv_qb_rope(
            p["attn_q_b.weight"], self.qr_bf16[:k], self.q[:k], self.heads, self.head,
            rot, pos0, rope_freqs, mscale,
            qx=self.qr_q[:k] if quant else None, qunit=self.qr_u[:k] if quant else None,
            qsum=self.qr_s[:k] if quant else None, stream=stream,
        )
        fk.attention(
            self.q[:k], raw_keys, pos0, window, ring_len, self.att_bf16[:k],
            comp_keys=comp_keys, sel=sel, nc=nc, sinks=sinks, rope_freqs=rope_freqs,
            mscale=mscale, rot=rot,
            out_q=self.att_q[:k] if quant else None, out_unit=self.att_u[:k] if quant else None,
            out_sum=self.att_s[:k] if quant else None, stream=stream,
        )
        fk.gemv_out_a(
            p["attn_output_a.weight"], self.att_bf16[:k], out_bf16=self.oa_bf16[:k],
            qx=self.att_q[:k] if quant else None, qunit=self.att_u[:k] if quant else None,
            qsum=self.att_s[:k] if quant else None, stream=stream,
        )
        if quant:
            fk.quantize_vec(self.oa_bf16[:k], self.oa_q[:k], self.oa_u[:k], self.oa_s[:k], stream=stream)
        fk.gemv_out_b_hc_post(
            p["attn_output_b.weight"], self.oa_bf16[:k], post, comb, streams,
            qx=self.oa_q[:k] if quant else None, qunit=self.oa_u[:k] if quant else None,
            qsum=self.oa_s[:k] if quant else None, stream=stream,
        )
        return pre

    def router_half(
        self,
        layer: int,
        streams: torch.Tensor,
        pre_attn: torch.Tensor,
        router_bias: torch.Tensor | None = None,
        hc_base: torch.Tensor | None = None,
        hc_scale: torch.Tensor | None = None,
        eps: float = EPS,
        hc_eps: float = 1e-6,
        sinkhorn: int = 20,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs steps 11-12 and returns (x_bf16, ids_i64, weights, pre_ffn, post_ffn, comb_ffn)
        in the exact dtypes Moe.begin(L, x, ids, w) expects."""
        fk, p, k = self.fk, self.params[layer], streams.shape[0]
        pre_f = torch.empty((k, HC), dtype=torch.float32, device=self.device)
        post_f = torch.empty((k, HC), dtype=torch.float32, device=self.device)
        comb_f = torch.empty((k, HC, HC), dtype=torch.float32, device=self.device)
        x_ffn = torch.empty((k, self.n), dtype=torch.bfloat16, device=self.device)
        ids_i16 = torch.empty((k, TOP), dtype=torch.int16, device=self.device)
        w_f32 = torch.empty((k, TOP), dtype=torch.float32, device=self.device)
        fk.hc_mix(streams, p["hc_ffn_fn.weight"], pre_f, post_f, comb_f, base=hc_base, scale=hc_scale,
                  eps=eps, hc_eps=hc_eps, sinkhorn=sinkhorn, stream=stream)
        fk.hc_pre_norm(streams, pre_attn, p["ffn_norm.weight"], x_ffn, eps=eps, stream=stream)
        fk.gemv_bf16(p["ffn_gate_inp.weight"], x_ffn, out_f32=self.logits[:k], stream=stream)
        fk.router_top6(self.logits[:k], router_bias, ids_i16, w_f32, stream=stream)
        return x_ffn, ids_i16.long(), w_f32, pre_f, post_f, comb_f

    def post_expert(
        self, streams: torch.Tensor, moe_out: torch.Tensor, post_ffn: torch.Tensor, comb_ffn: torch.Tensor, stream=None
    ) -> None:
        """Step 14: updates streams in place from Moe.end() output [K, n]."""
        y = moe_out.bfloat16().float() if moe_out.dtype != torch.float32 else moe_out
        self.fk.combine_hc_post(streams, post_ffn, comb_ffn, y_direct=y, stream=stream)


def quant_parity_report(w_bf16: torch.Tensor, x_bf16: torch.Tensor, fk: FastKernels) -> dict[str, dict[str, float]]:
    """Measure weight and matmul float-tolerance parity of fast8, fast4, pair4 against BF16."""
    d = fk.device
    w_d = w_bf16.to(d).bfloat16().contiguous()
    x_d = x_bf16.to(d).bfloat16().contiguous()
    K, C = x_d.shape
    R = w_d.shape[0]
    y_ref = (x_d.float() @ w_d.float().t())
    ref_norm = y_ref.norm().item()
    w_f = w_d.float()
    w_norm = w_f.norm().item()

    qx = torch.empty((K, C), dtype=torch.int8, device=d)
    qu = torch.empty((K, C // 32), dtype=torch.float32, device=d)
    qs = torch.empty((K, C // 32), dtype=torch.int32, device=d)
    fk.quantize_vec(x_d, qx, qu, qs)

    report = {}
    for fmt in ("fast8", "fast4", "pair4"):
        qm = fk.pack_dense(w_d, fmt)
        w_dq = FastKernels.dequant_dense(qm)
        out = torch.empty((K, R), dtype=torch.float32, device=d)
        fk.gemv_out_a(qm, x_d, out_f32=out, qx=qx, qunit=qu, qsum=qs)
        diff = (out - y_ref).abs()
        cos = torch.nn.functional.cosine_similarity(out.flatten(), y_ref.flatten(), dim=0).item()
        report[fmt] = {
            "bytes": qm.nbytes,
            "bits_per_weight": 8.0 * qm.nbytes / w_d.numel(),
            "weight_rel_l2": (w_dq - w_f).norm().item() / max(w_norm, 1e-12),
            "output_rel_l2": (out - y_ref).norm().item() / max(ref_norm, 1e-12),
            "output_max_abs": diff.max().item(),
            "output_cosine": cos,
        }
    return report
