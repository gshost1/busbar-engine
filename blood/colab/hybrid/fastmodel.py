"""Fast fused-kernel Mode-B decode model (FastModel) for DeepSeek 1214 on Colab G4.

Provides:
1. Fused NVRTC / Host-compilable CUDA kernels for:
   - 210K indexer scoring (full + candidate blocks + gathered candidates) and
     zero-host-sync exact 32-bit radix top-k + ascending bitonic sort.
   - All 40-layer dense/attention/compressor/engram/router/head operations with
     zero-copy F32 & BF16 weight support and optional PAIR4 dense weights.
2. FastModel(Model): drop-in subclass of blood.colab.hybrid.model.Model with
   identical constructor, State, step(state, tokens, probe=None) -> (logits, View),
   and rewind semantics, using Moe.begin/end overlap and zero host syncs inside
   the 40-layer loop.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import subprocess
import tempfile
import time
import weakref
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from blood.colab import mode_b_bench as mb
from blood.colab.hybrid.fast import FMT_ID, FastKernels, QuantMatrix
from blood.colab.hybrid.model import (
    NONE,
    VIEW_INDEX,
    VIEW_TAPS,
    Config,
    Model,
    State,
    View,
    _top_rows_exact,
)

# ======================================================================================
# NVRTC / Host-compilable kernel source (FASTMODEL_KERNEL)
# ======================================================================================

FASTMODEL_KERNEL = r"""
#ifndef HOST
#define ENTRY extern "C" __global__ void
#define FN static __device__ __forceinline__
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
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
        float v = (float)mant * 5.960464477539063e-8f;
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

FN u32 f32_to_ordered(float f) {
    if (f == 0.0f) f = 0.0f;
    u32 u = bits_of(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

FN float fm_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

#ifndef HOST
FN float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
FN double warp_sum_f64(double v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
FN float warp_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
FN int warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
FN u32 fm_smem_u32(const void *p) {
    u32 r;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }" : "=r"(r) : "l"(p));
    return r;
}
FN u32 fm_pack_f16x2(float a, float b) {
    u16 ha = f32_to_fp16(a), hb = f32_to_fp16(b);
    return (u32)ha | ((u32)hb << 16);
}
FN void fm_ldmatrix_x2(u32 &r0, u32 &r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
FN void fm_ldmatrix_x4(u32 &r0, u32 &r1, u32 &r2, u32 &r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
FN void fm_ldmatrix_x2_trans(u32 &r0, u32 &r1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
FN void fm_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

#define FM_FLT_MIN_NEG (-3.4028234663852886e+38f)

// ======================================================================================
// 1. FUSED INDEXER FULL SCORING (+ CANDIDATE BLOCK MAX & PINNING)
// ======================================================================================

ENTRY indexer_score_full_tc_32x128(
    int K, int seen, s64 pos0, int ratio,
    int pick, int bs, int nb_max, int tiles_per_blk,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    float *scores_out,
    float *blk_scores_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * 4096u;
        const float *iw_t = iw + (u64)t * 32u;
        float *sc_t = scores_out + (u64)t * (u64)seen;
        for (int r = 0; r < seen; r++) {
            if (r >= nv) { sc_t[r] = neg_inf; continue; }
            const u16 *kr = keys_fp16 + (u64)r * 128u;
            float kf[128];
            for (int d = 0; d < 128; d++) kf[d] = fp16_to_f32(kr[d]);
            float tot = 0.0f;
            for (int h = 0; h < 32; h++) {
                const float *qh = iq_t + (u64)h * 128u;
                float acc = 0.0f;
                for (int d = 0; d < 128; d++) acc += fp16_to_f32(f32_to_fp16(qh[d])) * kf[d];
                if (acc > 0.0f) tot += acc * iw_t[h];
            }
            sc_t[r] = tot;
        }
        if (pick && blk_scores_out) {
            float *bs_t = blk_scores_out + (u64)t * (u64)nb_max;
            int last_b = (nv > 0) ? ((nv - 1) / bs) : -1;
            for (int b = 0; b < nb_max; b++) {
                float bm = FM_FLT_MIN_NEG;
                int r0 = b * bs;
                for (int j = 0; j < bs; j++) {
                    int r = r0 + j;
                    if (r < nv && r < seen) {
                        float v = sc_t[r];
                        if (v > bm) bm = v;
                    }
                }
                if (b == last_b) bm += 1e30f;
                bs_t[b] = bm;
            }
        }
    }
#else
    // Single-pass Tensor Core m16n8k16 indexer: reads keys_fp16 ONCE across all K tokens!
    // K == 1: blockDim = 128 (4 warps), each warp scores 8 rows of the 32-row smem tile.
    // K >= 2: blockDim = K * 32 (K warps), warp t scores all 32 rows for token t.
    __shared__ __align__(16) u16 smem_K[32][136];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tgrp = lane & 3;
    const int t_my = (K == 1) ? 0 : warp;
    const int nv_t = (int)((pos0 + (s64)t_my + 1) / (s64)ratio);
    const int last_b = (nv_t > 0) ? ((nv_t - 1) >> 3) : -1;
    const float neg_inf = float_of(0xff800000u);

    u32 q0[8][4], q1[8][4];
    const float *qt = iq + (u64)t_my * 4096u;
    const float *iwt = iw + (u64)t_my * 32u;
    float w0 = iwt[grp], w1 = iwt[grp + 8], w2 = iwt[grp + 16], w3 = iwt[grp + 24];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int c0 = k * 16 + 2 * tgrp;
        int c1 = c0 + 8;
        q0[k][0] = fm_pack_f16x2(qt[(grp)      * 128 + c0], qt[(grp)      * 128 + c0 + 1]);
        q0[k][1] = fm_pack_f16x2(qt[(grp + 8)  * 128 + c0], qt[(grp + 8)  * 128 + c0 + 1]);
        q0[k][2] = fm_pack_f16x2(qt[(grp)      * 128 + c1], qt[(grp)      * 128 + c1 + 1]);
        q0[k][3] = fm_pack_f16x2(qt[(grp + 8)  * 128 + c1], qt[(grp + 8)  * 128 + c1 + 1]);
        q1[k][0] = fm_pack_f16x2(qt[(grp + 16) * 128 + c0], qt[(grp + 16) * 128 + c0 + 1]);
        q1[k][1] = fm_pack_f16x2(qt[(grp + 24) * 128 + c0], qt[(grp + 24) * 128 + c0 + 1]);
        q1[k][2] = fm_pack_f16x2(qt[(grp + 16) * 128 + c1], qt[(grp + 16) * 128 + c1 + 1]);
        q1[k][3] = fm_pack_f16x2(qt[(grp + 24) * 128 + c1], qt[(grp + 24) * 128 + c1 + 1]);
    }

    float *sc_t = scores_out + (u64)t_my * (u64)seen;
    float *bs_t = (pick && blk_scores_out) ? (blk_scores_out + (u64)t_my * (u64)nb_max) : 0;
    const int ld_row = lane & 7;
    const int ld_col = (lane & 8) ? 8 : 0;
    const int base_tile = blockIdx.x * tiles_per_blk;

    for (int it = 0; it < tiles_per_blk; it++) {
        int r_tile = (base_tile + it) * 32;
        if (r_tile >= seen) break;
        for (int idx = tid; idx < 512; idx += blockDim.x) {
            int kr = idx >> 4;
            int kc = (idx & 15) * 8;
            int gr = r_tile + kr;
            *(uint4 *)(&smem_K[kr][kc]) = (gr < seen) ? __ldg((const uint4 *)(keys_fp16 + (u64)gr * 128u + kc)) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int n_start = (K == 1) ? warp : 0;
        int n_end   = (K == 1) ? (warp + 1) : 4;
        for (int n = n_start; n < n_end; n++) {
            const int kb = n * 8;
            const int r_base = r_tile + kb;
            if (r_base >= seen) break;
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                u32 b0, b1;
                fm_ldmatrix_x2(b0, b1, fm_smem_u32(&smem_K[kb + ld_row][k * 16 + ld_col]));
                fm_mma_m16n8k16(c00, c01, c02, c03, q0[k][0], q0[k][1], q0[k][2], q0[k][3], b0, b1, c00, c01, c02, c03);
                fm_mma_m16n8k16(c10, c11, c12, c13, q1[k][0], q1[k][1], q1[k][2], q1[k][3], b0, b1, c10, c11, c12, c13);
            }
            float se = fmaxf(c00, 0.0f) * w0 + fmaxf(c02, 0.0f) * w1
                     + fmaxf(c10, 0.0f) * w2 + fmaxf(c12, 0.0f) * w3;
            float so = fmaxf(c01, 0.0f) * w0 + fmaxf(c03, 0.0f) * w1
                     + fmaxf(c11, 0.0f) * w2 + fmaxf(c13, 0.0f) * w3;
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 16);

            int r_e = r_base + 2 * tgrp;
            int r_o = r_e + 1;
            if (grp == 0) {
                if (r_e < seen) sc_t[r_e] = (r_e < nv_t) ? se : neg_inf;
                if (r_o < seen) sc_t[r_o] = (r_o < nv_t) ? so : neg_inf;
            }
            if (bs_t) {
                float ve_m = (r_e < nv_t && r_e < seen) ? se : FM_FLT_MIN_NEG;
                float vo_m = (r_o < nv_t && r_o < seen) ? so : FM_FLT_MIN_NEG;
                float bm = fmaxf(ve_m, vo_m);
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                if (lane == 0) {
                    int b = r_base >> 3;
                    if (b < nb_max) {
                        if (b == last_b) bm += 1e30f;
                        bs_t[b] = bm;
                    }
                }
            }
        }
        __syncthreads();
    }
#endif
}

ENTRY indexer_score_cand_tc_32x128(
    int K, int seen, s64 pos0, int ratio,
    int CB, int tiles_per_blk,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    const int *cand,
    float *scores_out,
    int *rows_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    int M = CB * 8;
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * 4096u;
        const float *iw_t = iw + (u64)t * 32u;
        const int *ct = cand + (u64)t * (u64)CB;
        float *sc_t = scores_out + (u64)t * (u64)M;
        int *rw_t = rows_out + (u64)t * (u64)M;
        for (int cb = 0; cb < CB; cb++) {
            int b = ct[cb];
            for (int j = 0; j < 8; j++) {
                int pos = cb * 8 + j;
                int r = b * 8 + j;
                rw_t[pos] = r;
                if (r < 0 || r >= nv || r >= seen) { sc_t[pos] = neg_inf; continue; }
                const u16 *kr = keys_fp16 + (u64)r * 128u;
                float kf[128];
                for (int d = 0; d < 128; d++) kf[d] = fp16_to_f32(kr[d]);
                float tot = 0.0f;
                for (int h = 0; h < 32; h++) {
                    const float *qh = iq_t + (u64)h * 128u;
                    float acc = 0.0f;
                    for (int d = 0; d < 128; d++) acc += fp16_to_f32(f32_to_fp16(qh[d])) * kf[d];
                    if (acc > 0.0f) tot += acc * iw_t[h];
                }
                sc_t[pos] = tot;
            }
        }
    }
#else
    // Grid: (n_blocks, K, 1), Block: (128, 1, 1) = 4 warps. Each warp scores 1 candidate block (8 rows), ZERO __syncthreads()!
    __shared__ __align__(16) u16 smem_K[4][8][136];

    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tgrp = lane & 3;
    const int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    const float neg_inf = float_of(0xff800000u);

    u32 q0[8][4], q1[8][4];
    const float *qt = iq + (u64)t * 4096u;
    const float *iwt = iw + (u64)t * 32u;
    float w0 = iwt[grp], w1 = iwt[grp + 8], w2 = iwt[grp + 16], w3 = iwt[grp + 24];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int c0 = k * 16 + 2 * tgrp;
        int c1 = c0 + 8;
        q0[k][0] = fm_pack_f16x2(qt[(grp)      * 128 + c0], qt[(grp)      * 128 + c0 + 1]);
        q0[k][1] = fm_pack_f16x2(qt[(grp + 8)  * 128 + c0], qt[(grp + 8)  * 128 + c0 + 1]);
        q0[k][2] = fm_pack_f16x2(qt[(grp)      * 128 + c1], qt[(grp)      * 128 + c1 + 1]);
        q0[k][3] = fm_pack_f16x2(qt[(grp + 8)  * 128 + c1], qt[(grp + 8)  * 128 + c1 + 1]);
        q1[k][0] = fm_pack_f16x2(qt[(grp + 16) * 128 + c0], qt[(grp + 16) * 128 + c0 + 1]);
        q1[k][1] = fm_pack_f16x2(qt[(grp + 24) * 128 + c0], qt[(grp + 24) * 128 + c0 + 1]);
        q1[k][2] = fm_pack_f16x2(qt[(grp + 16) * 128 + c1], qt[(grp + 16) * 128 + c1 + 1]);
        q1[k][3] = fm_pack_f16x2(qt[(grp + 24) * 128 + c1], qt[(grp + 24) * 128 + c1 + 1]);
    }

    const int M = CB * 8;
    const int *ct = cand + (u64)t * (u64)CB;
    float *sc_t = scores_out + (u64)t * (u64)M;
    int *rw_t = rows_out + (u64)t * (u64)M;
    const int ld_row = lane & 7;
    const int ld_col = (lane & 8) ? 8 : 0;
    const int base_tile = blockIdx.x * tiles_per_blk;

    for (int it = 0; it < tiles_per_blk; it++) {
        int cb = (base_tile + it) * 4 + warp;
        if (cb >= CB) break;
        int b = ct[cb];
        int r_base = b * 8;
        int out_base = cb * 8;
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int idx = lane + u * 32;
            int kr = idx >> 4;
            int kc = (idx & 15) * 8;
            int gr = r_base + kr;
            *(uint4 *)(&smem_K[warp][kr][kc]) = (gr >= 0 && gr < nv && gr < seen)
                ? __ldg((const uint4 *)(keys_fp16 + (u64)gr * 128u + kc))
                : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            u32 b0, b1;
            fm_ldmatrix_x2(b0, b1, fm_smem_u32(&smem_K[warp][ld_row][k * 16 + ld_col]));
            fm_mma_m16n8k16(c00, c01, c02, c03, q0[k][0], q0[k][1], q0[k][2], q0[k][3], b0, b1, c00, c01, c02, c03);
            fm_mma_m16n8k16(c10, c11, c12, c13, q1[k][0], q1[k][1], q1[k][2], q1[k][3], b0, b1, c10, c11, c12, c13);
        }
        float se = fmaxf(c00, 0.0f) * w0 + fmaxf(c02, 0.0f) * w1
                 + fmaxf(c10, 0.0f) * w2 + fmaxf(c12, 0.0f) * w3;
        float so = fmaxf(c01, 0.0f) * w0 + fmaxf(c03, 0.0f) * w1
                 + fmaxf(c11, 0.0f) * w2 + fmaxf(c13, 0.0f) * w3;
        se += __shfl_xor_sync(0xffffffffu, se, 4);
        se += __shfl_xor_sync(0xffffffffu, se, 8);
        se += __shfl_xor_sync(0xffffffffu, se, 16);
        so += __shfl_xor_sync(0xffffffffu, so, 4);
        so += __shfl_xor_sync(0xffffffffu, so, 8);
        so += __shfl_xor_sync(0xffffffffu, so, 16);

        if (grp == 0) {
            int r_e = r_base + 2 * tgrp;
            int r_o = r_e + 1;
            int o_e = out_base + 2 * tgrp;
            int o_o = o_e + 1;
            rw_t[o_e] = r_e;
            rw_t[o_o] = r_o;
            sc_t[o_e] = (r_e >= 0 && r_e < nv && r_e < seen) ? se : neg_inf;
            sc_t[o_o] = (r_o >= 0 && r_o < nv && r_o < seen) ? so : neg_inf;
        }
    }
#endif
}

ENTRY indexer_score_full_32x128(
    int K, int seen, s64 pos0, int ratio,
    int pick, int bs, int nb_max, int tiles_per_blk,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    float *scores_out,
    float *blk_scores_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * 4096u;
        const float *iw_t = iw + (u64)t * 32u;
        float *sc_t = scores_out + (u64)t * (u64)seen;
        for (int r = 0; r < seen; r++) {
            if (r >= nv) { sc_t[r] = neg_inf; continue; }
            const u16 *kr = keys_fp16 + (u64)r * 128u;
            float kf[128];
            for (int d = 0; d < 128; d++) kf[d] = fp16_to_f32(kr[d]);
            float tot = 0.0f;
            for (int h = 0; h < 32; h++) {
                const float *qh = iq_t + (u64)h * 128u;
                float acc = 0.0f;
                for (int d = 0; d < 128; d++) acc += qh[d] * kf[d];
                if (acc > 0.0f) tot += acc * iw_t[h];
            }
            sc_t[r] = tot;
        }
        if (pick && blk_scores_out) {
            float *bs_t = blk_scores_out + (u64)t * (u64)nb_max;
            int last_b = (nv > 0) ? ((nv - 1) / bs) : -1;
            for (int b = 0; b < nb_max; b++) {
                float bm = FM_FLT_MIN_NEG;
                int r0 = b * bs;
                for (int j = 0; j < bs; j++) {
                    int r = r0 + j;
                    if (r < nv && r < seen) {
                        float v = sc_t[r];
                        if (v > bm) bm = v;
                    }
                }
                if (b == last_b) bm += 1e30f;
                bs_t[b] = bm;
            }
        }
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    const float neg_inf = float_of(0xff800000u);

    __shared__ float s_iq[128][33];
    __shared__ float s_iw[32];
    __shared__ float s_k[4][4][128];
    __shared__ float s_wmax[4];

    const float *iq_t = iq + (u64)t * 4096u;
    for (int idx = tid; idx < 4096; idx += 128) {
        int h = idx >> 7;
        int d = idx & 127;
        s_iq[d][h] = iq_t[idx];
    }
    if (tid < 32) s_iw[tid] = iw[(u64)t * 32u + tid];
    __syncthreads();

    float wv = s_iw[lane];
    float *sc_t = scores_out + (u64)t * (u64)seen;
    float *bs_t = (pick && blk_scores_out) ? (blk_scores_out + (u64)t * (u64)nb_max) : 0;
    int last_b = (nv > 0) ? ((nv - 1) >> 3) : -1;

    int base_tile = blockIdx.x * tiles_per_blk;
    for (int it = 0; it < tiles_per_blk; it++) {
        int r_tile = (base_tile + it) * 16;
        if (r_tile >= seen) break;
        int r_base = r_tile + warp * 4;

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = r_base + j;
            if (r < nv && r < seen) {
                uint2 raw = *(const uint2 *)(keys_fp16 + (u64)r * 128u + lane * 4);
                float4 fv;
                fv.x = fp16_to_f32((u16)(raw.x & 0xffffu));
                fv.y = fp16_to_f32((u16)(raw.x >> 16));
                fv.z = fp16_to_f32((u16)(raw.y & 0xffffu));
                fv.w = fp16_to_f32((u16)(raw.y >> 16));
                *(float4 *)(s_k[warp][j] + lane * 4) = fv;
            }
        }
        __syncwarp();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const float *k0 = s_k[warp][0];
        const float *k1 = s_k[warp][1];
        const float *k2 = s_k[warp][2];
        const float *k3 = s_k[warp][3];
        if (r_base < nv && r_base < seen) {
            #pragma unroll 8
            for (int d = 0; d < 128; d += 4) {
                float q0 = s_iq[d + 0][lane];
                float q1 = s_iq[d + 1][lane];
                float q2 = s_iq[d + 2][lane];
                float q3 = s_iq[d + 3][lane];
                float4 v0 = *(const float4 *)(k0 + d);
                float4 v1 = *(const float4 *)(k1 + d);
                float4 v2 = *(const float4 *)(k2 + d);
                float4 v3 = *(const float4 *)(k3 + d);
                acc0 = fmaf(q0, v0.x, fmaf(q1, v0.y, fmaf(q2, v0.z, fmaf(q3, v0.w, acc0))));
                acc1 = fmaf(q0, v1.x, fmaf(q1, v1.y, fmaf(q2, v1.z, fmaf(q3, v1.w, acc1))));
                acc2 = fmaf(q0, v2.x, fmaf(q1, v2.y, fmaf(q2, v2.z, fmaf(q3, v2.w, acc2))));
                acc3 = fmaf(q0, v3.x, fmaf(q1, v3.y, fmaf(q2, v3.z, fmaf(q3, v3.w, acc3))));
            }
        }

        float s0 = warp_sum_f32(fmaxf(acc0, 0.0f) * wv);
        float s1 = warp_sum_f32(fmaxf(acc1, 0.0f) * wv);
        float s2 = warp_sum_f32(fmaxf(acc2, 0.0f) * wv);
        float s3 = warp_sum_f32(fmaxf(acc3, 0.0f) * wv);

        if (lane == 0) {
            float scv[4] = {s0, s1, s2, s3};
            float wmax = FM_FLT_MIN_NEG;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int r = r_base + j;
                if (r < seen) {
                    if (r < nv) {
                        sc_t[r] = scv[j];
                        if (scv[j] > wmax) wmax = scv[j];
                    } else {
                        sc_t[r] = neg_inf;
                    }
                }
            }
            if (bs_t) s_wmax[warp] = wmax;
        }
        if (bs_t) {
            __syncthreads();
            if (tid < 2) {
                int b = (r_tile >> 3) + tid;
                if (b < nb_max) {
                    float bm = fmaxf(s_wmax[2 * tid], s_wmax[2 * tid + 1]);
                    if (b == last_b) bm += 1e30f;
                    bs_t[b] = bm;
                }
            }
            __syncthreads();
        }
    }
#endif
}

ENTRY indexer_score_full_generic(
    int K, int H, int D, int seen, s64 pos0, int ratio,
    int pick, int bs, int nb_max,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    float *scores_out,
    float *blk_scores_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * (u64)(H * D);
        const float *iw_t = iw + (u64)t * (u64)H;
        float *sc_t = scores_out + (u64)t * (u64)seen;
        for (int r = 0; r < seen; r++) {
            if (r >= nv) { sc_t[r] = neg_inf; continue; }
            const u16 *kr = keys_fp16 + (u64)r * (u64)D;
            float tot = 0.0f;
            for (int h = 0; h < H; h++) {
                const float *qh = iq_t + (u64)h * (u64)D;
                float acc = 0.0f;
                for (int d = 0; d < D; d++) acc += qh[d] * fp16_to_f32(kr[d]);
                if (acc > 0.0f) tot += acc * iw_t[h];
            }
            sc_t[r] = tot;
        }
        if (pick && blk_scores_out) {
            float *bs_t = blk_scores_out + (u64)t * (u64)nb_max;
            int last_b = (nv > 0) ? ((nv - 1) / bs) : -1;
            for (int b = 0; b < nb_max; b++) {
                float bm = FM_FLT_MIN_NEG;
                for (int j = 0; j < bs; j++) {
                    int r = b * bs + j;
                    if (r < nv && r < seen) {
                        float v = sc_t[r];
                        if (v > bm) bm = v;
                    }
                }
                if (b == last_b) bm += 1e30f;
                bs_t[b] = bm;
            }
        }
    }
#else
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    const float neg_inf = float_of(0xff800000u);
    const float *iq_t = iq + (u64)t * (u64)(H * D);
    const float *iw_t = iw + (u64)t * (u64)H;
    float *sc_t = scores_out + (u64)t * (u64)seen;
    if (pick && blk_scores_out) {
        int b = idx;
        if (b >= nb_max) return;
        float bm = FM_FLT_MIN_NEG;
        int last_b = (nv > 0) ? ((nv - 1) / bs) : -1;
        for (int j = 0; j < bs; j++) {
            int r = b * bs + j;
            if (r >= seen) break;
            if (r >= nv) {
                sc_t[r] = neg_inf;
            } else {
                const u16 *kr = keys_fp16 + (u64)r * (u64)D;
                float tot = 0.0f;
                for (int h = 0; h < H; h++) {
                    const float *qh = iq_t + (u64)h * (u64)D;
                    float acc = 0.0f;
                    for (int d = 0; d < D; d++) acc = fmaf(qh[d], fp16_to_f32(kr[d]), acc);
                    if (acc > 0.0f) tot = fmaf(acc, iw_t[h], tot);
                }
                sc_t[r] = tot;
                if (tot > bm) bm = tot;
            }
        }
        if (b == last_b) bm += 1e30f;
        blk_scores_out[(u64)t * (u64)nb_max + b] = bm;
    } else {
        int r = idx;
        if (r >= seen) return;
        if (r >= nv) { sc_t[r] = neg_inf; return; }
        const u16 *kr = keys_fp16 + (u64)r * (u64)D;
        float tot = 0.0f;
        for (int h = 0; h < H; h++) {
            const float *qh = iq_t + (u64)h * (u64)D;
            float acc = 0.0f;
            for (int d = 0; d < D; d++) acc = fmaf(qh[d], fp16_to_f32(kr[d]), acc);
            if (acc > 0.0f) tot = fmaf(acc, iw_t[h], tot);
        }
        sc_t[r] = tot;
    }
#endif
}

// ======================================================================================
// 2. FUSED INDEXER CANDIDATE-BLOCK SCORING
// ======================================================================================

ENTRY indexer_score_cand_32x128(
    int K, int seen, s64 pos0, int ratio,
    int CB, int tiles_per_blk,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    const int *cand,
    float *scores_out,
    int *rows_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    int M = CB * 8;
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * 4096u;
        const float *iw_t = iw + (u64)t * 32u;
        const int *ct = cand + (u64)t * (u64)CB;
        float *sc_t = scores_out + (u64)t * (u64)M;
        int *rw_t = rows_out + (u64)t * (u64)M;
        for (int cb = 0; cb < CB; cb++) {
            int b = ct[cb];
            for (int j = 0; j < 8; j++) {
                int pos = cb * 8 + j;
                int r = b * 8 + j;
                rw_t[pos] = r;
                if (r < 0 || r >= nv || r >= seen) { sc_t[pos] = neg_inf; continue; }
                const u16 *kr = keys_fp16 + (u64)r * 128u;
                float kf[128];
                for (int d = 0; d < 128; d++) kf[d] = fp16_to_f32(kr[d]);
                float tot = 0.0f;
                for (int h = 0; h < 32; h++) {
                    const float *qh = iq_t + (u64)h * 128u;
                    float acc = 0.0f;
                    for (int d = 0; d < 128; d++) acc += qh[d] * kf[d];
                    if (acc > 0.0f) tot += acc * iw_t[h];
                }
                sc_t[pos] = tot;
            }
        }
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    const float neg_inf = float_of(0xff800000u);

    __shared__ float s_iq[128][33];
    __shared__ float s_iw[32];
    __shared__ float s_k[4][4][128];

    const float *iq_t = iq + (u64)t * 4096u;
    for (int idx = tid; idx < 4096; idx += 128) {
        int h = idx >> 7;
        int d = idx & 127;
        s_iq[d][h] = iq_t[idx];
    }
    if (tid < 32) s_iw[tid] = iw[(u64)t * 32u + tid];
    __syncthreads();

    float wv = s_iw[lane];
    int M = CB * 8;
    const int *ct = cand + (u64)t * (u64)CB;
    float *sc_t = scores_out + (u64)t * (u64)M;
    int *rw_t = rows_out + (u64)t * (u64)M;

    int base_tile = blockIdx.x * tiles_per_blk;
    for (int it = 0; it < tiles_per_blk; it++) {
        int cb_base = (base_tile + it) * 2;
        int cb = cb_base + (warp >> 1);
        if (cb >= CB) break;
        int half_off = (warp & 1) * 4;
        int b = ct[cb];
        int r_base = b * 8 + half_off;
        int out_base = cb * 8 + half_off;

        int any_valid = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = r_base + j;
            if (r >= 0 && r < nv && r < seen) {
                any_valid = 1;
                uint2 raw = *(const uint2 *)(keys_fp16 + (u64)r * 128u + lane * 4);
                float4 fv;
                fv.x = fp16_to_f32((u16)(raw.x & 0xffffu));
                fv.y = fp16_to_f32((u16)(raw.x >> 16));
                fv.z = fp16_to_f32((u16)(raw.y & 0xffffu));
                fv.w = fp16_to_f32((u16)(raw.y >> 16));
                *(float4 *)(s_k[warp][j] + lane * 4) = fv;
            }
        }
        __syncwarp();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (any_valid) {
            const float *k0 = s_k[warp][0];
            const float *k1 = s_k[warp][1];
            const float *k2 = s_k[warp][2];
            const float *k3 = s_k[warp][3];
            #pragma unroll 8
            for (int d = 0; d < 128; d += 4) {
                float q0 = s_iq[d + 0][lane];
                float q1 = s_iq[d + 1][lane];
                float q2 = s_iq[d + 2][lane];
                float q3 = s_iq[d + 3][lane];
                float4 v0 = *(const float4 *)(k0 + d);
                float4 v1 = *(const float4 *)(k1 + d);
                float4 v2 = *(const float4 *)(k2 + d);
                float4 v3 = *(const float4 *)(k3 + d);
                acc0 = fmaf(q0, v0.x, fmaf(q1, v0.y, fmaf(q2, v0.z, fmaf(q3, v0.w, acc0))));
                acc1 = fmaf(q0, v1.x, fmaf(q1, v1.y, fmaf(q2, v1.z, fmaf(q3, v1.w, acc1))));
                acc2 = fmaf(q0, v2.x, fmaf(q1, v2.y, fmaf(q2, v2.z, fmaf(q3, v2.w, acc2))));
                acc3 = fmaf(q0, v3.x, fmaf(q1, v3.y, fmaf(q2, v3.z, fmaf(q3, v3.w, acc3))));
            }
        }

        float s0 = warp_sum_f32(fmaxf(acc0, 0.0f) * wv);
        float s1 = warp_sum_f32(fmaxf(acc1, 0.0f) * wv);
        float s2 = warp_sum_f32(fmaxf(acc2, 0.0f) * wv);
        float s3 = warp_sum_f32(fmaxf(acc3, 0.0f) * wv);

        if (lane == 0) {
            float scv[4] = {s0, s1, s2, s3};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int r = r_base + j;
                rw_t[out_base + j] = r;
                sc_t[out_base + j] = (r >= 0 && r < nv && r < seen) ? scv[j] : neg_inf;
            }
        }
    }
#endif
}

ENTRY indexer_score_cand_generic(
    int K, int H, int D, int seen, s64 pos0, int ratio,
    int CB, int bs,
    const float *iq,
    const float *iw,
    const u16 *keys_fp16,
    const int *cand,
    float *scores_out,
    int *rows_out
) {
    const float neg_inf = float_of(0xff800000u);
    int M = CB * bs;
#ifdef HOST
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        const float *iq_t = iq + (u64)t * (u64)(H * D);
        const float *iw_t = iw + (u64)t * (u64)H;
        const int *ct = cand + (u64)t * (u64)CB;
        float *sc_t = scores_out + (u64)t * (u64)M;
        int *rw_t = rows_out + (u64)t * (u64)M;
        for (int pos = 0; pos < M; pos++) {
            int cb = pos / bs;
            int off = pos % bs;
            int r = ct[cb] * bs + off;
            rw_t[pos] = r;
            if (r < 0 || r >= nv || r >= seen) { sc_t[pos] = neg_inf; continue; }
            const u16 *kr = keys_fp16 + (u64)r * (u64)D;
            float tot = 0.0f;
            for (int h = 0; h < H; h++) {
                const float *qh = iq_t + (u64)h * (u64)D;
                float acc = 0.0f;
                for (int d = 0; d < D; d++) acc += qh[d] * fp16_to_f32(kr[d]);
                if (acc > 0.0f) tot += acc * iw_t[h];
            }
            sc_t[pos] = tot;
        }
    }
#else
    int t = blockIdx.y;
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= M) return;
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    int cb = pos / bs;
    int off = pos % bs;
    int r = cand[(u64)t * (u64)CB + cb] * bs + off;
    rows_out[(u64)t * (u64)M + pos] = r;
    if (r < 0 || r >= nv || r >= seen) {
        scores_out[(u64)t * (u64)M + pos] = neg_inf;
        return;
    }
    const float *iq_t = iq + (u64)t * (u64)(H * D);
    const float *iw_t = iw + (u64)t * (u64)H;
    const u16 *kr = keys_fp16 + (u64)r * (u64)D;
    float tot = 0.0f;
    for (int h = 0; h < H; h++) {
        const float *qh = iq_t + (u64)h * (u64)D;
        float acc = 0.0f;
        for (int d = 0; d < D; d++) acc = fmaf(qh[d], fp16_to_f32(kr[d]), acc);
        if (acc > 0.0f) tot = fmaf(acc, iw_t[h], tot);
    }
    scores_out[(u64)t * (u64)M + pos] = tot;
#endif
}

// ======================================================================================
// 3. ZERO-HOST-SYNC EXACT 32-BIT RADIX TOP-K + ASCENDING BITONIC SORT
// ======================================================================================

FN int fm_token_limit(s64 pos0, int t, int ratio, int is_blocks, int bs, int N) {
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    int lim = is_blocks ? ((nv + bs - 1) / bs) : nv;
    return lim < N ? lim : N;
}

ENTRY topk_radix_p1(
    int K, int N, int M, s64 pos0, int ratio, int is_blocks, int bs, int use_row_map,
    const float *scores,
    u32 *hist1, u32 *hist2, u32 *hist3, int *meta
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int *mt = meta + t * 16;
        for (int i = 0; i < 16; i++) mt[i] = 0;
        u32 *h1 = hist1 + (u64)t * 4096u;
        memset(h1, 0, 4096u * sizeof(u32));
        memset(hist2 + (u64)t * 1024u, 0, 1024u * sizeof(u32));
        memset(hist3 + (u64)t * 1024u, 0, 1024u * sizeof(u32));
        int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
        const float *sc = scores + (u64)t * (u64)N;
        int vcnt = 0;
        for (int i = 0; i < lim; i++) {
            float v = sc[i];
            if (v > neg_inf) { h1[f32_to_ordered(v) >> 20]++; vcnt++; }
        }
        mt[0] = vcnt;
        if (!use_row_map && lim <= M) { mt[12] = 1; continue; }
        if (vcnt <= M) { mt[12] = 2; continue; }
        u32 cum = 0;
        int p1 = 0;
        for (int b = 4095; b >= 0; b--) {
            u32 c = h1[b];
            if (cum + c >= (u32)M) { p1 = b; break; }
            cum += c;
        }
        mt[1] = p1;
        mt[2] = (int)cum;
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nblocks = gridDim.x;
    const float neg_inf = float_of(0xff800000u);
    int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);

    if (blockIdx.x == 0) {
        u32 *h2 = hist2 + (u64)t * 1024u;
        u32 *h3 = hist3 + (u64)t * 1024u;
        for (int i = tid; i < 1024; i += 256) { h2[i] = 0u; h3[i] = 0u; }
    }

    __shared__ u32 s_h1[4096];
    for (int i = tid; i < 4096; i += 256) s_h1[i] = 0u;
    __syncthreads();

    const float *sc = scores + (u64)t * (u64)N;
    int stride = nblocks * 256;
    int vlocal = 0;
    for (int i = blockIdx.x * 256 + tid; i < lim; i += stride) {
        float v = sc[i];
        if (v > neg_inf) {
            atomicAdd(&s_h1[f32_to_ordered(v) >> 20], 1u);
            vlocal++;
        }
    }
    __syncthreads();

    u32 *h1 = hist1 + (u64)t * 4096u;
    int *mt = meta + t * 16;
    for (int i = tid; i < 4096; i += 256) {
        u32 c = s_h1[i];
        if (c) atomicAdd(&h1[i], c);
    }
    int vsum = warp_sum_i32(vlocal);
    if ((tid & 31) == 0 && vsum) atomicAdd(&mt[0], vsum);

    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&mt[9], 1) + 1;
        is_last = (done == nblocks) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    __shared__ u32 s_chunk[256];
    int b_hi = 4095 - tid * 16;
    u32 my_sum = 0;
    for (int j = 0; j < 16; j++) my_sum += h1[b_hi - j];
    s_chunk[tid] = my_sum;
    __syncthreads();

    if (tid == 0) {
        int vcnt = mt[0];
        if (!use_row_map && lim <= M) {
            mt[12] = 1;
        } else if (vcnt <= M) {
            mt[12] = 2;
        } else {
            u32 cum = 0;
            int chunk = 0;
            for (; chunk < 256; chunk++) {
                if (cum + s_chunk[chunk] >= (u32)M) break;
                cum += s_chunk[chunk];
            }
            int p1 = 0;
            int start_b = 4095 - chunk * 16;
            for (int j = 0; j < 16; j++) {
                u32 c = h1[start_b - j];
                if (cum + c >= (u32)M) { p1 = start_b - j; break; }
                cum += c;
            }
            mt[1] = p1;
            mt[2] = (int)cum;
        }
    }
#endif
}

ENTRY topk_radix_p2(
    int K, int N, int M, s64 pos0, int ratio, int is_blocks, int bs, int use_row_map,
    const float *scores, u32 *hist2, int *meta, int *out_idx
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int *mt = meta + t * 16;
        if (mt[12] != 0) continue;
        int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
        const float *sc = scores + (u64)t * (u64)N;
        u32 p1 = (u32)mt[1];
        u32 *h2 = hist2 + (u64)t * 1024u;
        int *ot = out_idx + (u64)t * (u64)M;
        for (int i = 0; i < lim; i++) {
            float v = sc[i];
            if (v > neg_inf) {
                u32 k = f32_to_ordered(v);
                u32 b1 = k >> 20;
                if (b1 > p1) ot[mt[7]++] = i;
                else if (b1 == p1) h2[(k >> 10) & 0x3ffu]++;
            }
        }
        u32 cum = (u32)mt[2];
        int p2 = 0;
        for (int b = 1023; b >= 0; b--) {
            u32 c = h2[b];
            if (cum + c >= (u32)M) { p2 = b; break; }
            cum += c;
        }
        mt[3] = p2;
        mt[4] = (int)cum;
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nblocks = gridDim.x;
    int *mt = meta + t * 16;
    if (mt[12] != 0) return;

    const float neg_inf = float_of(0xff800000u);
    int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
    u32 p1 = (u32)mt[1];

    __shared__ u32 s_h2[1024];
    for (int i = tid; i < 1024; i += 256) s_h2[i] = 0u;
    __syncthreads();

    const float *sc = scores + (u64)t * (u64)N;
    int *ot = out_idx + (u64)t * (u64)M;
    int stride = nblocks * 256;
    for (int i = blockIdx.x * 256 + tid; i < lim; i += stride) {
        float v = sc[i];
        if (v > neg_inf) {
            u32 k = f32_to_ordered(v);
            u32 b1 = k >> 20;
            if (b1 > p1) {
                int pos = atomicAdd(&mt[7], 1);
                ot[pos] = i;
            } else if (b1 == p1) {
                atomicAdd(&s_h2[(k >> 10) & 0x3ffu], 1u);
            }
        }
    }
    __syncthreads();

    u32 *h2 = hist2 + (u64)t * 1024u;
    for (int i = tid; i < 1024; i += 256) {
        u32 c = s_h2[i];
        if (c) atomicAdd(&h2[i], c);
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&mt[10], 1) + 1;
        is_last = (done == nblocks) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    __shared__ u32 s_chunk[256];
    int b_hi = 1023 - tid * 4;
    s_chunk[tid] = h2[b_hi] + h2[b_hi - 1] + h2[b_hi - 2] + h2[b_hi - 3];
    __syncthreads();
    if (tid == 0) {
        u32 cum = (u32)mt[2];
        int chunk = 0;
        for (; chunk < 256; chunk++) {
            if (cum + s_chunk[chunk] >= (u32)M) break;
            cum += s_chunk[chunk];
        }
        int p2 = 0;
        int start_b = 1023 - chunk * 4;
        for (int j = 0; j < 4; j++) {
            u32 c = h2[start_b - j];
            if (cum + c >= (u32)M) { p2 = start_b - j; break; }
            cum += c;
        }
        mt[3] = p2;
        mt[4] = (int)cum;
    }
#endif
}

ENTRY topk_radix_p3(
    int K, int N, int M, s64 pos0, int ratio, int is_blocks, int bs, int use_row_map,
    const float *scores, u32 *hist3, int *meta, int *out_idx
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int *mt = meta + t * 16;
        if (mt[12] != 0) continue;
        int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
        const float *sc = scores + (u64)t * (u64)N;
        u32 p1 = (u32)mt[1], p2 = (u32)mt[3];
        u32 *h3 = hist3 + (u64)t * 1024u;
        int *ot = out_idx + (u64)t * (u64)M;
        for (int i = 0; i < lim; i++) {
            float v = sc[i];
            if (v > neg_inf) {
                u32 k = f32_to_ordered(v);
                if ((k >> 20) == p1) {
                    u32 b2 = (k >> 10) & 0x3ffu;
                    if (b2 > p2) ot[mt[7]++] = i;
                    else if (b2 == p2) h3[k & 0x3ffu]++;
                }
            }
        }
        u32 cum = (u32)mt[4];
        int p3 = 0;
        for (int b = 1023; b >= 0; b--) {
            u32 c = h3[b];
            if (cum + c >= (u32)M) { p3 = b; break; }
            cum += c;
        }
        mt[5] = p3;
        mt[6] = (int)cum;
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nblocks = gridDim.x;
    int *mt = meta + t * 16;
    if (mt[12] != 0) return;

    const float neg_inf = float_of(0xff800000u);
    int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
    u32 p1 = (u32)mt[1], p2 = (u32)mt[3];

    __shared__ u32 s_h3[1024];
    for (int i = tid; i < 1024; i += 256) s_h3[i] = 0u;
    __syncthreads();

    const float *sc = scores + (u64)t * (u64)N;
    int *ot = out_idx + (u64)t * (u64)M;
    int stride = nblocks * 256;
    for (int i = blockIdx.x * 256 + tid; i < lim; i += stride) {
        float v = sc[i];
        if (v > neg_inf) {
            u32 k = f32_to_ordered(v);
            if ((k >> 20) == p1) {
                u32 b2 = (k >> 10) & 0x3ffu;
                if (b2 > p2) {
                    int pos = atomicAdd(&mt[7], 1);
                    ot[pos] = i;
                } else if (b2 == p2) {
                    atomicAdd(&s_h3[k & 0x3ffu], 1u);
                }
            }
        }
    }
    __syncthreads();

    u32 *h3 = hist3 + (u64)t * 1024u;
    for (int i = tid; i < 1024; i += 256) {
        u32 c = s_h3[i];
        if (c) atomicAdd(&h3[i], c);
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&mt[11], 1) + 1;
        is_last = (done == nblocks) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    __shared__ u32 s_chunk[256];
    int b_hi = 1023 - tid * 4;
    s_chunk[tid] = h3[b_hi] + h3[b_hi - 1] + h3[b_hi - 2] + h3[b_hi - 3];
    __syncthreads();
    if (tid == 0) {
        u32 cum = (u32)mt[4];
        int chunk = 0;
        for (; chunk < 256; chunk++) {
            if (cum + s_chunk[chunk] >= (u32)M) break;
            cum += s_chunk[chunk];
        }
        int p3 = 0;
        int start_b = 1023 - chunk * 4;
        for (int j = 0; j < 4; j++) {
            u32 c = h3[start_b - j];
            if (cum + c >= (u32)M) { p3 = start_b - j; break; }
            cum += c;
        }
        mt[5] = p3;
        mt[6] = (int)cum;
        mt[13] = ((int)cum + (int)h3[p3] > M) ? 1 : 0;
    }
#endif
}

ENTRY topk_radix_p4(
    int K, int N, int M, s64 pos0, int ratio, int is_blocks, int bs, int use_row_map,
    const float *scores, int *meta, int *out_idx
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        int *mt = meta + t * 16;
        int skip = mt[12];
        int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
        const float *sc = scores + (u64)t * (u64)N;
        int *ot = out_idx + (u64)t * (u64)M;
        if (skip == 1) continue;
        if (skip == 2) {
            int cnt = 0;
            for (int i = 0; i < lim; i++) if (sc[i] > neg_inf) ot[cnt++] = i;
            mt[7] = cnt;
            continue;
        }
        u32 p12 = ((u32)mt[1] << 10) | (u32)mt[3];
        u32 p3 = (u32)mt[5];
        int above3 = mt[6];
        for (int i = 0; i < lim; i++) {
            float v = sc[i];
            if (v > neg_inf) {
                u32 k = f32_to_ordered(v);
                if ((k >> 10) == p12) {
                    u32 b3 = k & 0x3ffu;
                    if (b3 > p3) ot[mt[7]++] = i;
                    else if (b3 == p3) {
                        int eq_pos = mt[8]++;
                        if (above3 + eq_pos < M) ot[above3 + eq_pos] = i;
                    }
                }
            }
        }
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int nblocks = gridDim.x;
    int *mt = meta + t * 16;
    int skip = mt[12];
    if (skip == 1) return;

    const float neg_inf = float_of(0xff800000u);
    int lim = use_row_map ? N : fm_token_limit(pos0, t, ratio, is_blocks, bs, N);
    const float *sc = scores + (u64)t * (u64)N;
    int *ot = out_idx + (u64)t * (u64)M;
    int stride = nblocks * 256;

    if (skip == 2) {
        for (int i = blockIdx.x * 256 + tid; i < lim; i += stride) {
            if (sc[i] > neg_inf) {
                int pos = atomicAdd(&mt[7], 1);
                if (pos < M) ot[pos] = i;
            }
        }
        return;
    }

    u32 p12 = ((u32)mt[1] << 10) | (u32)mt[3];
    u32 p3 = (u32)mt[5];
    int above3 = mt[6];
    int has_ties = mt[13];
    for (int i = blockIdx.x * 256 + tid; i < lim; i += stride) {
        float v = sc[i];
        if (v > neg_inf) {
            u32 k = f32_to_ordered(v);
            if ((k >> 10) == p12) {
                u32 b3 = k & 0x3ffu;
                if (b3 > p3) {
                    int pos = atomicAdd(&mt[7], 1);
                    ot[pos] = i;
                } else if (b3 == p3 && !has_ties) {
                    int eq_pos = atomicAdd(&mt[8], 1);
                    if (above3 + eq_pos < M) ot[above3 + eq_pos] = i;
                }
            }
        }
    }
    if (has_ties && blockIdx.x == 0) {
        // Deterministic smallest-index tie breaking across 256-element chunks.
        int need = M - above3;
        int written = 0;
        __shared__ int s_flag[256];
        for (int base = 0; base < lim && written < need; base += 256) {
            int i = base + tid;
            int match = 0;
            if (i < lim) {
                float v = sc[i];
                if (v > neg_inf) {
                    u32 k = f32_to_ordered(v);
                    if ((k >> 10) == p12 && (k & 0x3ffu) == p3) match = 1;
                }
            }
            s_flag[tid] = match;
            __syncthreads();
            if (tid == 0) {
                for (int j = 0; j < 256 && written < need; j++) {
                    if (s_flag[j]) {
                        ot[above3 + written] = base + j;
                        written++;
                    }
                }
                s_flag[0] = written;
            }
            __syncthreads();
            written = s_flag[0];
            __syncthreads();
        }
    }
#endif
}

ENTRY topk_finish_sort(
    int K, int N, int M, int sentinel_val,
    const int *row_map, const int *meta, int *out_idx
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        const int *mt = meta + t * 16;
        int skip = mt[12];
        int *ot = out_idx + (u64)t * (u64)M;
        if (skip == 1) {
            for (int i = 0; i < M; i++) ot[i] = i;
            continue;
        }
        int valid = (skip == 2) ? mt[7] : M;
        const int *rm = row_map ? (row_map + (u64)t * (u64)N) : 0;
        for (int i = 0; i < M; i++) {
            if (i < valid) ot[i] = rm ? rm[ot[i]] : ot[i];
            else ot[i] = sentinel_val;
        }
        std::sort(ot, ot + M);
    }
#else
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const int *mt = meta + t * 16;
    int skip = mt[12];
    int *ot = out_idx + (u64)t * (u64)M;

    if (skip == 1) {
        for (int i = tid; i < M; i += blockDim.x) ot[i] = i;
        return;
    }

    int p2 = 1;
    while (p2 < M) p2 <<= 1;

    __shared__ int s_val[2048];
    int valid = (skip == 2) ? mt[7] : M;
    const int *rm = row_map ? (row_map + (u64)t * (u64)N) : 0;
    for (int i = tid; i < p2; i += blockDim.x) {
        if (i < valid) {
            int idx = ot[i];
            s_val[i] = rm ? rm[idx] : idx;
        } else if (i < M) {
            s_val[i] = sentinel_val;
        } else {
            s_val[i] = 0x7fffffff;
        }
    }
    __syncthreads();

    for (int k = 2; k <= p2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    int a = s_val[i];
                    int b = s_val[ixj];
                    int asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_val[i] = b;
                        s_val[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < M; i += blockDim.x) ot[i] = s_val[i];
#endif
}

// ======================================================================================
// 4. EMBED, VIEW TAPS, AND ENGRAM GATE + ADD (Step 0)
// ======================================================================================

ENTRY embed_expand_fm(
    int K, int n, int hc, int is_bf16,
    const s64 *ids, const void *embd, float *out_f32
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        s64 tok = ids[t];
        for (int i = 0; i < n; i++) {
            float v = is_bf16 ? bf16_to_f32(((const u16 *)embd)[(u64)tok * n + i])
                              : ((const float *)embd)[(u64)tok * n + i];
            for (int s = 0; s < hc; s++) out_f32[((u64)t * hc + s) * n + i] = v;
        }
    }
#else
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    s64 tok = ids[t];
    float v = is_bf16 ? bf16_to_f32(((const u16 *)embd)[(u64)tok * n + i])
                      : ((const float *)embd)[(u64)tok * n + i];
    for (int s = 0; s < hc; s++) out_f32[((u64)t * hc + s) * n + i] = v;
#endif
}

ENTRY view_tap_mean_fm(
    int K, int n, int hc, int tap_k, int n_taps,
    const float *x, u16 *view_aux_bf16
) {
#ifdef HOST
    float inv = 1.0f / (float)hc;
    for (int t = 0; t < K; t++) {
        for (int i = 0; i < n; i++) {
            float s = 0.0f;
            for (int c = 0; c < hc; c++) s += x[((u64)t * hc + c) * n + i];
            view_aux_bf16[((u64)t * n_taps + tap_k) * n + i] = f32_to_bf16(s * inv);
        }
    }
#else
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; c++) s += x[((u64)t * hc + c) * n + i];
    view_aux_bf16[((u64)t * n_taps + tap_k) * n + i] = f32_to_bf16(s * (1.0f / (float)hc));
#endif
}

ENTRY view_index_mask_fm(
    int K, int top_k, int idx_k, int n_idx, s64 pos0, int ratio,
    const int *sel, int *view_index_i32
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
        for (int j = 0; j < top_k; j++) {
            int r = sel[(u64)t * top_k + j];
            view_index_i32[((u64)t * n_idx + idx_k) * top_k + j] = (r >= 0 && r < nv) ? r : -1;
        }
    }
#else
    int t = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= top_k) return;
    int nv = (int)((pos0 + (s64)t + 1) / (s64)ratio);
    int r = sel[(u64)t * top_k + j];
    view_index_i32[((u64)t * n_idx + idx_k) * top_k + j] = (r >= 0 && r < nv) ? r : -1;
#endif
}

ENTRY engram_gate_add_fm(
    int K, int hc, int n, float eps, float scale,
    const float *kv,
    const float *engram_gate,
    float *x,
    float *dot_out,
    float *gate_out
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        const float *kv_t = kv + (u64)t * (u64)((hc + 1) * n);
        const float *val_t = kv_t + (u64)hc * n;
        for (int s = 0; s < hc; s++) {
            const float *ks = kv_t + (u64)s * n;
            float *xs = x + ((u64)t * hc + s) * n;
            const float *gs = engram_gate + (u64)s * n;
            double sq_x = 0.0, sq_k = 0.0;
            for (int i = 0; i < n; i++) {
                sq_x += (double)xs[i] * (double)xs[i];
                sq_k += (double)ks[i] * (double)ks[i];
            }
            float inv_x = 1.0f / sqrtf((float)(sq_x / (double)n) + eps);
            float inv_k = 1.0f / sqrtf((float)(sq_k / (double)n) + eps);
            double dot = 0.0;
            for (int i = 0; i < n; i++) {
                float a = xs[i] * inv_x;
                float b = ks[i] * inv_k;
                dot += (double)(a * b * gs[i]);
            }
            float d = (float)dot * scale;
            float mag = fabsf(d);
            if (mag < 1e-6f) mag = 1e-6f;
            float root = sqrtf(mag);
            float sign = (-d > 0.0f) ? -1.0f : 1.0f;
            float g = fm_sigmoid(root * sign);
            if (dot_out) dot_out[(u64)t * hc + s] = d;
            if (gate_out) gate_out[(u64)t * hc + s] = g;
            for (int i = 0; i < n; i++) xs[i] += val_t[i] * g;
        }
    }
#else
    // Grid: (hc, K, 1), Block: (256, 1, 1)
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    const float *kv_t = kv + (u64)t * (u64)((hc + 1) * n);
    const float *ks = kv_t + (u64)s * n;
    const float *val_t = kv_t + (u64)hc * n;
    float *xs = x + ((u64)t * hc + s) * n;
    const float *gs = engram_gate + (u64)s * n;

    double sq_x = 0.0, sq_k = 0.0;
    for (int i = tid; i < n; i += 256) {
        double vx = (double)xs[i];
        double vk = (double)ks[i];
        sq_x += vx * vx;
        sq_k += vk * vk;
    }
    sq_x = warp_sum_f64(sq_x);
    sq_k = warp_sum_f64(sq_k);
    __shared__ double s_x[8], s_k[8], s_d[8];
    if (lane == 0) { s_x[warp] = sq_x; s_k[warp] = sq_k; }
    __syncthreads();
    if (warp == 0) {
        double vx = (lane < 8) ? s_x[lane] : 0.0;
        double vk = (lane < 8) ? s_k[lane] : 0.0;
        vx = warp_sum_f64(vx);
        vk = warp_sum_f64(vk);
        if (lane == 0) { s_x[0] = vx; s_k[0] = vk; }
    }
    __syncthreads();
    float inv_x = 1.0f / sqrtf((float)(s_x[0] / (double)n) + eps);
    float inv_k = 1.0f / sqrtf((float)(s_k[0] / (double)n) + eps);

    double dot = 0.0;
    for (int i = tid; i < n; i += 256) {
        float a = xs[i] * inv_x;
        float b = ks[i] * inv_k;
        dot += (double)(a * b * gs[i]);
    }
    dot = warp_sum_f64(dot);
    if (lane == 0) s_d[warp] = dot;
    __syncthreads();
    __shared__ float s_gate;
    if (warp == 0) {
        double vd = (lane < 8) ? s_d[lane] : 0.0;
        vd = warp_sum_f64(vd);
        if (lane == 0) {
            float d = (float)vd * scale;
            float mag = fabsf(d);
            if (mag < 1e-6f) mag = 1e-6f;
            float root = sqrtf(mag);
            float sign = (-d > 0.0f) ? -1.0f : 1.0f;
            float g = fm_sigmoid(root * sign);
            if (dot_out) dot_out[(u64)t * hc + s] = d;
            if (gate_out) gate_out[(u64)t * hc + s] = g;
            s_gate = g;
        }
    }
    __syncthreads();
    float g = s_gate;
    for (int i = tid; i < n; i += 256) {
        xs[i] = fmaf(val_t[i], g, xs[i]);
    }
#endif
}

// ======================================================================================
// 5. FUSED HYPER-CONNECTION MIX (F32 or BF16 w_fn, zero-copy) + PRE-NORM + POST
// ======================================================================================

#ifndef HOST
// One warp folds the split dots in their original order, then runs Sinkhorn.
FN void hc_finish_token(int t, int wide, int splits, const float *base, const float *scale,
                        float eps, float hc_eps, int sinkhorn_iters,
                        const float *part_dot, const double *part_sq,
                        float *pre_out, float *post_out, float *comb_out, float *raw_out) {
    int lane = threadIdx.x & 31;
    float dot = 0.0f;
    double sq = 0.0;
    if (lane < 24) {
        const float *p = part_dot + (t * 24 + lane) * splits;
        #pragma unroll 32
        for (int s = 0; s < splits; s++) dot += p[s];
    }
    if (lane == 24) {
        #pragma unroll 32
        for (int s = 0; s < splits; s++) sq += part_sq[t * splits + s];
    }
    sq = __shfl_sync(0xffffffffu, sq, 24);
    float inv = 1.0f / sqrtf((float)(sq / (double)wide) + eps);
    float v = dot * inv;
    if (lane < 24) {
        if (raw_out) raw_out[t * 24 + lane] = v;
        v = v * scale[lane < 4 ? 0 : lane < 8 ? 1 : 2] + base[lane];
    }
    if (lane < 4) pre_out[t * 4 + lane] = fm_sigmoid(v) + hc_eps;
    if (lane >= 4 && lane < 8) post_out[t * 4 + lane - 4] = fm_sigmoid(v) * 2.0f;

    // Lanes 8..23 hold the 4x4 matrix. Each group reads its four
    // values in order, including the alternating column/row passes.
    if (lane >= 8 && lane < 24) {
        const unsigned mask = 0x00ffff00u;
        int row = lane & ~3, col = 8 + (lane & 3);
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float z = __shfl_sync(mask, v, row + j);
            if (z > mx) mx = z;
        }
        v = expf(v - mx);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sum += __shfl_sync(mask, v, row + j);
        v = v * (1.0f / sum) + hc_eps;
        for (int i = 0; i < 2 * sinkhorn_iters - 1; i++) {
            int first = (i & 1) ? row : col;
            int step = (i & 1) ? 1 : 4;
            float s = __shfl_sync(mask, v, first);
            #pragma unroll
            for (int j = 1; j < 4; ++j) s += __shfl_sync(mask, v, first + j * step);
            v *= 1.0f / (s + hc_eps);
        }
        comb_out[t * 16 + lane - 8] = v;
    }
}
#endif

FN void hc_mix_any_fm_core(
    int K, int wide, int splits, int w_is_f32,
    const float *streams,
    const void *w_fn,
    const float *base,
    const float *scale,
    float eps, float hc_eps, int sinkhorn_iters,
    float *part_dot, double *part_sq, int *done_cnt,
    float *pre_out, float *post_out, float *comb_out, float *raw_out, int mix_block
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        const float *xt = streams + (u64)t * wide;
        double sq = 0.0;
        for (int i = 0; i < wide; i++) sq += (double)xt[i] * (double)xt[i];
        float inv = 1.0f / sqrtf((float)(sq / (double)wide) + eps);
        float raw[24];
        for (int m = 0; m < 24; m++) {
            float acc = 0.0f;
            if (w_is_f32) {
                const float *wm = ((const float *)w_fn) + (u64)m * wide;
                for (int i = 0; i < wide; i++) acc = fmaf(xt[i] * inv, wm[i], acc);
            } else {
                const u16 *wm = ((const u16 *)w_fn) + (u64)m * wide;
                for (int i = 0; i < wide; i++) acc = fmaf(bf16_to_f32(f32_to_bf16(xt[i] * inv)), bf16_to_f32(wm[i]), acc);
            }
            raw[m] = acc;
            if (raw_out) raw_out[(u64)t * 24 + m] = acc;
        }
        float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        for (int j = 0; j < 4; j++) pre_out[t * 4 + j] = fm_sigmoid(raw[j] * s0 + base[j]) + hc_eps;
        for (int j = 0; j < 4; j++) post_out[t * 4 + j] = fm_sigmoid(raw[4 + j] * s1 + base[4 + j]) * 2.0f;
        float mat[4][4];
        for (int r = 0; r < 4; r++) {
            float mx = -1e30f;
            for (int c = 0; c < 4; c++) {
                float v = raw[8 + r * 4 + c] * s2 + base[8 + r * 4 + c];
                mat[r][c] = v;
                if (v > mx) mx = v;
            }
            float sm = 0.0f;
            for (int c = 0; c < 4; c++) { mat[r][c] = expf(mat[r][c] - mx); sm += mat[r][c]; }
            float iv = 1.0f / sm;
            for (int c = 0; c < 4; c++) mat[r][c] = mat[r][c] * iv + hc_eps;
        }
        int rounds = 2 * sinkhorn_iters - 1;
        for (int it = 0; it < rounds; it++) {
            if ((it & 1) == 0) {
                for (int c = 0; c < 4; c++) {
                    float sm = mat[0][c] + mat[1][c] + mat[2][c] + mat[3][c] + hc_eps;
                    float iv = 1.0f / sm;
                    for (int r = 0; r < 4; r++) mat[r][c] *= iv;
                }
            } else {
                for (int r = 0; r < 4; r++) {
                    float sm = mat[r][0] + mat[r][1] + mat[r][2] + mat[r][3] + hc_eps;
                    float iv = 1.0f / sm;
                    for (int c = 0; c < 4; c++) mat[r][c] *= iv;
                }
            }
        }
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                comb_out[t * 16 + r * 4 + c] = mat[r][c];
    }
#else
    // Grid: (splits, 6, K) for C dispatch. The single-plane fallback
    // reuses each weight in registers across the whole batch.
    // Independent token grids reuse the same weights from L2, with no
    // cross-token synchronization and the original single-token dot order.
    if (mix_block < 0 && gridDim.z > 1) {
        int t = blockIdx.z;
        streams += t * wide;
        part_dot += t * 24 * splits;
        part_sq += t * splits;
        if (done_cnt) done_cnt += t;
        pre_out += t * 4;
        post_out += t * 4;
        comb_out += t * 16;
        if (raw_out) raw_out += t * 24;
        K = 1;
    }
    // 5120 float4s / 32 splits = five full warps. Other shapes keep
    // eight warps and the same 256-vector stride as the generic path.
    int sp = mix_block < 0 ? blockIdx.x : mix_block % 32;
    int rg = mix_block < 0 ? blockIdx.y : mix_block / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int m0 = rg * 4;

    int n4 = wide >> 2;
    int c_start = (n4 * sp) / splits;
    int c_end = (n4 * (sp + 1)) / splits;

    __shared__ double s_sq[8];
    __shared__ float s_dot[4][8];

    if (K == 1) {
        const float4 *xt4 = (const float4 *)streams;
        double sq = 0.0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (w_is_f32) {
            const float4 *w4 = (const float4 *)w_fn;
            const float4 *wm0 = w4 + (u64)(m0 + 0) * n4;
            const float4 *wm1 = w4 + (u64)(m0 + 1) * n4;
            const float4 *wm2 = w4 + (u64)(m0 + 2) * n4;
            const float4 *wm3 = w4 + (u64)(m0 + 3) * n4;
            for (int i = c_start + tid; i < c_end; i += 256) {
                float4 xv = xt4[i];
                if (rg == 0) {
                    sq += (double)xv.x * (double)xv.x + (double)xv.y * (double)xv.y
                        + (double)xv.z * (double)xv.z + (double)xv.w * (double)xv.w;
                }
                float4 v0 = __ldg(wm0 + i);
                float4 v1 = __ldg(wm1 + i);
                float4 v2 = __ldg(wm2 + i);
                float4 v3 = __ldg(wm3 + i);
                acc0 = fmaf(xv.x, v0.x, fmaf(xv.y, v0.y, fmaf(xv.z, v0.z, fmaf(xv.w, v0.w, acc0))));
                acc1 = fmaf(xv.x, v1.x, fmaf(xv.y, v1.y, fmaf(xv.z, v1.z, fmaf(xv.w, v1.w, acc1))));
                acc2 = fmaf(xv.x, v2.x, fmaf(xv.y, v2.y, fmaf(xv.z, v2.z, fmaf(xv.w, v2.w, acc2))));
                acc3 = fmaf(xv.x, v3.x, fmaf(xv.y, v3.y, fmaf(xv.z, v3.z, fmaf(xv.w, v3.w, acc3))));
            }
        } else {
            const uint2 *w2 = (const uint2 *)w_fn;
            const uint2 *wm0 = w2 + (u64)(m0 + 0) * n4;
            const uint2 *wm1 = w2 + (u64)(m0 + 1) * n4;
            const uint2 *wm2 = w2 + (u64)(m0 + 2) * n4;
            const uint2 *wm3 = w2 + (u64)(m0 + 3) * n4;
            for (int i = c_start + tid; i < c_end; i += 256) {
                float4 xv = xt4[i];
                if (rg == 0) {
                    sq += (double)xv.x * (double)xv.x + (double)xv.y * (double)xv.y
                        + (double)xv.z * (double)xv.z + (double)xv.w * (double)xv.w;
                }
                uint2 u0 = __ldg(wm0 + i);
                uint2 u1 = __ldg(wm1 + i);
                uint2 u2 = __ldg(wm2 + i);
                uint2 u3 = __ldg(wm3 + i);
                acc0 = fmaf(xv.x, bf16_to_f32((u16)(u0.x & 0xffffu)), fmaf(xv.y, bf16_to_f32((u16)(u0.x >> 16)),
                       fmaf(xv.z, bf16_to_f32((u16)(u0.y & 0xffffu)), fmaf(xv.w, bf16_to_f32((u16)(u0.y >> 16)), acc0))));
                acc1 = fmaf(xv.x, bf16_to_f32((u16)(u1.x & 0xffffu)), fmaf(xv.y, bf16_to_f32((u16)(u1.x >> 16)),
                       fmaf(xv.z, bf16_to_f32((u16)(u1.y & 0xffffu)), fmaf(xv.w, bf16_to_f32((u16)(u1.y >> 16)), acc1))));
                acc2 = fmaf(xv.x, bf16_to_f32((u16)(u2.x & 0xffffu)), fmaf(xv.y, bf16_to_f32((u16)(u2.x >> 16)),
                       fmaf(xv.z, bf16_to_f32((u16)(u2.y & 0xffffu)), fmaf(xv.w, bf16_to_f32((u16)(u2.y >> 16)), acc2))));
                acc3 = fmaf(xv.x, bf16_to_f32((u16)(u3.x & 0xffffu)), fmaf(xv.y, bf16_to_f32((u16)(u3.x >> 16)),
                       fmaf(xv.z, bf16_to_f32((u16)(u3.y & 0xffffu)), fmaf(xv.w, bf16_to_f32((u16)(u3.y >> 16)), acc3))));
            }
        }
        if (rg == 0) {
            sq = warp_sum_f64(sq);
            if (lane == 0) s_sq[warp] = sq;
        }
        acc0 = warp_sum_f32(acc0); acc1 = warp_sum_f32(acc1);
        acc2 = warp_sum_f32(acc2); acc3 = warp_sum_f32(acc3);
        if (lane == 0) {
            s_dot[0][warp] = acc0; s_dot[1][warp] = acc1;
            s_dot[2][warp] = acc2; s_dot[3][warp] = acc3;
        }
        __syncthreads();
        if (tid == 0 && rg == 0) {
            double ts = 0.0;
            for (int w = 0; w < (blockDim.x >> 5); w++) ts += s_sq[w];
            part_sq[sp] = ts;
        }
        if (tid < 4) {
            float td = 0.0f;
            for (int w = 0; w < (blockDim.x >> 5); w++) td += s_dot[tid][w];
            part_dot[(u64)(m0 + tid) * splits + sp] = td;
        }
    } else {
        double sq[9];
        float acc0[9], acc1[9], acc2[9], acc3[9];
        #pragma unroll
        for (int t = 0; t < 9; t++) {
            sq[t] = 0.0; acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
        }
        if (w_is_f32) {
            const float4 *w4 = (const float4 *)w_fn;
            const float4 *wm0 = w4 + (u64)(m0 + 0) * n4;
            const float4 *wm1 = w4 + (u64)(m0 + 1) * n4;
            const float4 *wm2 = w4 + (u64)(m0 + 2) * n4;
            const float4 *wm3 = w4 + (u64)(m0 + 3) * n4;
            for (int i = c_start + tid; i < c_end; i += 256) {
                float4 v0 = __ldg(wm0 + i);
                float4 v1 = __ldg(wm1 + i);
                float4 v2 = __ldg(wm2 + i);
                float4 v3 = __ldg(wm3 + i);
                #pragma unroll
                for (int t = 0; t < 9; t++) {
                    if (t < K) {
                        float4 xv = ((const float4 *)(streams + (u64)t * wide))[i];
                        if (rg == 0) {
                            sq[t] += (double)xv.x * (double)xv.x + (double)xv.y * (double)xv.y
                                   + (double)xv.z * (double)xv.z + (double)xv.w * (double)xv.w;
                        }
                        acc0[t] = fmaf(xv.x, v0.x, fmaf(xv.y, v0.y, fmaf(xv.z, v0.z, fmaf(xv.w, v0.w, acc0[t]))));
                        acc1[t] = fmaf(xv.x, v1.x, fmaf(xv.y, v1.y, fmaf(xv.z, v1.z, fmaf(xv.w, v1.w, acc1[t]))));
                        acc2[t] = fmaf(xv.x, v2.x, fmaf(xv.y, v2.y, fmaf(xv.z, v2.z, fmaf(xv.w, v2.w, acc2[t]))));
                        acc3[t] = fmaf(xv.x, v3.x, fmaf(xv.y, v3.y, fmaf(xv.z, v3.z, fmaf(xv.w, v3.w, acc3[t]))));
                    }
                }
            }
        } else {
            const uint2 *w2 = (const uint2 *)w_fn;
            const uint2 *wm0 = w2 + (u64)(m0 + 0) * n4;
            const uint2 *wm1 = w2 + (u64)(m0 + 1) * n4;
            const uint2 *wm2 = w2 + (u64)(m0 + 2) * n4;
            const uint2 *wm3 = w2 + (u64)(m0 + 3) * n4;
            for (int i = c_start + tid; i < c_end; i += 256) {
                uint2 u0 = __ldg(wm0 + i), u1 = __ldg(wm1 + i), u2 = __ldg(wm2 + i), u3 = __ldg(wm3 + i);
                float f00 = bf16_to_f32((u16)(u0.x & 0xffffu)), f01 = bf16_to_f32((u16)(u0.x >> 16)),
                      f02 = bf16_to_f32((u16)(u0.y & 0xffffu)), f03 = bf16_to_f32((u16)(u0.y >> 16));
                float f10 = bf16_to_f32((u16)(u1.x & 0xffffu)), f11 = bf16_to_f32((u16)(u1.x >> 16)),
                      f12 = bf16_to_f32((u16)(u1.y & 0xffffu)), f13 = bf16_to_f32((u16)(u1.y >> 16));
                float f20 = bf16_to_f32((u16)(u2.x & 0xffffu)), f21 = bf16_to_f32((u16)(u2.x >> 16)),
                      f22 = bf16_to_f32((u16)(u2.y & 0xffffu)), f23 = bf16_to_f32((u16)(u2.y >> 16));
                float f30 = bf16_to_f32((u16)(u3.x & 0xffffu)), f31 = bf16_to_f32((u16)(u3.x >> 16)),
                      f32 = bf16_to_f32((u16)(u3.y & 0xffffu)), f33 = bf16_to_f32((u16)(u3.y >> 16));
                #pragma unroll
                for (int t = 0; t < 9; t++) {
                    if (t < K) {
                        float4 xv = ((const float4 *)(streams + (u64)t * wide))[i];
                        if (rg == 0) {
                            sq[t] += (double)xv.x * (double)xv.x + (double)xv.y * (double)xv.y
                                   + (double)xv.z * (double)xv.z + (double)xv.w * (double)xv.w;
                        }
                        acc0[t] = fmaf(xv.x, f00, fmaf(xv.y, f01, fmaf(xv.z, f02, fmaf(xv.w, f03, acc0[t]))));
                        acc1[t] = fmaf(xv.x, f10, fmaf(xv.y, f11, fmaf(xv.z, f12, fmaf(xv.w, f13, acc1[t]))));
                        acc2[t] = fmaf(xv.x, f20, fmaf(xv.y, f21, fmaf(xv.z, f22, fmaf(xv.w, f23, acc2[t]))));
                        acc3[t] = fmaf(xv.x, f30, fmaf(xv.y, f31, fmaf(xv.z, f32, fmaf(xv.w, f33, acc3[t]))));
                    }
                }
            }
        }
        // Keep each token's warp partials in a distinct slot. Publish all
        // of them at one barrier, then use one lane per output and token.
        __shared__ double token_sq[9][8];
        __shared__ float token_dot[9][4][8];
        #pragma unroll
        for (int t = 0; t < 9; t++) {
            if (t < K) {
                if (rg == 0) {
                    double vs = warp_sum_f64(sq[t]);
                    if (lane == 0) token_sq[t][warp] = vs;
                }
                float a0 = warp_sum_f32(acc0[t]), a1 = warp_sum_f32(acc1[t]);
                float a2 = warp_sum_f32(acc2[t]), a3 = warp_sum_f32(acc3[t]);
                if (lane == 0) {
                    token_dot[t][0][warp] = a0; token_dot[t][1][warp] = a1;
                    token_dot[t][2][warp] = a2; token_dot[t][3][warp] = a3;
                }
            }
        }
        __syncthreads();
        if (tid < K && rg == 0) {
            double ts = 0.0;
            #pragma unroll
            for (int w = 0; w < (blockDim.x >> 5); w++) ts += token_sq[tid][w];
            part_sq[tid * splits + sp] = ts;
        }
        if (tid < K * 4) {
            int t = tid >> 2, row = tid & 3;
            float td = 0.0f;
            #pragma unroll
            for (int w = 0; w < (blockDim.x >> 5); w++) td += token_dot[t][row][w];
            part_dot[(t * 24 + m0 + row) * splits + sp] = td;
        }
    }

    // C attention dispatch folds the partials alongside the independent
    // previous-layer pre-norm. The next launch supplies the memory barrier.
    if (!done_cnt) return;
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        int done = atomicAdd(&done_cnt[0], 1) + 1;
        is_last = (done == splits * 6) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) return;

    if (tid == 0) done_cnt[0] = 0;
    for (int t = warp; t < K; t += 8)
        hc_finish_token(t, wide, splits, base, scale, eps, hc_eps, sinkhorn_iters,
                        part_dot, part_sq, pre_out, post_out, comb_out, raw_out);
#endif
}

ENTRY hc_mix_any_fm(
    int K, int wide, int splits, int w_is_f32,
    const float *streams,
    const void *w_fn,
    const float *base,
    const float *scale,
    float eps, float hc_eps, int sinkhorn_iters,
    float *part_dot, double *part_sq, int *done_cnt,
    float *pre_out, float *post_out, float *comb_out, float *raw_out
) {
    hc_mix_any_fm_core(K, wide, splits, w_is_f32, streams, w_fn, base, scale, eps, hc_eps, sinkhorn_iters,
                    part_dot, part_sq, done_cnt, pre_out, post_out, comb_out, raw_out, -1);
}

#ifndef HOST
FN float4 hc_residual(int i, int use_pre,
                      const float4 *bx0, const float4 *bx1, const float4 *bx2, const float4 *bx3,
                      float p0, float p1, float p2, float p3) {
    float4 a0 = bx0[i];
    float4 v;
    if (use_pre) {
        float4 a1 = bx1[i], a2 = bx2[i], a3 = bx3[i];
        v.x = fmaf(a3.x, p3, fmaf(a2.x, p2, fmaf(a1.x, p1, a0.x * p0)));
        v.y = fmaf(a3.y, p3, fmaf(a2.y, p2, fmaf(a1.y, p1, a0.y * p0)));
        v.z = fmaf(a3.z, p3, fmaf(a2.z, p2, fmaf(a1.z, p1, a0.z * p0)));
        v.w = fmaf(a3.w, p3, fmaf(a2.w, p2, fmaf(a1.w, p1, a0.w * p0)));
    } else {
        v = a0;
    }
    return v;
}

template<int fixed_n>
FN void hc_norm_device(
    int K, int n, int hc, int use_pre,
    const float *in_x, const float *pre, const float *norm_w, float eps,
    u16 *out_bf16, float *out_f32, float *cur_out
) {
    // Grid: (K, 1, 1), Block: (512, 1, 1) — float4 vectorized loads (n % 4 == 0).
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n4 = fixed_n ? fixed_n / 4 : n >> 2;
    const float4 *bx0 = (const float4 *)(in_x + (u64)t * (u64)(hc * n));
    const float4 *bx1 = bx0 + n4;
    const float4 *bx2 = bx0 + 2 * n4;
    const float4 *bx3 = bx0 + 3 * n4;
    float p0 = use_pre ? pre[t * 4 + 0] : 1.0f;
    float p1 = use_pre ? pre[t * 4 + 1] : 0.0f;
    float p2 = use_pre ? pre[t * 4 + 2] : 0.0f;
    float p3 = use_pre ? pre[t * 4 + 3] : 0.0f;

    // n=5120 fits in three vectors per thread. Keep the mixed residual
    // in registers across the reduction, and prefetch its norm weight.
    float4 residual[3], weight[3];
    const float4 *nw4 = (const float4 *)norm_w;
    __shared__ float inv_rms;
    double sq = 0.0;
    #pragma unroll
    for (int j = 0; j < (n4 + 511) / 512; j++) {
        int i = tid + j * 512;
        if (i >= n4) continue;
        float4 v = hc_residual(i, use_pre, bx0, bx1, bx2, bx3, p0, p1, p2, p3);
        if (fixed_n) {
            residual[j] = v;
            weight[j] = nw4 ? __ldg(nw4 + i) : make_float4(1, 1, 1, 1);
        }
        if (cur_out) ((float4 *)(cur_out + (u64)t * n))[i] = v;
        sq += (double)v.x * (double)v.x + (double)v.y * (double)v.y
            + (double)v.z * (double)v.z + (double)v.w * (double)v.w;
    }
    sq = warp_sum_f64(sq);
    __shared__ double s_sq[16];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 16) ? s_sq[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) inv_rms = 1.0f / sqrtf((float)(v / (double)n) + eps);
    }
    __syncthreads();
    float inv = inv_rms;
    #pragma unroll
    for (int j = 0; j < (n4 + 511) / 512; j++) {
        int i = tid + j * 512;
        if (i >= n4) continue;
        float4 v = fixed_n ? residual[j]
                           : hc_residual(i, use_pre, bx0, bx1, bx2, bx3, p0, p1, p2, p3);
        float4 wv = fixed_n ? weight[j]
                            : (nw4 ? __ldg(nw4 + i) : make_float4(1, 1, 1, 1));
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        if (out_bf16) {
            uint2 pack;
            pack.x = (u32)f32_to_bf16(y.x) | ((u32)f32_to_bf16(y.y) << 16);
            pack.y = (u32)f32_to_bf16(y.z) | ((u32)f32_to_bf16(y.w) << 16);
            ((uint2 *)(out_bf16 + (u64)t * n))[i] = pack;
        }
        if (out_f32) ((float4 *)(out_f32 + (u64)t * n))[i] = y;
    }
}
#endif

FN void hc_norm_core(
    int K, int n, int hc, int use_pre,
    const float *in_x, const float *pre, const float *norm_w, float eps,
    u16 *out_bf16, float *out_f32, float *cur_out
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        const float *bx = in_x + (u64)t * (u64)(hc * n);
        float p0 = use_pre ? pre[t * 4 + 0] : 1.0f;
        float p1 = use_pre ? pre[t * 4 + 1] : 0.0f;
        float p2 = use_pre ? pre[t * 4 + 2] : 0.0f;
        float p3 = use_pre ? pre[t * 4 + 3] : 0.0f;
        double sq = 0.0;
        for (int i = 0; i < n; i++) {
            float v = use_pre ? (bx[i] * p0 + bx[n + i] * p1 + bx[2 * n + i] * p2 + bx[3 * n + i] * p3) : bx[i];
            if (cur_out) cur_out[(u64)t * n + i] = v;
            sq += (double)v * (double)v;
        }
        float inv = 1.0f / sqrtf((float)(sq / (double)n) + eps);
        for (int i = 0; i < n; i++) {
            float v = use_pre ? (bx[i] * p0 + bx[n + i] * p1 + bx[2 * n + i] * p2 + bx[3 * n + i] * p3) : bx[i];
            float y = v * inv * (norm_w ? norm_w[i] : 1.0f);
            if (out_bf16) out_bf16[(u64)t * n + i] = f32_to_bf16(y);
            if (out_f32) out_f32[(u64)t * n + i] = y;
        }
    }
#else
    if (n == 5120)
        hc_norm_device<5120>(K, n, hc, use_pre, in_x, pre, norm_w, eps, out_bf16, out_f32, cur_out);
    else
        hc_norm_device<0>(K, n, hc, use_pre, in_x, pre, norm_w, eps, out_bf16, out_f32, cur_out);
#endif
}

ENTRY hc_pre_norm_fm(
    int K, int n, int hc, int use_pre,
    const float *in_x, const float *pre, const float *norm_w, float eps,
    u16 *out_bf16, float *out_f32, float *cur_out
) {
    hc_norm_core(K, n, hc, use_pre, in_x, pre, norm_w, eps, out_bf16, out_f32, cur_out);
}

ENTRY hc_attn_finish_fm(
    int K, int n, int hc, int use_pre,
    const float *in_x, const float *pre, const float *norm_w, float eps,
    u16 *out_bf16, float *out_f32, float *cur_out,
    int splits, const float *base, const float *scale, float hc_eps, int iters,
    const float *dots, const double *squares, float *next_pre, float *post, float *comb
) {
#ifndef HOST
    if (blockIdx.y == 1) {
        if (threadIdx.x < 32)
            hc_finish_token(blockIdx.x, hc * n, splits, base, scale, eps, hc_eps, iters,
                            dots, squares, next_pre, post, comb, nullptr);
    } else {
        hc_norm_core(K, n, hc, use_pre, in_x, pre, norm_w, eps, out_bf16, out_f32, cur_out);
    }
#endif
}

ENTRY hc_post_fm(
    int K, int n, int y_is_bf16,
    const void *y, const float *post, const float *comb, float *streams
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
        float *st = streams + (u64)t * (u64)(4 * n);
        const float *pt = post + t * 4;
        const float *ct = comb + t * 16;
        for (int i = 0; i < n; i++) {
            float yv = y_is_bf16 ? bf16_to_f32(((const u16 *)y)[(u64)t * n + i])
                                 : ((const float *)y)[(u64)t * n + i];
            float x0 = st[i], x1 = st[n + i], x2 = st[2 * n + i], x3 = st[3 * n + i];
            for (int d = 0; d < 4; d++) {
                float v = yv * pt[d] + x0 * ct[d] + x1 * ct[4 + d] + x2 * ct[8 + d] + x3 * ct[12 + d];
                st[d * n + i] = v;
            }
        }
    }
#else
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float *st = streams + (u64)t * (u64)(4 * n);
    const float *pt = post + t * 4;
    const float *ct = comb + t * 16;
    float yv = y_is_bf16 ? bf16_to_f32(((const u16 *)y)[(u64)t * n + i])
                         : ((const float *)y)[(u64)t * n + i];
    float x0 = st[i], x1 = st[n + i], x2 = st[2 * n + i], x3 = st[3 * n + i];
    #pragma unroll
    for (int d = 0; d < 4; d++) {
        float v = fmaf(x3, ct[12 + d], fmaf(x2, ct[8 + d], fmaf(x1, ct[4 + d], fmaf(x0, ct[d], yv * pt[d]))));
        st[d * n + i] = v;
    }
#endif
}

// ======================================================================================
// 6. QR NORM (+ QUANT) AND KV NORM + ROPE + FP16 RING STORE (Step 4)
// ======================================================================================

FN void qr_kv_norm_core(
    int K, int rank, int head, int rot, s64 pos0, int ring_len,
    const float *qa, const float *qa_w,
    const float *kv, const float *kv_w,
    const float *rope_freqs, float mscale, float eps,
    u16 *qr_bf16, float *qr_f32,
    s8 *qr_q, float *qr_unit, int *qr_sum,
    u16 *raw_keys_fp16, float *kv_f32
) {
#ifdef HOST
    for (int t = 0; t < K; t++) {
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
                if (qr_f32) qr_f32[(u64)t * rank + i] = y;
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
        double sqk = 0.0;
        for (int i = 0; i < head; i++) sqk += (double)kv[(u64)t * head + i] * (double)kv[(u64)t * head + i];
        float invk = 1.0f / sqrtf((float)(sqk / (double)head) + eps);
        int slot = (int)((pos0 + t) % (s64)ring_len);
        u16 *dst = raw_keys_fp16 + (u64)slot * head;
        float *dst_f = kv_f32 ? (kv_f32 + (u64)t * head) : 0;
        int nope = head - rot;
        for (int i = 0; i < nope; i++) {
            float y = kv[(u64)t * head + i] * invk * kv_w[i];
            dst[i] = f32_to_fp16(y);
            if (dst_f) dst_f[i] = y;
        }
        float pf = (float)(pos0 + t);
        for (int p = 0; p < rot / 2; p++) {
            int i0 = nope + 2 * p;
            float x0 = kv[(u64)t * head + i0] * invk * kv_w[i0];
            float x1 = kv[(u64)t * head + i0 + 1] * invk * kv_w[i0 + 1];
            float ang = pf * rope_freqs[p];
            float c = cosf(ang) * mscale;
            float s = sinf(ang) * mscale;
            float y0 = x0 * c - x1 * s;
            float y1 = x0 * s + x1 * c;
            dst[i0] = f32_to_fp16(y0);
            dst[i0 + 1] = f32_to_fp16(y1);
            if (dst_f) { dst_f[i0] = y0; dst_f[i0 + 1] = y1; }
        }
    }
#else
    // Grid: (2, K, 1), Block: (256, 1, 1) — blockIdx.x==0 does qr, blockIdx.x==1 does kv.
    int which = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ double s_sq[8];

    if (which == 0) {
        const float *in = qa + (u64)t * rank;
        double sq = 0.0;
        for (int i = tid; i < rank; i += 256) sq += (double)in[i] * (double)in[i];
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
            float y = in[i] * inv * qa_w[i];
            u16 bh = f32_to_bf16(y);
            qr_bf16[(u64)t * rank + i] = bh;
            if (qr_f32) qr_f32[(u64)t * rank + i] = y;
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
        const float *in = kv + (u64)t * head;
        double sq = 0.0;
        for (int i = tid; i < head; i += 256) sq += (double)in[i] * (double)in[i];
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
        int slot = (int)((pos0 + t) % (s64)ring_len);
        u16 *dst = raw_keys_fp16 + (u64)slot * head;
        float *dst_f = kv_f32 ? (kv_f32 + (u64)t * head) : 0;
        int nope = head - rot;
        float pf = (float)(pos0 + t);
        for (int base_i = 0; base_i < head; base_i += 256) {
            int i = base_i + tid;
            float y = (i < head) ? (in[i] * inv * kv_w[i]) : 0.0f;
            float other = __shfl_xor_sync(0xffffffffu, y, 1);
            if (i < head) {
                if (i >= nope && rot > 0) {
                    int rp = (i - nope) >> 1;
                    float ang = pf * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = sinf(ang) * mscale;
                    y = ((i & 1) == 0) ? fmaf(-other, s, y * c) : fmaf(other, s, y * c);
                }
                dst[i] = f32_to_fp16(y);
                if (dst_f) dst_f[i] = y;
            }
        }
    }
#endif
}

ENTRY qr_kv_norm_rope_fm(
    int K, int rank, int head, int rot, s64 pos0, int ring_len,
    const float *qa, const float *qa_w,
    const float *kv, const float *kv_w,
    const float *rope_freqs, float mscale, float eps,
    u16 *qr_bf16, float *qr_f32,
    s8 *qr_q, float *qr_unit, int *qr_sum,
    u16 *raw_keys_fp16, float *kv_f32
) {
    qr_kv_norm_core(K, rank, head, rot, pos0, ring_len, qa, qa_w, kv, kv_w, rope_freqs, mscale, eps,
                    qr_bf16, qr_f32, qr_q, qr_unit, qr_sum, raw_keys_fp16, kv_f32);
}

ENTRY attn_norm_finish_fm(
    int K, int rank, int head, int rot, s64 pos0, int ring_len,
    const float *qa, const float *qa_w,
    const float *kv, const float *kv_w,
    const float *rope_freqs, float mscale, float eps,
    u16 *qr_bf16, float *qr_f32,
    s8 *qr_q, float *qr_unit, int *qr_sum,
    u16 *raw_keys_fp16, float *kv_f32,
    const float *base, const float *scale, float hc_eps, int iters, const float *dots,
    const double *squares, float *pre, float *post, float *comb
) {
#ifndef HOST
    if (blockIdx.x == 2) {
        if (threadIdx.x < 32)
            hc_finish_token(blockIdx.y, 20480, 32, base, scale, eps, hc_eps, iters,
                            dots, squares, pre, post, comb, nullptr);
        return;
    }
    qr_kv_norm_core(K, rank, head, rot, pos0, ring_len, qa, qa_w, kv, kv_w, rope_freqs, mscale, eps,
                    qr_bf16, qr_f32, qr_q, qr_unit, qr_sum, raw_keys_fp16, kv_f32);
#endif
}

// ======================================================================================
// 7. COMPRESSOR POOLING + NORM + YARN ROPE + RING UPDATE (Step 5)
// ======================================================================================

ENTRY compress_pool_norm_rope_fm(
    int n_blocks, int r, int head, int rot, s64 pos0, int b_first, int st_cap,
    const float *comp_kv_in,
    const float *comp_gate_in,
    const float *st_kv,
    const float *st_gate,
    const float *comp_norm,
    const float *rope_freqs, float mscale, float eps,
    u16 *lat_bf16, float *lat_f32,
    u16 *comp_table_fp16
) {
#ifdef HOST
    int lead = (r > 1) ? (int)(pos0 % (s64)r) : 0;
    int nope = head - rot;
    for (int b = 0; b < n_blocks; b++) {
        float pooled[512];
        double sq = 0.0;
        for (int i = 0; i < head; i++) {
            float val;
            if (r == 1) {
                val = comp_kv_in[(u64)b * head + i];
            } else {
                float kvs[8], gs[8];
                float mx = -1e30f;
                for (int s = 0; s < r; s++) {
                    int u = b * r + s;
                    if (u < lead) {
                        int slot = (int)((pos0 - lead + u) % st_cap);
                        kvs[s] = st_kv[(u64)slot * head + i];
                        gs[s] = st_gate[(u64)slot * head + i];
                    } else {
                        int idx = u - lead;
                        kvs[s] = comp_kv_in[(u64)idx * head + i];
                        gs[s] = comp_gate_in[(u64)idx * head + i];
                    }
                    if (gs[s] > mx) mx = gs[s];
                }
                float wsum = 0.0f;
                float ws[8];
                for (int s = 0; s < r; s++) { ws[s] = expf(gs[s] - mx); wsum += ws[s]; }
                double acc = 0.0;
                for (int s = 0; s < r; s++) acc += (double)kvs[s] * (double)(ws[s] / wsum);
                val = (float)acc;
            }
            pooled[i] = val;
            sq += (double)val * (double)val;
        }
        float inv = 1.0f / sqrtf((float)(sq / (double)head) + eps);
        u16 *dst = comp_table_fp16 + (u64)(b_first + b) * head;
        float pf = (float)((s64)(b_first + b) * (s64)r);
        for (int i = 0; i < head; i++) {
            float y = pooled[i] * inv * comp_norm[i];
            lat_bf16[(u64)b * head + i] = f32_to_bf16(y);
            if (lat_f32) lat_f32[(u64)b * head + i] = y;
            pooled[i] = y;
        }
        for (int i = 0; i < nope; i++) dst[i] = f32_to_fp16(pooled[i]);
        for (int p = 0; p < rot / 2; p++) {
            int i0 = nope + 2 * p;
            float x0 = pooled[i0], x1 = pooled[i0 + 1];
            float ang = pf * rope_freqs[p];
            float c = cosf(ang) * mscale;
            float s = sinf(ang) * mscale;
            dst[i0] = f32_to_fp16(x0 * c - x1 * s);
            dst[i0 + 1] = f32_to_fp16(x0 * s + x1 * c);
        }
    }
#else
    // Grid: (n_blocks, 1, 1), Block: (256, 1, 1) — handles head <= 512.
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int lead = (r > 1) ? (int)(pos0 % (s64)r) : 0;

    __shared__ float s_pool[512];
    __shared__ double s_sq[8];

    double sq = 0.0;
    for (int i = tid; i < head; i += 256) {
        float val;
        if (r == 1) {
            val = comp_kv_in[(u64)b * head + i];
        } else {
            float kvs[8], gs[8];
            float mx = -1e30f;
            for (int s = 0; s < r; s++) {
                int u = b * r + s;
                if (u < lead) {
                    int slot = (int)((pos0 - lead + u) % st_cap);
                    kvs[s] = st_kv[(u64)slot * head + i];
                    gs[s] = st_gate[(u64)slot * head + i];
                } else {
                    int idx = u - lead;
                    kvs[s] = comp_kv_in[(u64)idx * head + i];
                    gs[s] = comp_gate_in[(u64)idx * head + i];
                }
                if (gs[s] > mx) mx = gs[s];
            }
            float wsum = 0.0f;
            float ws[8];
            for (int s = 0; s < r; s++) { ws[s] = expf(gs[s] - mx); wsum += ws[s]; }
            double acc = 0.0;
            for (int s = 0; s < r; s++) acc += (double)kvs[s] * (double)(ws[s] / wsum);
            val = (float)acc;
        }
        s_pool[i] = val;
        sq += (double)val * (double)val;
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
    u16 *dst = comp_table_fp16 + (u64)(b_first + b) * head;
    int nope = head - rot;
    float pf = (float)((s64)(b_first + b) * (s64)r);
    for (int base_i = 0; base_i < head; base_i += 256) {
        int i = base_i + tid;
        float y = (i < head) ? (s_pool[i] * inv * comp_norm[i]) : 0.0f;
        float other = __shfl_xor_sync(0xffffffffu, y, 1);
        if (i < head) {
            lat_bf16[(u64)b * head + i] = f32_to_bf16(y);
            if (lat_f32) lat_f32[(u64)b * head + i] = y;
            float yr = y;
            if (i >= nope && rot > 0) {
                int rp = (i - nope) >> 1;
                float ang = pf * rope_freqs[rp];
                float c = cosf(ang) * mscale;
                float s = sinf(ang) * mscale;
                yr = ((i & 1) == 0) ? fmaf(-other, s, y * c) : fmaf(other, s, y * c);
            }
            dst[i] = f32_to_fp16(yr);
        }
    }
#endif
}

ENTRY compress_ring_update_fm(
    int K, int head, s64 pos0, int st_cap,
    const float *comp_kv_in, const float *comp_gate_in,
    float *st_kv, float *st_gate
) {
    int n_write = K < st_cap ? K : st_cap;
    int start_k = K - n_write;
#ifdef HOST
    for (int j = 0; j < n_write; j++) {
        int src_t = start_k + j;
        int slot = (int)((pos0 + (s64)src_t) % (s64)st_cap);
        for (int i = 0; i < head; i++) {
            st_kv[(u64)slot * head + i] = comp_kv_in[(u64)src_t * head + i];
            if (comp_gate_in && st_gate) st_gate[(u64)slot * head + i] = comp_gate_in[(u64)src_t * head + i];
        }
    }
#else
    int j = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_write || i >= head) return;
    int src_t = start_k + j;
    int slot = (int)((pos0 + (s64)src_t) % (s64)st_cap);
    st_kv[(u64)slot * head + i] = comp_kv_in[(u64)src_t * head + i];
    if (comp_gate_in && st_gate) st_gate[(u64)slot * head + i] = comp_gate_in[(u64)src_t * head + i];
#endif
}

ENTRY idx_k_norm_rope_store_fm(
    int n_blocks, int r, int idx_head, int rot, int b_first,
    const float *ik, const float *idx_k_norm,
    const float *rope_freqs, float mscale, float eps,
    u16 *index_table_fp16
) {
#ifdef HOST
    int nope = idx_head - rot;
    for (int b = 0; b < n_blocks; b++) {
        const float *in = ik + (u64)b * idx_head;
        double sq = 0.0;
        for (int i = 0; i < idx_head; i++) sq += (double)in[i] * (double)in[i];
        float inv = 1.0f / sqrtf((float)(sq / (double)idx_head) + eps);
        float tmp[256];
        for (int i = 0; i < idx_head; i++) tmp[i] = in[i] * inv * idx_k_norm[i];
        u16 *dst = index_table_fp16 + (u64)(b_first + b) * idx_head;
        for (int i = 0; i < nope; i++) dst[i] = f32_to_fp16(tmp[i]);
        float pf = (float)((s64)(b_first + b) * (s64)r);
        for (int p = 0; p < rot / 2; p++) {
            int i0 = nope + 2 * p;
            float x0 = tmp[i0], x1 = tmp[i0 + 1];
            float ang = pf * rope_freqs[p];
            float c = cosf(ang) * mscale;
            float s = sinf(ang) * mscale;
            dst[i0] = f32_to_fp16(x0 * c - x1 * s);
            dst[i0 + 1] = f32_to_fp16(x0 * s + x1 * c);
        }
    }
#else
    // Grid: (n_blocks, 1, 1), Block: (128, 1, 1) — handles idx_head <= 128.
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float *in = ik + (u64)b * idx_head;
    double sq = 0.0;
    if (tid < idx_head) sq = (double)in[tid] * (double)in[tid];
    sq = warp_sum_f64(sq);
    __shared__ double s_sq[4];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 4) ? s_sq[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) s_sq[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sqrtf((float)(s_sq[0] / (double)idx_head) + eps);
    float y = (tid < idx_head) ? (in[tid] * inv * idx_k_norm[tid]) : 0.0f;
    float other = __shfl_xor_sync(0xffffffffu, y, 1);
    if (tid < idx_head) {
        int nope = idx_head - rot;
        if (tid >= nope && rot > 0) {
            float pf = (float)((s64)(b_first + b) * (s64)r);
            int rp = (tid - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = sinf(ang) * mscale;
            y = ((tid & 1) == 0) ? fmaf(-other, s, y * c) : fmaf(other, s, y * c);
        }
        index_table_fp16[(u64)(b_first + b) * idx_head + tid] = f32_to_fp16(y);
    }
#endif
}

// ======================================================================================
// 8. FUSED ATTENTION (Window + Compressed sel < nv + Sink + Undo-RoPE + Optional Quant)
// ======================================================================================

ENTRY attention_fm(
    int K, int heads, int head, s64 pos0, int window, int ring_len,
    int ratio, int seen_total,
    const float *q,
    const u16 *raw_keys_fp16,
    const u16 *comp_keys_fp16,
    const int *sel_i32,
    int top_k,
    const float *sinks,
    const float *rope_freqs, float mscale, int rot,
    u16 *out_bf16, float *out_f32,
    s8 *out_q, float *out_unit, int *out_sum
) {
    float scale = 1.0f / sqrtf((float)head);
#ifdef HOST
    for (int t = 0; t < K; t++) {
        s64 p = pos0 + t;
        int nk = (int)((p + 1 < (s64)window) ? (p + 1) : (s64)window);
        int nv = (ratio > 0) ? (int)((p + 1) / (s64)ratio) : 0;
        int m_comp = (ratio > 0 && seen_total > 0 && comp_keys_fp16 && sel_i32)
            ? (top_k < seen_total ? top_k : seen_total) : 0;
        for (int h = 0; h < heads; h++) {
            const float *qh = q + ((u64)t * heads + h) * head;
            float top = float_of(0xff800000u);
            float total = 0.0f;
            float acc[512];
            for (int d = 0; d < head; d++) acc[d] = 0.0f;
            // Window keys
            for (int i = 0; i < nk; i++) {
                int slot = (int)((p + 1 - nk + i) % (s64)ring_len);
                const u16 *kr = raw_keys_fp16 + (u64)slot * head;
                float dot = 0.0f;
                for (int d = 0; d < head; d++) dot = fmaf(qh[d], fp16_to_f32(kr[d]), dot);
                float s = dot * scale;
                float ms = 1.0f, vs = 1.0f;
                if (s > top) { ms = expf(top - s); top = s; for (int d = 0; d < head; d++) acc[d] *= ms; }
                else { vs = expf(s - top); }
                for (int d = 0; d < head; d++) acc[d] = fmaf(fp16_to_f32(kr[d]), vs, acc[d]);
                total = total * ms + vs;
            }
            // Compressed keys (only row >= 0 && row < nv)
            for (int i = 0; i < m_comp; i++) {
                int row = sel_i32[(u64)t * top_k + i];
                if (row < 0 || row >= nv) continue;
                const u16 *kr = comp_keys_fp16 + (u64)row * head;
                float dot = 0.0f;
                for (int d = 0; d < head; d++) dot = fmaf(qh[d], fp16_to_f32(kr[d]), dot);
                float s = dot * scale;
                float ms = 1.0f, vs = 1.0f;
                if (s > top) { ms = expf(top - s); top = s; for (int d = 0; d < head; d++) acc[d] *= ms; }
                else { vs = expf(s - top); }
                for (int d = 0; d < head; d++) acc[d] = fmaf(fp16_to_f32(kr[d]), vs, acc[d]);
                total = total * ms + vs;
            }
            if (sinks) {
                float sink = sinks[h];
                float ms = 1.0f, vs = 1.0f;
                if (sink > top) { ms = expf(top - sink); top = sink; for (int d = 0; d < head; d++) acc[d] *= ms; }
                else { vs = expf(sink - top); }
                total = total * ms + vs;
            }
            float inv = total == 0.0f ? 0.0f : (1.0f / total);
            for (int d = 0; d < head; d++) acc[d] *= inv;
            if (rot > 0 && rope_freqs) {
                int nope = head - rot;
                float pf = (float)p;
                for (int rp = 0; rp < rot / 2; rp++) {
                    int i0 = nope + 2 * rp;
                    float x0 = acc[i0], x1 = acc[i0 + 1];
                    float ang = pf * rope_freqs[rp];
                    float c = cosf(ang) * mscale;
                    float s = -sinf(ang) * mscale;
                    acc[i0] = x0 * c - x1 * s;
                    acc[i0 + 1] = x0 * s + x1 * c;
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
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    s64 p = pos0 + t;
    int nk = (int)((p + 1 < (s64)window) ? (p + 1) : (s64)window);
    int nv = (ratio > 0) ? (int)((p + 1) / (s64)ratio) : 0;
    int m_comp = (ratio > 0 && seen_total > 0 && comp_keys_fp16 && sel_i32)
        ? (top_k < seen_total ? top_k : seen_total) : 0;
    int total_k = nk + m_comp;
    const float *qh = q + ((u64)t * heads + h) * head;

    float acc0 = 0.0f, acc1 = 0.0f;
    int two = (head > 256);

    if (head == 512) {
        const float4 *q4 = (const float4 *)qh;
        float4 qa0 = q4[lane * 2 + 0];
        float4 qa1 = q4[lane * 2 + 1];
        float4 qb0 = q4[64 + lane * 2 + 0];
        float4 qb1 = q4[64 + lane * 2 + 1];

        float top = float_of(0xff800000u);
        float tot = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

        for (int idx = warp; idx < total_k; idx += 8) {
            const u16 *kr;
            if (idx < nk) {
                int slot = (int)((p + 1 - nk + idx) % (s64)ring_len);
                kr = raw_keys_fp16 + (u64)slot * 512u;
            } else {
                int row = sel_i32[(u64)t * top_k + (idx - nk)];
                if (row < 0 || row >= nv) continue;
                kr = comp_keys_fp16 + (u64)row * 512u;
            }
            const uint4 *k4 = (const uint4 *)kr;
            uint4 k0 = __ldg(k4 + lane);
            uint4 k1 = __ldg(k4 + 32 + lane);
            float v0 = fp16_to_f32((u16)(k0.x & 0xffffu)), v1 = fp16_to_f32((u16)(k0.x >> 16));
            float v2 = fp16_to_f32((u16)(k0.y & 0xffffu)), v3 = fp16_to_f32((u16)(k0.y >> 16));
            float v4 = fp16_to_f32((u16)(k0.z & 0xffffu)), v5 = fp16_to_f32((u16)(k0.z >> 16));
            float v6 = fp16_to_f32((u16)(k0.w & 0xffffu)), v7 = fp16_to_f32((u16)(k0.w >> 16));
            float u0 = fp16_to_f32((u16)(k1.x & 0xffffu)), u1 = fp16_to_f32((u16)(k1.x >> 16));
            float u2 = fp16_to_f32((u16)(k1.y & 0xffffu)), u3 = fp16_to_f32((u16)(k1.y >> 16));
            float u4 = fp16_to_f32((u16)(k1.z & 0xffffu)), u5 = fp16_to_f32((u16)(k1.z >> 16));
            float u6 = fp16_to_f32((u16)(k1.w & 0xffffu)), u7 = fp16_to_f32((u16)(k1.w >> 16));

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
        __shared__ float s_dot[8];
        __shared__ float s_sc;
        for (int idx = 0; idx < total_k; idx++) {
            const u16 *kr = 0;
            if (idx < nk) {
                int slot = (int)((p + 1 - nk + idx) % (s64)ring_len);
                kr = raw_keys_fp16 + (u64)slot * head;
            } else {
                int row = sel_i32[(u64)t * top_k + (idx - nk)];
                if (row < 0 || row >= nv) continue;
                kr = comp_keys_fp16 + (u64)row * head;
            }
            float v0 = (tid < head) ? fp16_to_f32(__ldg(kr + tid)) : 0.0f;
            float v1 = (two && (tid + 256) < head) ? fp16_to_f32(__ldg(kr + tid + 256)) : 0.0f;
            float pd = warp_sum_f32(fmaf(v0, q0, v1 * q1));
            if (lane == 0) s_dot[warp] = pd;
            __syncthreads();
            if (tid == 0) {
                float s = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
                s_sc = s * scale;
            }
            __syncthreads();
            float s = s_sc;
            float ms = 1.0f, vs = 1.0f;
            if (s > top) { ms = expf(top - s); top = s; acc0 *= ms; acc1 *= ms; }
            else { vs = expf(s - top); }
            acc0 = fmaf(v0, vs, acc0);
            acc1 = fmaf(v1, vs, acc1);
            total = fmaf(total, ms, vs);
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

    // Undo RoPE unconditionally calling __shfl_xor_sync across full warp mask!
    if (rot > 0 && rope_freqs) {
        int nope = head - rot;
        float pf = (float)p;
        float other0 = __shfl_xor_sync(0xffffffffu, acc0, 1);
        float other1 = __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (tid < head && tid >= nope) {
            int rp = (tid - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc0 = ((tid & 1) == 0) ? fmaf(-other0, s, acc0 * c) : fmaf(other0, s, acc0 * c);
        }
        if (two && (tid + 256) < head && (tid + 256) >= nope) {
            int rp = (tid + 256 - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc1 = (((tid + 256) & 1) == 0) ? fmaf(-other1, s, acc1 * c) : fmaf(other1, s, acc1 * c);
        }
    }

    u64 base_o = ((u64)t * heads + h) * head;
    u16 bh0 = (tid < head) ? f32_to_bf16(acc0) : 0u;
    if (tid < head) {
        if (out_bf16) out_bf16[base_o + tid] = bh0;
        if (out_f32) out_f32[base_o + tid] = acc0;
    }
    if (out_q) {
        // Compute warp quant unconditionally for active warps (head is a multiple of 32).
        float qin = (tid < head) ? bf16_to_f32(bh0) : 0.0f;
        float mx = warp_max_f32(fabsf(qin));
        float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
        s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
        int sum = warp_sum_i32((int)qv);
        if (tid < head) {
            out_q[base_o + tid] = qv;
            if (lane == 0) {
                u64 bidx = ((u64)t * heads + h) * (head / 32) + warp;
                out_unit[bidx] = mx * (1.0f / 127.0f);
                if (out_sum) out_sum[bidx] = -sum;
            }
        }
    }
    if (two) {
        u16 bh1 = ((tid + 256) < head) ? f32_to_bf16(acc1) : 0u;
        if ((tid + 256) < head) {
            if (out_bf16) out_bf16[base_o + tid + 256] = bh1;
            if (out_f32) out_f32[base_o + tid + 256] = acc1;
        }
        if (out_q) {
            float qin = ((tid + 256) < head) ? bf16_to_f32(bh1) : 0.0f;
            float mx = warp_max_f32(fabsf(qin));
            float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
            s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
            int sum = warp_sum_i32((int)qv);
            if ((tid + 256) < head) {
                out_q[base_o + tid + 256] = qv;
                if (lane == 0) {
                    u64 bidx = ((u64)t * heads + h) * (head / 32) + 8 + warp;
                    out_unit[bidx] = mx * (1.0f / 127.0f);
                    if (out_sum) out_sum[bidx] = -sum;
                }
            }
        }
    }
#endif
}

ENTRY attention_fm_split_p1(
    int K, int heads, int splits, s64 pos0, int window, int ring_len,
    int ratio, int seen_total,
    const float *q,
    const u16 *raw_keys_fp16,
    const u16 *comp_keys_fp16,
    const int *sel_i32,
    int top_k,
    float *part_top,
    float *part_tot,
    float *part_acc
) {
#ifdef HOST
    (void)K; (void)heads; (void)splits; (void)pos0; (void)window; (void)ring_len;
    (void)ratio; (void)seen_total; (void)q; (void)raw_keys_fp16; (void)comp_keys_fp16;
    (void)sel_i32; (void)top_k; (void)part_top; (void)part_tot; (void)part_acc;
#else
    // Grid: (heads, splits, K), Block: (128, 1, 1) = 4 warps. head == 512.
    const float scale = 1.0f / sqrtf(512.0f);
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int t = blockIdx.z;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    s64 p = pos0 + t;
    int nk = (int)((p + 1 < (s64)window) ? (p + 1) : (s64)window);
    int nv = (ratio > 0) ? (int)((p + 1) / (s64)ratio) : 0;
    int m_comp = (ratio > 0 && seen_total > 0 && comp_keys_fp16 && sel_i32)
        ? (top_k < seen_total ? top_k : seen_total) : 0;
    int total_k = nk + m_comp;

    const float4 *q4 = (const float4 *)(q + ((u64)t * heads + h) * 512u);
    float4 qa0 = q4[lane * 2 + 0];
    float4 qa1 = q4[lane * 2 + 1];
    float4 qb0 = q4[64 + lane * 2 + 0];
    float4 qb1 = q4[64 + lane * 2 + 1];

    float top = float_of(0xff800000u);
    float tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

    int stride = splits * 4;
    for (int idx = sp * 4 + warp; idx < total_k; idx += stride) {
        const u16 *kr;
        if (idx < nk) {
            int slot = (int)((p + 1 - nk + idx) % (s64)ring_len);
            kr = raw_keys_fp16 + (u64)slot * 512u;
        } else {
            int row = sel_i32[(u64)t * top_k + (idx - nk)];
            if (row < 0 || row >= nv) continue;
            kr = comp_keys_fp16 + (u64)row * 512u;
        }
        const uint4 *k4 = (const uint4 *)kr;
        uint4 k0 = __ldg(k4 + lane);
        uint4 k1 = __ldg(k4 + 32 + lane);
        float v0 = fp16_to_f32((u16)(k0.x & 0xffffu)), v1 = fp16_to_f32((u16)(k0.x >> 16));
        float v2 = fp16_to_f32((u16)(k0.y & 0xffffu)), v3 = fp16_to_f32((u16)(k0.y >> 16));
        float v4 = fp16_to_f32((u16)(k0.z & 0xffffu)), v5 = fp16_to_f32((u16)(k0.z >> 16));
        float v6 = fp16_to_f32((u16)(k0.w & 0xffffu)), v7 = fp16_to_f32((u16)(k0.w >> 16));
        float u0 = fp16_to_f32((u16)(k1.x & 0xffffu)), u1 = fp16_to_f32((u16)(k1.x >> 16));
        float u2 = fp16_to_f32((u16)(k1.y & 0xffffu)), u3 = fp16_to_f32((u16)(k1.y >> 16));
        float u4 = fp16_to_f32((u16)(k1.z & 0xffffu)), u5 = fp16_to_f32((u16)(k1.z >> 16));
        float u6 = fp16_to_f32((u16)(k1.w & 0xffffu)), u7 = fp16_to_f32((u16)(k1.w >> 16));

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

    __shared__ float s_top[4];
    __shared__ float s_tot[4];
    __shared__ float s_acc[4][512];
    if (lane == 0) { s_top[warp] = top; s_tot[warp] = tot; }
    int dlo = lane * 8;
    s_acc[warp][dlo + 0] = a0; s_acc[warp][dlo + 1] = a1; s_acc[warp][dlo + 2] = a2; s_acc[warp][dlo + 3] = a3;
    s_acc[warp][dlo + 4] = a4; s_acc[warp][dlo + 5] = a5; s_acc[warp][dlo + 6] = a6; s_acc[warp][dlo + 7] = a7;
    int dhi = 256 + dlo;
    s_acc[warp][dhi + 0] = b0; s_acc[warp][dhi + 1] = b1; s_acc[warp][dhi + 2] = b2; s_acc[warp][dhi + 3] = b3;
    s_acc[warp][dhi + 4] = b4; s_acc[warp][dhi + 5] = b5; s_acc[warp][dhi + 6] = b6; s_acc[warp][dhi + 7] = b7;
    __syncthreads();

    float g_top = float_of(0xff800000u);
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        if (s_tot[w] > 0.0f && s_top[w] > g_top) g_top = s_top[w];
    }
    float w0 = (s_tot[0] > 0.0f) ? expf(s_top[0] - g_top) : 0.0f;
    float w1 = (s_tot[1] > 0.0f) ? expf(s_top[1] - g_top) : 0.0f;
    float w2 = (s_tot[2] > 0.0f) ? expf(s_top[2] - g_top) : 0.0f;
    float w3 = (s_tot[3] > 0.0f) ? expf(s_top[3] - g_top) : 0.0f;
    u64 p_idx = ((u64)t * heads + h) * (u64)splits + (u64)sp;
    if (tid == 0) {
        part_top[p_idx] = g_top;
        part_tot[p_idx] = s_tot[0] * w0 + s_tot[1] * w1 + s_tot[2] * w2 + s_tot[3] * w3;
    }
    float *pa = part_acc + p_idx * 512u;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = tid + c * 128;
        pa[d] = fmaf(s_acc[0][d], w0, fmaf(s_acc[1][d], w1, fmaf(s_acc[2][d], w2, s_acc[3][d] * w3)));
    }
#endif
}

// MLA Shared-KV Tensor Core Split-KV Attention Phase 1 (16 heads share 1 KV gather in smem!).
// Uses verified mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for both QK^T and PV.
// Output feeds directly into attention_fm_split_p2!
ENTRY attention_fm_mla_tc_p1(
    int K, int heads, int splits, s64 pos0, int window, int ring_len,
    int ratio, int seen_total,
    const float *q,
    const u16 *raw_keys_fp16,
    const u16 *comp_keys_fp16,
    const int *sel_i32,
    int top_k,
    float *part_top,
    float *part_tot,
    float *part_acc
) {
#ifdef HOST
    (void)K; (void)heads; (void)splits; (void)pos0; (void)window; (void)ring_len;
    (void)ratio; (void)seen_total; (void)q; (void)raw_keys_fp16; (void)comp_keys_fp16;
    (void)sel_i32; (void)top_k; (void)part_top; (void)part_tot; (void)part_acc;
#else
    // Grid: (heads / 16, splits, K), Block: (256, 1, 1) = 8 warps. head == 512.
    // 8 warps x 64 dims each halves per-thread output accumulators (32 floats vs 64 -> 2x SM occupancy!).
    const float scale = 1.0f / sqrtf(512.0f);
    const int hg = blockIdx.x;
    const int h0 = hg * 16;
    const int sp = blockIdx.y;
    const int t = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tgrp = lane & 3;
    const int mat = lane >> 3;
    const int m_row = ((mat & 1) << 3) + (lane & 7);
    const int m_col = (mat & 2) << 2;

    s64 p = pos0 + t;
    int nk = (int)((p + 1 < (s64)window) ? (p + 1) : (s64)window);
    int nv = (ratio > 0) ? (int)((p + 1) / (s64)ratio) : 0;
    int m_comp = (ratio > 0 && seen_total > 0 && comp_keys_fp16 && sel_i32)
        ? (top_k < seen_total ? top_k : seen_total) : 0;
    int total_k = nk + m_comp;

    int keys_per_split = (total_k + splits - 1) / splits;
    int k_begin = sp * keys_per_split;
    int k_end = k_begin + keys_per_split;
    if (k_end > total_k) k_end = total_k;

    if (k_begin >= k_end) {
        if (tid < 16) {
            u64 p_idx = ((u64)t * heads + (u64)(h0 + tid)) * (u64)splits + (u64)sp;
            part_top[p_idx] = float_of(0xff800000u);
            part_tot[p_idx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) u16 s_Q[16][520];
    __shared__ __align__(16) u16 s_KV[16][520];
    __shared__ float s_S[4][16][16];
    __shared__ __align__(16) u16 s_P[16][24];
    __shared__ float s_top[16];
    __shared__ float s_tot[16];
    __shared__ float s_rescale[16];
    __shared__ const u16 *s_kptr[16];
    __shared__ int s_valid[16];

    // Load 16 query heads [16, 512] FP32 -> FP16 into s_Q[16][520] (8 float4s/thread)
    for (int idx = tid; idx < 16 * 128; idx += 256) {
        int lh = idx >> 7;
        int d4 = (idx & 127) << 2;
        float4 qv = ((const float4 *)(q + ((u64)t * heads + (u64)(h0 + lh)) * 512u))[idx & 127];
        u32 p0 = fm_pack_f16x2(qv.x, qv.y);
        u32 p1 = fm_pack_f16x2(qv.z, qv.w);
        *(uint2 *)(&s_Q[lh][d4]) = make_uint2(p0, p1);
    }
    if (tid < 16) {
        s_top[tid] = float_of(0xff800000u);
        s_tot[tid] = 0.0f;
    }

    // Per-warp output accumulators: 16 heads x 64 dims = 8 m16n8k16 tiles (32 floats/thread!)
    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f;
    }
    __syncthreads();

    const int nw = warp & 1;
    const int dw = warp >> 1;
    const int ld_row = lane & 7;
    const int ld_col = (lane & 8) ? 8 : 0;
    const int d_base = warp * 64;

    for (int kb = k_begin; kb < k_end; kb += 16) {
        if (tid < 16) {
            int idx = kb + tid;
            int ok = 0;
            const u16 *kr = 0;
            if (idx < k_end) {
                if (idx < nk) {
                    int slot = (int)((p + 1 - nk + idx) % (s64)ring_len);
                    kr = raw_keys_fp16 + (u64)slot * 512u;
                    ok = 1;
                } else {
                    int row = sel_i32[(u64)t * top_k + (idx - nk)];
                    if (row >= 0 && row < nv) {
                        kr = comp_keys_fp16 + (u64)row * 512u;
                        ok = 1;
                    }
                }
            }
            s_valid[tid] = ok;
            s_kptr[tid] = kr;
        }
        __syncthreads();

        // Cooperative gather of 16 KV rows (4 uint4s/thread, shared by all 16 heads!)
        for (int i = tid; i < 16 * 64; i += 256) {
            int lk = i >> 6;
            int c8 = (i & 63) << 3;
            uint4 kv = s_valid[lk] ? __ldg((const uint4 *)(s_kptr[lk]) + (i & 63)) : make_uint4(0, 0, 0, 0);
            *(uint4 *)(&s_KV[lk][c8]) = kv;
        }
        __syncthreads();

        // QK^T via Tensor Core m16n8k16: 8 warps = 2 key-halves x 4 dim-quarters (8 MMAs/warp!)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int d_off = dw * 128;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int d = d_off + ks * 16;
            u32 a0, a1, a2, a3, b0, b1;
            fm_ldmatrix_x4(a0, a1, a2, a3, fm_smem_u32(&s_Q[m_row][d + m_col]));
            fm_ldmatrix_x2(b0, b1, fm_smem_u32(&s_KV[nw * 8 + ld_row][d + ld_col]));
            fm_mma_m16n8k16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, s0, s1, s2, s3);
        }
        s_S[dw][grp][nw * 8 + 2 * tgrp + 0] = s0;
        s_S[dw][grp][nw * 8 + 2 * tgrp + 1] = s1;
        s_S[dw][grp + 8][nw * 8 + 2 * tgrp + 0] = s2;
        s_S[dw][grp + 8][nw * 8 + 2 * tgrp + 1] = s3;
        __syncthreads();

        // Online softmax over the 16 keys (16 threads in parallel, 1 head/thread)
        if (tid < 16) {
            int lh = tid;
            float old_top = s_top[lh];
            float old_tot = s_tot[lh];
            float nt = old_top;
            float sc[16];
            int any_v = 0;
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                if (s_valid[j]) {
                    float v = ((s_S[0][lh][j] + s_S[1][lh][j]) + (s_S[2][lh][j] + s_S[3][lh][j])) * scale;
                    sc[j] = v;
                    if (v > nt) nt = v;
                    any_v = 1;
                } else {
                    sc[j] = 0.0f;
                }
            }
            if (any_v) {
                float ms = (old_tot > 0.0f) ? expf(old_top - nt) : 0.0f;
                float add_tot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; j++) {
                    float pv = s_valid[j] ? expf(sc[j] - nt) : 0.0f;
                    s_P[lh][j] = f32_to_fp16(pv);
                    add_tot += pv;
                }
                s_top[lh] = nt;
                s_tot[lh] = fmaf(old_tot, ms, add_tot);
                s_rescale[lh] = ms;
            } else {
                #pragma unroll
                for (int j = 0; j < 16; j++) s_P[lh][j] = 0;
                s_rescale[lh] = 1.0f;
            }
        }
        __syncthreads();

        // Rescale O and accumulate PV via Tensor Core m16n8k16: 8 MMAs/warp!
        float r_lo = s_rescale[grp];
        float r_hi = s_rescale[grp + 8];
        u32 p0, p1, p2, p3;
        fm_ldmatrix_x4(p0, p1, p2, p3, fm_smem_u32(&s_P[m_row][m_col]));
        int kv_row = lane & 15;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            o0[j] *= r_lo; o1[j] *= r_lo;
            o2[j] *= r_hi; o3[j] *= r_hi;
            u32 b0, b1;
            fm_ldmatrix_x2_trans(b0, b1, fm_smem_u32(&s_KV[kv_row][d_base + j * 8]));
            fm_mma_m16n8k16(o0[j], o1[j], o2[j], o3[j], p0, p1, p2, p3, b0, b1, o0[j], o1[j], o2[j], o3[j]);
        }
        __syncthreads();
    }

    if (tid < 16) {
        u64 p_idx = ((u64)t * heads + (u64)(h0 + tid)) * (u64)splits + (u64)sp;
        part_top[p_idx] = s_top[tid];
        part_tot[p_idx] = s_tot[tid];
    }
    u64 p_lo = ((u64)t * heads + (u64)(h0 + grp)) * (u64)splits + (u64)sp;
    u64 p_hi = ((u64)t * heads + (u64)(h0 + grp + 8)) * (u64)splits + (u64)sp;
    float *pa_lo = part_acc + p_lo * 512u + d_base;
    float *pa_hi = part_acc + p_hi * 512u + d_base;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        pa_lo[j * 8 + 2 * tgrp + 0] = o0[j];
        pa_lo[j * 8 + 2 * tgrp + 1] = o1[j];
        pa_hi[j * 8 + 2 * tgrp + 0] = o2[j];
        pa_hi[j * 8 + 2 * tgrp + 1] = o3[j];
    }
#endif
}

ENTRY attention_fm_split_p2(
    int K, int heads, int splits, s64 pos0,
    const float *part_top, const float *part_tot, const float *part_acc,
    const float *sinks, const float *rope_freqs, float mscale, int rot,
    u16 *out_bf16, float *out_f32,
    s8 *out_q, float *out_unit, int *out_sum
) {
#ifdef HOST
    (void)K; (void)heads; (void)splits; (void)pos0; (void)part_top; (void)part_tot; (void)part_acc;
    (void)sinks; (void)rope_freqs; (void)mscale; (void)rot;
    (void)out_bf16; (void)out_f32; (void)out_q; (void)out_unit; (void)out_sum;
#else
    // Grid: (heads, K, 1), Block: (256, 1, 1). head == 512.
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    s64 p = pos0 + t;
    u64 base_sp = ((u64)t * heads + h) * (u64)splits;

    float g_top = sinks ? sinks[h] : float_of(0xff800000u);
    for (int sp = 0; sp < splits; sp++) {
        float stot = part_tot[base_sp + sp];
        float stop = part_top[base_sp + sp];
        if (stot > 0.0f && stop > g_top) g_top = stop;
    }
    float g_tot = sinks ? expf(sinks[h] - g_top) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sp = 0; sp < splits; sp++) {
        float stot = part_tot[base_sp + sp];
        if (stot > 0.0f) {
            float wt = expf(part_top[base_sp + sp] - g_top);
            g_tot = fmaf(stot, wt, g_tot);
            const float *pa = part_acc + (base_sp + sp) * 512u;
            acc0 = fmaf(pa[tid], wt, acc0);
            acc1 = fmaf(pa[tid + 256], wt, acc1);
        }
    }
    float inv = g_tot == 0.0f ? 0.0f : (1.0f / g_tot);
    acc0 *= inv;
    acc1 *= inv;

    if (rot > 0 && rope_freqs) {
        int nope = 512 - rot;
        float pf = (float)p;
        float other0 = __shfl_xor_sync(0xffffffffu, acc0, 1);
        float other1 = __shfl_xor_sync(0xffffffffu, acc1, 1);
        if (tid >= nope) {
            int rp = (tid - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc0 = ((tid & 1) == 0) ? fmaf(-other0, s, acc0 * c) : fmaf(other0, s, acc0 * c);
        }
        if ((tid + 256) >= nope) {
            int rp = (tid + 256 - nope) >> 1;
            float ang = pf * rope_freqs[rp];
            float c = cosf(ang) * mscale;
            float s = -sinf(ang) * mscale;
            acc1 = (((tid + 256) & 1) == 0) ? fmaf(-other1, s, acc1 * c) : fmaf(other1, s, acc1 * c);
        }
    }

    u64 base_o = ((u64)t * heads + h) * 512u;
    u16 bh0 = f32_to_bf16(acc0);
    if (out_bf16) out_bf16[base_o + tid] = bh0;
    if (out_f32) out_f32[base_o + tid] = acc0;
    if (out_q) {
        float qin = bf16_to_f32(bh0);
        float mx = warp_max_f32(fabsf(qin));
        float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
        s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
        int sum = warp_sum_i32((int)qv);
        out_q[base_o + tid] = qv;
        if (lane == 0) {
            u64 bidx = ((u64)t * heads + h) * 16u + warp;
            out_unit[bidx] = mx * (1.0f / 127.0f);
            if (out_sum) out_sum[bidx] = -sum;
        }
    }
    u16 bh1 = f32_to_bf16(acc1);
    if (out_bf16) out_bf16[base_o + tid + 256] = bh1;
    if (out_f32) out_f32[base_o + tid + 256] = acc1;
    if (out_q) {
        float qin = bf16_to_f32(bh1);
        float mx = warp_max_f32(fabsf(qin));
        float up = mx < 1e-30f ? 0.0f : 127.0f / mx;
        s8 qv = (s8)(bits_of(qin * up + 12582912.0f) & 255u);
        int sum = warp_sum_i32((int)qv);
        out_q[base_o + tid + 256] = qv;
        if (lane == 0) {
            u64 bidx = ((u64)t * heads + h) * 16u + 8 + warp;
            out_unit[bidx] = mx * (1.0f / 127.0f);
            if (out_sum) out_sum[bidx] = -sum;
        }
    }
#endif
}

// ======================================================================================
// 9. ROUTER GEMV (F32 or BF16 gate_inp) + TOP-6 + SCALED BF16 GEMV (idx_proj)
// ======================================================================================

FN void gemv_router_fm_core(
    int K, int R, int C, int w_is_f32,
    const void *w, const u16 *x_bf16, float *out_f32, int first_row = 0
) {
#ifdef HOST
    for (int r = 0; r < R; r++) {
        for (int t = 0; t < K; t++) {
            const u16 *xt = x_bf16 + (u64)t * C;
            float acc = 0.0f;
            if (w_is_f32) {
                const float *wr = ((const float *)w) + (u64)r * C;
                for (int c = 0; c < C; c++) acc = fmaf(wr[c], bf16_to_f32(xt[c]), acc);
            } else {
                const u16 *wr = ((const u16 *)w) + (u64)r * C;
                for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            }
            out_f32[(u64)t * R + r] = acc;
        }
    }
#else
    if (gridDim.y > 1) {
        x_bf16 += blockIdx.y * C;
        out_f32 += blockIdx.y * R;
        K = 1;
    }
    int wpb = blockDim.x >> 5;
    int r = blockIdx.x * wpb + (threadIdx.x >> 5) - first_row;
    int lane = threadIdx.x & 31;
    if (r >= R) return;
    if (K == 1) {
        float acc = 0.0f;
        if (w_is_f32) {
            int n4 = C >> 2;
            const float4 *wr = (const float4 *)(((const float *)w) + (u64)r * C);
            const uint2 *xr = (const uint2 *)x_bf16;
            for (int i = lane; i < n4; i += 32) {
                float4 wv = __ldg(wr + i);
                uint2 xv = __ldg(xr + i);
                acc = fmaf(wv.x, bf16_to_f32((u16)(xv.x & 0xffffu)), acc);
                acc = fmaf(wv.y, bf16_to_f32((u16)(xv.x >> 16)),      acc);
                acc = fmaf(wv.z, bf16_to_f32((u16)(xv.y & 0xffffu)), acc);
                acc = fmaf(wv.w, bf16_to_f32((u16)(xv.y >> 16)),      acc);
            }
        } else {
            int n8 = C >> 3;
            const uint4 *wr = (const uint4 *)(((const u16 *)w) + (u64)r * C);
            const uint4 *xr = (const uint4 *)x_bf16;
            for (int i = lane; i < n8; i += 32) {
                uint4 wv = __ldg(wr + i);
                uint4 xv = __ldg(xr + i);
                acc = fmaf(bf16_to_f32((u16)(wv.x & 0xffffu)), bf16_to_f32((u16)(xv.x & 0xffffu)), acc);
                acc = fmaf(bf16_to_f32((u16)(wv.x >> 16)),      bf16_to_f32((u16)(xv.x >> 16)),      acc);
                acc = fmaf(bf16_to_f32((u16)(wv.y & 0xffffu)), bf16_to_f32((u16)(xv.y & 0xffffu)), acc);
                acc = fmaf(bf16_to_f32((u16)(wv.y >> 16)),      bf16_to_f32((u16)(xv.y >> 16)),      acc);
                acc = fmaf(bf16_to_f32((u16)(wv.z & 0xffffu)), bf16_to_f32((u16)(xv.z & 0xffffu)), acc);
                acc = fmaf(bf16_to_f32((u16)(wv.z >> 16)),      bf16_to_f32((u16)(xv.z >> 16)),      acc);
                acc = fmaf(bf16_to_f32((u16)(wv.w & 0xffffu)), bf16_to_f32((u16)(xv.w & 0xffffu)), acc);
                acc = fmaf(bf16_to_f32((u16)(wv.w >> 16)),      bf16_to_f32((u16)(xv.w >> 16)),      acc);
            }
        }
        float s = warp_sum_f32(acc);
        if (lane == 0) out_f32[r] = s;
        return;
    }
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    if (w_is_f32) {
        int n4 = C >> 2;
        const float4 *wr = (const float4 *)(((const float *)w) + (u64)r * C);
        for (int i = lane; i < n4; i += 32) {
            float4 wv = __ldg(wr + i);
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    uint2 xv = __ldg((const uint2 *)(x_bf16 + (u64)t * C) + i);
                    acc[t] = fmaf(wv.x, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
                    acc[t] = fmaf(wv.y, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
                    acc[t] = fmaf(wv.z, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
                    acc[t] = fmaf(wv.w, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
                }
            }
        }
    } else {
        int n8 = C >> 3;
        const uint4 *wr = (const uint4 *)(((const u16 *)w) + (u64)r * C);
        for (int i = lane; i < n8; i += 32) {
            uint4 wv = __ldg(wr + i);
            float w0 = bf16_to_f32((u16)(wv.x & 0xffffu)), w1 = bf16_to_f32((u16)(wv.x >> 16));
            float w2 = bf16_to_f32((u16)(wv.y & 0xffffu)), w3 = bf16_to_f32((u16)(wv.y >> 16));
            float w4 = bf16_to_f32((u16)(wv.z & 0xffffu)), w5 = bf16_to_f32((u16)(wv.z >> 16));
            float w6 = bf16_to_f32((u16)(wv.w & 0xffffu)), w7 = bf16_to_f32((u16)(wv.w >> 16));
            #pragma unroll
            for (int t = 0; t < 9; t++) {
                if (t < K) {
                    uint4 xv = __ldg((const uint4 *)(x_bf16 + (u64)t * C) + i);
                    acc[t] = fmaf(w0, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
                    acc[t] = fmaf(w1, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
                    acc[t] = fmaf(w2, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
                    acc[t] = fmaf(w3, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
                    acc[t] = fmaf(w4, bf16_to_f32((u16)(xv.z & 0xffffu)), acc[t]);
                    acc[t] = fmaf(w5, bf16_to_f32((u16)(xv.z >> 16)),      acc[t]);
                    acc[t] = fmaf(w6, bf16_to_f32((u16)(xv.w & 0xffffu)), acc[t]);
                    acc[t] = fmaf(w7, bf16_to_f32((u16)(xv.w >> 16)),      acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 9; t++) {
        if (t < K) {
            float s = warp_sum_f32(acc[t]);
            if (lane == 0) out_f32[(u64)t * R + r] = s;
        }
    }
#endif
}

ENTRY gemv_router_fm(
    int K, int R, int C, int w_is_f32,
    const void *w, const u16 *x_bf16, float *out_f32
) {
    gemv_router_fm_core(K, R, C, w_is_f32, w, x_bf16, out_f32);
}

FN void router_top6_fm_core(
    int K, int experts, int top_k, float w_scale,
    const float *logits, const float *bias,
    s64 *ids_out, float *w_out
) {
#ifdef HOST
    const float neg_inf = float_of(0xff800000u);
    for (int t = 0; t < K; t++) {
        const float *lt = logits + (u64)t * experts;
        float sc[1024], ck[1024];
        for (int e = 0; e < experts; e++) {
            float x = lt[e];
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float s = sqrtf(sp);
            sc[e] = s;
            ck[e] = s + bias[e];
        }
        float sum = 0.0f;
        int chosen[16];
        float csc[16];
        for (int k = 0; k < top_k; k++) {
            float best = neg_inf;
            int bi = 0;
            for (int e = 0; e < experts; e++) {
                if (ck[e] > best) { best = ck[e]; bi = e; }
            }
            chosen[k] = bi;
            csc[k] = sc[bi];
            sum += sc[bi];
            ck[bi] = neg_inf;
        }
        float inv = w_scale / (sum + 1e-20f);
        for (int k = 0; k < top_k; k++) {
            ids_out[(u64)t * top_k + k] = (s64)chosen[k];
            w_out[(u64)t * top_k + k] = csc[k] * inv;
        }
    }
#else
    // Grid: (K, 1, 1), Block: (128, 1, 1) — supports experts <= 1024.
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float neg_inf = float_of(0xff800000u);
    const float *lt = logits + (u64)t * experts;

    __shared__ float s_sc[1024];
    __shared__ float s_ck[1024];
    __shared__ float s_val[128];
    __shared__ int s_idx[128];
    __shared__ int s_chosen[16];
    __shared__ float s_csc[16];

    for (int e = tid; e < experts; e += 128) {
        float x = lt[e];
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float s = sqrtf(sp);
        s_sc[e] = s;
        s_ck[e] = s + bias[e];
    }
    __syncthreads();

    // Only one block barrier. For the 384-way router, keep twelve keys
    // per lane and select all six winners with warp reductions.
#if __CUDA_ARCH__ >= 800
    if (experts == 384 && top_k == 6) {
        if (tid >= 32) return;
        u32 keys[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            float z = s_ck[tid + 32 * j];
            keys[j] = z == z ? f32_to_ordered(z) : 0;
        }
        float sum = 0.0f, score = 0.0f;
        int chosen = 0;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            u32 best = 0;
            #pragma unroll
            for (int j = 0; j < 12; ++j) best = max(best, keys[j]);
            best = __reduce_max_sync(0xffffffffu, best);
            int e = 384;
            #pragma unroll
            for (int j = 11; j >= 0; --j)
                if (keys[j] == best) e = tid + 32 * j;
            int win = __reduce_min_sync(0xffffffffu, e);
            #pragma unroll
            for (int j = 0; j < 12; ++j)
                if (tid + 32 * j == win) keys[j] = 0;
            float s = s_sc[win];
            sum += s;
            if (tid == k) { chosen = win; score = s; }
        }
        if (tid < 6) {
            ids_out[t * 6 + tid] = chosen;
            w_out[t * 6 + tid] = score * (w_scale / (sum + 1e-20f));
        }
        return;
    }
#endif
    for (int k = 0; k < top_k; k++) {
        float best = neg_inf;
        int bi = experts;
        for (int e = tid; e < experts; e += 128) {
            float v = s_ck[e];
            if (v > best || (v == best && e < bi)) { best = v; bi = e; }
        }
        s_val[tid] = best;
        s_idx[tid] = bi;
        __syncthreads();
        for (int step = 64; step > 0; step >>= 1) {
            if (tid < step) {
                float vb = s_val[tid + step];
                int ib = s_idx[tid + step];
                if (vb > s_val[tid] || (vb == s_val[tid] && ib < s_idx[tid])) {
                    s_val[tid] = vb;
                    s_idx[tid] = ib;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = s_idx[0];
            s_chosen[k] = win;
            s_csc[k] = s_sc[win];
            s_ck[win] = neg_inf;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; k++) sum += s_csc[k];
        float inv = w_scale / (sum + 1e-20f);
        for (int k = 0; k < top_k; k++) {
            ids_out[(u64)t * top_k + k] = (s64)s_chosen[k];
            w_out[(u64)t * top_k + k] = s_csc[k] * inv;
        }
    }
#endif
}

ENTRY router_top6_fm(
    int K, int experts, int top_k, float w_scale,
    const float *logits, const float *bias,
    s64 *ids_out, float *w_out
) {
    router_top6_fm_core(K, experts, top_k, w_scale, logits, bias, ids_out, w_out);
}

// The previous FFN supplies the pre-norm, so the attention mix can
// share the projection grid. Its final warp runs alongside QR/KV norm.
ENTRY attn_dots_fm(
    int K, int projection_blocks, int mix_f32, const float *x, const void *fn,
    float *dots, double *squares, const u16 *xa,
    const u16 *wq, const u16 *wk, const u16 *wc, const u16 *wg,
    float *qa, float *kv, float *ckv, float *gate
) {
#ifndef HOST
    int b = (int)blockIdx.x - projection_blocks;
    if (b >= 0) {
        int t = b / 192;
        hc_mix_any_fm_core(1, 20480, 32, mix_f32, x + t * 20480, fn, nullptr, nullptr,
                           0, 0, 0, dots + t * 24 * 32, squares + t * 32, nullptr,
                           nullptr, nullptr, nullptr, nullptr, b % 192);
        return;
    }
    int row = blockIdx.x * 5 + (threadIdx.x >> 5);
    int first = row < 1280 ? 0 : row < 1792 ? 1280 : row < 2304 ? 1792 : 2304;
    const u16 *w = first == 0 ? wq : first == 1280 ? wk : first == 1792 ? wc : wg;
    float *out = first == 0 ? qa : first == 1280 ? kv : first == 1792 ? ckv : gate;
    if (!w) return;
    int rows = first == 0 ? 1280 : 512;
    if (K == 3) gemv_router_fm_core(3, rows, 5120, 0, w, xa, out, first);
    if (K == 4) gemv_router_fm_core(4, rows, 5120, 0, w, xa, out, first);
#endif
}

// Route and FFN mix read the same residual. Assign the first 77 CTAs
// to the 384 router rows, then 6 x 32 to the HC partials. The top-6
// launch doubles as the grid barrier, removing the FFN completion atomic.
ENTRY route_dots_fm(
    int router_f32, const void *gate, const u16 *xf, float *logits,
    int mix_f32, const float *x, const void *fn, float *dots, double *squares
) {
#ifndef HOST
    int t = blockIdx.z;
    const int router_ctas = (384 + 4) / 5;
    if (blockIdx.x < router_ctas) {
        gemv_router_fm_core(1, 384, 5120, router_f32, gate, xf + t * 5120, logits + t * 384);
    } else {
        hc_mix_any_fm_core(1, 20480, 32, mix_f32, x + t * 20480, fn, nullptr, nullptr,
                           0, 0, 0, dots + t * 24 * 32, squares + t * 32, nullptr,
                           nullptr, nullptr, nullptr, nullptr, blockIdx.x - router_ctas);
    }
#endif
}

ENTRY route_finish_fm(
    int K, float w_scale, const float *logits, const float *bias, s64 *ids, float *weights,
    const float *base, const float *scale, float eps, float hc_eps, int iters,
    const float *dots, const double *squares, float *pre, float *post, float *comb
) {
#ifndef HOST
    if (blockIdx.y == 0) {
        router_top6_fm_core(K, 384, 6, w_scale, logits, bias, ids, weights);
    } else if (threadIdx.x < 32) {
        hc_finish_token(blockIdx.x, 20480, 32, base, scale, eps, hc_eps, iters,
                        dots, squares, pre, post, comb, nullptr);
    }
#endif
}

ENTRY gemv_bf16_scale_fm(
    int K, int R, int C, float scale_val,
    const u16 *w, const u16 *x, float *out_f32
) {
#ifdef HOST
    for (int r = 0; r < R; r++) {
        const u16 *wr = w + (u64)r * C;
        for (int t = 0; t < K; t++) {
            const u16 *xt = x + (u64)t * C;
            float acc = 0.0f;
            for (int c = 0; c < C; c++) acc = fmaf(bf16_to_f32(wr[c]), bf16_to_f32(xt[c]), acc);
            out_f32[(u64)t * R + r] = acc * scale_val;
        }
    }
#else
    int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (r >= R) return;
    int n8 = C >> 3;
    const uint4 *wr = (const uint4 *)(w + (u64)r * C);
    float acc[9];
    #pragma unroll
    for (int t = 0; t < 9; t++) acc[t] = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 wv = __ldg(wr + i);
        float w0 = bf16_to_f32((u16)(wv.x & 0xffffu)), w1 = bf16_to_f32((u16)(wv.x >> 16));
        float w2 = bf16_to_f32((u16)(wv.y & 0xffffu)), w3 = bf16_to_f32((u16)(wv.y >> 16));
        float w4 = bf16_to_f32((u16)(wv.z & 0xffffu)), w5 = bf16_to_f32((u16)(wv.z >> 16));
        float w6 = bf16_to_f32((u16)(wv.w & 0xffffu)), w7 = bf16_to_f32((u16)(wv.w >> 16));
        for (int t = 0; t < K; t++) {
            uint4 xv = __ldg((const uint4 *)(x + (u64)t * C) + i);
            acc[t] = fmaf(w0, bf16_to_f32((u16)(xv.x & 0xffffu)), acc[t]);
            acc[t] = fmaf(w1, bf16_to_f32((u16)(xv.x >> 16)),      acc[t]);
            acc[t] = fmaf(w2, bf16_to_f32((u16)(xv.y & 0xffffu)), acc[t]);
            acc[t] = fmaf(w3, bf16_to_f32((u16)(xv.y >> 16)),      acc[t]);
            acc[t] = fmaf(w4, bf16_to_f32((u16)(xv.z & 0xffffu)), acc[t]);
            acc[t] = fmaf(w5, bf16_to_f32((u16)(xv.z >> 16)),      acc[t]);
            acc[t] = fmaf(w6, bf16_to_f32((u16)(xv.w & 0xffffu)), acc[t]);
            acc[t] = fmaf(w7, bf16_to_f32((u16)(xv.w >> 16)),      acc[t]);
        }
    }
    for (int t = 0; t < K; t++) {
        float s = warp_sum_f32(acc[t]) * scale_val;
        if (lane == 0) out_f32[(u64)t * R + r] = s;
    }
#endif
}
"""

FASTMODEL_ENTRIES = (
    "indexer_score_full_tc_32x128",
    "indexer_score_cand_tc_32x128",
    "indexer_score_full_32x128",
    "indexer_score_full_generic",
    "indexer_score_cand_32x128",
    "indexer_score_cand_generic",
    "topk_radix_p1",
    "topk_radix_p2",
    "topk_radix_p3",
    "topk_radix_p4",
    "topk_finish_sort",
    "embed_expand_fm",
    "view_tap_mean_fm",
    "view_index_mask_fm",
    "engram_gate_add_fm",
    "hc_mix_any_fm",
    "hc_attn_finish_fm",
    "hc_pre_norm_fm",
    "hc_post_fm",
    "qr_kv_norm_rope_fm",
    "compress_pool_norm_rope_fm",
    "compress_ring_update_fm",
    "idx_k_norm_rope_store_fm",
    "attention_fm",
    "attention_fm_split_p1",
    "attention_fm_mla_tc_p1",
    "attention_fm_split_p2",
    "attn_dots_fm",
    "attn_norm_finish_fm",
    "route_dots_fm",
    "route_finish_fm",
    "gemv_router_fm",
    "router_top6_fm",
    "gemv_bf16_scale_fm",
)


def _compile_fastmodel_ptx(arch: str | None = None) -> bytes:
    lib = mb.nvrtc_library()
    prog = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(prog), FASTMODEL_KERNEL.encode(), b"fastmodel.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    if arch is None:
        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            arch = f"compute_{maj}{mn}"
        else:
            arch = "compute_75"
    options = [f"--gpu-architecture={arch}".encode(), b"--fmad=false", b"--prec-div=true", b"--ftz=false"]
    code = lib.nvrtcCompileProgram(prog, len(options), (ctypes.c_char_p * len(options))(*options))
    size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
    log = ctypes.create_string_buffer(max(size.value, 1))
    lib.nvrtcGetProgramLog(prog, log)
    if code:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError("nvrtc fastmodel.cu: " + log.value.decode())
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value


class FastModelGpuLaunch:
    """NVRTC-compiled FASTMODEL_KERNEL launched directly via libcuda cuLaunchKernel."""

    def __init__(self, arch: str | None = None):
        torch.zeros(1, device="cuda")
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        ptx = _compile_fastmodel_ptx(arch)
        self.check(self.driver.cuModuleLoadData(ctypes.byref(self.module), ptx))
        self.entry: dict[str, ctypes.c_void_p] = {}
        for name in FASTMODEL_ENTRIES:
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


class FastModelHostLaunch:
    """Host-compiled FASTMODEL_KERNEL (g++ -O2 -ffp-contract=off) for CPU parity tests."""

    def __init__(self):
        body = "#define HOST\n" + FASTMODEL_KERNEL + '\nextern "C" {\n'
        for name in FASTMODEL_ENTRIES:
            m = re.search(rf"ENTRY {name}\((.*?)\)\s*\{{", FASTMODEL_KERNEL, re.S)
            if m is None:
                raise RuntimeError(f"ENTRY {name} not found in FASTMODEL_KERNEL")
            raw_sig = re.sub(r"//[^\n]*", "", m.group(1))
            sig = " ".join(raw_sig.split())
            arg_names = ", ".join(re.findall(r"(\w+)\s*(?:,|$)", sig))
            body += f"void run_{name}({sig}) {{ {name}({arg_names}); }}\n"
        body += "}\n"
        tag = hashlib.sha256(body.encode()).hexdigest()[:16]
        from blood.colab import stage
        home = Path(tempfile.gettempdir()) / f"fastmodel_host_{os.getuid()}"
        home.mkdir(mode=0o700, exist_ok=True)
        stage._verify_private_dir(str(home))
        so = home / f"fastmodel_{tag}.so"
        if not so.exists():
            src = home / f"fastmodel_{tag}.{os.getpid()}.cpp"
            part = home / f"fastmodel_{tag}.{os.getpid()}.so"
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


def _u64(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.data_ptr())


# ======================================================================================
# C-level cuLaunchKernel dispatcher for FastModel (eliminates Python ctypes overhead)
# ======================================================================================

_FM_CDISPATCH_C = r"""
#include <stdint.h>
#include <stddef.h>
#include <dlfcn.h>

typedef int (*cuLaunchKernel_fn)(
    void *f,
    unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int sharedMemBytes,
    void *hStream,
    void **kernelParams,
    void **extra
);

typedef int (*cuMemsetD32Async_fn)(
    uint64_t dstDevice,
    unsigned int ui,
    size_t N,
    void *hStream
);

static cuLaunchKernel_fn g_launch = NULL;
static cuMemsetD32Async_fn g_memset32 = NULL;

static int ensure_cuda_launch(void) {
    if (g_launch && g_memset32) return 0;
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) return -1;
    g_launch = (cuLaunchKernel_fn)dlsym(h, "cuLaunchKernel");
    g_memset32 = (cuMemsetD32Async_fn)dlsym(h, "cuMemsetD32Async");
    return (g_launch && g_memset32) ? 0 : -2;
}

typedef struct {
    /* Kernel CUfunction handles */
    uint64_t f_hc_mix;
    uint64_t f_hc_attn_finish;
    uint64_t f_hc_pre_norm;
    uint64_t f_hc_post;
    uint64_t f_qr_kv_norm_rope;
    uint64_t f_comp_pool;
    uint64_t f_comp_ring;
    uint64_t f_idx_k_store;
    uint64_t f_attention;
    uint64_t f_attention_p1;
    uint64_t f_attention_mla_tc_p1;
    uint64_t f_attention_p2;
    uint64_t f_attn_dots;
    uint64_t f_attn_norm_finish;
    uint64_t f_route_dots;
    uint64_t f_route_finish;
    uint64_t f_gemv_router;
    uint64_t f_router_top6;
    uint64_t f_gemv_bf16_scale;
    uint64_t f_engram_gate_add;
    uint64_t f_embed_expand;
    uint64_t f_view_tap;
    uint64_t f_view_index;
    uint64_t f_gemv_bf16;
    uint64_t f_gemv_bf16_pair;
    uint64_t f_gemv_bf16_qb_rope;
    uint64_t f_gemv_quant_qb_rope;
    uint64_t f_gemv_quant_qb_rope_p4_k1;
    uint64_t f_gemv_quant_qb_rope_p4_k4;
    uint64_t f_gemv_quant_qb_rope_p4_k6;
    uint64_t f_gemv_bf16_grouped;
    uint64_t f_gemv_quant;
    uint64_t f_gemv_quant_p4_k1;
    uint64_t f_gemv_quant_p4_k4;
    uint64_t f_gemv_quant_p4_k6;
    uint64_t f_gemv_bf16_hc_post;
    uint64_t f_quantize_vec;
    uint64_t f_idx_full_tc;
    uint64_t f_idx_cand_tc;
    uint64_t f_idx_full_fp32;
    uint64_t f_idx_cand_fp32;
    uint64_t f_topk_p1;
    uint64_t f_topk_p2;
    uint64_t f_topk_p3;
    uint64_t f_topk_p4;
    uint64_t f_topk_finish;

    /* Model dimensions & flags */
    int32_t n;
    int32_t hc;
    int32_t rank;
    int32_t head;
    int32_t heads;
    int32_t groups;
    int32_t out_rank;
    int32_t rot;
    int32_t window;
    int32_t idx_head;
    int32_t idx_heads;
    int32_t idx_top;
    int32_t experts;
    int32_t top_experts;
    int32_t vocab;
    int32_t hc_splits;
    int32_t sinkhorn;
    int32_t use_quant;
    int32_t embd_is_bf16;
    int32_t _pad0;

    float eps;
    float hc_eps;
    float weights_scale;
    float idx_scale;
    float engram_scale;
    float _pad1;

    /* Global weights & tables */
    uint64_t token_embd;
    uint64_t output_norm;
    uint64_t output;
    uint64_t freq_plain;
    uint64_t freq_yarn;
    uint64_t pair4_lut;

    /* Decode workspace buffers */
    uint64_t part_dot;
    uint64_t part_sq;
    uint64_t done_cnt;
    uint64_t pre_a;
    uint64_t post_a;
    uint64_t comb_a;
    uint64_t pre_f;
    uint64_t post_f;
    uint64_t comb_f;
    uint64_t xa_bf;
    uint64_t qa;
    uint64_t kv;
    uint64_t comp_kv;
    uint64_t comp_gate;
    uint64_t comp_lat_bf;
    uint64_t comp_ik;
    uint64_t qr_bf;
    uint64_t q;
    uint64_t iq;
    uint64_t iw;
    uint64_t att_bf;
    uint64_t out_a_bf;
    uint64_t router_logits;
    uint64_t eng_kv;

    /* PAIR4 activation quant scratch */
    uint64_t qr_q;
    uint64_t qr_u;
    uint64_t qr_s;
    uint64_t att_q;
    uint64_t att_u;
    uint64_t att_s;
    uint64_t oa_q;
    uint64_t oa_u;
    uint64_t oa_s;

    /* Indexer workspace buffers */
    uint64_t idx_scores;
    uint64_t idx_blk_scores;
    uint64_t idx_cand_scores;
    uint64_t idx_cand_rows;
    uint64_t idx_hist1;
    uint64_t idx_hist2;
    uint64_t idx_hist3;
    uint64_t idx_meta;

    /* Split-KV attention scratch (K <= 2, head == 512) */
    uint64_t att_part_top;
    uint64_t att_part_tot;
    uint64_t att_part_acc;
    int32_t use_mla_tc_attn;
} GlobalDesc;

typedef struct {
    int32_t own_kv;
    int32_t own_idx;
    int32_t ratio;
    int32_t has_comp_gate;
    int32_t yarn;
    int32_t hc_attn_f32;
    int32_t hc_ffn_f32;
    int32_t router_f32;
    int32_t qb_fmt;
    int32_t oa_fmt;
    int32_t ob_fmt;
    int32_t engram_cols;

    uint64_t hc_attn_fn;
    uint64_t hc_attn_base;
    uint64_t hc_attn_scale;
    uint64_t attn_norm;
    uint64_t q_a;
    uint64_t kv;
    uint64_t comp_kv;
    uint64_t comp_gate;
    uint64_t q_a_norm;
    uint64_t kv_a_norm;
    uint64_t comp_norm;
    uint64_t idx_k;
    uint64_t idx_k_norm;
    uint64_t qb_w;
    uint64_t qb_scales;
    uint64_t idx_q_b;
    uint64_t idx_proj;
    uint64_t attn_sinks;
    uint64_t oa_w;
    uint64_t oa_scales;
    uint64_t ob_w;
    uint64_t ob_scales;
    uint64_t ffn_norm;
    uint64_t gate_inp;
    uint64_t probs_b;
    uint64_t hc_ffn_fn;
    uint64_t hc_ffn_base;
    uint64_t hc_ffn_scale;
    uint64_t engram_kv;
    uint64_t engram_gate;
    uint64_t moe_x;
    uint64_t moe_ids;
    uint64_t moe_w;
} LayerDesc;

#define CHK(call) do { int _rc = (call); if (_rc) return _rc; } while (0)

int fm_c_init(void) {
    return ensure_cuda_launch();
}

int fm_c_embed(uint64_t stream_u, const GlobalDesc *g, int K, uint64_t ids_ptr, uint64_t out_ptr) {
    void *stream = (void *)(uintptr_t)stream_u;
    int n = g->n, hc = g->hc, is_bf16 = g->embd_is_bf16;
    uint64_t embd = g->token_embd;
    void *args[] = { &K, &n, &hc, &is_bf16, &ids_ptr, &embd, &out_ptr };
    return g_launch((void *)(uintptr_t)g->f_embed_expand,
                    (unsigned)((n + 255) / 256), (unsigned)K, 1, 256, 1, 1, 0, stream, args, NULL);
}

int fm_c_engram(uint64_t stream_u, const GlobalDesc *g, const LayerDesc *l, int K,
                uint64_t x_ptr, uint64_t rows_bf_ptr) {
    void *stream = (void *)(uintptr_t)stream_u;
    int R = (g->hc + 1) * g->n;
    int C = l->engram_cols;
    int wpb = (R <= 1024) ? 2 : 4;
    uint64_t w = l->engram_kv, out_f32 = g->eng_kv, zero = 0;
    void *a0[] = { &K, &R, &C, &w, &rows_bf_ptr, &out_f32, &zero };
    CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16,
                 (unsigned)((R + wpb - 1) / wpb), 1, 1, (unsigned)(wpb * 32), 1, 1, 0, stream, a0, NULL));

    int hc = g->hc, n = g->n;
    float eps = g->eps, scale = g->engram_scale;
    uint64_t gate = l->engram_gate;
    void *a1[] = { &K, &hc, &n, &eps, &scale, &out_f32, &gate, &x_ptr, &zero, &zero };
    return g_launch((void *)(uintptr_t)g->f_engram_gate_add,
                    (unsigned)hc, (unsigned)K, 1, 256, 1, 1, 0, stream, a1, NULL);
}

int fm_c_attn_pre_idx(
    uint64_t stream_u,
    const GlobalDesc *g,
    const LayerDesc *l,
    int K,
    int64_t pos0,
    int raw_cap,
    uint64_t raw_ptr,
    uint64_t comp_ptr,
    uint64_t idx_ptr,
    uint64_t st_kv_ptr,
    uint64_t st_gate_ptr,
    int st_cap,
    uint64_t x_ptr,
    uint64_t pre_ptr,
    uint64_t view_aux_ptr,
    int tap_k,
    int n_taps,
    int need_idx_q
) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t zero = 0;
    int n = g->n, hc = g->hc, rank = g->rank, head = g->head, heads = g->heads, rot = g->rot;
    float eps = g->eps, hc_eps = g->hc_eps, one = 1.0f;

    /* Optional View tap */
    if (tap_k >= 0 && view_aux_ptr != 0) {
        void *at[] = { &K, &n, &hc, &tap_k, &n_taps, &x_ptr, &view_aux_ptr };
        CHK(g_launch((void *)(uintptr_t)g->f_view_tap,
                     (unsigned)((n + 255) / 256), (unsigned)K, 1, 256, 1, 1, 0, stream, at, NULL));
    }

    /* At K=5 the separate path is within 0.12 ms over 40 layers. */
    const int together = g->f_attn_dots && (K == 3 || K == 4) && n == 5120 &&
                         rank == 1280 && head == 512 && hc == 4 && g->hc_splits == 32;
    if (together) {
        int use_pre = pre_ptr != 0, mf = l->hc_attn_f32;
        uint64_t nw = l->attn_norm, xa = g->xa_bf;
        void *norm[] = { &K, &n, &hc, &use_pre, &x_ptr, &pre_ptr, &nw, &eps, &xa, &zero, &zero };
        CHK(g_launch((void *)(uintptr_t)g->f_hc_pre_norm,
                     (unsigned)K, 1, 1, 512, 1, 1, 0, stream, norm, NULL));
        uint64_t wc = l->own_kv ? l->comp_kv : 0, wg = wc && l->has_comp_gate ? l->comp_gate : 0;
        int blocks = (rank + head + (wc ? head : 0) + (wg ? head : 0) + 4) / 5;
        uint64_t fn = l->hc_attn_fn, pd = g->part_dot, ps = g->part_sq;
        uint64_t wq = l->q_a, wk = l->kv, qa = g->qa, kv = g->kv, ck = g->comp_kv, cg = g->comp_gate;
        void *dots[] = { &K, &blocks, &mf, &x_ptr, &fn, &pd, &ps,
                         &xa, &wq, &wk, &wc, &wg, &qa, &kv, &ck, &cg };
        CHK(g_launch((void *)(uintptr_t)g->f_attn_dots,
                     (unsigned)(blocks + K * 192), 1, 1, 160, 1, 1, 0, stream, dots, NULL));
    }
    /* Step 1: hc_mix_any_fm (attn) */
    if (!together) {
        int wide = hc * n, splits = g->hc_splits, w_f32 = l->hc_attn_f32, sh = g->sinkhorn;
        uint64_t w_fn = l->hc_attn_fn, w_base = l->hc_attn_base, w_scale = l->hc_attn_scale;
        uint64_t pd = g->part_dot, ps = g->part_sq;
        uint64_t pre_a = g->pre_a, post_a = g->post_a, comb_a = g->comb_a;
        void *a[] = { &K, &wide, &splits, &w_f32, &x_ptr, &w_fn, &w_base, &w_scale,
                      &eps, &hc_eps, &sh, &pd, &ps, &zero, &pre_a, &post_a, &comb_a, &zero };
        CHK(g_launch((void *)(uintptr_t)g->f_hc_mix,
                     (unsigned)splits, 6, (unsigned)K,
                     (wide == 20480 && splits == 32) ? 160 : 256, 1, 1, 0, stream, a, NULL));

        // Step 2: pre-norm depends on the previous FFN, so it can run
        // concurrently with this layer's attention mix epilogue.
        int use_pre = (pre_ptr != 0);
        uint64_t nw = l->attn_norm, xa = g->xa_bf;
        void *finish[] = { &K, &n, &hc, &use_pre, &x_ptr, &pre_ptr, &nw, &eps, &xa, &zero, &zero,
                           &splits, &w_base, &w_scale, &hc_eps, &sh, &pd, &ps, &pre_a, &post_a, &comb_a };
        CHK(g_launch((void *)(uintptr_t)g->f_hc_attn_finish,
                     (unsigned)K, 2, 1, 512, 1, 1, 0, stream, finish, NULL));
    }

    /* Step 3: q_a + kv fused pair */
    if (!together) {
        int R0 = rank, R1 = head, C = n;
        int wpb = ((R0 + R1) <= 2048) ? 2 : 4;
        uint64_t w0 = l->q_a, w1 = l->kv, x_in = g->xa_bf, o0 = g->qa, o1 = g->kv;
        void *a[] = { &K, &R0, &R1, &C, &w0, &w1, &x_in, &o0, &o1 };
        CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_pair,
                     (unsigned)((R0 + R1 + wpb - 1) / wpb), 1, 1, (unsigned)(wpb * 32), 1, 1, 0, stream, a, NULL));
    }

    /* Step 3b: comp_kv (+ comp_gate) on own_kv */
    if (!together && l->own_kv && l->comp_kv != 0) {
        uint64_t x_in = g->xa_bf;
        if (l->has_comp_gate && l->comp_gate != 0) {
            int R0 = head, R1 = head, C = n;
            uint64_t w0 = l->comp_kv, w1 = l->comp_gate, o0 = g->comp_kv, o1 = g->comp_gate;
            void *a[] = { &K, &R0, &R1, &C, &w0, &w1, &x_in, &o0, &o1 };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_pair,
                         (unsigned)((R0 + R1 + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        } else {
            int R = head, C = n;
            int wpb = (R <= 1024) ? 2 : 4;
            uint64_t w = l->comp_kv, o0 = g->comp_kv;
            void *a[] = { &K, &R, &C, &w, &x_in, &o0, &zero };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16,
                         (unsigned)((R + wpb - 1) / wpb), 1, 1, (unsigned)(wpb * 32), 1, 1, 0, stream, a, NULL));
        }
    }

    /* Step 4: qr_kv_norm_rope_fm */
    uint64_t freqs = l->yarn ? g->freq_yarn : g->freq_plain;
    {
        uint64_t qa = g->qa, qaw = l->q_a_norm, kv = g->kv, kvw = l->kv_a_norm, qr_bf = g->qr_bf;
        uint64_t qr_q = g->use_quant ? g->qr_q : 0;
        uint64_t qr_u = g->use_quant ? g->qr_u : 0;
        uint64_t qr_s = g->use_quant ? g->qr_s : 0;
        uint64_t base = l->hc_attn_base, scale = l->hc_attn_scale, pd = g->part_dot, ps = g->part_sq;
        uint64_t pre = g->pre_a, post = g->post_a, comb = g->comb_a;
        int iters = g->sinkhorn;
        void *a[] = { &K, &rank, &head, &rot, &pos0, &raw_cap,
                      &qa, &qaw, &kv, &kvw, &freqs, &one, &eps,
                      &qr_bf, &zero, &qr_q, &qr_u, &qr_s, &raw_ptr, &zero,
                      &base, &scale, &hc_eps, &iters, &pd, &ps, &pre, &post, &comb };
        CHK(g_launch((void *)(uintptr_t)(together ? g->f_attn_norm_finish : g->f_qr_kv_norm_rope),
                     together ? 3 : 2, (unsigned)K, 1, 256, 1, 1, 0, stream, a, NULL));
    }

    /* Step 5: Compressor (own_kv) */
    if (l->own_kv) {
        int r = l->ratio;
        int b_first = (int)(pos0 / r);
        int b_last_excl = (int)((pos0 + K) / r);
        int n_blocks = b_last_excl - b_first;
        uint64_t ckv = g->comp_kv;
        uint64_t cgate = l->has_comp_gate ? g->comp_gate : 0;
        uint64_t st_g = l->has_comp_gate ? st_gate_ptr : 0;
        if (n_blocks > 0) {
            uint64_t cnorm = l->comp_norm, fy = g->freq_yarn, lat_bf = g->comp_lat_bf;
            void *a0[] = { &n_blocks, &r, &head, &rot, &pos0, &b_first, &st_cap,
                           &ckv, &cgate, &st_kv_ptr, &st_gate_ptr, &cnorm, &fy, &one, &eps,
                           &lat_bf, &zero, &comp_ptr };
            CHK(g_launch((void *)(uintptr_t)g->f_comp_pool,
                         (unsigned)n_blocks, 1, 1, 256, 1, 1, 0, stream, a0, NULL));

            int idx_head = g->idx_head;
            int wpb = (idx_head <= 1024) ? 2 : 4;
            uint64_t w_ik = l->idx_k, ik = g->comp_ik;
            void *a1[] = { &n_blocks, &idx_head, &head, &w_ik, &lat_bf, &ik, &zero };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16,
                         (unsigned)((idx_head + wpb - 1) / wpb), 1, 1, (unsigned)(wpb * 32), 1, 1, 0, stream, a1, NULL));

            uint64_t ikn = l->idx_k_norm;
            void *a2[] = { &n_blocks, &r, &idx_head, &rot, &b_first, &ik, &ikn, &fy, &one, &eps, &idx_ptr };
            CHK(g_launch((void *)(uintptr_t)g->f_idx_k_store,
                         (unsigned)n_blocks, 1, 1, 128, 1, 1, 0, stream, a2, NULL));
        }
        int n_write = (K < st_cap) ? K : st_cap;
        void *ar[] = { &K, &head, &pos0, &st_cap, &ckv, &cgate, &st_kv_ptr, &st_g };
        CHK(g_launch((void *)(uintptr_t)g->f_comp_ring,
                     (unsigned)((head + 255) / 256), (unsigned)n_write, 1, 256, 1, 1, 0, stream, ar, NULL));
    }

    /* Step 6: q_b + RoPE */
    {
        int R = heads * head;
        uint64_t q_out = g->q;
        if (l->qb_fmt == 0) {
            uint64_t w = l->qb_w, x_in = g->qr_bf;
            void *a[] = { &K, &heads, &head, &rank, &rot, &pos0, &w, &x_in, &freqs, &one, &q_out };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_qb_rope,
                         (unsigned)((R + 7) / 8), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        } else {
            int fmt = l->qb_fmt;
            uint64_t codes = l->qb_w, scales = l->qb_scales, lut = g->pair4_lut;
            uint64_t qx = g->qr_q, qu = g->qr_u, qs = g->qr_s;
            void *a[] = { &fmt, &K, &heads, &head, &rank, &rot, &pos0,
                          &codes, &scales, &lut, &qx, &qu, &qs, &freqs, &one, &q_out };
            uint64_t qbfn = (fmt == 2) ? (K == 1 ? g->f_gemv_quant_qb_rope_p4_k1
                                          : (K <= 4 ? g->f_gemv_quant_qb_rope_p4_k4
                                          : (K <= 6 ? g->f_gemv_quant_qb_rope_p4_k6 : g->f_gemv_quant_qb_rope)))
                                       : g->f_gemv_quant_qb_rope;
            CHK(g_launch((void *)(uintptr_t)qbfn,
                         (unsigned)((R + 15) / 16), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        }
    }

    /* Step 7a: Indexer query projections (only when need_idx_q) */
    if (need_idx_q) {
        int ih = g->idx_heads, id = g->idx_head, R = ih * id;
        uint64_t w_iq = l->idx_q_b, qr_bf = g->qr_bf, iq_out = g->iq;
        void *a0[] = { &K, &ih, &id, &rank, &rot, &pos0, &w_iq, &qr_bf, &freqs, &one, &iq_out };
        CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_qb_rope,
                     (unsigned)((R + 7) / 8), 1, 1, 128, 1, 1, 0, stream, a0, NULL));

        float isc = g->idx_scale;
        uint64_t w_ip = l->idx_proj, xa_bf = g->xa_bf, iw_out = g->iw;
        void *a1[] = { &K, &ih, &n, &isc, &w_ip, &xa_bf, &iw_out };
        CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_scale,
                     (unsigned)((ih + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a1, NULL));
    }

    return 0;
}

int fm_c_attn_post_idx(
    uint64_t stream_u,
    const GlobalDesc *g,
    const LayerDesc *l,
    int K,
    int64_t pos0,
    int raw_cap,
    uint64_t raw_ptr,
    uint64_t comp_ptr,
    uint64_t sel_ptr,
    uint64_t x_ptr,
    uint64_t view_index_ptr,
    int idx_k,
    int n_idx
) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t zero = 0;
    int n = g->n, heads = g->heads, head = g->head, rot = g->rot;
    int window = g->window, ratio = l->ratio, idx_top = g->idx_top;
    int seen_total = (ratio != 0) ? (int)((pos0 + K) / ratio) : 0;
    uint64_t freqs = l->yarn ? g->freq_yarn : g->freq_plain;
    float one = 1.0f;

    /* Step 8: attention_fm (MLA Shared-KV Tensor Core Split-KV for head==512, heads%16==0!) */
    {
        uint64_t q = g->q, sinks = l->attn_sinks, att_bf = g->att_bf;
        uint64_t aq = g->use_quant ? g->att_q : 0;
        uint64_t au = g->use_quant ? g->att_u : 0;
        uint64_t as = g->use_quant ? g->att_s : 0;
        int m_comp = (ratio > 0 && seen_total > 0 && comp_ptr != 0 && sel_ptr != 0)
            ? (idx_top < seen_total ? idx_top : seen_total) : 0;
        int nk_est = ((pos0 + K) < (int64_t)window) ? (int)(pos0 + K) : window;
        if (g->use_mla_tc_attn && head == 512 && (heads % 16) == 0 && (nk_est + m_comp) >= 64 && g->att_part_acc != 0) {
            int splits = (K == 1) ? 32 : ((K <= 3) ? 16 : ((K == 4) ? 12 : 8));
            int max_s = (nk_est + m_comp + 15) / 16;
            if (splits > max_s) splits = max_s;
            if (splits < 1) splits = 1;
            uint64_t pt = g->att_part_top, pl = g->att_part_tot, pa = g->att_part_acc;
            void *a1[] = { &K, &heads, &splits, &pos0, &window, &raw_cap, &ratio, &seen_total,
                           &q, &raw_ptr, &comp_ptr, &sel_ptr, &idx_top, &pt, &pl, &pa };
            CHK(g_launch((void *)(uintptr_t)g->f_attention_mla_tc_p1,
                         (unsigned)(heads / 16), (unsigned)splits, (unsigned)K, 256, 1, 1, 0, stream, a1, NULL));
            void *a2[] = { &K, &heads, &splits, &pos0, &pt, &pl, &pa, &sinks, &freqs, &one, &rot,
                           &att_bf, &zero, &aq, &au, &as };
            CHK(g_launch((void *)(uintptr_t)g->f_attention_p2,
                         (unsigned)heads, (unsigned)K, 1, 256, 1, 1, 0, stream, a2, NULL));
        } else if (K <= 2 && head == 512 && (nk_est + m_comp) >= 128 && g->att_part_acc != 0) {
            int splits = 4;
            uint64_t pt = g->att_part_top, pl = g->att_part_tot, pa = g->att_part_acc;
            void *a1[] = { &K, &heads, &splits, &pos0, &window, &raw_cap, &ratio, &seen_total,
                           &q, &raw_ptr, &comp_ptr, &sel_ptr, &idx_top, &pt, &pl, &pa };
            CHK(g_launch((void *)(uintptr_t)g->f_attention_p1,
                         (unsigned)heads, (unsigned)splits, (unsigned)K, 128, 1, 1, 0, stream, a1, NULL));
            void *a2[] = { &K, &heads, &splits, &pos0, &pt, &pl, &pa, &sinks, &freqs, &one, &rot,
                           &att_bf, &zero, &aq, &au, &as };
            CHK(g_launch((void *)(uintptr_t)g->f_attention_p2,
                         (unsigned)heads, (unsigned)K, 1, 256, 1, 1, 0, stream, a2, NULL));
        } else {
            void *a[] = { &K, &heads, &head, &pos0, &window, &raw_cap, &ratio, &seen_total,
                          &q, &raw_ptr, &comp_ptr, &sel_ptr, &idx_top, &sinks, &freqs, &one, &rot,
                          &att_bf, &zero, &aq, &au, &as };
            CHK(g_launch((void *)(uintptr_t)g->f_attention,
                         (unsigned)heads, (unsigned)K, 1, 256, 1, 1, 0, stream, a, NULL));
        }
    }

    /* Step 9: out_a (+ quantize_vec if pair4) */
    int G = g->groups, Rg = g->out_rank, Cg = (heads * head) / G;
    int oc = G * Rg;
    {
        uint64_t out_a_bf = g->out_a_bf;
        if (l->oa_fmt == 0) {
            uint64_t w = l->oa_w, x_in = g->att_bf;
            void *a[] = { &K, &G, &Rg, &Cg, &w, &x_in, &out_a_bf, &zero };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_grouped,
                         (unsigned)((oc + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        } else {
            int fmt = l->oa_fmt;
            uint64_t codes = l->oa_w, scales = l->oa_scales, lut = g->pair4_lut;
            uint64_t qx = g->att_q, qu = g->att_u, qs = g->att_s;
            void *a[] = { &fmt, &K, &G, &Rg, &Cg, &codes, &scales, &lut, &qx, &qu, &qs,
                          &zero, &out_a_bf, &zero, &zero, &zero };
            uint64_t qfn = (fmt == 2) ? (K == 1 ? g->f_gemv_quant_p4_k1
                                         : (K <= 4 ? g->f_gemv_quant_p4_k4
                                         : (K <= 6 ? g->f_gemv_quant_p4_k6 : g->f_gemv_quant)))
                                      : g->f_gemv_quant;
            CHK(g_launch((void *)(uintptr_t)qfn,
                         (unsigned)((oc + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a, NULL));

            int count = (K * oc) / 32;
            int is_bf16 = 1;
            uint64_t oq = g->oa_q, ou = g->oa_u, os = g->oa_s;
            void *aq[] = { &count, &is_bf16, &out_a_bf, &oq, &ou, &os };
            CHK(g_launch((void *)(uintptr_t)g->f_quantize_vec,
                         (unsigned)((count + 7) / 8), 1, 1, 256, 1, 1, 0, stream, aq, NULL));
        }
    }

    /* Step 10: out_b + hc_post */
    {
        uint64_t post_a = g->post_a, comb_a = g->comb_a;
        if (l->ob_fmt == 0) {
            uint64_t w = l->ob_w, x_in = g->out_a_bf;
            void *a[] = { &K, &n, &oc, &w, &x_in, &post_a, &comb_a, &x_ptr };
            CHK(g_launch((void *)(uintptr_t)g->f_gemv_bf16_hc_post,
                         (unsigned)((n + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        } else {
            int fmt = l->ob_fmt, G1 = 1;
            uint64_t codes = l->ob_w, scales = l->ob_scales, lut = g->pair4_lut;
            uint64_t qx = g->oa_q, qu = g->oa_u, qs = g->oa_s;
            void *a[] = { &fmt, &K, &G1, &n, &oc, &codes, &scales, &lut, &qx, &qu, &qs,
                          &zero, &zero, &post_a, &comb_a, &x_ptr };
            uint64_t qfn = (fmt == 2) ? (K == 1 ? g->f_gemv_quant_p4_k1
                                         : (K <= 4 ? g->f_gemv_quant_p4_k4
                                         : (K <= 6 ? g->f_gemv_quant_p4_k6 : g->f_gemv_quant)))
                                      : g->f_gemv_quant;
            CHK(g_launch((void *)(uintptr_t)qfn,
                         (unsigned)((n + 3) / 4), 1, 1, 128, 1, 1, 0, stream, a, NULL));
        }
    }

    /* Optional View index mask */
    if (idx_k >= 0 && sel_ptr != 0 && view_index_ptr != 0) {
        void *av[] = { &K, &idx_top, &idx_k, &n_idx, &pos0, &ratio, &sel_ptr, &view_index_ptr };
        CHK(g_launch((void *)(uintptr_t)g->f_view_index,
                     (unsigned)((idx_top + 255) / 256), (unsigned)K, 1, 256, 1, 1, 0, stream, av, NULL));
    }

    return 0;
}

int fm_c_route(uint64_t stream_u, const GlobalDesc *g, const LayerDesc *l, int K,
               uint64_t x_ptr, uint64_t pre_ptr, int fuse) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t zero = 0;
    int n = g->n, hc = g->hc, use_pre = (pre_ptr != 0) ? 1 : 0;
    float eps = g->eps;
    uint64_t nw = l->ffn_norm, xf = l->moe_x;
    void *a0[] = { &K, &n, &hc, &use_pre, &x_ptr, &pre_ptr, &nw, &eps, &xf, &zero, &zero };
    CHK(g_launch((void *)(uintptr_t)g->f_hc_pre_norm,
                 (unsigned)K, 1, 1, 512, 1, 1, 0, stream, a0, NULL));

    int experts = g->experts, w_f32 = l->router_f32;
    uint64_t gi = l->gate_inp, logits = g->router_logits;
    int top_k = g->top_experts;
    float w_scale = g->weights_scale;
    uint64_t pb = l->probs_b, ids_out = l->moe_ids, w_out = l->moe_w;

    if (fuse) {
        int mf = l->hc_ffn_f32, sh = g->sinkhorn;
        float he = g->hc_eps;
        uint64_t fn = l->hc_ffn_fn, base = l->hc_ffn_base, scale = l->hc_ffn_scale;
        uint64_t pd = g->part_dot, ps = g->part_sq;
        uint64_t pre = g->pre_f, post = g->post_f, comb = g->comb_f;
        void *a[] = { &w_f32, &gi, &xf, &logits, &mf, &x_ptr, &fn, &pd, &ps };
        CHK(g_launch((void *)(uintptr_t)g->f_route_dots,
                     (384 + 4) / 5 + 6 * 32, 1, (unsigned)K, 160, 1, 1, 0, stream, a, NULL));
        void *b[] = { &K, &w_scale, &logits, &pb, &ids_out, &w_out,
                      &base, &scale, &eps, &he, &sh, &pd, &ps, &pre, &post, &comb };
        return g_launch((void *)(uintptr_t)g->f_route_finish,
                        (unsigned)K, 2, 1, 128, 1, 1, 0, stream, b, NULL);
    }
    void *a1[] = { &K, &experts, &n, &w_f32, &gi, &xf, &logits };
    CHK(g_launch((void *)(uintptr_t)g->f_gemv_router,
                 (unsigned)((experts + 1) / 2), (unsigned)K, 1, 64, 1, 1, 0, stream, a1, NULL));

    void *a2[] = { &K, &experts, &top_k, &w_scale, &logits, &pb, &ids_out, &w_out };
    return g_launch((void *)(uintptr_t)g->f_router_top6,
                    (unsigned)K, 1, 1, 128, 1, 1, 0, stream, a2, NULL);
}

int fm_c_hc_mix_ffn(uint64_t stream_u, const GlobalDesc *g, const LayerDesc *l, int K, uint64_t x_ptr) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t zero = 0;
    int wide = g->hc * g->n, splits = g->hc_splits, w_f32 = l->hc_ffn_f32, sh = g->sinkhorn;
    float eps = g->eps, hc_eps = g->hc_eps;
    uint64_t w_fn = l->hc_ffn_fn, w_base = l->hc_ffn_base, w_scale = l->hc_ffn_scale;
    uint64_t pd = g->part_dot, ps = g->part_sq, dc = g->done_cnt;
    uint64_t pre_f = g->pre_f, post_f = g->post_f, comb_f = g->comb_f;
    void *a[] = { &K, &wide, &splits, &w_f32, &x_ptr, &w_fn, &w_base, &w_scale,
                  &eps, &hc_eps, &sh, &pd, &ps, &dc, &pre_f, &post_f, &comb_f, &zero };
    return g_launch((void *)(uintptr_t)g->f_hc_mix,
                    (unsigned)splits, 6, (unsigned)K,
                     (wide == 20480 && splits == 32) ? 160 : 256, 1, 1, 0, stream, a, NULL);
}

int fm_c_hc_post_ffn(uint64_t stream_u, const GlobalDesc *g, int K,
                     uint64_t x_ptr, uint64_t moe_out_ptr, int moe_is_bf16) {
    void *stream = (void *)(uintptr_t)stream_u;
    int n = g->n;
    uint64_t post_f = g->post_f, comb_f = g->comb_f;
    void *a[] = { &K, &n, &moe_is_bf16, &moe_out_ptr, &post_f, &comb_f, &x_ptr };
    return g_launch((void *)(uintptr_t)g->f_hc_post,
                    (unsigned)((n + 255) / 256), (unsigned)K, 1, 256, 1, 1, 0, stream, a, NULL);
}

int fm_c_head(uint64_t stream_u, const GlobalDesc *g, int K,
              uint64_t x_ptr, uint64_t pre_ptr, uint64_t out_hidden_ptr, uint64_t out_logits_ptr) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t zero = 0;
    int n = g->n, hc = g->hc, use_pre = (pre_ptr != 0) ? 1 : 0;
    float eps = g->eps;
    uint64_t nw = g->output_norm;
    void *a0[] = { &K, &n, &hc, &use_pre, &x_ptr, &pre_ptr, &nw, &eps, &out_hidden_ptr, &zero, &zero };
    CHK(g_launch((void *)(uintptr_t)g->f_hc_pre_norm,
                 (unsigned)K, 1, 1, 512, 1, 1, 0, stream, a0, NULL));

    int R = g->vocab, wpb = (R <= 1024) ? 2 : 4;
    uint64_t w = g->output;
    void *a1[] = { &K, &R, &n, &w, &out_hidden_ptr, &out_logits_ptr, &zero };
    return g_launch((void *)(uintptr_t)g->f_gemv_bf16,
                    (unsigned)((R + wpb - 1) / wpb), 1, 1, (unsigned)(wpb * 32), 1, 1, 0, stream, a1, NULL);
}

static int fm_c_topk_radix(
    void *stream, const GlobalDesc *g, int K, int N, int M, int64_t pos0, int ratio,
    int is_blocks, int bs, uint64_t scores_ptr, uint64_t row_map_ptr, int sentinel_val, uint64_t out_ptr
) {
    if (M > 2048) return -1;
    CHK(g_memset32(g->idx_hist1, 0u, (size_t)K * 4096u, stream));
    CHK(g_memset32(g->idx_meta,  0u, (size_t)K * 16u,   stream));
    int use_rm = (row_map_ptr != 0) ? 1 : 0;
    int n_blocks = (N + 2047) / 2048;
    if (n_blocks < 1) n_blocks = 1;
    if (n_blocks > 128) n_blocks = 128;
    uint64_t h1 = g->idx_hist1, h2 = g->idx_hist2, h3 = g->idx_hist3, meta = g->idx_meta;
    void *a1[] = { &K, &N, &M, &pos0, &ratio, &is_blocks, &bs, &use_rm, &scores_ptr, &h1, &h2, &h3, &meta };
    CHK(g_launch((void *)(uintptr_t)g->f_topk_p1, (unsigned)n_blocks, (unsigned)K, 1, 256, 1, 1, 0, stream, a1, NULL));
    void *a2[] = { &K, &N, &M, &pos0, &ratio, &is_blocks, &bs, &use_rm, &scores_ptr, &h2, &meta, &out_ptr };
    CHK(g_launch((void *)(uintptr_t)g->f_topk_p2, (unsigned)n_blocks, (unsigned)K, 1, 256, 1, 1, 0, stream, a2, NULL));
    void *a3[] = { &K, &N, &M, &pos0, &ratio, &is_blocks, &bs, &use_rm, &scores_ptr, &h3, &meta, &out_ptr };
    CHK(g_launch((void *)(uintptr_t)g->f_topk_p3, (unsigned)n_blocks, (unsigned)K, 1, 256, 1, 1, 0, stream, a3, NULL));
    void *a4[] = { &K, &N, &M, &pos0, &ratio, &is_blocks, &bs, &use_rm, &scores_ptr, &meta, &out_ptr };
    CHK(g_launch((void *)(uintptr_t)g->f_topk_p4, (unsigned)n_blocks, (unsigned)K, 1, 256, 1, 1, 0, stream, a4, NULL));
    void *a5[] = { &K, &N, &M, &sentinel_val, &row_map_ptr, &meta, &out_ptr };
    return g_launch((void *)(uintptr_t)g->f_topk_finish, 1, (unsigned)K, 1, 512, 1, 1, 0, stream, a5, NULL);
}

int fm_c_indexer(
    uint64_t stream_u, const GlobalDesc *g, int K, int64_t pos0, int ratio,
    int seen, int idx_top, int pick, int within, int cand_blocks, int bs, int use_tc,
    uint64_t keys_ptr, uint64_t cand_in_ptr, uint64_t sel_out_ptr, uint64_t cand_out_ptr
) {
    void *stream = (void *)(uintptr_t)stream_u;
    uint64_t iq = g->iq, iw = g->iw;
    int nb_max = (seen > 0) ? ((seen + bs - 1) / bs) : 0;
    if (within && cand_in_ptr != 0 && nb_max > cand_blocks) {
        int CB = cand_blocks;
        int M = CB * bs;
        uint64_t sc = g->idx_cand_scores, rw = g->idx_cand_rows;
        if (use_tc) {
            int tpb = (CB >= 1024) ? 2 : 1;
            int n_blocks = (CB + 4 * tpb - 1) / (4 * tpb);
            void *ac[] = { &K, &seen, &pos0, &ratio, &CB, &tpb, &iq, &iw, &keys_ptr, &cand_in_ptr, &sc, &rw };
            CHK(g_launch((void *)(uintptr_t)g->f_idx_cand_tc, (unsigned)n_blocks, (unsigned)K, 1, 128, 1, 1, 0, stream, ac, NULL));
        } else {
            int tpb = (CB >= 1024) ? 2 : 1;
            int n_blocks = (CB + 2 * tpb - 1) / (2 * tpb);
            void *ac[] = { &K, &seen, &pos0, &ratio, &CB, &tpb, &iq, &iw, &keys_ptr, &cand_in_ptr, &sc, &rw };
            CHK(g_launch((void *)(uintptr_t)g->f_idx_cand_fp32, (unsigned)n_blocks, (unsigned)K, 1, 128, 1, 1, 0, stream, ac, NULL));
        }
        int sent = (seen > idx_top) ? seen : idx_top;
        return fm_c_topk_radix(stream, g, K, M, idx_top, pos0, ratio, 0, bs, sc, rw, sent, sel_out_ptr);
    }
    uint64_t sc = g->idx_scores;
    uint64_t bsc = (pick && nb_max > 0) ? g->idx_blk_scores : 0;
    if (use_tc && K <= 9) {
        int tpb = (seen >= 65536) ? 8 : ((seen >= 16384) ? 4 : 2);
        int n_blocks = (seen + 32 * tpb - 1) / (32 * tpb);
        unsigned bdim = (K == 1) ? 128u : (unsigned)(K * 32);
        void *af[] = { &K, &seen, &pos0, &ratio, &pick, &bs, &nb_max, &tpb, &iq, &iw, &keys_ptr, &sc, &bsc };
        CHK(g_launch((void *)(uintptr_t)g->f_idx_full_tc, (unsigned)n_blocks, 1, 1, bdim, 1, 1, 0, stream, af, NULL));
    } else {
        int tpb = (seen >= 65536) ? 4 : ((seen >= 16384) ? 2 : 1);
        int n_blocks = (seen + 16 * tpb - 1) / (16 * tpb);
        void *af[] = { &K, &seen, &pos0, &ratio, &pick, &bs, &nb_max, &tpb, &iq, &iw, &keys_ptr, &sc, &bsc };
        CHK(g_launch((void *)(uintptr_t)g->f_idx_full_fp32, (unsigned)n_blocks, (unsigned)K, 1, 128, 1, 1, 0, stream, af, NULL));
    }
    if (pick && nb_max > cand_blocks && cand_out_ptr != 0) {
        CHK(fm_c_topk_radix(stream, g, K, nb_max, cand_blocks, pos0, ratio, 1, bs, bsc, 0, 0, cand_out_ptr));
    }
    if (seen > idx_top) {
        CHK(fm_c_topk_radix(stream, g, K, seen, idx_top, pos0, ratio, 0, bs, sc, 0, 0, sel_out_ptr));
    }
    return 0;
}
"""


class _GlobalDesc(ctypes.Structure):
    _fields_ = [
        ("f_hc_mix", ctypes.c_uint64),
        ("f_hc_attn_finish", ctypes.c_uint64),
        ("f_hc_pre_norm", ctypes.c_uint64),
        ("f_hc_post", ctypes.c_uint64),
        ("f_qr_kv_norm_rope", ctypes.c_uint64),
        ("f_comp_pool", ctypes.c_uint64),
        ("f_comp_ring", ctypes.c_uint64),
        ("f_idx_k_store", ctypes.c_uint64),
        ("f_attention", ctypes.c_uint64),
        ("f_attention_p1", ctypes.c_uint64),
        ("f_attention_mla_tc_p1", ctypes.c_uint64),
        ("f_attention_p2", ctypes.c_uint64),
        ("f_attn_dots", ctypes.c_uint64),
        ("f_attn_norm_finish", ctypes.c_uint64),
        ("f_route_dots", ctypes.c_uint64),
        ("f_route_finish", ctypes.c_uint64),
        ("f_gemv_router", ctypes.c_uint64),
        ("f_router_top6", ctypes.c_uint64),
        ("f_gemv_bf16_scale", ctypes.c_uint64),
        ("f_engram_gate_add", ctypes.c_uint64),
        ("f_embed_expand", ctypes.c_uint64),
        ("f_view_tap", ctypes.c_uint64),
        ("f_view_index", ctypes.c_uint64),
        ("f_gemv_bf16", ctypes.c_uint64),
        ("f_gemv_bf16_pair", ctypes.c_uint64),
        ("f_gemv_bf16_qb_rope", ctypes.c_uint64),
        ("f_gemv_quant_qb_rope", ctypes.c_uint64),
        ("f_gemv_quant_qb_rope_p4_k1", ctypes.c_uint64),
        ("f_gemv_quant_qb_rope_p4_k4", ctypes.c_uint64),
        ("f_gemv_quant_qb_rope_p4_k6", ctypes.c_uint64),
        ("f_gemv_bf16_grouped", ctypes.c_uint64),
        ("f_gemv_quant", ctypes.c_uint64),
        ("f_gemv_quant_p4_k1", ctypes.c_uint64),
        ("f_gemv_quant_p4_k4", ctypes.c_uint64),
        ("f_gemv_quant_p4_k6", ctypes.c_uint64),
        ("f_gemv_bf16_hc_post", ctypes.c_uint64),
        ("f_quantize_vec", ctypes.c_uint64),
        ("f_idx_full_tc", ctypes.c_uint64),
        ("f_idx_cand_tc", ctypes.c_uint64),
        ("f_idx_full_fp32", ctypes.c_uint64),
        ("f_idx_cand_fp32", ctypes.c_uint64),
        ("f_topk_p1", ctypes.c_uint64),
        ("f_topk_p2", ctypes.c_uint64),
        ("f_topk_p3", ctypes.c_uint64),
        ("f_topk_p4", ctypes.c_uint64),
        ("f_topk_finish", ctypes.c_uint64),
        ("n", ctypes.c_int32),
        ("hc", ctypes.c_int32),
        ("rank", ctypes.c_int32),
        ("head", ctypes.c_int32),
        ("heads", ctypes.c_int32),
        ("groups", ctypes.c_int32),
        ("out_rank", ctypes.c_int32),
        ("rot", ctypes.c_int32),
        ("window", ctypes.c_int32),
        ("idx_head", ctypes.c_int32),
        ("idx_heads", ctypes.c_int32),
        ("idx_top", ctypes.c_int32),
        ("experts", ctypes.c_int32),
        ("top_experts", ctypes.c_int32),
        ("vocab", ctypes.c_int32),
        ("hc_splits", ctypes.c_int32),
        ("sinkhorn", ctypes.c_int32),
        ("use_quant", ctypes.c_int32),
        ("embd_is_bf16", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("hc_eps", ctypes.c_float),
        ("weights_scale", ctypes.c_float),
        ("idx_scale", ctypes.c_float),
        ("engram_scale", ctypes.c_float),
        ("_pad1", ctypes.c_float),
        ("token_embd", ctypes.c_uint64),
        ("output_norm", ctypes.c_uint64),
        ("output", ctypes.c_uint64),
        ("freq_plain", ctypes.c_uint64),
        ("freq_yarn", ctypes.c_uint64),
        ("pair4_lut", ctypes.c_uint64),
        ("part_dot", ctypes.c_uint64),
        ("part_sq", ctypes.c_uint64),
        ("done_cnt", ctypes.c_uint64),
        ("pre_a", ctypes.c_uint64),
        ("post_a", ctypes.c_uint64),
        ("comb_a", ctypes.c_uint64),
        ("pre_f", ctypes.c_uint64),
        ("post_f", ctypes.c_uint64),
        ("comb_f", ctypes.c_uint64),
        ("xa_bf", ctypes.c_uint64),
        ("qa", ctypes.c_uint64),
        ("kv", ctypes.c_uint64),
        ("comp_kv", ctypes.c_uint64),
        ("comp_gate", ctypes.c_uint64),
        ("comp_lat_bf", ctypes.c_uint64),
        ("comp_ik", ctypes.c_uint64),
        ("qr_bf", ctypes.c_uint64),
        ("q", ctypes.c_uint64),
        ("iq", ctypes.c_uint64),
        ("iw", ctypes.c_uint64),
        ("att_bf", ctypes.c_uint64),
        ("out_a_bf", ctypes.c_uint64),
        ("router_logits", ctypes.c_uint64),
        ("eng_kv", ctypes.c_uint64),
        ("qr_q", ctypes.c_uint64),
        ("qr_u", ctypes.c_uint64),
        ("qr_s", ctypes.c_uint64),
        ("att_q", ctypes.c_uint64),
        ("att_u", ctypes.c_uint64),
        ("att_s", ctypes.c_uint64),
        ("oa_q", ctypes.c_uint64),
        ("oa_u", ctypes.c_uint64),
        ("oa_s", ctypes.c_uint64),
        ("idx_scores", ctypes.c_uint64),
        ("idx_blk_scores", ctypes.c_uint64),
        ("idx_cand_scores", ctypes.c_uint64),
        ("idx_cand_rows", ctypes.c_uint64),
        ("idx_hist1", ctypes.c_uint64),
        ("idx_hist2", ctypes.c_uint64),
        ("idx_hist3", ctypes.c_uint64),
        ("idx_meta", ctypes.c_uint64),
        ("att_part_top", ctypes.c_uint64),
        ("att_part_tot", ctypes.c_uint64),
        ("att_part_acc", ctypes.c_uint64),
        ("use_mla_tc_attn", ctypes.c_int32),
    ]


class _LayerDesc(ctypes.Structure):
    _fields_ = [
        ("own_kv", ctypes.c_int32),
        ("own_idx", ctypes.c_int32),
        ("ratio", ctypes.c_int32),
        ("has_comp_gate", ctypes.c_int32),
        ("yarn", ctypes.c_int32),
        ("hc_attn_f32", ctypes.c_int32),
        ("hc_ffn_f32", ctypes.c_int32),
        ("router_f32", ctypes.c_int32),
        ("qb_fmt", ctypes.c_int32),
        ("oa_fmt", ctypes.c_int32),
        ("ob_fmt", ctypes.c_int32),
        ("engram_cols", ctypes.c_int32),
        ("hc_attn_fn", ctypes.c_uint64),
        ("hc_attn_base", ctypes.c_uint64),
        ("hc_attn_scale", ctypes.c_uint64),
        ("attn_norm", ctypes.c_uint64),
        ("q_a", ctypes.c_uint64),
        ("kv", ctypes.c_uint64),
        ("comp_kv", ctypes.c_uint64),
        ("comp_gate", ctypes.c_uint64),
        ("q_a_norm", ctypes.c_uint64),
        ("kv_a_norm", ctypes.c_uint64),
        ("comp_norm", ctypes.c_uint64),
        ("idx_k", ctypes.c_uint64),
        ("idx_k_norm", ctypes.c_uint64),
        ("qb_w", ctypes.c_uint64),
        ("qb_scales", ctypes.c_uint64),
        ("idx_q_b", ctypes.c_uint64),
        ("idx_proj", ctypes.c_uint64),
        ("attn_sinks", ctypes.c_uint64),
        ("oa_w", ctypes.c_uint64),
        ("oa_scales", ctypes.c_uint64),
        ("ob_w", ctypes.c_uint64),
        ("ob_scales", ctypes.c_uint64),
        ("ffn_norm", ctypes.c_uint64),
        ("gate_inp", ctypes.c_uint64),
        ("probs_b", ctypes.c_uint64),
        ("hc_ffn_fn", ctypes.c_uint64),
        ("hc_ffn_base", ctypes.c_uint64),
        ("hc_ffn_scale", ctypes.c_uint64),
        ("engram_kv", ctypes.c_uint64),
        ("engram_gate", ctypes.c_uint64),
        ("moe_x", ctypes.c_uint64),
        ("moe_ids", ctypes.c_uint64),
        ("moe_w", ctypes.c_uint64),
    ]


_FM_CDISPATCH_LIB: ctypes.CDLL | None = None


def _get_fm_cdispatch_lib() -> ctypes.CDLL:
    global _FM_CDISPATCH_LIB
    if _FM_CDISPATCH_LIB is not None:
        return _FM_CDISPATCH_LIB
    tag = hashlib.sha256(_FM_CDISPATCH_C.encode()).hexdigest()[:16]
    from blood.colab import stage
    home = Path(tempfile.gettempdir()) / f"fm_cdispatch_{os.getuid()}"
    home.mkdir(mode=0o700, exist_ok=True)
    stage._verify_private_dir(str(home))
    so = home / f"fm_cdispatch_{tag}.so"
    if not so.exists():
        src = home / f"fm_cdispatch_{tag}.{os.getpid()}.c"
        part = home / f"fm_cdispatch_{tag}.{os.getpid()}.so"
        src.write_text(_FM_CDISPATCH_C)
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(src), "-o", str(part), "-ldl"],
            check=True,
        )
        part.replace(so)
        src.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(so))
    u64, i32, i64, vp = ctypes.c_uint64, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    lib.fm_c_init.argtypes = []
    lib.fm_c_init.restype = i32
    lib.fm_c_embed.argtypes = [u64, vp, i32, u64, u64]
    lib.fm_c_embed.restype = i32
    lib.fm_c_engram.argtypes = [u64, vp, vp, i32, u64, u64]
    lib.fm_c_engram.restype = i32
    lib.fm_c_attn_pre_idx.argtypes = [
        u64, vp, vp, i32, i64, i32, u64, u64, u64, u64, u64, i32, u64, u64, u64, i32, i32, i32
    ]
    lib.fm_c_attn_pre_idx.restype = i32
    lib.fm_c_attn_post_idx.argtypes = [u64, vp, vp, i32, i64, i32, u64, u64, u64, u64, u64, i32, i32]
    lib.fm_c_attn_post_idx.restype = i32
    lib.fm_c_route.argtypes = [u64, vp, vp, i32, u64, u64, i32]
    lib.fm_c_route.restype = i32
    lib.fm_c_hc_mix_ffn.argtypes = [u64, vp, vp, i32, u64]
    lib.fm_c_hc_mix_ffn.restype = i32
    lib.fm_c_hc_post_ffn.argtypes = [u64, vp, i32, u64, u64, i32]
    lib.fm_c_hc_post_ffn.restype = i32
    lib.fm_c_head.argtypes = [u64, vp, i32, u64, u64, u64, u64]
    lib.fm_c_head.restype = i32
    lib.fm_c_indexer.argtypes = [
        u64, vp, i32, i64, i32, i32, i32, i32, i32, i32, i32, i32, u64, u64, u64, u64
    ]
    lib.fm_c_indexer.restype = i32
    rc = lib.fm_c_init()
    if rc != 0:
        raise RuntimeError(f"fm_c_init failed with code {rc}")
    _FM_CDISPATCH_LIB = lib
    return lib


class _FastModelCDispatch:
    """Thin C-level cuLaunchKernel batcher bound to a FastModel instance."""

    def __init__(self, model: FastModel) -> None:
        self.lib = _get_fm_cdispatch_lib()
        cfg = model.cfg
        fm_e = model.fm_launch.entry
        fk_e = model.fk.launch.entry
        self._keep: list[torch.Tensor] = []

        def _c(t: torch.Tensor | None) -> int:
            if t is None:
                return 0
            if not t.is_contiguous():
                t = t.contiguous()
                self._keep.append(t)
            return int(t.data_ptr())

        g = _GlobalDesc()
        g.f_hc_mix = int(fm_e["hc_mix_any_fm"].value)
        g.f_hc_attn_finish = int(fm_e["hc_attn_finish_fm"].value)
        g.f_hc_pre_norm = int(fm_e["hc_pre_norm_fm"].value)
        g.f_hc_post = int(fm_e["hc_post_fm"].value)
        g.f_qr_kv_norm_rope = int(fm_e["qr_kv_norm_rope_fm"].value)
        g.f_comp_pool = int(fm_e["compress_pool_norm_rope_fm"].value)
        g.f_comp_ring = int(fm_e["compress_ring_update_fm"].value)
        g.f_idx_k_store = int(fm_e["idx_k_norm_rope_store_fm"].value)
        g.f_attention = int(fm_e["attention_fm"].value)
        g.f_attention_p1 = int(fm_e["attention_fm_split_p1"].value)
        g.f_attention_mla_tc_p1 = int(fm_e["attention_fm_mla_tc_p1"].value)
        g.f_attention_p2 = int(fm_e["attention_fm_split_p2"].value)
        g.f_attn_dots = int(fm_e["attn_dots_fm"].value)
        g.f_attn_norm_finish = int(fm_e["attn_norm_finish_fm"].value)
        g.f_route_dots = int(fm_e["route_dots_fm"].value)
        g.f_route_finish = int(fm_e["route_finish_fm"].value)
        g.f_gemv_router = int(fm_e["gemv_router_fm"].value)
        g.f_router_top6 = int(fm_e["router_top6_fm"].value)
        g.f_gemv_bf16_scale = int(fm_e["gemv_bf16_scale_fm"].value)
        g.f_engram_gate_add = int(fm_e["engram_gate_add_fm"].value)
        g.f_embed_expand = int(fm_e["embed_expand_fm"].value)
        g.f_view_tap = int(fm_e["view_tap_mean_fm"].value)
        g.f_view_index = int(fm_e["view_index_mask_fm"].value)
        g.f_gemv_bf16 = int(fk_e["gemv_bf16"].value)
        g.f_gemv_bf16_pair = int(fk_e["gemv_bf16_pair"].value)
        g.f_gemv_bf16_qb_rope = int(fk_e["gemv_bf16_qb_rope"].value)
        g.f_gemv_quant_qb_rope = int(fk_e["gemv_quant_qb_rope"].value)
        g.f_gemv_quant_qb_rope_p4_k1 = int(fk_e["gemv_quant_qb_rope_p4_k1"].value)
        g.f_gemv_quant_qb_rope_p4_k4 = int(fk_e["gemv_quant_qb_rope_p4_k4"].value)
        g.f_gemv_quant_qb_rope_p4_k6 = int(fk_e["gemv_quant_qb_rope_p4_k6"].value)
        g.f_gemv_bf16_grouped = int(fk_e["gemv_bf16_grouped"].value)
        g.f_gemv_quant = int(fk_e["gemv_quant"].value)
        g.f_gemv_quant_p4_k1 = int(fk_e["gemv_quant_p4_k1"].value)
        g.f_gemv_quant_p4_k4 = int(fk_e["gemv_quant_p4_k4"].value)
        g.f_gemv_quant_p4_k6 = int(fk_e["gemv_quant_p4_k6"].value)
        g.f_gemv_bf16_hc_post = int(fk_e["gemv_bf16_hc_post"].value)
        g.f_quantize_vec = int(fk_e["quantize_vec"].value)
        g.f_idx_full_tc = int(fm_e["indexer_score_full_tc_32x128"].value)
        g.f_idx_cand_tc = int(fm_e["indexer_score_cand_tc_32x128"].value)
        g.f_idx_full_fp32 = int(fm_e["indexer_score_full_32x128"].value)
        g.f_idx_cand_fp32 = int(fm_e["indexer_score_cand_32x128"].value)
        g.f_topk_p1 = int(fm_e["topk_radix_p1"].value)
        g.f_topk_p2 = int(fm_e["topk_radix_p2"].value)
        g.f_topk_p3 = int(fm_e["topk_radix_p3"].value)
        g.f_topk_p4 = int(fm_e["topk_radix_p4"].value)
        g.f_topk_finish = int(fm_e["topk_finish_sort"].value)

        g.n = cfg.n
        g.hc = cfg.hc
        g.rank = cfg.rank
        g.head = cfg.head
        g.heads = cfg.heads
        g.groups = cfg.groups
        g.out_rank = cfg.out_rank
        g.rot = cfg.rot
        g.window = cfg.window
        g.idx_head = cfg.idx_head
        g.idx_heads = cfg.idx_heads
        g.idx_top = cfg.idx_top
        g.experts = cfg.experts
        g.top_experts = cfg.top_experts
        g.vocab = cfg.vocab
        g.hc_splits = model._hc_splits
        g.sinkhorn = cfg.sinkhorn
        g.use_quant = 1 if model.dense_format != "bf16" else 0
        g.embd_is_bf16 = 1 if model.token_embd.dtype == torch.bfloat16 else 0

        g.eps = float(cfg.eps)
        g.hc_eps = float(cfg.hc_eps)
        g.weights_scale = float(cfg.weights_scale)
        g.idx_scale = float(model._idx_scale)
        g.engram_scale = float(model._engram_scale)

        g.token_embd = _c(model.token_embd)
        g.output_norm = _c(model.output_norm)
        g.output = _c(model.output)
        g.freq_plain = _c(model._freq_plain_c)
        g.freq_yarn = _c(model._freq_yarn_c)
        g.pair4_lut = _c(model.fk._pair4_lut)

        g.part_dot = _c(model._part_dot)
        g.part_sq = _c(model._part_sq)
        g.done_cnt = _c(model._done_cnt)
        g.pre_a = _c(model._pre_a)
        g.post_a = _c(model._post_a)
        g.comb_a = _c(model._comb_a)
        g.pre_f = _c(model._pre_f)
        g.post_f = _c(model._post_f)
        g.comb_f = _c(model._comb_f)
        g.xa_bf = _c(model._xa_bf)
        g.qa = _c(model._qa)
        g.kv = _c(model._kv)
        g.comp_kv = _c(model._comp_kv)
        g.comp_gate = _c(model._comp_gate)
        g.comp_lat_bf = _c(model._comp_lat_bf)
        g.comp_ik = _c(model._comp_ik)
        g.qr_bf = _c(model._qr_bf)
        g.q = _c(model._q)
        g.iq = _c(model._iq)
        g.iw = _c(model._iw)
        g.att_bf = _c(model._att_bf)
        g.out_a_bf = _c(model._out_a_bf)
        g.router_logits = _c(model._router_logits)
        g.eng_kv = _c(model._eng_kv)

        g.qr_q = _c(model._qr_q)
        g.qr_u = _c(model._qr_u)
        g.qr_s = _c(model._qr_s)
        g.att_q = _c(model._att_q)
        g.att_u = _c(model._att_u)
        g.att_s = _c(model._att_s)
        g.oa_q = _c(model._oa_q)
        g.oa_u = _c(model._oa_u)
        g.oa_s = _c(model._oa_s)
        g.att_part_top = _c(model._att_part_top)
        g.att_part_tot = _c(model._att_part_tot)
        g.att_part_acc = _c(model._att_part_acc)
        g.use_mla_tc_attn = 1 if getattr(model, "use_mla_tc_attn", True) else 0

        self.g = g
        self.g_ptr = ctypes.addressof(self.g)
        self.sync_indexer(model.indexer)

        LayerArr = _LayerDesc * cfg.layers
        self.layers = LayerArr()
        self.l_ptrs: list[int] = []
        base_addr = ctypes.addressof(self.layers)
        stride = ctypes.sizeof(_LayerDesc)
        for L in range(cfg.layers):
            lw = model.layers[L]
            ld = self.layers[L]
            ratio = cfg.compress_ratios[L]
            ld.own_kv = 1 if cfg.own_kv[L] else 0
            ld.own_idx = 1 if cfg.own_idx[L] else 0
            ld.ratio = ratio
            ld.has_comp_gate = 1 if (ratio > 1 and lw.comp_gate is not None) else 0
            ld.yarn = 1 if ratio != 0 else 0
            ld.hc_attn_f32 = 1 if lw.hc_attn_fn.dtype == torch.float32 else 0
            ld.hc_ffn_f32 = 1 if lw.hc_ffn_fn.dtype == torch.float32 else 0
            ld.router_f32 = 1 if lw.gate_inp.dtype == torch.float32 else 0

            qm_qb = model._qm_qb[L]
            qm_oa = model._qm_out_a[L]
            qm_ob = model._qm_out_b[L]
            ld.qb_fmt = 0 if qm_qb.fmt == "bf16" else FMT_ID[qm_qb.fmt]
            ld.oa_fmt = 0 if qm_oa.fmt == "bf16" else FMT_ID[qm_oa.fmt]
            ld.ob_fmt = 0 if qm_ob.fmt == "bf16" else FMT_ID[qm_ob.fmt]
            ld.engram_cols = int(lw.engram_kv.shape[1]) if lw.engram_kv is not None else 0

            ld.hc_attn_fn = _c(lw.hc_attn_fn)
            ld.hc_attn_base = _c(lw.hc_attn_base)
            ld.hc_attn_scale = _c(lw.hc_attn_scale)
            ld.attn_norm = _c(lw.attn_norm)
            ld.q_a = _c(lw.q_a)
            ld.kv = _c(lw.kv)
            ld.comp_kv = _c(lw.comp_kv)
            ld.comp_gate = _c(lw.comp_gate)
            ld.q_a_norm = _c(lw.q_a_norm)
            ld.kv_a_norm = _c(lw.kv_a_norm)
            ld.comp_norm = _c(lw.comp_norm)
            ld.idx_k = _c(lw.idx_k)
            ld.idx_k_norm = _c(lw.idx_k_norm)
            ld.qb_w = _c(qm_qb.bf16 if ld.qb_fmt == 0 else qm_qb.codes)
            ld.qb_scales = _c(None if ld.qb_fmt == 0 else qm_qb.scales)
            qm_iq = model._qm_iq[L]
            ld.idx_q_b = _c(qm_iq.bf16 if qm_iq is not None else None)
            ld.idx_proj = _c(lw.idx_proj)
            ld.attn_sinks = _c(lw.attn_sinks)
            ld.oa_w = _c(qm_oa.bf16 if ld.oa_fmt == 0 else qm_oa.codes)
            ld.oa_scales = _c(None if ld.oa_fmt == 0 else qm_oa.scales)
            ld.ob_w = _c(qm_ob.bf16 if ld.ob_fmt == 0 else qm_ob.codes)
            ld.ob_scales = _c(None if ld.ob_fmt == 0 else qm_ob.scales)
            ld.ffn_norm = _c(lw.ffn_norm)
            ld.gate_inp = _c(lw.gate_inp)
            ld.probs_b = _c(lw.probs_b)
            ld.hc_ffn_fn = _c(lw.hc_ffn_fn)
            ld.hc_ffn_base = _c(lw.hc_ffn_base)
            ld.hc_ffn_scale = _c(lw.hc_ffn_scale)
            ld.engram_kv = _c(lw.engram_kv)
            ld.engram_gate = _c(lw.engram_gate)
            ld.moe_x = _c(model._moe_x[L])
            ld.moe_ids = _c(model._moe_ids[L])
            ld.moe_w = _c(model._moe_w[L])
            self.l_ptrs.append(base_addr + L * stride)

    @staticmethod
    def _chk(rc: int) -> None:
        if rc:
            raise RuntimeError(f"CUDA C dispatch error {rc}")

    def sync_indexer(self, idxr: FastIndexer) -> None:
        g = self.g
        g.idx_scores = int(idxr._scores.data_ptr())
        g.idx_blk_scores = int(idxr._blk_scores.data_ptr())
        g.idx_cand_scores = int(idxr._cand_scores.data_ptr())
        g.idx_cand_rows = int(idxr._cand_rows.data_ptr())
        g.idx_hist1 = int(idxr._hist1.data_ptr())
        g.idx_hist2 = int(idxr._hist2.data_ptr())
        g.idx_hist3 = int(idxr._hist3.data_ptr())
        g.idx_meta = int(idxr._meta.data_ptr())
        self.idx_max_rows = int(idxr._scores.shape[1])
        self.idx_max_blk = int(idxr._blk_scores.shape[1])
        self.idx_max_cand = int(idxr._cand_scores.shape[1])
        self._idx_gen = idxr._gen

    def embed(self, stream: int, K: int, ids_ptr: int, out_ptr: int) -> None:
        self._chk(self.lib.fm_c_embed(stream, self.g_ptr, K, ids_ptr, out_ptr))

    def engram(self, stream: int, L: int, K: int, x_ptr: int, rows_bf_ptr: int) -> None:
        self._chk(self.lib.fm_c_engram(stream, self.g_ptr, self.l_ptrs[L], K, x_ptr, rows_bf_ptr))

    def attn_pre_idx(
        self,
        stream: int,
        L: int,
        K: int,
        pos0: int,
        raw_cap: int,
        raw_ptr: int,
        comp_ptr: int,
        idx_ptr: int,
        st_kv_ptr: int,
        st_gate_ptr: int,
        st_cap: int,
        x_ptr: int,
        pre_ptr: int,
        view_aux_ptr: int,
        tap_k: int,
        n_taps: int,
        need_idx_q: int,
    ) -> None:
        self._chk(self.lib.fm_c_attn_pre_idx(
            stream, self.g_ptr, self.l_ptrs[L], K, pos0, raw_cap,
            raw_ptr, comp_ptr, idx_ptr, st_kv_ptr, st_gate_ptr, st_cap,
            x_ptr, pre_ptr, view_aux_ptr, tap_k, n_taps, need_idx_q,
        ))

    def attn_post_idx(
        self,
        stream: int,
        L: int,
        K: int,
        pos0: int,
        raw_cap: int,
        raw_ptr: int,
        comp_ptr: int,
        sel_ptr: int,
        x_ptr: int,
        view_index_ptr: int,
        idx_k: int,
        n_idx: int,
    ) -> None:
        self._chk(self.lib.fm_c_attn_post_idx(
            stream, self.g_ptr, self.l_ptrs[L], K, pos0, raw_cap,
            raw_ptr, comp_ptr, sel_ptr, x_ptr, view_index_ptr, idx_k, n_idx,
        ))

    def route(self, stream: int, L: int, K: int, x_ptr: int, pre_ptr: int, *, fuse: bool = False) -> None:
        self._chk(self.lib.fm_c_route(stream, self.g_ptr, self.l_ptrs[L], K, x_ptr, pre_ptr, int(fuse)))

    def hc_mix_ffn(self, stream: int, L: int, K: int, x_ptr: int) -> None:
        self._chk(self.lib.fm_c_hc_mix_ffn(stream, self.g_ptr, self.l_ptrs[L], K, x_ptr))

    def hc_post_ffn(self, stream: int, K: int, x_ptr: int, moe_out_ptr: int, moe_is_bf16: int) -> None:
        self._chk(self.lib.fm_c_hc_post_ffn(stream, self.g_ptr, K, x_ptr, moe_out_ptr, moe_is_bf16))

    def head(self, stream: int, K: int, x_ptr: int, pre_ptr: int, out_hidden_ptr: int, out_logits_ptr: int) -> None:
        self._chk(self.lib.fm_c_head(stream, self.g_ptr, K, x_ptr, pre_ptr, out_hidden_ptr, out_logits_ptr))

    def indexer(
        self,
        stream: int,
        K: int,
        pos0: int,
        ratio: int,
        seen: int,
        idx_top: int,
        pick: int,
        within: int,
        cand_blocks: int,
        bs: int,
        use_tc: int,
        keys_ptr: int,
        cand_in_ptr: int,
        sel_out_ptr: int,
        cand_out_ptr: int,
    ) -> None:
        self._chk(self.lib.fm_c_indexer(
            stream, self.g_ptr, K, pos0, ratio, seen, idx_top,
            pick, within, cand_blocks, bs, use_tc,
            keys_ptr, cand_in_ptr, sel_out_ptr, cand_out_ptr,
        ))


# ======================================================================================
# FastIndexer
# ======================================================================================

class FastIndexer:
    """Reusable workspace + kernel wrapper for 210K indexer scoring, candidate blocks & top-k."""

    def __init__(
        self,
        device: str = "cuda",
        max_k: int = 9,
        max_rows: int = 210_064,
        cand_blocks: int = 2048,
        cand_block: int = 8,
        launch: FastModelGpuLaunch | FastModelHostLaunch | None = None,
        fp16_tc: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.max_k = max_k
        self.max_rows = max_rows
        self.cand_blocks = cand_blocks
        self.cand_block = cand_block
        self.fp16_tc = bool(fp16_tc)
        self.launch = launch or (FastModelGpuLaunch() if self.device.type == "cuda" else FastModelHostLaunch())

        nb_cap = (max_rows + max(cand_block, 1) - 1) // max(cand_block, 1)
        m_cand = max(1, cand_blocks * cand_block)
        self._scores = torch.empty((max_k, max_rows), dtype=torch.float32, device=self.device)
        self._blk_scores = torch.empty((max_k, nb_cap), dtype=torch.float32, device=self.device)
        self._cand_scores = torch.empty((max_k, m_cand), dtype=torch.float32, device=self.device)
        self._cand_rows = torch.empty((max_k, m_cand), dtype=torch.int32, device=self.device)
        self._hist1 = torch.empty((max_k, 4096), dtype=torch.int32, device=self.device)
        self._hist2 = torch.empty((max_k, 1024), dtype=torch.int32, device=self.device)
        self._hist3 = torch.empty((max_k, 1024), dtype=torch.int32, device=self.device)
        self._meta = torch.empty((max_k, 16), dtype=torch.int32, device=self.device)
        self._gen = 0

    def _ensure_cap(self, K: int, seen: int, nb_max: int, m_cand: int) -> None:
        """Grows the buffers. All are allocated before any is replaced: the C descriptor holds their
        addresses until ``_gen`` moves, so out of memory halfway must leave the old ones in place."""
        new = {}

        def empty(rows, cols, dtype):
            return torch.empty((rows, cols), dtype=dtype, device=self.device)

        if K > self._scores.shape[0] or seen > self._scores.shape[1]:
            nk = max(K, self._scores.shape[0])
            new["_scores"] = empty(nk, max(seen, self._scores.shape[1]), torch.float32)
            for name in ("_hist1", "_hist2", "_hist3", "_meta"):
                new[name] = empty(nk, getattr(self, name).shape[1], torch.int32)
        if K > self._blk_scores.shape[0] or nb_max > self._blk_scores.shape[1]:
            new["_blk_scores"] = empty(max(K, self._blk_scores.shape[0]), max(nb_max, self._blk_scores.shape[1]), torch.float32)
        if K > self._cand_scores.shape[0] or m_cand > self._cand_scores.shape[1]:
            nk, nm = max(K, self._cand_scores.shape[0]), max(m_cand, self._cand_scores.shape[1])
            new["_cand_scores"] = empty(nk, nm, torch.float32)
            new["_cand_rows"] = empty(nk, nm, torch.int32)
        if new:
            self.__dict__.update(new)
            self._gen += 1

    def score_full(
        self,
        iq: torch.Tensor,
        iw: torch.Tensor,
        keys_fp16: torch.Tensor,
        seen: int,
        pos0: int,
        ratio: int,
        pick: bool = False,
        bs: int = 8,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        K, H, D = iq.shape
        nb_max = (seen + bs - 1) // bs if (pick and seen > 0) else 0
        self._ensure_cap(K, max(seen, 1), max(nb_max, 1), 1)
        scores = self._scores.view(-1)[: K * seen].view(K, seen) if seen > 0 else torch.empty((K, 0), dtype=torch.float32, device=self.device)
        blk_scores = (
            self._blk_scores.view(-1)[: K * nb_max].view(K, nb_max)
            if (pick and nb_max > 0)
            else None
        )
        if seen == 0:
            return scores, blk_scores

        if H == 32 and D == 128 and (not pick or bs == 8):
            if self.fp16_tc and self.device.type == "cuda" and 1 <= K <= 9:
                tiles_per_blk = 8 if seen >= 65536 else (4 if seen >= 16384 else 2)
                n_blocks = (seen + 32 * tiles_per_blk - 1) // (32 * tiles_per_blk)
                bdim = 128 if K == 1 else (K * 32)
                self.launch.launch(
                    "indexer_score_full_tc_32x128",
                    (n_blocks, 1, 1),
                    (bdim, 1, 1),
                    ctypes.c_int(K),
                    ctypes.c_int(seen),
                    ctypes.c_int64(pos0),
                    ctypes.c_int(ratio),
                    ctypes.c_int(1 if pick else 0),
                    ctypes.c_int(bs),
                    ctypes.c_int(nb_max),
                    ctypes.c_int(tiles_per_blk),
                    _ptr(iq),
                    _ptr(iw),
                    _ptr(keys_fp16),
                    _ptr(scores),
                    _ptr(blk_scores),
                    stream=stream,
                )
            else:
                tiles_per_blk = 4 if seen >= 65536 else (2 if seen >= 16384 else 1)
                n_blocks = (seen + 16 * tiles_per_blk - 1) // (16 * tiles_per_blk)
                self.launch.launch(
                    "indexer_score_full_32x128",
                    (n_blocks, K, 1),
                    (128, 1, 1),
                    ctypes.c_int(K),
                    ctypes.c_int(seen),
                    ctypes.c_int64(pos0),
                    ctypes.c_int(ratio),
                    ctypes.c_int(1 if pick else 0),
                    ctypes.c_int(bs),
                    ctypes.c_int(nb_max),
                    ctypes.c_int(tiles_per_blk),
                    _ptr(iq),
                    _ptr(iw),
                    _ptr(keys_fp16),
                    _ptr(scores),
                    _ptr(blk_scores),
                    stream=stream,
                )
        else:
            work = nb_max if pick else seen
            n_blocks = (work + 127) // 128
            self.launch.launch(
                "indexer_score_full_generic",
                (n_blocks, K, 1),
                (128, 1, 1),
                ctypes.c_int(K),
                ctypes.c_int(H),
                ctypes.c_int(D),
                ctypes.c_int(seen),
                ctypes.c_int64(pos0),
                ctypes.c_int(ratio),
                ctypes.c_int(1 if pick else 0),
                ctypes.c_int(bs),
                ctypes.c_int(nb_max),
                _ptr(iq),
                _ptr(iw),
                _ptr(keys_fp16),
                _ptr(scores),
                _ptr(blk_scores),
                stream=stream,
            )
        return scores, blk_scores

    def score_cand(
        self,
        iq: torch.Tensor,
        iw: torch.Tensor,
        keys_fp16: torch.Tensor,
        cand_i32: torch.Tensor,
        seen: int,
        pos0: int,
        ratio: int,
        bs: int = 8,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K, H, D = iq.shape
        CB = cand_i32.shape[1]
        M = CB * bs
        self._ensure_cap(K, 1, 1, M)
        scores = self._cand_scores.view(-1)[: K * M].view(K, M)
        rows = self._cand_rows.view(-1)[: K * M].view(K, M)

        if H == 32 and D == 128 and bs == 8:
            tiles_per_blk = 2 if CB >= 1024 else 1
            if self.fp16_tc and self.device.type == "cuda":
                n_blocks = (CB + 4 * tiles_per_blk - 1) // (4 * tiles_per_blk)
                kname = "indexer_score_cand_tc_32x128"
            else:
                n_blocks = (CB + 2 * tiles_per_blk - 1) // (2 * tiles_per_blk)
                kname = "indexer_score_cand_32x128"
            self.launch.launch(
                kname,
                (n_blocks, K, 1),
                (128, 1, 1),
                ctypes.c_int(K),
                ctypes.c_int(seen),
                ctypes.c_int64(pos0),
                ctypes.c_int(ratio),
                ctypes.c_int(CB),
                ctypes.c_int(tiles_per_blk),
                _ptr(iq),
                _ptr(iw),
                _ptr(keys_fp16),
                _ptr(cand_i32),
                _ptr(scores),
                _ptr(rows),
                stream=stream,
            )
        else:
            n_blocks = (M + 127) // 128
            self.launch.launch(
                "indexer_score_cand_generic",
                (n_blocks, K, 1),
                (128, 1, 1),
                ctypes.c_int(K),
                ctypes.c_int(H),
                ctypes.c_int(D),
                ctypes.c_int(seen),
                ctypes.c_int64(pos0),
                ctypes.c_int(ratio),
                ctypes.c_int(CB),
                ctypes.c_int(bs),
                _ptr(iq),
                _ptr(iw),
                _ptr(keys_fp16),
                _ptr(cand_i32),
                _ptr(scores),
                _ptr(rows),
                stream=stream,
            )
        return scores, rows

    def topk_radix_sort(
        self,
        scores: torch.Tensor,
        M: int,
        pos0: int,
        ratio: int,
        *,
        is_blocks: bool = False,
        bs: int = 8,
        row_map: torch.Tensor | None = None,
        sentinel_val: int = 0,
        out: torch.Tensor | None = None,
        stream=None,
    ) -> torch.Tensor:
        K, N = scores.shape
        if M > 2048:            # the kernel sorts in that much shared memory: not an assert, which -O drops
            raise ValueError(f"topk_finish_sort supports M <= 2048, got {M}")
        if out is None:
            out = torch.empty((K, M), dtype=torch.int32, device=self.device)
        h1 = self._hist1[:K]
        h2 = self._hist2[:K]
        h3 = self._hist3[:K]
        meta = self._meta[:K]
        h1.zero_()
        meta.zero_()

        use_rm = 1 if row_map is not None else 0
        n_blocks = max(1, min(128, (N + 2047) // 2048))
        common = (
            ctypes.c_int(K),
            ctypes.c_int(N),
            ctypes.c_int(M),
            ctypes.c_int64(pos0),
            ctypes.c_int(ratio),
            ctypes.c_int(1 if is_blocks else 0),
            ctypes.c_int(bs),
            ctypes.c_int(use_rm),
            _ptr(scores),
        )
        self.launch.launch("topk_radix_p1", (n_blocks, K, 1), (256, 1, 1), *common, _ptr(h1), _ptr(h2), _ptr(h3), _ptr(meta), stream=stream)
        self.launch.launch("topk_radix_p2", (n_blocks, K, 1), (256, 1, 1), *common, _ptr(h2), _ptr(meta), _ptr(out), stream=stream)
        self.launch.launch("topk_radix_p3", (n_blocks, K, 1), (256, 1, 1), *common, _ptr(h3), _ptr(meta), _ptr(out), stream=stream)
        self.launch.launch("topk_radix_p4", (n_blocks, K, 1), (256, 1, 1), *common, _ptr(meta), _ptr(out), stream=stream)
        self.launch.launch(
            "topk_finish_sort", (1, K, 1), (512, 1, 1),
            ctypes.c_int(K), ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(sentinel_val),
            _ptr(row_map), _ptr(meta), _ptr(out), stream=stream,
        )
        return out

    def score_and_select(
        self,
        iq: torch.Tensor,
        iw: torch.Tensor,
        keys_fp16: torch.Tensor,
        pos0: int,
        ratio: int,
        idx_top: int,
        *,
        pick: bool = False,
        within: bool = False,
        cand_i32: torch.Tensor | None = None,
        cand_blocks: int = 2048,
        cand_block: int = 8,
        use_torch_topk: bool = False,
        sel_out: torch.Tensor | None = None,
        cand_out: torch.Tensor | None = None,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        K = iq.shape[0]
        seen = (pos0 + K) // ratio
        bs = max(cand_block, 1)
        nb_max = (seen + bs - 1) // bs if seen > 0 else 0

        if seen <= idx_top and not (pick and nb_max > cand_blocks):
            sel = torch.arange(idx_top, dtype=torch.int32, device=self.device).unsqueeze(0).expand(K, idx_top).contiguous()
            if pick:
                co = torch.arange(cand_blocks, dtype=torch.int32, device=self.device).unsqueeze(0).expand(K, cand_blocks).contiguous()
            else:
                co = cand_i32
            return sel, co

        if within and cand_i32 is not None and nb_max > cand_blocks:
            sc, rows = self.score_cand(iq, iw, keys_fp16, cand_i32, seen, pos0, ratio, bs=bs, stream=stream)
            if use_torch_topk:
                top_pos = torch.topk(sc, idx_top, dim=-1, largest=True, sorted=False).indices
                chosen = rows.gather(-1, top_pos)
                chosen = torch.where(
                    sc.gather(-1, top_pos) > float("-inf"),
                    chosen,
                    torch.full_like(chosen, max(seen, idx_top)),
                )
                sel = chosen.sort(dim=-1).values.to(torch.int32)
            else:
                sel = self.topk_radix_sort(
                    sc, idx_top, pos0, ratio,
                    is_blocks=False, bs=bs, row_map=rows,
                    sentinel_val=max(seen, idx_top), out=sel_out, stream=stream,
                )
            return sel, cand_i32

        sc, blk_sc = self.score_full(iq, iw, keys_fp16, seen, pos0, ratio, pick=pick, bs=bs, stream=stream)
        co = cand_i32
        if pick:
            if nb_max <= cand_blocks:
                co = torch.arange(cand_blocks, dtype=torch.int32, device=self.device).unsqueeze(0).expand(K, cand_blocks).contiguous()
            elif use_torch_topk:
                assert blk_sc is not None
                pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=self.device)
                nb_c = ((pos_t + 1) // ratio + bs - 1) // bs
                b_idx = torch.arange(nb_max, dtype=torch.int64, device=self.device).unsqueeze(0)
                blk_for_top = blk_sc.masked_fill(b_idx >= nb_c.unsqueeze(1), float("-inf"))
                top_b = torch.topk(blk_for_top, cand_blocks, dim=-1, largest=True, sorted=False).indices
                co = top_b.sort(dim=-1).values.to(torch.int32)
            else:
                assert blk_sc is not None
                co = self.topk_radix_sort(
                    blk_sc, cand_blocks, pos0, ratio,
                    is_blocks=True, bs=bs, out=cand_out, stream=stream,
                )

        if seen <= idx_top:
            sel = torch.arange(idx_top, dtype=torch.int32, device=self.device).unsqueeze(0).expand(K, idx_top).contiguous()
        elif use_torch_topk:
            top_r = torch.topk(sc, idx_top, dim=-1, largest=True, sorted=False).indices
            sel = top_r.sort(dim=-1).values.to(torch.int32)
        else:
            sel = self.topk_radix_sort(
                sc, idx_top, pos0, ratio,
                is_blocks=False, bs=bs, out=sel_out, stream=stream,
            )
        return sel, co


# ======================================================================================
# FastModel(Model)
# ======================================================================================

def _wait_for_reads(slots: list[torch.Tensor], reads: list[torch.cuda.Event]) -> None:
    """Nothing reads the pinned slots any more once this returns, so their memory may go."""
    for read in reads:
        read.synchronize()


class FastModel(Model):
    """Fused-kernel Mode-B decode model subclassing blood.colab.hybrid.model.Model.

    Preserves Model's constructor, State, View, step(state, tokens, probe=None),
    attention_half, expert_half, head, and rewind semantics while running all 40 layers
    through fused CUDA / Host kernels with Moe.begin/end overlap and zero host syncs
    inside the layer loop.

    Supports dense_format in {'bf16', 'pair4'}, including zero-copy binding of pre-packed
    ("PAIR4", original_shape, QuantMatrix) entries from holder.attach().
    """

    def __init__(
        self,
        cfg: Config,
        dense: Mapping[str, tuple[str, tuple[int, ...], Any]],
        moe: Any,
        engram: Any = None,
        *,
        exact_ties: bool = False,
        dense_format: str = "bf16",
        max_k: int = 9,
        max_index_rows: int = 210_064,
        use_torch_topk: bool = False,
        use_c_dispatch: bool = True,
        use_mla_tc_attn: bool | None = None,
        fk: FastKernels | None = None,
        fm_launch: FastModelGpuLaunch | FastModelHostLaunch | None = None,
    ) -> None:
        """Initialize FastModel.

        Note on attention precision: on CUDA when ``head == 512`` and ``heads % 16 == 0``,
        the C dispatch path enables ``attention_fm_mla_tc_p1`` (Tensor Core MLA attention,
        which casts queries and softmax weights to FP16 for speed), whereas the Python
        dispatch path uses FP32 ``attention_fm``. Because of the FP16 casts, C dispatch
        and Python dispatch differ numerically when ``use_mla_tc_attn`` is enabled. Pass
        ``use_mla_tc_attn=False`` or set ``BUSBAR_MLA_TC_ATTN=0`` to disable FP16 Tensor
        Core attention in the C dispatch path as well.
        """
        if dense_format not in ("bf16", "pair4"):
            raise ValueError(f"FastModel supports dense_format in ('bf16', 'pair4'), got {dense_format!r}")
        self.dense_format = dense_format
        self.max_k = max_k
        self.use_torch_topk = use_torch_topk
        self.use_c_dispatch = use_c_dispatch

        # Intercept any pre-packed ("PAIR4", shape, QuantMatrix) entries before Model.__init__
        # binds tensors, without allocating copies of BF16 weights.
        prepacked: dict[str, QuantMatrix] = {}
        dense_for_super: dict[str, tuple[str, tuple[int, ...], Any]] | Mapping[str, Any] = dense
        has_pair4 = any(v[0] == "PAIR4" for v in dense.values())
        if has_pair4:
            if dense_format != "pair4":
                bad_k = next(k for k, v in dense.items() if v[0] == "PAIR4")
                raise ValueError(
                    f"{bad_k} is pre-packed PAIR4; requires dense_format='pair4', got {dense_format!r}"
                )
            # Determine device from token_embd.weight
            dev0 = dense["token_embd.weight"][2].device
            dummy_bf16 = torch.zeros((1,), dtype=torch.bfloat16, device=dev0)
            gw = (cfg.heads * cfg.head) // cfg.groups
            dense_copy = dict(dense)
            for name, (kind, orig_shape, given) in dense.items():
                if kind == "PAIR4":
                    if not isinstance(given, QuantMatrix):
                        raise TypeError(f"{name} has kind 'PAIR4' but value is {type(given).__name__}, expected QuantMatrix")
                    prepacked[name] = given
                    # Provide a 2-byte expanded view of the exact shape expected by Model.__init__
                    if name.endswith("attn_q_b.weight"):
                        exp_shape = (cfg.heads * cfg.head, cfg.rank)
                    elif name.endswith("attn_output_a.weight"):
                        exp_shape = (cfg.groups, cfg.out_rank, gw)
                    elif name.endswith("attn_output_b.weight"):
                        exp_shape = (cfg.n, cfg.groups * cfg.out_rank)
                    else:
                        cols, rows = orig_shape if len(orig_shape) == 2 else (orig_shape[0], 1)
                        exp_shape = (rows, cols) if rows > 1 else (cols,)
                    dense_copy[name] = ("BF16", orig_shape, dummy_bf16.expand(exp_shape))
            dense_for_super = dense_copy

        self._has_prepacked = bool(prepacked)
        super().__init__(cfg, dense_for_super, moe, engram=engram, exact_ties=exact_ties)

        dev_str = self.device.type
        self.fk = fk or FastKernels(device=dev_str, max_k=max_k)
        self.fm_launch = fm_launch or (FastModelGpuLaunch() if dev_str == "cuda" else FastModelHostLaunch())
        self.indexer = FastIndexer(
            device=dev_str,
            max_k=max_k,
            max_rows=max_index_rows,
            cand_blocks=cfg.cand_blocks,
            cand_block=cfg.cand_block,
            launch=self.fm_launch,
            fp16_tc=(dev_str == "cuda"),
        )

        # Bind q_b, out_a, out_b as QuantMatrix (zero-copy BF16 or pre-packed/packed PAIR4),
        # and cache idx_q_b QuantMatrix per own_idx layer.
        self._qm_qb: list[QuantMatrix] = []
        self._qm_out_a: list[QuantMatrix] = []
        self._qm_out_b: list[QuantMatrix] = []
        self._qm_iq: list[QuantMatrix | None] = []
        gw = (cfg.heads * cfg.head) // cfg.groups
        for L in range(cfg.layers):
            lw = self.layers[L]
            p = f"blk.{L}."
            for attr, key_name, tensor, groups in (
                (self._qm_qb, p + "attn_q_b.weight", lw.q_b, 1),
                (self._qm_out_a, p + "attn_output_a.weight", lw.out_a, cfg.groups),
                (self._qm_out_b, p + "attn_output_b.weight", lw.out_b, 1),
            ):
                if key_name in prepacked:
                    attr.append(prepacked[key_name])
                elif dense_format == "bf16":
                    if groups > 1:
                        attr.append(QuantMatrix("bf16", groups * cfg.out_rank, gw, groups=groups, bf16=tensor.contiguous()))
                    else:
                        attr.append(QuantMatrix("bf16", tensor.shape[0], tensor.shape[1], groups=1, bf16=tensor.contiguous()))
                else:
                    # Pack BF16 into pair4 (read-only on attached tensor!)
                    attr.append(self.fk.pack_dense(tensor.contiguous(), "pair4"))
            if cfg.own_idx[L] and lw.idx_q_b is not None:
                self._qm_iq.append(
                    QuantMatrix("bf16", cfg.idx_heads * cfg.idx_head, cfg.rank, bf16=lw.idx_q_b.contiguous())
                )
            else:
                self._qm_iq.append(None)

        # Contiguous RoPE frequency tables on device (already created by Model.__init__).
        self._freq_plain_c = self._freq_plain.contiguous()
        self._freq_yarn_c = self._freq_yarn.contiguous()

        # Preallocated decode workspace (small: ~30 MB total for Kmax=9, 40 layers).
        d = self.device
        K = max_k
        self._hc_splits = 32 if (dev_str == "cuda" and cfg.hc * cfg.n >= 4096) else 1
        self._part_dot = torch.empty((K, cfg.mix, self._hc_splits), dtype=torch.float32, device=d)
        self._part_sq = torch.empty((K, self._hc_splits), dtype=torch.float64, device=d)
        self._done_cnt = torch.zeros((K,), dtype=torch.int32, device=d)

        self._pre_a = torch.empty((K, cfg.hc), dtype=torch.float32, device=d)
        self._post_a = torch.empty((K, cfg.hc), dtype=torch.float32, device=d)
        self._comb_a = torch.empty((K, cfg.hc, cfg.hc), dtype=torch.float32, device=d)
        self._pre_f = torch.empty((K, cfg.hc), dtype=torch.float32, device=d)
        self._post_f = torch.empty((K, cfg.hc), dtype=torch.float32, device=d)
        self._comb_f = torch.empty((K, cfg.hc, cfg.hc), dtype=torch.float32, device=d)

        self._xa_bf = torch.empty((K, cfg.n), dtype=torch.bfloat16, device=d)
        self._qa = torch.empty((K, cfg.rank), dtype=torch.float32, device=d)
        self._kv = torch.empty((K, cfg.head), dtype=torch.float32, device=d)
        self._comp_kv = torch.empty((K, cfg.head), dtype=torch.float32, device=d)
        self._comp_gate = torch.empty((K, cfg.head), dtype=torch.float32, device=d)
        self._comp_lat_bf = torch.empty((K, cfg.head), dtype=torch.bfloat16, device=d)
        self._comp_ik = torch.empty((K, cfg.idx_head), dtype=torch.float32, device=d)

        self._qr_bf = torch.empty((K, cfg.rank), dtype=torch.bfloat16, device=d)
        self._q = torch.empty((K, cfg.heads, cfg.head), dtype=torch.float32, device=d)
        self._iq = torch.empty((K, cfg.idx_heads, cfg.idx_head), dtype=torch.float32, device=d)
        self._iw = torch.empty((K, cfg.idx_heads), dtype=torch.float32, device=d)

        self._att_bf = torch.empty((K, cfg.heads, cfg.head), dtype=torch.bfloat16, device=d)
        # C dispatch uses attention_fm_mla_tc_p1 (Tensor Cores: queries and softmax weights
        # in FP16) for speed, while Python dispatch uses FP32 attention_fm, so the two differ
        # numerically. Set use_mla_tc_attn=False or BUSBAR_MLA_TC_ATTN=0 to turn it off in C
        # dispatch too.
        if use_mla_tc_attn is None:
            env_tc = os.environ.get("BUSBAR_MLA_TC_ATTN", "").strip().lower()
            want_mla_tc = env_tc not in ("0", "false", "no", "off")
        else:
            want_mla_tc = bool(use_mla_tc_attn)
        self.use_mla_tc_attn = (
            want_mla_tc and dev_str == "cuda" and cfg.head == 512 and (cfg.heads % 16) == 0
        )
        if dev_str == "cuda" and cfg.head == 512:
            max_ks = max(48, 8 * K)
            self._att_part_top = torch.empty((max_ks * cfg.heads,), dtype=torch.float32, device=d)
            self._att_part_tot = torch.empty((max_ks * cfg.heads,), dtype=torch.float32, device=d)
            self._att_part_acc = torch.empty((max_ks * cfg.heads, 512), dtype=torch.float32, device=d)
        else:
            self._att_part_top = self._att_part_tot = self._att_part_acc = None
        self._out_a_bf = torch.empty((K, cfg.groups * cfg.out_rank), dtype=torch.bfloat16, device=d)
        self._out_y = torch.empty((K, cfg.n), dtype=torch.float32, device=d)
        self._router_logits = torch.empty((K, cfg.experts), dtype=torch.float32, device=d)
        self._xn_bf = torch.empty((K, cfg.n), dtype=torch.bfloat16, device=d)
        self._sel_buf = torch.empty((K, cfg.idx_top), dtype=torch.int32, device=d)
        self._cand_buf = torch.empty((K, cfg.cand_blocks), dtype=torch.int32, device=d)
        self._arange_top_i32 = torch.arange(cfg.idx_top, dtype=torch.int32, device=d)
        self._arange_cand_i32 = torch.arange(cfg.cand_blocks, dtype=torch.int32, device=d)
        self._arange_top_2d = self._arange_top_i32.unsqueeze(0).expand(K, cfg.idx_top).contiguous()
        self._arange_cand_2d = self._arange_cand_i32.unsqueeze(0).expand(K, cfg.cand_blocks).contiguous()

        # Engram scratch (only if model has engram layers)
        if len(cfg.engram_layers) > 0:
            self._eng_kv = torch.empty((K, (cfg.hc + 1) * cfg.n), dtype=torch.float32, device=d)
        else:
            self._eng_kv = None

        # Per-layer Moe input slots so Moe's async copy stream NEVER races with layer L+1!
        # Total: 40 * 9 * 5120 * 2 = 3.68 MB VRAM.
        self._moe_x = [torch.empty((K, cfg.n), dtype=torch.bfloat16, device=d) for _ in range(cfg.layers)]
        self._moe_ids = [torch.empty((K, cfg.top_experts), dtype=torch.int64, device=d) for _ in range(cfg.layers)]
        self._moe_w = [torch.empty((K, cfg.top_experts), dtype=torch.float32, device=d) for _ in range(cfg.layers)]

        # Optional int8 activation quant scratch for PAIR4 dense format
        if dense_format == "pair4":
            self._qr_q = torch.empty((K, cfg.rank), dtype=torch.int8, device=d)
            self._qr_u = torch.empty((K, cfg.rank // 32), dtype=torch.float32, device=d)
            self._qr_s = torch.empty((K, cfg.rank // 32), dtype=torch.int32, device=d)
            hd = cfg.heads * cfg.head
            self._att_q = torch.empty((K, hd), dtype=torch.int8, device=d)
            self._att_u = torch.empty((K, hd // 32), dtype=torch.float32, device=d)
            self._att_s = torch.empty((K, hd // 32), dtype=torch.int32, device=d)
            oc = cfg.groups * cfg.out_rank
            self._oa_q = torch.empty((K, oc), dtype=torch.int8, device=d)
            self._oa_u = torch.empty((K, oc // 32), dtype=torch.float32, device=d)
            self._oa_s = torch.empty((K, oc // 32), dtype=torch.int32, device=d)
        else:
            self._qr_q = self._qr_u = self._qr_s = None
            self._att_q = self._att_u = self._att_s = None
            self._oa_q = self._oa_u = self._oa_s = None

        # Preallocated step scratch (reused across steps; never returned to callers).
        self._x_buf = torch.empty((K, cfg.hc, cfg.n), dtype=torch.float32, device=d)
        self._moe_out_buf = torch.empty((K, cfg.n), dtype=torch.float32, device=d)
        self._moe_slices: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        if dev_str == "cuda":
            self._ids_cpu_ring = [torch.empty((K,), dtype=torch.int64, pin_memory=True) for _ in range(4)]
            self._ids_read = [torch.cuda.Event() for _ in range(4)]     # the last embedding that reads the slot has run
            self._ids_ring_idx = 0
            # Holds the pinned slots after the model, until no embedding reads them.
            weakref.finalize(self, _wait_for_reads, self._ids_cpu_ring, self._ids_read)
            self._engram_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=d)
            self._engram_event: torch.cuda.Event | None = torch.cuda.Event()
        else:
            self._ids_cpu_ring = None
            self._ids_ring_idx = 0
            self._engram_stream = None
            self._engram_event = None

        # Build thin C-level cuLaunchKernel batcher on CUDA (cuts ~9 ms Python ctypes overhead).
        self._c_dispatch: _FastModelCDispatch | None = None
        if (
            use_c_dispatch
            and dev_str == "cuda"
            and isinstance(self.fm_launch, FastModelGpuLaunch)
            and hasattr(self.fk.launch, "entry")
        ):
            self._c_dispatch = _FastModelCDispatch(self)

    # ---- Fused kernel helpers ----

    def _fm_hc_mix(
        self,
        x: torch.Tensor,
        w_fn: torch.Tensor,
        w_base: torch.Tensor,
        w_scale: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        raw_out: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        K = x.shape[0]
        wide = cfg.hc * cfg.n
        w_is_f32 = 1 if w_fn.dtype == torch.float32 else 0
        self.fm_launch.launch(
            "hc_mix_any_fm",
            (self._hc_splits, 6, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(wide),
            ctypes.c_int(self._hc_splits),
            ctypes.c_int(w_is_f32),
            _ptr(x),
            _ptr(w_fn),
            _ptr(w_base),
            _ptr(w_scale),
            ctypes.c_float(cfg.eps),
            ctypes.c_float(cfg.hc_eps),
            ctypes.c_int(cfg.sinkhorn),
            _ptr(self._part_dot),
            _ptr(self._part_sq),
            _ptr(self._done_cnt),
            _ptr(pre_out),
            _ptr(post_out),
            _ptr(comb_out),
            _ptr(raw_out),
        )

    def _fm_pre_norm(
        self,
        x: torch.Tensor,
        pre: torch.Tensor | None,
        norm_w: torch.Tensor,
        out_bf16: torch.Tensor,
        out_f32: torch.Tensor | None = None,
        cur_out: torch.Tensor | None = None,
    ) -> None:
        cfg = self.cfg
        K = x.shape[0]
        self.fm_launch.launch(
            "hc_pre_norm_fm",
            (K, 1, 1),
            (512, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.n),
            ctypes.c_int(cfg.hc),
            ctypes.c_int(1 if pre is not None else 0),
            _ptr(x),
            _ptr(pre),
            _ptr(norm_w),
            ctypes.c_float(cfg.eps),
            _ptr(out_bf16),
            _ptr(out_f32),
            _ptr(cur_out),
        )

    def _fm_hc_post(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> None:
        cfg = self.cfg
        K = x.shape[0]
        y_is_bf16 = 1 if y.dtype == torch.bfloat16 else 0
        self.fm_launch.launch(
            "hc_post_fm",
            ((cfg.n + 255) // 256, K, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.n),
            ctypes.c_int(y_is_bf16),
            _ptr(y),
            _ptr(post),
            _ptr(comb),
            _ptr(x),
        )

    def embed(self, ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
        if not isinstance(ids, torch.Tensor):
            ids_t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        else:
            ids_t = ids.to(device=self.device, dtype=torch.int64)
        K = int(ids_t.shape[0])
        if K > self.max_k:
            return super().embed(ids_t)
        out = torch.empty((K, self.cfg.hc, self.cfg.n), dtype=torch.float32, device=self.device)
        is_bf16 = 1 if self.token_embd.dtype == torch.bfloat16 else 0
        self.fm_launch.launch(
            "embed_expand_fm",
            ((self.cfg.n + 255) // 256, K, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(self.cfg.n),
            ctypes.c_int(self.cfg.hc),
            ctypes.c_int(is_bf16),
            _ptr(ids_t),
            _ptr(self.token_embd),
            _ptr(out),
        )
        return out

    def _fm_apply_engram(
        self,
        L: int,
        x: torch.Tensor,
        rows: torch.Tensor,
        probe: dict[str, torch.Tensor] | None,
    ) -> None:
        cfg = self.cfg
        lw = self.layers[L]
        assert lw.engram_kv is not None and lw.engram_gate is not None
        K = x.shape[0]
        rows_bf = rows.to(device=self.device, dtype=torch.bfloat16).contiguous()
        assert self._eng_kv is not None
        kv = self._eng_kv[:K]
        self.fk.gemv_bf16(lw.engram_kv, rows_bf, out_f32=kv)

        dot_p = torch.empty((K, cfg.hc), dtype=torch.float32, device=self.device) if probe is not None else None
        gate_p = torch.empty((K, cfg.hc), dtype=torch.float32, device=self.device) if probe is not None else None
        self.fm_launch.launch(
            "engram_gate_add_fm",
            (cfg.hc, K, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.hc),
            ctypes.c_int(cfg.n),
            ctypes.c_float(cfg.eps),
            ctypes.c_float(self._engram_scale),
            _ptr(kv),
            _ptr(lw.engram_gate),
            _ptr(x),
            _ptr(dot_p),
            _ptr(gate_p),
        )
        if probe is not None:
            assert dot_p is not None and gate_p is not None
            probe[f"engram_kv-{L}"] = kv.clone()
            probe[f"engram_dot-{L}"] = dot_p
            probe[f"engram_gate-{L}"] = gate_p
            probe[f"engram_out-{L}"] = x.clone()

    def _fm_compress_rows(
        self,
        L: int,
        state: State,
        pos0: int,
        comp_kv_in: torch.Tensor,
        comp_gate_in: torch.Tensor | None,
        probe: dict[str, torch.Tensor] | None,
    ) -> None:
        cfg = self.cfg
        lw = self.layers[L]
        slot = cfg.kv_slot[L]
        r = cfg.compress_ratios[L]
        K = comp_kv_in.shape[0]
        st_kv = state.st_kv[slot]
        st_gate = state.st_gate[slot]
        st_cap = st_kv.shape[0]

        b_first = pos0 // r
        b_last_excl = (pos0 + K) // r
        n_blocks = b_last_excl - b_first

        if n_blocks > 0:
            assert lw.comp_norm is not None and lw.idx_k is not None and lw.idx_k_norm is not None
            lat_bf = self._comp_lat_bf[:n_blocks]
            lat_f32 = (
                torch.empty((n_blocks, cfg.head), dtype=torch.float32, device=self.device)
                if probe is not None
                else None
            )
            self.fm_launch.launch(
                "compress_pool_norm_rope_fm",
                (n_blocks, 1, 1),
                (256, 1, 1),
                ctypes.c_int(n_blocks),
                ctypes.c_int(r),
                ctypes.c_int(cfg.head),
                ctypes.c_int(cfg.rot),
                ctypes.c_int64(pos0),
                ctypes.c_int(b_first),
                ctypes.c_int(st_cap),
                _ptr(comp_kv_in),
                _ptr(comp_gate_in),
                _ptr(st_kv),
                _ptr(st_gate),
                _ptr(lw.comp_norm),
                _ptr(self._freq_yarn_c),
                ctypes.c_float(1.0),
                ctypes.c_float(cfg.eps),
                _ptr(lat_bf),
                _ptr(lat_f32),
                _ptr(state.comp[slot]),
            )
            if probe is not None and lat_f32 is not None:
                probe[f"comp_latent-{L}"] = lat_f32

            ik = self._comp_ik[:n_blocks]
            self.fk.gemv_bf16(lw.idx_k, lat_bf, out_f32=ik)
            self.fm_launch.launch(
                "idx_k_norm_rope_store_fm",
                (n_blocks, 1, 1),
                (128, 1, 1),
                ctypes.c_int(n_blocks),
                ctypes.c_int(r),
                ctypes.c_int(cfg.idx_head),
                ctypes.c_int(cfg.rot),
                ctypes.c_int(b_first),
                _ptr(ik),
                _ptr(lw.idx_k_norm),
                _ptr(self._freq_yarn_c),
                ctypes.c_float(1.0),
                ctypes.c_float(cfg.eps),
                _ptr(state.index[slot]),
            )

        n_write = min(K, st_cap)
        self.fm_launch.launch(
            "compress_ring_update_fm",
            ((cfg.head + 255) // 256, n_write, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.head),
            ctypes.c_int64(pos0),
            ctypes.c_int(st_cap),
            _ptr(comp_kv_in),
            _ptr(comp_gate_in),
            _ptr(st_kv),
            _ptr(st_gate if comp_gate_in is not None else None),
        )

    def _fm_score_and_select(
        self,
        L: int,
        state: State,
        pos0: int,
        iq: torch.Tensor,
        iw: torch.Tensor,
        cand: torch.Tensor | None,
        probe: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        K = iq.shape[0]
        ratio = cfg.compress_ratios[L]
        slot = cfg.kv_slot[L]
        seen = (pos0 + K) // ratio
        pick = cfg.cand_src == L
        within = cfg.cand_src >= 0 and cfg.cand_src < L and cand is not None
        bs = max(cfg.cand_block, 1)
        nb_max = (seen + bs - 1) // bs if seen > 0 else 0

        if probe is None and not self.exact_ties:
            need_score = seen > cfg.idx_top or (pick and nb_max > cfg.cand_blocks)
            if not need_score:
                sel = self._arange_top_2d[:K]
                co = self._arange_cand_2d[:K] if pick else cand
                return sel, co
            cand_i32 = cand.to(torch.int32) if (cand is not None and cand.dtype != torch.int32) else cand
            sel_out = self._sel_buf[:K]
            cand_out = self._cand_buf[:K] if pick else None
            return self.indexer.score_and_select(
                iq, iw, state.index[slot],
                pos0=pos0, ratio=ratio, idx_top=cfg.idx_top,
                pick=pick, within=within, cand_i32=cand_i32,
                cand_blocks=cfg.cand_blocks, cand_block=bs,
                use_torch_topk=self.use_torch_topk,
                sel_out=sel_out, cand_out=cand_out,
            )

        # Probe or exact_ties path: run fused full scoring, then exact_ties / probe capture.
        sc, blk_sc = self.indexer.score_full(
            iq, iw, state.index[slot], seen=seen, pos0=pos0, ratio=ratio, pick=pick, bs=bs
        )
        pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=self.device)
        nv = (pos_t + 1) // ratio

        if probe is not None and seen > 0:
            probe[f"idx_score-{L}"] = sc.clone()
            if pick and blk_sc is not None:
                probe[f"cand_block_score-{L}"] = blk_sc.clone()

        co = cand
        if pick:
            if nb_max <= cfg.cand_blocks:
                co = self._arange_cand_i32[: cfg.cand_blocks].unsqueeze(0).expand(K, cfg.cand_blocks).contiguous()
            elif self.exact_ties:
                assert blk_sc is not None
                nb_c = ((nv + bs - 1) // bs).detach().cpu().tolist()
                co = torch.empty((K, cfg.cand_blocks), dtype=torch.int32, device=self.device)
                for ti in range(K):
                    nb_i = int(nb_c[ti])
                    if nb_i <= cfg.cand_blocks:
                        co[ti] = self._arange_cand_i32[: cfg.cand_blocks]
                    else:
                        chosen_b = _top_rows_exact(blk_sc[ti], nb_i, cfg.cand_blocks)
                        co[ti] = torch.tensor(chosen_b, dtype=torch.int32, device=self.device)
            else:
                assert blk_sc is not None
                co = self.indexer.topk_radix_sort(
                    blk_sc, cfg.cand_blocks, pos0, ratio, is_blocks=True, bs=bs, out=self._cand_buf[:K]
                )
        elif within and nb_max > cfg.cand_blocks:
            assert cand is not None
            nb_c = (nv + bs - 1) // bs
            cand_mask = torch.zeros((K, nb_max), dtype=torch.bool, device=self.device)
            cand_clamped = cand.to(torch.int64).clamp(min=0, max=nb_max - 1)
            cand_mask.scatter_(1, cand_clamped, True)
            row_allowed = cand_mask.unsqueeze(-1).expand(K, nb_max, bs).reshape(K, nb_max * bs)[:, :seen]
            row_allowed = row_allowed | (nb_c <= cfg.cand_blocks).unsqueeze(1)
            sc = sc.masked_fill(~row_allowed, float("-inf"))

        if seen <= cfg.idx_top:
            sel = self._arange_top_i32.unsqueeze(0).expand(K, cfg.idx_top).contiguous()
        elif self.exact_ties:
            nv_list = nv.detach().cpu().tolist()
            sel = torch.empty((K, cfg.idx_top), dtype=torch.int32, device=self.device)
            for ti in range(K):
                nv_i = int(nv_list[ti])
                if nv_i <= cfg.idx_top:
                    sel[ti] = self._arange_top_i32
                else:
                    chosen_r = _top_rows_exact(sc[ti], nv_i, cfg.idx_top)
                    sel[ti] = torch.tensor(chosen_r, dtype=torch.int32, device=self.device)
        else:
            sel = self.indexer.topk_radix_sort(
                sc, cfg.idx_top, pos0, ratio, is_blocks=False, bs=bs, out=self._sel_buf[:K]
            )

        if probe is not None:
            probe[f"comp_top_k_sorted-{L}"] = sel.to(torch.int64)
        return sel, co

    def attention_half(
        self,
        L: int,
        state: State,
        x: torch.Tensor,
        pre: torch.Tensor | None,
        pos0: int | None = None,
        sel: torch.Tensor | None = None,
        cand: torch.Tensor | None = None,
        engram_rows: torch.Tensor | None = None,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        K = x.shape[0]
        if K > self.max_k:
            if self._has_prepacked:
                raise ValueError(
                    f"K={K} exceeds max_k={self.max_k} with pre-packed PAIR4 weights; "
                    f"pass max_k>={K} or chunk to <= {self.max_k} tokens"
                )
            return super().attention_half(
                L, state, x, pre, pos0=pos0, sel=sel, cand=cand, engram_rows=engram_rows, probe=probe
            )

        cfg = self.cfg
        lw = self.layers[L]
        if pos0 is None:
            pos0 = state.length
        use_quant = self.dense_format != "bf16"

        # Step 0: Engram on layers 1 and 14 (or configured ple.layers).
        if cfg.engram_slot[L] >= 0:
            if engram_rows is None and self.engram is not None:
                engram_rows = self.engram.rows(L)
            if engram_rows is not None:
                self._fm_apply_engram(L, x, engram_rows, probe)

        # Step 1: Attention hyper-connection mixes.
        pre_a = self._pre_a[:K]
        post_a = self._post_a[:K]
        comb_a = self._comb_a[:K]
        raw_a = torch.empty((K, cfg.mix), dtype=torch.float32, device=self.device) if probe is not None else None
        self._fm_hc_mix(x, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, pre_a, post_a, comb_a, raw_a)

        # Step 2: Attention pre-collapse + RMSNorm.
        xa_bf = self._xa_bf[:K]
        cur_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        xa_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        self._fm_pre_norm(x, pre, lw.attn_norm, xa_bf, out_f32=xa_p, cur_out=cur_p)
        if probe is not None:
            assert cur_p is not None and xa_p is not None and raw_a is not None
            probe[f"hc_attn_pre-{L}"] = cur_p
            probe[f"attn_norm-{L}"] = xa_p
            probe[f"hc_mixes-{L}:0"] = raw_a

        # Step 3: Front projections (fused q_a + kv, plus comp_kv + comp_gate on own_kv).
        qa = self._qa[:K]
        kv = self._kv[:K]
        self.fk.gemv_bf16_pair(lw.q_a, lw.kv, xa_bf, qa, kv)

        comp_kv_in: torch.Tensor | None = None
        comp_gate_in: torch.Tensor | None = None
        if cfg.own_kv[L] and lw.comp_kv is not None:
            comp_kv_in = self._comp_kv[:K]
            if cfg.compress_ratios[L] > 1 and lw.comp_gate is not None:
                comp_gate_in = self._comp_gate[:K]
                self.fk.gemv_bf16_pair(lw.comp_kv, lw.comp_gate, xa_bf, comp_kv_in, comp_gate_in)
            else:
                self.fk.gemv_bf16(lw.comp_kv, xa_bf, out_f32=comp_kv_in)

        # Step 4: qr_norm (+ optional quant for pair4) and kv_norm + RoPE + FP16 ring store.
        yarn = cfg.compress_ratios[L] != 0
        freqs = self._freq_yarn_c if yarn else self._freq_plain_c
        qr_bf = self._qr_bf[:K]
        qr_p = torch.empty((K, cfg.rank), dtype=torch.float32, device=self.device) if probe is not None else None
        kv_p = torch.empty((K, cfg.head), dtype=torch.float32, device=self.device) if probe is not None else None
        self.fm_launch.launch(
            "qr_kv_norm_rope_fm",
            (2, K, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.rank),
            ctypes.c_int(cfg.head),
            ctypes.c_int(cfg.rot),
            ctypes.c_int64(pos0),
            ctypes.c_int(state.raw_cap),
            _ptr(qa),
            _ptr(lw.q_a_norm),
            _ptr(kv),
            _ptr(lw.kv_a_norm),
            _ptr(freqs),
            ctypes.c_float(1.0),
            ctypes.c_float(cfg.eps),
            _ptr(qr_bf),
            _ptr(qr_p),
            _ptr(self._qr_q if use_quant else None),
            _ptr(self._qr_u if use_quant else None),
            _ptr(self._qr_s if use_quant else None),
            _ptr(state.raw[L]),
            _ptr(kv_p),
        )
        if probe is not None:
            assert qr_p is not None and kv_p is not None
            probe[f"qr_norm-{L}"] = qr_p
            probe[f"kv-{L}"] = kv_p

        # Step 5: Compressor (own_kv layers).
        if cfg.own_kv[L]:
            assert comp_kv_in is not None
            self._fm_compress_rows(L, state, pos0, comp_kv_in, comp_gate_in, probe)

        # Step 6: q_b + RoPE (fused!).
        q = self._q[:K]
        self.fk.gemv_qb_rope(
            self._qm_qb[L],
            qr_bf,
            q,
            cfg.heads,
            cfg.head,
            cfg.rot,
            pos0,
            freqs,
            1.0,
            qx=self._qr_q[:K] if use_quant else None,
            qunit=self._qr_u[:K] if use_quant else None,
            qsum=self._qr_s[:K] if use_quant else None,
        )
        if probe is not None:
            probe[f"q-{L}"] = q.clone()

        # Step 7: Indexer scoring, candidate blocks, top-k rows (own_idx layers).
        if cfg.own_idx[L]:
            ratio = cfg.compress_ratios[L]
            seen = (pos0 + K) // ratio
            bs = max(cfg.cand_block, 1)
            nb_max = (seen + bs - 1) // bs if seen > 0 else 0
            pick = cfg.cand_src == L
            need_score = probe is not None or seen > cfg.idx_top or (pick and nb_max > cfg.cand_blocks)
            iq = self._iq[:K]
            iw = self._iw[:K]
            if need_score:
                assert lw.idx_q_b is not None and lw.idx_proj is not None
                qm_iq = self._qm_iq[L]
                assert qm_iq is not None
                self.fk.gemv_qb_rope(qm_iq, qr_bf, iq, cfg.idx_heads, cfg.idx_head, cfg.rot, pos0, freqs, 1.0)
                self.fm_launch.launch(
                    "gemv_bf16_scale_fm",
                    ((cfg.idx_heads + 3) // 4, 1, 1),
                    (128, 1, 1),
                    ctypes.c_int(K),
                    ctypes.c_int(cfg.idx_heads),
                    ctypes.c_int(cfg.n),
                    ctypes.c_float(self._idx_scale),
                    _ptr(lw.idx_proj),
                    _ptr(xa_bf),
                    _ptr(iw),
                )
            sel, cand = self._fm_score_and_select(L, state, pos0, iq, iw, cand, probe)

        # Step 8: Fused attention (window + compressed sel < nv + sink + undo-RoPE).
        ratio = cfg.compress_ratios[L]
        seen_total = (pos0 + K) // ratio if ratio != 0 else 0
        comp_table = state.comp[cfg.kv_slot[L]] if ratio != 0 else None
        sel_i32 = sel.to(torch.int32) if (sel is not None and sel.dtype != torch.int32) else sel
        att_bf = self._att_bf[:K]
        att_p = (
            torch.empty((K, cfg.heads, cfg.head), dtype=torch.float32, device=self.device)
            if probe is not None
            else None
        )
        self.fm_launch.launch(
            "attention_fm",
            (cfg.heads, K, 1),
            (256, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.heads),
            ctypes.c_int(cfg.head),
            ctypes.c_int64(pos0),
            ctypes.c_int(cfg.window),
            ctypes.c_int(state.raw_cap),
            ctypes.c_int(ratio),
            ctypes.c_int(seen_total),
            _ptr(q),
            _ptr(state.raw[L]),
            _ptr(comp_table),
            _ptr(sel_i32),
            ctypes.c_int(cfg.idx_top),
            _ptr(lw.attn_sinks),
            _ptr(freqs),
            ctypes.c_float(1.0),
            ctypes.c_int(cfg.rot),
            _ptr(att_bf),
            _ptr(att_p),
            _ptr(self._att_q if use_quant else None),
            _ptr(self._att_u if use_quant else None),
            _ptr(self._att_s if use_quant else None),
        )
        if probe is not None and att_p is not None:
            probe[f"attn_derope-{L}"] = att_p

        # Step 9 + 10: Grouped out_a, then out_b + hc_post.
        out_a_bf = self._out_a_bf[:K]
        self.fk.gemv_out_a(
            self._qm_out_a[L],
            att_bf.view(K, cfg.heads * cfg.head),
            out_a_bf,
            qx=self._att_q[:K] if use_quant else None,
            qunit=self._att_u[:K] if use_quant else None,
            qsum=self._att_s[:K] if use_quant else None,
        )
        if use_quant:
            assert self._oa_q is not None and self._oa_u is not None and self._oa_s is not None
            self.fk.quantize_vec(out_a_bf, self._oa_q[:K], self._oa_u[:K], self._oa_s[:K])

        if probe is None:
            self.fk.gemv_out_b_hc_post(
                self._qm_out_b[L],
                out_a_bf,
                post_a,
                comb_a,
                x,
                qx=self._oa_q[:K] if use_quant else None,
                qunit=self._oa_u[:K] if use_quant else None,
                qsum=self._oa_s[:K] if use_quant else None,
            )
        else:
            y = self._out_y[:K]
            if not use_quant:
                self.fk.gemv_bf16(lw.out_b, out_a_bf, out_f32=y)
            else:
                # Reuse quant kernel to write y_f32 directly without fusing hc_post
                qm_ob = self._qm_out_b[L]
                assert self._oa_q is not None and self._oa_u is not None and self._oa_s is not None
                from blood.colab.hybrid.fast import FMT_ID
                self.fk.launch.launch(
                    "gemv_quant",
                    ((cfg.n + 3) // 4, 1, 1),
                    (128, 1, 1),
                    ctypes.c_int(FMT_ID[qm_ob.fmt]),
                    ctypes.c_int(K),
                    ctypes.c_int(1),
                    ctypes.c_int(cfg.n),
                    ctypes.c_int(qm_ob.cols),
                    _ptr(qm_ob.codes),
                    _ptr(qm_ob.scales),
                    _ptr(self.fk._pair4_lut),
                    _ptr(self._oa_q[:K]),
                    _ptr(self._oa_u[:K]),
                    _ptr(self._oa_s[:K]),
                    _ptr(y),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                )
            self._fm_hc_post(x, y, post_a, comb_a)
            probe[f"attn_out-{L}"] = y.clone()
            probe[f"hc_attn_post-{L}"] = x.clone()

        return x, pre_a, sel, cand

    def route(
        self,
        L: int,
        x: torch.Tensor,
        pre_a: torch.Tensor,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = x.shape[0]
        if K > self.max_k:
            return super().route(L, x, pre_a, probe=probe)
        cfg = self.cfg
        lw = self.layers[L]
        xf_bf = self._moe_x[L][:K]
        cur_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        xf_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        self._fm_pre_norm(x, pre_a, lw.ffn_norm, xf_bf, out_f32=xf_p, cur_out=cur_p)

        logits = self._router_logits[:K]
        w_is_f32 = 1 if lw.gate_inp.dtype == torch.float32 else 0
        self.fm_launch.launch(
            "gemv_router_fm",
            ((cfg.experts + 3) // 4, 1, 1),
            (128, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.experts),
            ctypes.c_int(cfg.n),
            ctypes.c_int(w_is_f32),
            _ptr(lw.gate_inp),
            _ptr(xf_bf),
            _ptr(logits),
        )
        top_ids = self._moe_ids[L][:K]
        top_w = self._moe_w[L][:K]
        self.fm_launch.launch(
            "router_top6_fm",
            (K, 1, 1),
            (128, 1, 1),
            ctypes.c_int(K),
            ctypes.c_int(cfg.experts),
            ctypes.c_int(cfg.top_experts),
            ctypes.c_float(cfg.weights_scale),
            _ptr(logits),
            _ptr(lw.probs_b),
            _ptr(top_ids),
            _ptr(top_w),
        )
        if probe is not None:
            assert cur_p is not None and xf_p is not None
            probe[f"hc_ffn_pre-{L}"] = cur_p
            probe[f"ffn_norm-{L}"] = xf_p
            probe[f"moe.x-{L}"] = xf_bf.clone()
            probe[f"moe.logits-{L}"] = logits.clone()
            probe[f"moe.experts-{L}"] = top_ids.clone()
            probe[f"moe.weights-{L}"] = top_w.clone()
        return xf_bf, top_ids, top_w

    def expert_half(
        self,
        L: int,
        x: torch.Tensor,
        pre_a: torch.Tensor,
        moe: Any = None,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K = x.shape[0]
        if K > self.max_k:
            return super().expert_half(L, x, pre_a, moe=moe, probe=probe)
        cfg = self.cfg
        lw = self.layers[L]
        m = self.moe if moe is None else moe

        xf_bf, top_ids, top_w = self.route(L, x, pre_a, probe=probe)
        # Launch Moe BEFORE hc_ffn mix so cold CPU experts overlap with GPU Sinkhorn mix!
        m.begin(L, xf_bf, top_ids, top_w)

        pre_f = self._pre_f[:K]
        post_f = self._post_f[:K]
        comb_f = self._comb_f[:K]
        raw_f = torch.empty((K, cfg.mix), dtype=torch.float32, device=self.device) if probe is not None else None
        self._fm_hc_mix(x, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, pre_f, post_f, comb_f, raw_f)

        moe_out = m.end()
        self._fm_hc_post(x, moe_out, post_f, comb_f)

        if probe is not None:
            assert raw_f is not None
            probe[f"hc_mixes-{L}:1"] = raw_f
            probe[f"moe.out-{L}"] = moe_out.to(torch.float32).clone()
            probe[f"l_out-{L}"] = x.clone()
        return x, pre_f

    def head(
        self,
        x: torch.Tensor,
        pre: torch.Tensor,
        probe: dict[str, torch.Tensor] | None = None,
        *,
        out_logits: torch.Tensor | None = None,
        out_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        K = x.shape[0]
        if K > self.max_k:
            return super().head(x, pre, probe=probe)
        cfg = self.cfg
        xn_bf = out_hidden if out_hidden is not None else torch.empty((K, cfg.n), dtype=torch.bfloat16, device=self.device)
        cur_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        xn_p = torch.empty((K, cfg.n), dtype=torch.float32, device=self.device) if probe is not None else None
        self._fm_pre_norm(x, pre, self.output_norm, xn_bf, out_f32=xn_p, cur_out=cur_p)

        logits = out_logits if out_logits is not None else torch.empty((K, cfg.vocab), dtype=torch.float32, device=self.device)
        # Always use our NVRTC gemv_bf16 (zero cuBLAS init/workspace driver lock while Moe slots are in flight).
        self.fk.gemv_bf16(self.output, xn_bf, out_f32=logits)

        if probe is not None:
            assert cur_p is not None and xn_p is not None
            probe["hc_out"] = cur_p
            probe["result_norm"] = xn_p
            probe["result_output"] = logits
        return logits, xn_bf

    def _step_c_dispatch(
        self,
        state: State,
        ids_list: list[int],
        ids_t: torch.Tensor | None,
        K: int,
        pos0: int,
    ) -> tuple[torch.Tensor, View]:
        cfg = self.cfg
        cd = self._c_dispatch
        assert cd is not None
        cur_stream = torch.cuda.current_stream()
        stream = int(cur_stream.cuda_stream)

        if ids_t is None:
            assert self._ids_cpu_ring is not None
            slot_i = self._ids_ring_idx
            self._ids_ring_idx = (slot_i + 1) & 3
            cpu_buf = self._ids_cpu_ring[slot_i]
            self._ids_read[slot_i].synchronize()        # at once for one never recorded, or long done
            for j in range(K):
                cpu_buf[j] = ids_list[j]
            # The embedding reads the pinned ids itself: a copy would queue behind those of the hot set.
            ids_ptr = int(cpu_buf.data_ptr())
        else:
            ids_c = ids_t.contiguous()
            ids_ptr = int(ids_c.data_ptr())

        # Pre-allocate step outputs BEFORE layer 0 so no cudaMalloc can occur while Moe slots are in flight.
        view_aux = torch.zeros((K, len(VIEW_TAPS), cfg.n), dtype=torch.bfloat16, device=self.device)
        view_index = torch.full((K, len(VIEW_INDEX), cfg.idx_top), NONE, dtype=torch.int32, device=self.device)
        out_logits = torch.empty((K, cfg.vocab), dtype=torch.float32, device=self.device)
        out_hidden = torch.empty((K, cfg.n), dtype=torch.bfloat16, device=self.device)

        x_ptr = int(self._x_buf.data_ptr())
        if ids_t is None:
            try:
                cd.embed(stream, K, ids_ptr, x_ptr)
                self._ids_read[slot_i].record(cur_stream)
            except BaseException:
                cur_stream.synchronize()        # the embedding may be queued with nothing that marks its end
                raise
        else:
            cd.embed(stream, K, ids_ptr, x_ptr)

        moe_slices = self._moe_slices.get(K)
        if moe_slices is None:
            moe_slices = [(self._moe_x[L][:K], self._moe_ids[L][:K], self._moe_w[L][:K]) for L in range(cfg.layers)]
            self._moe_slices[K] = moe_slices

        # Snapshot State device pointers once for the step.
        raw_cap = state.raw_cap
        raw_ptrs = [int(t.data_ptr()) for t in state.raw]
        comp_ptrs = [int(t.data_ptr()) for t in state.comp]
        idx_ptrs = [int(t.data_ptr()) for t in state.index]
        st_kv_ptrs = [int(t.data_ptr()) for t in state.st_kv]
        st_gate_ptrs = [int(t.data_ptr()) for t in state.st_gate]
        st_caps = [int(t.shape[0]) for t in state.st_kv]

        pre_ptr = 0
        pre_a_ptr = cd.g.pre_a
        pre_f_ptr = cd.g.pre_f
        view_aux_ptr = int(view_aux.data_ptr())
        view_idx_ptr = int(view_index.data_ptr())
        n_taps = len(VIEW_TAPS)
        n_idx = len(VIEW_INDEX)
        bs = max(cfg.cand_block, 1)
        idx_top = cfg.idx_top
        cand_blocks = cfg.cand_blocks
        cand_src = cfg.cand_src
        own_kv = cfg.own_kv
        own_idx = cfg.own_idx
        ratios = cfg.compress_ratios
        kv_slot = cfg.kv_slot
        engram_slot = cfg.engram_slot
        engram = self.engram
        moe = self.moe
        tap_map = self._view_tap_map
        idx_map = self._view_idx_map
        arange_top = self._arange_top_2d[:K]
        arange_cand = self._arange_cand_2d[:K]
        sel_buf = self._sel_buf[:K]
        cand_buf = self._cand_buf[:K]
        iq_slice = self._iq[:K]
        iw_slice = self._iw[:K]

        sel: torch.Tensor | None = None
        sel_ptr = 0
        cand: torch.Tensor | None = None
        cand_ptr = 0
        can_c_idx = (
            not self.use_torch_topk
            and cfg.idx_heads == 32
            and cfg.idx_head == 128
            and bs == 8
            and idx_top <= 2048
            and cand_blocks <= 2048
        )
        use_tc_int = 1 if self.indexer.fp16_tc else 0
        if cd._idx_gen != self.indexer._gen:
            cd.sync_indexer(self.indexer)
        idx_max_rows = cd.idx_max_rows
        idx_max_blk = cd.idx_max_blk
        idx_max_cand = cd.idx_max_cand
        sel_buf_ptr = int(sel_buf.data_ptr())
        cand_buf_ptr = int(cand_buf.data_ptr())
        arange_top_ptr = int(arange_top.data_ptr())
        arange_cand_ptr = int(arange_cand.data_ptr())
        moe_out_buf = self._moe_out_buf[:K]
        moe_end_takes_out = hasattr(moe, "finish_args")
        eng_stream = self._engram_stream
        eng_event = self._engram_event
        keep_engram: list[torch.Tensor] = []

        for L in range(cfg.layers):
            if engram_slot[L] >= 0 and engram is not None:
                # Run engram.rows(L) on a dedicated side stream so its integrity check
                # (engram.py:75 `(out == BAD).any()`) never drains the main compute stream or Moe.
                if eng_stream is not None and eng_event is not None:
                    with torch.cuda.stream(eng_stream):
                        engram_rows = engram.rows(L)
                        if engram_rows is not None:
                            if engram_rows.device != self.device or engram_rows.dtype != torch.bfloat16:
                                rows_bf = engram_rows.to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()
                            elif not engram_rows.is_contiguous():
                                rows_bf = engram_rows.contiguous()
                            else:
                                rows_bf = engram_rows
                            eng_event.record(eng_stream)
                    if engram_rows is not None:
                        cur_stream.wait_event(eng_event)
                        rows_bf.record_stream(cur_stream)
                        keep_engram.append(rows_bf)
                        cd.engram(stream, L, K, x_ptr, int(rows_bf.data_ptr()))
                else:
                    engram_rows = engram.rows(L)
                    if engram_rows is not None:
                        if engram_rows.device != self.device or engram_rows.dtype != torch.bfloat16:
                            rows_bf = engram_rows.to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()
                        elif not engram_rows.is_contiguous():
                            rows_bf = engram_rows.contiguous()
                        else:
                            rows_bf = engram_rows
                        cd.engram(stream, L, K, x_ptr, int(rows_bf.data_ptr()))

            ratio = ratios[L]
            slot = kv_slot[L]
            comp_ptr = comp_ptrs[slot] if ratio != 0 else 0
            idx_ptr = idx_ptrs[slot] if own_kv[L] else 0
            st_kv_ptr = st_kv_ptrs[slot] if own_kv[L] else 0
            st_gate_ptr = st_gate_ptrs[slot] if own_kv[L] else 0
            st_cap = st_caps[slot] if own_kv[L] else 0

            need_score = False
            pick = False
            seen = 0
            nb_max = 0
            if own_idx[L]:
                seen = (pos0 + K) // ratio
                nb_max = (seen + bs - 1) // bs if seen > 0 else 0
                pick = cand_src == L
                need_score = seen > idx_top or (pick and nb_max > cand_blocks)

            tap_k = tap_map.get(L, -1)
            cd.attn_pre_idx(
                stream, L, K, pos0, raw_cap,
                raw_ptrs[L], comp_ptr, idx_ptr, st_kv_ptr, st_gate_ptr, st_cap,
                x_ptr, pre_ptr, view_aux_ptr, tap_k, n_taps, 1 if need_score else 0,
            )

            if own_idx[L]:
                if not need_score:
                    sel = arange_top
                    sel_ptr = arange_top_ptr
                    if pick:
                        cand = arange_cand
                        cand_ptr = arange_cand_ptr
                elif can_c_idx and seen <= idx_max_rows and nb_max <= idx_max_blk and cand_blocks * bs <= idx_max_cand:
                    within = cand_src >= 0 and cand_src < L and cand_ptr != 0
                    c_out_p = cand_buf_ptr if (pick and nb_max > cand_blocks) else 0
                    cd.indexer(
                        stream, K, pos0, ratio, seen, idx_top,
                        1 if pick else 0, 1 if within else 0, cand_blocks, bs, use_tc_int,
                        idx_ptrs[slot], cand_ptr if within else 0, sel_buf_ptr, c_out_p,
                    )
                    if pick:
                        if nb_max <= cand_blocks:
                            cand = arange_cand
                            cand_ptr = arange_cand_ptr
                        else:
                            cand = cand_buf
                            cand_ptr = cand_buf_ptr
                    if seen <= idx_top:
                        sel = arange_top
                        sel_ptr = arange_top_ptr
                    else:
                        sel = sel_buf
                        sel_ptr = sel_buf_ptr
                else:
                    within = cand_src >= 0 and cand_src < L and cand is not None
                    sel, cand = self.indexer.score_and_select(
                        iq_slice, iw_slice, state.index[slot],
                        pos0=pos0, ratio=ratio, idx_top=idx_top,
                        pick=pick, within=within, cand_i32=cand,
                        cand_blocks=cand_blocks, cand_block=bs,
                        use_torch_topk=self.use_torch_topk,
                        sel_out=sel_buf, cand_out=cand_buf if pick else None,
                    )
                    sel_ptr = int(sel.data_ptr())
                    cand_ptr = int(cand.data_ptr()) if cand is not None else 0
                    if cd._idx_gen != self.indexer._gen:
                        cd.sync_indexer(self.indexer)
                        idx_max_rows = cd.idx_max_rows
                        idx_max_blk = cd.idx_max_blk
                        idx_max_cand = cd.idx_max_cand

            idx_k = idx_map.get(L, -1)
            cd.attn_post_idx(
                stream, L, K, pos0, raw_cap,
                raw_ptrs[L], comp_ptr, sel_ptr, x_ptr, view_idx_ptr, idx_k, n_idx,
            )

            # The production router also computes the FFN mix. For other
            # shapes retain the independent launch overlapping cold experts.
            fuse = cfg.n == 5120 and cfg.experts == 384 and cfg.top_experts == 6 and self._hc_splits == 32
            cd.route(stream, L, K, x_ptr, pre_a_ptr, fuse=fuse)
            xf_bf, top_ids, top_w = moe_slices[L]
            moe.begin(L, xf_bf, top_ids, top_w)
            if not fuse:
                cd.hc_mix_ffn(stream, L, K, x_ptr)
            moe_out = moe.end(out=moe_out_buf) if moe_end_takes_out else moe.end()
            cd.hc_post_ffn(stream, K, x_ptr, int(moe_out.data_ptr()), 1 if moe_out.dtype == torch.bfloat16 else 0)
            pre_ptr = pre_f_ptr

        cd.head(stream, K, x_ptr, pre_ptr, int(out_hidden.data_ptr()), int(out_logits.data_ptr()))

        state.tokens.extend(ids_list)
        state.length = pos0 + K
        if state.length > state._high:
            state._high = state.length

        return out_logits, View(aux=view_aux, hidden=out_hidden, index=view_index)

    @torch.no_grad()
    def step(
        self,
        state: State,
        ids: torch.Tensor | Sequence[int],
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, View]:
        cfg = self.cfg
        ids_t: torch.Tensor | None = None
        if isinstance(ids, torch.Tensor):
            if ids.ndim != 1:
                raise ValueError(f"ids must be 1D, got shape {tuple(ids.shape)}")
            K = int(ids.shape[0])
            ids_list = [int(v) for v in ids.detach().cpu().tolist()]
            ids_t = ids.to(device=self.device, dtype=torch.int64)
        else:
            ids_list = [int(v) for v in ids]
            K = len(ids_list)

        if K > self.max_k:
            if self._has_prepacked:
                raise ValueError(
                    f"K={K} exceeds max_k={self.max_k} with pre-packed PAIR4 weights; "
                    f"pass max_k>={K} or chunk to <= {self.max_k} tokens"
                )
            if ids_t is None:
                ids_t = torch.tensor(ids_list, dtype=torch.int64, device=self.device)
            return super().step(state, ids_t, probe=probe)
        if K < 1:
            raise ValueError("ids must contain at least 1 token")
        pos0 = state.length
        if pos0 + K > state.cap:
            raise ValueError(f"state capacity {state.cap} exceeded: pos0={pos0}, K={K}")

        if self.engram is not None and len(cfg.engram_layers) > 0:
            self.engram.start(ids_list, state.history())

        # Fast CUDA C-dispatch path (zero Python ctypes marshalling per kernel, ~15x less host launch overhead).
        cd = self._c_dispatch
        if cd is not None and probe is None and not self.exact_ties:
            return self._step_c_dispatch(state, ids_list, ids_t, K, pos0)

        if ids_t is None:
            ids_t = torch.tensor(ids_list, dtype=torch.int64, device=self.device)
        x = self.embed(ids_t)
        pre: torch.Tensor | None = None
        sel: torch.Tensor | None = None
        cand: torch.Tensor | None = None

        # Pre-allocate step outputs BEFORE layer 0 so no cudaMalloc can occur while Moe slots are in flight.
        view_aux = torch.zeros((K, len(VIEW_TAPS), cfg.n), dtype=torch.bfloat16, device=self.device)
        view_index = torch.full((K, len(VIEW_INDEX), cfg.idx_top), NONE, dtype=torch.int32, device=self.device)
        out_logits = torch.empty((K, cfg.vocab), dtype=torch.float32, device=self.device)
        out_hidden = torch.empty((K, cfg.n), dtype=torch.bfloat16, device=self.device)

        for L in range(cfg.layers):
            tap_k = self._view_tap_map.get(L)
            if tap_k is not None:
                self.fm_launch.launch(
                    "view_tap_mean_fm",
                    ((cfg.n + 255) // 256, K, 1),
                    (256, 1, 1),
                    ctypes.c_int(K),
                    ctypes.c_int(cfg.n),
                    ctypes.c_int(cfg.hc),
                    ctypes.c_int(tap_k),
                    ctypes.c_int(len(VIEW_TAPS)),
                    _ptr(x),
                    _ptr(view_aux),
                )

            x, pre_a, sel, cand = self.attention_half(L, state, x, pre, pos0=pos0, sel=sel, cand=cand, probe=probe)

            idx_k = self._view_idx_map.get(L)
            if idx_k is not None and sel is not None:
                sel_i32 = sel.to(torch.int32) if sel.dtype != torch.int32 else sel
                self.fm_launch.launch(
                    "view_index_mask_fm",
                    ((cfg.idx_top + 255) // 256, K, 1),
                    (256, 1, 1),
                    ctypes.c_int(K),
                    ctypes.c_int(cfg.idx_top),
                    ctypes.c_int(idx_k),
                    ctypes.c_int(len(VIEW_INDEX)),
                    ctypes.c_int64(pos0),
                    ctypes.c_int(cfg.compress_ratios[L]),
                    _ptr(sel_i32),
                    _ptr(view_index),
                )

            x, pre = self.expert_half(L, x, pre_a, probe=probe)

        assert pre is not None
        logits, hidden_bf = self.head(x, pre, probe=probe, out_logits=out_logits, out_hidden=out_hidden)

        state.tokens.extend(ids_list)
        state.length = pos0 + K
        if state.length > state._high:
            state._high = state.length

        return logits, View(aux=view_aux, hidden=hidden_bf, index=view_index)


# ======================================================================================
# Item 1 Benchmark: Synthetic 210K Indexer Timing
# ======================================================================================

def benchmark_indexer_210k(
    ks: tuple[int, ...] = (1, 4, 8),
    pos0: int = 210_000,
    iters: int = 20,
    warmup: int = 5,
    device: str = "cuda",
) -> dict[str, Any]:
    """Benchmark all 8 real-model indexer scoring layers at 210K positions (synthetic keys)."""
    dev = torch.device(device)
    torch.manual_seed(42)
    max_k = max(ks)
    keys_r2 = [
        (torch.randn((105_032, 128), dtype=torch.float32, device=dev) * 0.1).to(torch.float16)
        for _ in range(3)
    ]
    keys_r1 = (torch.randn((210_032, 128), dtype=torch.float32, device=dev) * 0.1).to(torch.float16)
    iqs = [torch.randn((max_k, 32, 128), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]
    iws = [torch.randn((max_k, 32), dtype=torch.float32, device=dev) * 0.1 for _ in range(8)]

    idxer = FastIndexer(device=device, max_k=max_k, max_rows=210_032)

    cfg = Config.load(Path(__file__).resolve().parents[3] / "bench/deepseek1214/plan-inputs/index/metadata.json")
    dummy = Model.__new__(Model)
    dummy.cfg = cfg
    dummy.device = dev
    dummy.exact_ties = False
    dummy._use_fp16_indexer = (dev.type == "cuda")
    dummy._arange_top = torch.arange(cfg.idx_top, dtype=torch.int64, device=dev)
    dummy._arange_cand = torch.arange(cfg.cand_blocks, dtype=torch.int64, device=dev)
    dummy._arange_bs = torch.arange(cfg.cand_block, dtype=torch.int64, device=dev)

    class _DummyState:
        pass
    st = _DummyState()
    st.index = [keys_r2[0], keys_r2[1], keys_r2[2], keys_r1]

    layers = (2, 8, 14, 20, 24, 28, 32, 36)
    results: dict[str, Any] = {"pos0": pos0, "device": str(dev), "modes": {}}

    def run_fused(K: int, use_torch_topk: bool):
        cand = None
        sels = []
        for li, L in enumerate(layers):
            slot = cfg.kv_slot[L]
            ratio = cfg.compress_ratios[L]
            pick = (L == 20)
            within = (L > 20)
            sel, cand = idxer.score_and_select(
                iqs[li][:K], iws[li][:K], st.index[slot],
                pos0=pos0, ratio=ratio, idx_top=cfg.idx_top,
                pick=pick, within=within, cand_i32=cand,
                cand_blocks=cfg.cand_blocks, cand_block=cfg.cand_block,
                use_torch_topk=use_torch_topk,
            )
            sels.append(sel)
        return sels, cand

    def run_model_ref(K: int):
        cand = None
        sels = []
        for li, L in enumerate(layers):
            sel, cand = dummy._score_and_select(L, st, pos0, iqs[li][:K], iws[li][:K], cand, probe=None)
            sels.append(sel)
        return sels, cand

    def time_fn(fn, K: int) -> tuple[float, list[float]]:
        for _ in range(warmup):
            fn(K)
        if dev.type == "cuda":
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(iters):
                ev0.record()
                fn(K)
                ev1.record()
                ev1.synchronize()
                samples.append(ev0.elapsed_time(ev1))
            samples.sort()
            return samples[len(samples) // 2], samples
        else:
            samples = []
            for _ in range(iters):
                t0 = time.perf_counter()
                fn(K)
                samples.append((time.perf_counter() - t0) * 1000.0)
            samples.sort()
            return samples[len(samples) // 2], samples

    for mode_name, fn in [
        ("model_py_baseline", run_model_ref),
        ("fused_score_torch_topk", lambda K: run_fused(K, True)),
        ("fused_score_radix_topk", lambda K: run_fused(K, False)),
    ]:
        results["modes"][mode_name] = {}
        for K in ks:
            med, samples = time_fn(fn, K)
            results["modes"][mode_name][str(K)] = {
                "median_ms": round(med, 4),
                "min_ms": round(min(samples), 4),
                "max_ms": round(max(samples), 4),
            }
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(benchmark_indexer_210k(), indent=2))
