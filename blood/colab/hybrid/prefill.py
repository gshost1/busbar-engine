"""A prompt or its new suffix, layer by layer over the new tokens.

prefill(model, layout, state, ids) -> (logits of the last token, View of up to 512 new tokens). `state` is left as step() over
the same ids leaves it: window rings, compressed rows and index keys, compressor inputs, length.

THE CONE. Compressed rows come from layers 2, 8, 14 and 20 only, so what a layer above 20 computes for a token is read
by the next 127 tokens of the next layer and by nobody else. The logits, the 512 views and the rings of 160 keys
therefore need layers 0 to 19 for the whole prompt, layer 20 up to its compressed rows, and layers 20 to 39 for the last
639 (layer 39) to 2,925 (layer 20) tokens. Nothing is approximated. It halves the work, and layer 20, whose indexer has
the most rows, scores them for 2,925 tokens and not for 200,000.

TIME, 200,000 random tokens on the real weights in holder.py, H=128, RTX PRO 6000 Blackwell, 24 Turin cores: 59.6 s WITHOUT the
Engram disk (rows of zeros). `--time 200000 --holder DIR` measures it, `--budget 200000` prints the second column for any length:
max(multiply-adds at 45% of the BF16 peak, bytes at 75% of the bandwidth), written before the measurement.

    part                                    multiply-adds   VRAM traffic   budget  measured
    experts, 6 routed + shared                    1.0e15         7.3 TB      9.7      18.8   with waiting for cold experts
    attention, window + 512 rows                  1.6e14        13.1 TB     11.0      11.9
    indexer scores                                1.3e14         8.1 TB      6.8      10.2
    streams, mixes, norms, router                 1.2e13         3.3 TB      2.8       8.8
    q_a, kv, q_b, out_a, out_b                    5.1e14         2.2 TB      4.5       5.6
    lent memory, out and back                                   0.03 TB      0.5       2.7   its host pages are new: 1.0 for 20,000 tokens, 0.12 again
    Engram projection, compressed rows            6.7e13         0.2 TB      0.6       1.1
    cold experts over PCIe                                      0.22 TB      4.1         -   in experts; the ring alone runs at 55 GB/s
    20,000 tokens: 9.7 to 11.2 s, 13.8 s with work=300 MiB. 1,000 tokens: 4 to 5 s, nearly all of it 5,700 cold experts.

THE DISK DECIDES. The rows are 9.6 million reads of 264 bytes at random places (24 a token in each of layers 1 and 14), half of
them due before layer 1. The network disk of a Colab G4 gives 2,400 to 2,800 a second: 3,000 tokens took 64 s, 57 of them
waiting, and 200,000 would take about 5 minutes with the scan of engram.py. 60 s need 130,000 to 190,000 reads a second.

MEMORY. The streams [T, 4, 5120] stay in float in VRAM; moving them to host RAM would cost 20 round trips. They, the expert inputs,
the sums and the chosen rows (116 KB a token) get the memory of the hot experts of the LAST layers, whose bytes wait in host RAM
and come back before those layers run. `lend` limits that: a longer prompt goes through layers 0 to 20 in parts, 200,000 tokens in
2, each of which brings the cold experts of those layers once more. Peaks measured at 200,000 tokens: 1.6 GB of VRAM beside the
weights (0.65 GB with work=300 MiB), 16.7 GB of host RAM with the lent bytes. At least 0.5 GiB of VRAM must be free behind the ring of 230 MB.
While memory is lent, no other process may read the hot experts of the holder.

EXPERTS. All tokens of an expert in one batch, experts in ascending number, which is the order of the sum of the engine;
so hot or cold changes nothing. An r3 weight is level (1, 4, 7, 12) x (8+m)/8 x 2^e: at most 8 significant bits, so exact in BF16.
The input is a signed byte x a float step, and rounds. Against the kernel of step(), on real weights:
    "ordered"   its bits, a (token, expert) pair at a time: for checks
    "dense"     BF16 inputs on tensor cores: 0.6% off for an expert (norm of the difference)
    "two"       inputs as the sum of two BF16: no closer behind all layers, so not worth its time
Behind 224 tokens of text, logits and states of Model.step in steps of 8 tokens differ by 7 and 8% (median) from those of steps of
3, and by 7 and 8% from "dense": no more than step() differs from itself. The next 16 tokens had the same best token.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import concurrent.futures
import contextlib
import ctypes
import fcntl
import functools
import hashlib
import importlib.util
import itertools
import json
import math
import mmap
import os
from pathlib import Path
import signal
import stat
import sys
import threading
import time

import numpy as np
import torch

from blood.colab import canary, mode_b_bench, stage

TILE = 45, 75       # assumed shares in percent: of the BF16 peak in products, of the bandwidth in traffic
CARD = dict(macs=503.8e12/2, bytes=1597e9, pcie=54e9)
REAL = dict(n=5120, ff=2304, experts=384, heads=64, head=512, rank=1280, groups=8, out_rank=1024, window=128, idx_heads=32,
            idx_head=128, idx_top=512, cand=2048*8, layers=40, sources=(2, 8, 14, 20), scoring=(2, 8, 14, 20, 24, 28, 32, 36),
            engram=(1, 14), table=24*256, expert_bytes=14376960, hot=128, lend=12 << 30)
VIEW = 512          # tokens whose states the drafter gets
RING = 160          # keys a layer keeps: window + KEEP


def cone(T, layers, sources, window, view=VIEW, ring=RING):
    """[(out, keys, into)] by layer: how many of the last tokens leave it, need its window keys, and enter it."""
    need, plan = min(view, T), []
    for l in reversed(range(layers)):
        keys = min(T, max(need + window - 1, ring))
        into = T if l in sources else keys
        plan.append((need, keys, into))
        need = into
    return plan[::-1]


def budget(T, m=REAL, card=CARD):
    """{part: (multiply-adds, bytes of VRAM traffic, seconds)}."""
    g = argparse.Namespace(**m)
    parts = {}

    def add(name, macs, size):
        a, b, s = parts.get(name, (0, 0, 0))
        parts[name] = a + macs, b + size, s + max(macs/card["macs"]/TILE[0], size/card["bytes"]/TILE[1])*100

    stream, wide = 16*g.n, g.heads*g.head
    for l, (o, keys, into) in enumerate(cone(T, g.layers, g.sources, g.window)):
        ratio = 0 if l < min(g.sources) else 1 if l >= max(g.sources) else 2
        add("streams, mixes, norms, router", (48*4*g.n + g.experts*g.n)*o, 10*stream*o + 2*stream*(into - o))
        add("q_a, kv, q_b, out_a, out_b", (g.rank*(g.n + wide) + wide*g.out_rank + g.groups*g.out_rank*g.n)*o + g.head*g.n*keys,
            (12*wide + 32*g.n)*o)
        rows = g.window + (g.idx_top if ratio else 0)
        add("attention, window + chosen rows", 2*rows*wide*o,
            o*((8*g.idx_top*g.head if ratio else 0) + 6*g.window*g.head + 16*wide + 12*g.heads*rows))
        if l in g.sources:
            add("compressed rows", (2*g.n + g.idx_head)*g.head*T, 32*g.head*T)
        if l in g.scoring:
            seen = T//ratio
            pairs = o*(seen - o/ratio/2) if l <= max(g.sources) else o*min(g.cand, seen)
            add("indexer scores", (pairs*g.idx_head + o*(g.rank*g.idx_head + g.n))*g.idx_heads, 8*pairs*(g.idx_heads + 1))
        if l in g.engram:
            add("Engram projection", 5*g.n*g.table*o, (6*g.table + 60*g.n + 3*stream)*o)
        add("experts, 6 routed and shared", 21*g.n*g.ff*o, 7*o*180e3 + g.experts*12*g.n*g.ff)
    lent = T*(16*g.n + 2*g.n + 4*g.n + 4*g.idx_top + 2*g.head)
    times_, lent = -(-lent//g.lend), min(lent, g.lend)          # parts of the prompt
    cold = (g.experts - g.hot)*(g.layers + (times_ - 1)*max(g.sources))*g.expert_bytes
    parts["cold experts over PCIe (beside the GPU)"] = 0, cold, cold/card["pcie"]
    parts["memory lent by hot experts, out and back"] = 0, 2*lent, 2*lent/card["pcie"]
    return parts


# ---- what the model is ----

NAMES = dict(       # here: (the GGUF metadata name behind "deepseek41.", the field of model.Config)
    window=("attention.sliding_window", "window"), ratios=("attention.compress_ratios", "compress_ratios"),
    sources=("attention.kv_source_layers", "kv_source_layers"), scoring=("attention.indexer.source_layers", "idx_source_layers"),
    top=("attention.indexer.top_k", "idx_top"), pick=("attention.indexer.candidate_source_layer", "cand_src"),
    blocks=("attention.indexer.candidate_top_k_blocks", "cand_blocks"), block=("attention.indexer.candidate_block_size", "cand_block"),
    groups=("attention.output_group_count", "groups"), rot=("rope.dimension_count", "rot"), base=("rope.freq_base", "rope_base"),
    far_base=("attention.compress_rope_freq_base", "comp_base"), factor=("rope.scaling.factor", "yarn_factor"),
    context=("rope.scaling.original_context_length", "ctx_orig"), fast=("rope.scaling.yarn_beta_fast", "beta_fast"),
    slow=("rope.scaling.yarn_beta_slow", "beta_slow"), eps=("attention.layer_norm_rms_epsilon", "eps"),
    hc_eps=("hyper_connection.epsilon", "hc_eps"), sinkhorn=("hyper_connection.sinkhorn_iterations", "sinkhorn"),
    scale=("expert_weights_scale", "weights_scale"), engram=("ple.layers", "engram_layers"))


def facts(cfg):
    """The numbers of NAMES from a model.Config or from the GGUF metadata as a dict."""
    read = (lambda name, field: cfg["deepseek41." + name]) if isinstance(cfg, dict) else (lambda name, field: getattr(cfg, field))
    out = argparse.Namespace(**{key: read(*names) for key, names in NAMES.items()})
    out.sources, out.scoring, out.ratios, out.engram = map(list, (out.sources, out.scoring, out.ratios, out.engram))
    return out


# ---- kernels: what torch has no single operation for ----

KERNELS = r"""
typedef unsigned short u16;
FN u16 bf(float f) { u32 u = bits_of(f); return (u16)((u + 0x7fffu + (u >> 16 & 1u)) >> 16); }
// 32 values as whole numbers of -127..127 times a step, as the r3 kernel takes them, then as one BF16 number each or the sum of two.
FN void fold(const float *v, int pieces, u16 *out, u64 apart) {
    float top = 0.0f;
    for (int j = 0; j < 32; j++) { float a = fabsf(v[j]); top = a > top ? a : top; }
    float up = top < 1e-30f ? 0.0f : 127.0f/top, unit = top*(1.0f/127.0f);
    for (int j = 0; j < 32; j++) {
        float x = (float)(signed char)(bits_of(v[j]*up + 12582912.0f) & 255u)*unit;
        out[j] = bf(x);
        if (pieces > 1) out[apart + j] = bf(x - float_of((u32)out[j] << 16));
    }
}
// An r3 matrix as BF16 [rows, 32*blocks]. No value is rounded: a weight has 8 significant bits.
ENTRY unpack(int count, const u8 *m, int blocks, u16 *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int row = (int)(i/blocks), k = (int)(i%blocks), r = row%16;
    const u8 *strip = m + (u64)(row/16)*208*blocks;
    const u32 *b = (const u32 *)(strip + 192*k + 4*r);
    float s = float_of(((u32)strip[192*blocks + 16*k + r] << 20) + (96u << 23));
    u32 low[2], high = b[32];
    low[0] = b[0]; low[1] = b[16];
    for (int v = 0; v < 8; v++) {
        u32 w = weights(low[v/4] >> 2*(v%4), high >> v);
        for (int j = 0; j < 4; j++) out[32*i + 4*v + j] = (u16)(bits_of((float)(signed char)(w >> 8*j)*s) >> 16);
    }
}
// BF16 rows idx[] of an array in spans of `each` rows. pieces 0: as they are, else folded, [pieces, rows, n].
ENTRY take(int count, const u64 *base, int each, const int *idx, int n, int pieces, u64 apart, u16 *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int row = idx[i/(n/32)], k = (int)(i%(n/32));
    const u16 *from = (const u16 *)base[row/each] + (u64)(row%each)*n + 32*k;
    float v[32];
    if (!pieces) { for (int j = 0; j < 32; j++) out[32*i + j] = from[j]; return; }
    for (int j = 0; j < 32; j++) v[j] = float_of((u32)from[j] << 16);
    fold(v, pieces, out + 32*i, apart);
}
ENTRY hidden(int count, const float *g, const float *u, const float *weight, int ff, int pieces, u64 apart, u16 *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    float v[32], w = weight[i/(ff/32)];
    for (int j = 0; j < 32; j++) v[j] = activate(g[32*i + j], u[32*i + j], w);
    fold(v, pieces, out + 32*i, apart);
}
ENTRY add(int count, const float *in, const int *idx, int n, const u64 *base, int each) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int row = idx[i/n];
    ((float *)base[row/each])[(u64)(row%each)*n + i%n] += in[i];
}
// The 24 products of a hyper-connection to pre [4], post [4] and comb [from, to].
ENTRY mixes(int count, const float *raw, const float *base, const float *scale, float eps, int rounds, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    const float *r = raw + 24*i;
    float *o = out + 24*i, m[16];
    for (int k = 0; k < 4; k++) {
        o[k] = 1.0f/(1.0f + expf(-(r[k]*scale[0] + base[k]))) + eps;
        o[4 + k] = 1.0f/(1.0f + expf(-(r[4 + k]*scale[1] + base[4 + k])))*2.0f;
    }
    for (int s = 0; s < 4; s++) {
        float x[4], top = 0.0f, sum = 0.0f;
        for (int d = 0; d < 4; d++) { x[d] = fmaf(r[8 + 4*s + d], scale[2], base[8 + 4*s + d]); top = !d || x[d] > top ? x[d] : top; }
        for (int d = 0; d < 4; d++) { x[d] = expf(x[d] - top); sum += x[d]; }
        float inv = 1.0f/sum;
        for (int d = 0; d < 4; d++) m[4*s + d] = fmaf(x[d], inv, eps);
    }
    for (int k = 0; k < rounds; k++) for (int a = 0; a < 4; a++) {      // even: a destination, odd: a source
        int first = k & 1 ? 4*a : a, step = k & 1 ? 1 : 4;
        float sum = eps;
        for (int b = 0; b < 4; b++) sum += m[first + step*b];
        float inv = 1.0f/sum;
        for (int b = 0; b < 4; b++) m[first + step*b] *= inv;
    }
    for (int k = 0; k < 16; k++) o[8 + k] = m[k];
}
"""


@functools.cache       # compiled once, while a server makes a Prefill for every long prompt
def launcher(device):
    """mode_b_bench with the kernels above beside its own, as a copy of the module, and its launcher."""
    spec = importlib.util.spec_from_file_location("blood_prefill_kernels", mode_b_bench.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.KERNEL += KERNELS
    m.ENTRIES += ("unpack", "take", "hidden", "add", "mixes")
    return m, m.GpuLaunch() if device.type == "cuda" else m.HostLaunch()


_PREFILL_GPU_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

static __device__ __forceinline__ u32 bits_of(float f) { union { float f; u32 u; } c; c.f = f; return c.u; }
static __device__ __forceinline__ float float_of(u32 u) { union { float f; u32 u; } c; c.u = u; return c.f; }
#define NEG_INF (float_of(0xff800000u))
static __device__ __forceinline__ u16 bf(float f) { u32 u = bits_of(f); return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static __device__ __forceinline__ float bf_to_f(u16 h) { return float_of((u32)h << 16); }
static __device__ __forceinline__ u16 f_to_f16(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
static __device__ __forceinline__ float f16_to_f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
static __device__ __forceinline__ u32 pack_f16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
static __device__ __forceinline__ u32 pack_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
static __device__ __forceinline__ u32 smem_u32(const void *p) {
    u32 addr;
    asm volatile(
        "{\n\t"
        " .reg .u64 u64a;\n\t"
        " cvta.to.shared.u64 u64a, %1;\n\t"
        " cvt.u32.u64 %0, u64a;\n\t"
        "}\n"
        : "=r"(addr) : "l"(p)
    );
    return addr;
}
static __device__ __forceinline__ void ldmatrix_x2(u32 &b0, u32 &b1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}
static __device__ __forceinline__ void ldmatrix_x2_trans(u32 &b0, u32 &b1, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}
static __device__ __forceinline__ void mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
static __device__ __forceinline__ u32 r3_weights(u32 low, u32 high) {
    u32 l = low & 0x03030303u, s = high & 0x01010101u;
    u32 m = 0x01010101u + 3u*l + ((l & (l >> 1) & 0x01010101u) << 1);
    return (m ^ (s*255u)) + s;
}
static __device__ __forceinline__ float r3_activate(float g, float u, float weight) {
    float a = g > 10.0f ? 10.0f : g;
    float b = u > 10.0f ? 10.0f : u < -10.0f ? -10.0f : u;
    float x = a < -80.0f ? 80.0f : -a;
    float t = x*1.4426950408889634f + 12582912.0f;
    float k = t - 12582912.0f;
    float r = (x - k*0.693359375f) + k*2.12194440e-4f;
    float p = 1.0f/720.0f;
    p = p*r + 1.0f/120.0f; p = p*r + 1.0f/24.0f; p = p*r + 1.0f/6.0f; p = p*r + 0.5f; p = p*r + 1.0f; p = p*r + 1.0f;
    float e = float_of(bits_of(p) + (bits_of(t) << 23));
    return a/(1.0f + e)*b*weight;
}
static __device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// 1. Coalesced 1-launch unpack of gate -> gu[0:ff], up -> gu[ff:2*ff], down -> dn[0:n]
extern "C" __global__ void pf_unpack_expert_bf16(
    int n_tiles_g, int n_tiles_d, int ff, int n,
    const u8 *data, u64 off_d, u64 off_u,
    u16 *gu_out, u16 *dn_out
) {
    __shared__ u32 s_l0[16], s_l1[16], s_hi[16];
    __shared__ float s_sc[16];

    int bid = blockIdx.x;
    const u8 *m;
    u16 *out;
    int blocks, cols;
    if (bid < n_tiles_g) {
        m = data; out = gu_out; blocks = n >> 5; cols = n;
    } else if (bid < 2 * n_tiles_g) {
        bid -= n_tiles_g;
        m = data + off_u; out = gu_out + (size_t)ff * n; blocks = n >> 5; cols = n;
    } else {
        bid -= 2 * n_tiles_g;
        m = data + off_d; out = dn_out; blocks = ff >> 5; cols = ff;
    }

    const int strip_idx = bid / blocks;
    const int k = bid - strip_idx * blocks;
    const u8 *strip = m + (u64)strip_idx * 208 * blocks;
    const int tid = threadIdx.x;

    if (tid < 16) {
        const u32 *b = (const u32 *)(strip + 192 * k);
        s_l0[tid] = b[tid];
        s_l1[tid] = b[16 + tid];
        s_hi[tid] = b[32 + tid];
        s_sc[tid] = float_of(((u32)strip[192 * blocks + 16 * k + tid] << 20) + (96u << 23));
    }
    __syncthreads();

    const int r = tid >> 4;        // 0..15
    const int p = tid & 15;        // 0..15 (2 weights per thread)
    const int v = p >> 1;          // 0..7
    const int hj = (p & 1) * 2;    // 0 or 2
    const u32 low_src = (v < 4) ? s_l0[r] : s_l1[r];
    const u32 w = r3_weights(low_src >> (2 * (v & 3)), s_hi[r] >> v);
    const float sc = s_sc[r];
    const float f0 = (float)(signed char)(w >> (8 * hj)) * sc;
    const float f1 = (float)(signed char)(w >> (8 * (hj + 1))) * sc;
    const u16 b0 = (u16)(bits_of(f0) >> 16);
    const u16 b1 = (u16)(bits_of(f1) >> 16);
    u16 *dst = out + (size_t)(strip_idx * 16 + r) * cols + 32 * k;
    ((u32 *)dst)[p] = (u32)b0 | ((u32)b1 << 16);
}

// 2. Coalesced warp-per-32-block take + fold
extern "C" __global__ void pf_take_fast(
    int total_blocks, const u64 *base, int each, const int *idx,
    int n, int pieces, u64 apart, u16 *out
) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int nblk = n >> 5;
    const int row_i = blk / nblk;
    const int k = blk - row_i * nblk;
    const int tok = idx[row_i];
    const u16 *from = (const u16 *)base[tok / each] + (u64)(tok % each) * n + 32 * k;
    const u16 raw = from[lane];
    if (!pieces) {
        out[(u64)blk * 32 + lane] = raw;
        return;
    }
    const float val = bf_to_f(raw);
    const float top = warp_max(fabsf(val));
    const float up = top < 1e-30f ? 0.0f : 127.0f / top;
    const float unit = top * (1.0f / 127.0f);
    const float x = (float)(signed char)(bits_of(val * up + 12582912.0f) & 255u) * unit;
    const u16 q0 = bf(x);
    out[(u64)blk * 32 + lane] = q0;
    if (pieces > 1) {
        out[apart + (u64)blk * 32 + lane] = bf(x - bf_to_f(q0));
    }
}

// 3. Coalesced warp-per-32-block hidden activation on fused gu [m, 2*ff]
extern "C" __global__ void pf_hidden_gu_fast(
    int total_blocks, const float *gu, const float *weight,
    int ff, int pieces, u64 apart, u16 *out
) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int fblk = ff >> 5;
    const int row = blk / fblk;
    const int k = blk - row * fblk;
    const float *rp = gu + (u64)row * (2 * ff);
    const float val = r3_activate(rp[32 * k + lane], rp[ff + 32 * k + lane], weight[row]);
    const float top = warp_max(fabsf(val));
    const float up = top < 1e-30f ? 0.0f : 127.0f / top;
    const float unit = top * (1.0f / 127.0f);
    const float x = (float)(signed char)(bits_of(val * up + 12582912.0f) & 255u) * unit;
    const u16 q0 = bf(x);
    out[(u64)blk * 32 + lane] = q0;
    if (pieces > 1) {
        out[apart + (u64)blk * 32 + lane] = bf(x - bf_to_f(q0));
    }
}

// 4. Vectorized float4 scatter-add onto spans
extern "C" __global__ void pf_add_f4(
    int total_f4, const float *in, const int *idx, int n, const u64 *base, int each
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_f4) return;
    const int n4 = n >> 2;
    const int row = i / n4;
    const int c4 = i - row * n4;
    const int tok = idx[row];
    float4 v = ((const float4 *)in)[i];
    float4 *dst = ((float4 *)((float *)base[tok / each] + (u64)(tok % each) * n)) + c4;
    float4 cur = *dst;
    cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
    *dst = cur;
}

// 5. Fused collapse(x, pre) + RMSNorm + BF16 (1 pass over x when n <= 6144)
extern "C" __global__ void pf_collapse_norm_bf16(
    int K, int n, int use_pre, int pre_stride, const float *x, const float *pre,
    const float *w, float eps, u16 *out_bf16
) {
    __shared__ float s_sum[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float *xt = x + (size_t)t * 4 * n;
    float p0 = 1.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (use_pre) {
        const float *pt = pre + (size_t)t * pre_stride;
        p0 = pt[0]; p1 = pt[1]; p2 = pt[2]; p3 = pt[3];
    }

    float reg[24];
    int cnt = 0;
    float sq = 0.0f;
    if (n <= 24 * 256) {
        for (int j = tid; j < n; j += 256) {
            float v = use_pre ? (p0*xt[j] + p1*xt[n + j] + p2*xt[2*n + j] + p3*xt[3*n + j]) : xt[j];
            reg[cnt++] = v;
            sq += v * v;
        }
    } else {
        for (int j = tid; j < n; j += 256) {
            float v = use_pre ? (p0*xt[j] + p1*xt[n + j] + p2*xt[2*n + j] + p3*xt[3*n + j]) : xt[j];
            sq += v * v;
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    u16 *out = out_bf16 + (size_t)t * n;
    if (n <= 24 * 256) {
        int idx = 0;
        for (int j = tid; j < n; j += 256) out[j] = bf(reg[idx++] * inv * w[j]);
    } else {
        for (int j = tid; j < n; j += 256) {
            float v = use_pre ? (p0*xt[j] + p1*xt[n + j] + p2*xt[2*n + j] + p3*xt[3*n + j]) : xt[j];
            out[j] = bf(v * inv * w[j]);
        }
    }
}

// 6. 1-pass RMSNorm over wide = 4*n for hyper-connection mix()
extern "C" __global__ void pf_norm_wide(
    int K, int wide, int out_bf16_mode, const float *x, float eps, void *out
) {
    __shared__ float s_sum[16];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float *xt = x + (size_t)t * wide;
    float sq = 0.0f;
    for (int j = tid; j < wide; j += 512) {
        float v = xt[j];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 16) ? s_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)wide + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    if (out_bf16_mode) {
        u16 *o = (u16 *)out + (size_t)t * wide;
        for (int j = tid; j < wide; j += 512) o[j] = bf(xt[j] * inv);
    } else {
        float *o = (float *)out + (size_t)t * wide;
        for (int j = tid; j < wide; j += 512) o[j] = xt[j] * inv;
    }
}

// 7. In-place spread (optionally fusing (sum + y).bf16().f32() and pre = mix[:, :4])
extern "C" __global__ void pf_spread_inplace(
    int K, int n, int add_sum,
    const float *y, const float *sum_ptr, const float *mix,
    float *x, float *pre_out
) {
    const int t = blockIdx.y;
    const int j = blockIdx.x * 256 + threadIdx.x;
    const float *mt = mix + (size_t)t * 24;
    if (pre_out != NULL && blockIdx.x == 0 && threadIdx.x < 4) {
        pre_out[(size_t)t * 4 + threadIdx.x] = mt[threadIdx.x];
    }
    if (j >= n) return;
    float yv = y[(size_t)t * n + j];
    if (add_sum) {
        yv = bf_to_f(bf(sum_ptr[(size_t)t * n + j] + yv));
    }
    float *xt = x + (size_t)t * 4 * n;
    const float x0 = xt[j], x1 = xt[n + j], x2 = xt[2*n + j], x3 = xt[3*n + j];
    const float *post = mt + 4;
    const float *comb = mt + 8;
    xt[j]       = yv * post[0] + x0 * comb[0] + x1 * comb[4] + x2 * comb[8]  + x3 * comb[12];
    xt[n + j]   = yv * post[1] + x0 * comb[1] + x1 * comb[5] + x2 * comb[9]  + x3 * comb[13];
    xt[2*n + j] = yv * post[2] + x0 * comb[2] + x1 * comb[6] + x2 * comb[10] + x3 * comb[14];
    xt[3*n + j] = yv * post[3] + x0 * comb[3] + x1 * comb[7] + x2 * comb[11] + x3 * comb[15];
}

// 8. Fused router softplus + sqrt + top-k + weight normalization (int32 ids!)
extern "C" __global__ void pf_router_top6(
    int K, int experts, int top_k, float scale,
    const float *logits, const float *bias, int *ids_out, float *w_out
) {
    __shared__ float s_sc[1024];
    __shared__ float s_bi[1024];
    __shared__ float s_val[4];
    __shared__ int s_idx[4];
    __shared__ int chosen_id[16];
    __shared__ float chosen_sc[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float *lt = logits + (size_t)t * experts;

    for (int e = tid; e < experts; e += 128) {
        float l = lt[e];
        float sp = (l > 20.0f) ? l : (float)log1p(exp((double)l));
        float sc = sqrtf(sp);
        s_sc[e] = sc;
        s_bi[e] = sc + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < top_k; k++) {
        float bv = NEG_INF;
        int bi = 0x7fffffff;
        for (int e = tid; e < experts; e += 128) {
            float v = s_bi[e];
            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float best_v = s_val[0]; int best_i = s_idx[0];
            for (int w = 1; w < 4; w++) {
                if (s_val[w] > best_v || (s_val[w] == best_v && s_idx[w] < best_i)) {
                    best_v = s_val[w]; best_i = s_idx[w];
                }
            }
            chosen_id[k] = best_i;
            chosen_sc[k] = s_sc[best_i];
            s_bi[best_i] = NEG_INF;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; k++) sum += chosen_sc[k];
        float inv = scale / (sum + 1e-20f);
        int *io = ids_out + (size_t)t * top_k;
        float *wo = w_out + (size_t)t * top_k;
        for (int k = 0; k < top_k; k++) {
            io[k] = chosen_id[k];
            wo[k] = chosen_sc[k] * inv;
        }
    }
}

// 9. Fused RMSNorm + RoPE + FP16 (D <= 1024, e.g. kv=512, comp=512, idx_k=128)
extern "C" __global__ void pf_norm_rope_fp16(
    int K, int D, int rot, int cs_stride,
    const float *in, const float *w, const float *cos_p, const float *sin_p,
    float eps, u16 *out_fp16
) {
    __shared__ float s_buf[1024];
    __shared__ float s_sum[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float *it = in + (size_t)t * D;
    float sq = 0.0f;
    for (int j = tid; j < D; j += 256) {
        float v = it[j];
        s_buf[j] = v;
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int j = tid; j < D; j += 256) s_buf[j] = s_buf[j] * inv * w[j];
    __syncthreads();

    u16 *ot = out_fp16 + (size_t)t * D;
    const int pre_rot = D - rot;
    for (int j = tid; j < pre_rot; j += 256) ot[j] = f_to_f16(s_buf[j]);
    const float *ct = cos_p + (size_t)t * cs_stride;
    const float *st = sin_p + (size_t)t * cs_stride;
    for (int p = tid; p < (rot >> 1); p += 256) {
        float a = s_buf[pre_rot + 2 * p];
        float b = s_buf[pre_rot + 2 * p + 1];
        float co = ct[p], si = st[p];
        ot[pre_rot + 2 * p]     = f_to_f16(a * co - b * si);
        ot[pre_rot + 2 * p + 1] = f_to_f16(a * si + b * co);
    }
}

// 10. Fused RMSNorm + BF16 (qr: D=1280)
extern "C" __global__ void pf_norm_bf16(
    int K, int D, const float *in, const float *w, float eps, u16 *out_bf16
) {
    __shared__ float s_sum[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float *it = in + (size_t)t * D;
    float sq = 0.0f;
    for (int j = tid; j < D; j += 256) {
        float v = it[j];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    u16 *ot = out_bf16 + (size_t)t * D;
    for (int j = tid; j < D; j += 256) ot[j] = bf(it[j] * inv * w[j]);
}

// 11. In-place RoPE on last rot values of [K, H, D] FP32
extern "C" __global__ void pf_rope_inplace(
    int K, int H, int D, int rot, int cs_stride, int back,
    float *x, const float *cos_p, const float *sin_p
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int half_r = rot >> 1;
    const float *ct = cos_p + (size_t)t * cs_stride;
    const float *st = sin_p + (size_t)t * cs_stride;
    float *xt = x + ((size_t)t * H + h) * D + (D - rot);
    for (int p = threadIdx.x; p < half_r; p += blockDim.x) {
        float a = xt[2 * p], b = xt[2 * p + 1];
        float co = ct[p], si = back ? -st[p] : st[p];
        xt[2 * p]     = a * co - b * si;
        xt[2 * p + 1] = a * si + b * co;
    }
}

// 12. Fused Engram gate + add
extern "C" __global__ void pf_engram_gate_add(
    int K, int hc, int n, float eps, float inv_sqrt_n,
    const float *kv, const float *gate, float *x
) {
    __shared__ double s_d[8];
    __shared__ float s_xsq[8], s_ksq[8];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    float *xh = x + ((size_t)t * hc + h) * n;
    const float *kh = kv + ((size_t)t * (hc + 1) + h) * n;
    const float *kv_val = kv + ((size_t)t * (hc + 1) + hc) * n;

    float xsq = 0.0f, ksq = 0.0f;
    for (int j = tid; j < n; j += 256) {
        float xv = xh[j], kvv = kh[j];
        xsq += xv * xv; ksq += kvv * kvv;
    }
    xsq = warp_sum(xsq); ksq = warp_sum(ksq);
    if ((tid & 31) == 0) { s_xsq[tid >> 5] = xsq; s_ksq[tid >> 5] = ksq; }
    __syncthreads();
    if (tid < 32) {
        float tx = (tid < 8) ? s_xsq[tid] : 0.0f;
        float tk = (tid < 8) ? s_ksq[tid] : 0.0f;
        tx = warp_sum(tx); tk = warp_sum(tk);
        if (tid == 0) {
            s_xsq[0] = rsqrtf(tx / (float)n + eps);
            s_ksq[0] = rsqrtf(tk / (float)n + eps);
        }
    }
    __syncthreads();
    const float ix = s_xsq[0], ik = s_ksq[0];
    const float *gh = gate + (size_t)h * n;
    double dot = 0.0;
    for (int j = tid; j < n; j += 256) {
        dot += (double)(xh[j] * ix * kh[j] * ik * gh[j]);
    }
    // Warp reduce double
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if ((tid & 31) == 0) s_d[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; w++) tot += s_d[w];
        float d = (float)tot * inv_sqrt_n;
        float rt = sqrtf(fmaxf(fabsf(d), 1e-6f));
        float signed_rt = (d < 0.0f) ? -rt : rt;
        s_xsq[0] = 1.0f / (1.0f + expf(-signed_rt));
    }
    __syncthreads();
    const float sig = s_xsq[0];
    for (int j = tid; j < n; j += 256) xh[j] += kv_val[j] * sig;
}

// 13. Fused shared expert activation: silu(min(g, 10)) * clamp(u, -10, 10) -> BF16 or FP32
extern "C" __global__ void pf_shared_act(
    int total, int out_bf16_mode, const float *g, const float *u, void *out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float gv = g[i]; if (gv > 10.0f) gv = 10.0f;
    float uv = u[i]; if (uv > 10.0f) uv = 10.0f; else if (uv < -10.0f) uv = -10.0f;
    float h = (gv / (1.0f + expf(-gv))) * uv;
    if (out_bf16_mode) ((u16 *)out)[i] = bf(h);
    else ((float *)out)[i] = h;
}

// 14. Fused Tensor Core Indexer Scoring: out[t, r] = sum_{h=0..31} max(hq[t,h].keys[r], 0) * iw[t,h]
extern "C" __global__ void pf_idx_score_f16(
    int K, int R, const u16 *hq, const float *iw, const u16 *keys, const int *nv, float *out
) {
    __shared__ __align__(16) u16 smem_K[32][136];
    __shared__ float smem_out[4][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tgrp = lane & 3;
    const int t = blockIdx.y * 4 + warp;
    const bool valid_t = (t < K);
    const int nv_t = valid_t ? nv[t] : 0;

    u32 q0[8][4], q1[8][4];
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (valid_t) {
        const u32 *qt = (const u32 *)(hq + (size_t)t * 32 * 128);
        const float *iwt = iw + (size_t)t * 32;
        w0 = iwt[grp]; w1 = iwt[grp + 8]; w2 = iwt[grp + 16]; w3 = iwt[grp + 24];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int c0 = k * 8 + tgrp, c1 = c0 + 4;
            q0[k][0] = qt[(grp)      * 64 + c0];
            q0[k][1] = qt[(grp + 8)  * 64 + c0];
            q0[k][2] = qt[(grp)      * 64 + c1];
            q0[k][3] = qt[(grp + 8)  * 64 + c1];
            q1[k][0] = qt[(grp + 16) * 64 + c0];
            q1[k][1] = qt[(grp + 24) * 64 + c0];
            q1[k][2] = qt[(grp + 16) * 64 + c1];
            q1[k][3] = qt[(grp + 24) * 64 + c1];
        }
    }

    const int r_start = blockIdx.x * 1024;
    const int r_end = (r_start + 1024 < R) ? (r_start + 1024) : R;
    const int ld_row = lane & 7;
    const int ld_col = (lane & 8) ? 8 : 0;

    for (int r = r_start; r < r_end; r += 32) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int idx = tid + u * 128;
            int kr = idx >> 4;
            int kc = (idx & 15) * 8;
            int gr = r + kr;
            *(uint4 *)(&smem_K[kr][kc]) = (gr < R) ? *(const uint4 *)(keys + (size_t)gr * 128 + kc) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (valid_t) {
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int kb = n * 8;
                float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
                float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    u32 b0, b1;
                    ldmatrix_x2(b0, b1, smem_u32(&smem_K[kb + ld_row][k * 16 + ld_col]));
                    mma_m16n8k16(c00, c01, c02, c03, q0[k][0], q0[k][1], q0[k][2], q0[k][3], b0, b1, c00, c01, c02, c03);
                    mma_m16n8k16(c10, c11, c12, c13, q1[k][0], q1[k][1], q1[k][2], q1[k][3], b0, b1, c10, c11, c12, c13);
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
                    smem_out[warp][kb + 2 * tgrp]     = se;
                    smem_out[warp][kb + 2 * tgrp + 1] = so;
                }
            }
            __syncwarp();
            int gr = r + lane;
            if (gr < R) {
                out[(size_t)t * R + gr] = (gr < nv_t) ? smem_out[warp][lane] : NEG_INF;
            }
        }
        __syncthreads();
    }
}

// 15. Fused ReLU + iw reduction for general/FP32 scores tiles
extern "C" __global__ void pf_relu_iw_reduce(
    int K, int H, int R_tile, int R_total, int r0,
    int s_is_f16, const void *s, int iw_is_f16, const void *iw,
    const int *nv, float *out
) {
    const int r = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    if (r >= R_tile) return;
    const int gr = r0 + r;
    if (gr >= nv[t]) {
        out[(size_t)t * R_total + gr] = NEG_INF;
        return;
    }
    float acc = 0.0f;
    if (s_is_f16) {
        const u16 *sp = (const u16 *)s + (size_t)t * H * R_tile + r;
        if (iw_is_f16) {
            const u16 *wp = (const u16 *)iw + (size_t)t * H;
            for (int h = 0; h < H; h++) {
                float v = f16_to_f(sp[(size_t)h * R_tile]);
                if (v > 0.0f) acc += v * f16_to_f(wp[h]);
            }
        } else {
            const float *wp = (const float *)iw + (size_t)t * H;
            for (int h = 0; h < H; h++) {
                float v = f16_to_f(sp[(size_t)h * R_tile]);
                if (v > 0.0f) acc += v * wp[h];
            }
        }
    } else {
        const float *sp = (const float *)s + (size_t)t * H * R_tile + r;
        const float *wp = (const float *)iw + (size_t)t * H;
        for (int h = 0; h < H; h++) {
            float v = sp[(size_t)h * R_tile];
            if (v > 0.0f) acc += v * wp[h];
        }
    }
    out[(size_t)t * R_total + gr] = acc;
}

// 16. Zero-host-sync 2-pass histogram bound + candidate gather for shortlist()
static __device__ __forceinline__ u32 f2ord(float v) {
    u32 u = bits_of(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
static __device__ __forceinline__ float ord2f(u32 o) {
    u32 u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return float_of(u);
}
extern "C" __global__ void pf_shortlist_select(
    int K, int R, int least, int most, int none_val,
    const float *c, const int *nv,
    float *bound_out, u8 *good_out, int *rows_out
) {
    __shared__ u32 hist[2048];
    __shared__ u32 s_pref, s_b1, s_b2, s_ord_bnd, s_wpos;
    __shared__ int s_state;  // 0: found, 1: need pass 1b, 2: need pass 1c, -1: failed

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int nvt = nv[t] < R ? nv[t] : R;
    const float *ct = c + (size_t)t * R;
    int *ro = rows_out + (size_t)t * most;

    if (nvt < least) {
        for (int j = tid; j < most; j += 256) ro[j] = none_val;
        if (tid == 0) { bound_out[t] = NEG_INF; good_out[t] = 0; }
        return;
    }

    // Pass 1a: top 11 bits
    for (int i = tid; i < 2048; i += 256) hist[i] = 0;
    __syncthreads();
    for (int r = tid; r < nvt; r += 256) {
        u32 o = f2ord(ct[r]);
        atomicAdd(&hist[o >> 21], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        u32 cum = 0;
        s_state = -1;
        for (int b = 2047; b >= 0; b--) {
            u32 h = hist[b];
            if (cum + h >= (u32)least) {
                s_b1 = (u32)b;
                s_pref = cum;
                if (cum + h <= (u32)most) {
                    s_ord_bnd = (u32)b << 21;
                    s_state = 0;
                } else {
                    s_state = 1;
                }
                break;
            }
            cum += h;
        }
    }
    __syncthreads();

    // Pass 1b: middle 11 bits within bin s_b1
    if (s_state == 1) {
        const u32 target_b1 = s_b1;
        for (int i = tid; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int r = tid; r < nvt; r += 256) {
            u32 o = f2ord(ct[r]);
            if ((o >> 21) == target_b1) atomicAdd(&hist[(o >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            u32 cum = s_pref;
            s_state = -1;
            for (int b = 2047; b >= 0; b--) {
                u32 h = hist[b];
                if (cum + h >= (u32)least) {
                    s_b2 = (u32)b;
                    s_pref = cum;
                    if (cum + h <= (u32)most) {
                        s_ord_bnd = (target_b1 << 21) | ((u32)b << 10);
                        s_state = 0;
                    } else {
                        s_state = 2;
                    }
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }

    // Pass 1c: low 10 bits within (s_b1, s_b2)
    if (s_state == 2) {
        const u32 target_hi = (s_b1 << 11) | s_b2;
        for (int i = tid; i < 1024; i += 256) hist[i] = 0;
        __syncthreads();
        for (int r = tid; r < nvt; r += 256) {
            u32 o = f2ord(ct[r]);
            if ((o >> 10) == target_hi) atomicAdd(&hist[o & 1023u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            u32 cum = s_pref;
            s_state = -1;
            for (int b = 1023; b >= 0; b--) {
                u32 h = hist[b];
                if (cum + h >= (u32)least) {
                    if (cum + h <= (u32)most) {
                        s_ord_bnd = (target_hi << 10) | (u32)b;
                        s_state = 0;
                    }
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }

    if (s_state != 0) {
        for (int j = tid; j < most; j += 256) ro[j] = none_val;
        if (tid == 0) { bound_out[t] = NEG_INF; good_out[t] = 0; }
        return;
    }

    // Pass 2: gather all r < nvt with c[t, r] >= bnd directly into rows_out[t]
    const float bnd = ord2f(s_ord_bnd);
    if (tid == 0) s_wpos = 0;
    __syncthreads();
    for (int r = tid; r < nvt; r += 256) {
        if (ct[r] >= bnd) {
            u32 p = atomicAdd(&s_wpos, 1u);
            if (p < (u32)most) ro[p] = r;
        }
    }
    __syncthreads();
    const u32 got = s_wpos;
    for (int j = (int)got + tid; j < most; j += 256) ro[j] = none_val;
    if (tid == 0) {
        bound_out[t] = bnd;
        good_out[t] = (got >= (u32)least && got <= (u32)most) ? 1 : 0;
    }
}

// 17. Fused Tensor Core MQA FlashAttention + Window + 512 Comp Rows + Sink + Forward/Undo RoPE -> [groups, K, wide] BF16
// Supports any rot in (0, 128] divisible by 16 (e.g. rot=64 on DeepSeek 1214, rot=128).
extern "C" __global__ void pf_mqa_attn_f16(
    int K, int a0, int window, int roll_base,
    int ratio, int top_k, int groups, int rot, int cs_stride,
    const float *q_f32,
    const u16 *roll_fp16,
    const u16 *comp_fp16,
    const int *sel_i32,
    const float *sinks,
    const float *cos_f32,
    const float *sin_f32,
    u16 *out_bf16
) {
    __shared__ __align__(16) u16 smem_K[32][520];
    __shared__ float smem_S[2][4][16][16];
    __shared__ float smem_qmax[2][4][16];
    __shared__ u32 smem_valid;
    __shared__ int smem_sel[32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_h = warp >> 2;
    const int warp_d = warp & 3;
    const int grp = lane >> 2;
    const int tgrp = lane & 3;

    const int t = blockIdx.y;
    const int h_base = blockIdx.x * 32 + warp_h * 16;
    const int d_base = warp_d * 128;
    const int h0 = h_base + grp;
    const int h1 = h_base + grp + 8;

    const float *qt0 = q_f32 + ((size_t)t * 64 + h0) * 512 + d_base;
    const float *qt1 = q_f32 + ((size_t)t * 64 + h1) * 512 + d_base;
    const float *ct = cos_f32 + (size_t)t * cs_stride;
    const float *st = sin_f32 + (size_t)t * cs_stride;

    const int k_rot_start = 8 - (rot >> 4);
    const int dn_rot_start = 16 - (rot >> 3);

    float qm0 = 0.0f, qm1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int off0 = k * 16 + 2 * tgrp, off1 = off0 + 8;
        float a0v = qt0[off0], a1v = qt0[off0 + 1], b0v = qt0[off1], b1v = qt0[off1 + 1];
        float c0v = qt1[off0], c1v = qt1[off0 + 1], d0v = qt1[off1], d1v = qt1[off1 + 1];
        if (warp_d == 3 && k >= k_rot_start) {
            int p0 = (k - k_rot_start) * 8 + tgrp, p1 = p0 + 4;
            float co0 = ct[p0], si0 = st[p0], co1 = ct[p1], si1 = st[p1];
            float na0 = a0v*co0 - a1v*si0, na1 = a0v*si0 + a1v*co0; a0v = na0; a1v = na1;
            float nb0 = b0v*co1 - b1v*si1, nb1 = b0v*si1 + b1v*co1; b0v = nb0; b1v = nb1;
            float nc0 = c0v*co0 - c1v*si0, nc1 = c0v*si0 + c1v*co0; c0v = nc0; c1v = nc1;
            float nd0 = d0v*co1 - d1v*si1, nd1 = d0v*si1 + d1v*co1; d0v = nd0; d1v = nd1;
        }
        qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(a0v), fabsf(a1v)), fmaxf(fabsf(b0v), fabsf(b1v))));
        qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(c0v), fabsf(c1v)), fmaxf(fabsf(d0v), fabsf(d1v))));
    }
    qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, 1));
    qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, 2));
    qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, 1));
    qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, 2));
    if (tgrp == 0) {
        smem_qmax[warp_h][warp_d][grp]     = qm0;
        smem_qmax[warp_h][warp_d][grp + 8] = qm1;
    }
    __syncthreads();

    float e0 = fmaxf(fmaxf(smem_qmax[warp_h][0][grp],     smem_qmax[warp_h][1][grp]),
                     fmaxf(smem_qmax[warp_h][2][grp],     smem_qmax[warp_h][3][grp]));
    float e1 = fmaxf(fmaxf(smem_qmax[warp_h][0][grp + 8], smem_qmax[warp_h][1][grp + 8]),
                     fmaxf(smem_qmax[warp_h][2][grp + 8], smem_qmax[warp_h][3][grp + 8]));
    e0 = fmaxf(e0, 1e-6f); e1 = fmaxf(e1, 1e-6f);
    const float inv_e0 = 1.0f / e0, inv_e1 = 1.0f / e1;
    const float sc0 = e0 * 0.04419417382415922f;
    const float sc1 = e1 * 0.04419417382415922f;

    u32 q_reg[8][4];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int off0 = k * 16 + 2 * tgrp, off1 = off0 + 8;
        float a0v = qt0[off0], a1v = qt0[off0 + 1], b0v = qt0[off1], b1v = qt0[off1 + 1];
        float c0v = qt1[off0], c1v = qt1[off0 + 1], d0v = qt1[off1], d1v = qt1[off1 + 1];
        if (warp_d == 3 && k >= k_rot_start) {
            int p0 = (k - k_rot_start) * 8 + tgrp, p1 = p0 + 4;
            float co0 = ct[p0], si0 = st[p0], co1 = ct[p1], si1 = st[p1];
            float na0 = a0v*co0 - a1v*si0, na1 = a0v*si0 + a1v*co0; a0v = na0; a1v = na1;
            float nb0 = b0v*co1 - b1v*si1, nb1 = b0v*si1 + b1v*co1; b0v = nb0; b1v = nb1;
            float nc0 = c0v*co0 - c1v*si0, nc1 = c0v*si0 + c1v*co0; c0v = nc0; c1v = nc1;
            float nd0 = d0v*co1 - d1v*si1, nd1 = d0v*si1 + d1v*co1; d0v = nd0; d1v = nd1;
        }
        q_reg[k][0] = pack_f16x2(a0v * inv_e0, a1v * inv_e0);
        q_reg[k][1] = pack_f16x2(c0v * inv_e1, c1v * inv_e1);
        q_reg[k][2] = pack_f16x2(b0v * inv_e0, b1v * inv_e0);
        q_reg[k][3] = pack_f16x2(d0v * inv_e1, d1v * inv_e1);
    }

    float m0 = sinks[h0], m1 = sinks[h1];
    float l0 = 1.0f, l1 = 1.0f;
    float o_reg[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; dn++) {
        o_reg[dn][0] = 0.0f; o_reg[dn][1] = 0.0f; o_reg[dn][2] = 0.0f; o_reg[dn][3] = 0.0f;
    }

    const int n_win_tiles = window >> 5;
    const int n_comp_tiles = (ratio != 0) ? (top_k >> 5) : 0;
    const int n_tiles = n_win_tiles + n_comp_tiles;
    const int nv_t = (ratio != 0) ? ((a0 + t + 1) / ratio) : 0;
    const int ld_row = lane & 7;
    const int ld_col = (lane & 8) ? 8 : 0;
    const int ld_vrow = lane & 15;

    for (int tile = 0; tile < n_tiles; tile++) {
        if (tile < n_win_tiles) {
            const int j0 = tile * 32;
            if (tid < 32) {
                int pos = (a0 + t) - window + 1 + j0 + tid;
                u32 mask = __ballot_sync(0xffffffffu, pos >= 0);
                if (tid == 0) smem_valid = mask;
            }
            const u16 *src_base = roll_fp16 + (size_t)(roll_base + t + j0) * 512;
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int idx = tid + u * 256;
                int kr = idx >> 6;
                int kc = (idx & 63) * 8;
                *(uint4 *)(&smem_K[kr][kc]) = *(const uint4 *)(src_base + (size_t)kr * 512 + kc);
            }
        } else {
            const int c0 = (tile - n_win_tiles) * 32;
            if (tid < 32) {
                int row = sel_i32[(size_t)t * top_k + c0 + tid];
                bool ok = (row >= 0 && row < nv_t);
                smem_sel[tid] = ok ? row : -1;
                u32 mask = __ballot_sync(0xffffffffu, ok);
                if (tid == 0) smem_valid = mask;
            }
            __syncthreads();
            #pragma unroll
            for (int u = 0; u < 8; u++) {
                int idx = tid + u * 256;
                int kr = idx >> 6;
                int kc = (idx & 63) * 8;
                int ridx = smem_sel[kr];
                *(uint4 *)(&smem_K[kr][kc]) = (ridx >= 0) ? *(const uint4 *)(comp_fp16 + (size_t)ridx * 512 + kc) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        const u32 vmask = smem_valid;
        if (vmask == 0u) continue;

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const int kb = half * 16;
            const u32 hmask = (vmask >> kb) & 0xffffu;
            if (hmask == 0u) continue;

            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                u32 b0, b1, b2, b3;
                ldmatrix_x2(b0, b1, smem_u32(&smem_K[kb + ld_row][d_base + k * 16 + ld_col]));
                ldmatrix_x2(b2, b3, smem_u32(&smem_K[kb + 8 + ld_row][d_base + k * 16 + ld_col]));
                mma_m16n8k16(s00, s01, s02, s03, q_reg[k][0], q_reg[k][1], q_reg[k][2], q_reg[k][3], b0, b1, s00, s01, s02, s03);
                mma_m16n8k16(s10, s11, s12, s13, q_reg[k][0], q_reg[k][1], q_reg[k][2], q_reg[k][3], b2, b3, s10, s11, s12, s13);
            }
            smem_S[warp_h][warp_d][grp][2 * tgrp]         = s00;
            smem_S[warp_h][warp_d][grp][2 * tgrp + 1]     = s01;
            smem_S[warp_h][warp_d][grp + 8][2 * tgrp]     = s02;
            smem_S[warp_h][warp_d][grp + 8][2 * tgrp + 1] = s03;
            smem_S[warp_h][warp_d][grp][2 * tgrp + 8]     = s10;
            smem_S[warp_h][warp_d][grp][2 * tgrp + 9]     = s11;
            smem_S[warp_h][warp_d][grp + 8][2 * tgrp + 8] = s12;
            smem_S[warp_h][warp_d][grp + 8][2 * tgrp + 9] = s13;
            __syncthreads();

            int c0 = 2 * tgrp, c1 = c0 + 1, c2 = c0 + 8, c3 = c0 + 9;
            float r00 = (smem_S[warp_h][0][grp][c0] + smem_S[warp_h][1][grp][c0] + smem_S[warp_h][2][grp][c0] + smem_S[warp_h][3][grp][c0]) * sc0;
            float r01 = (smem_S[warp_h][0][grp][c1] + smem_S[warp_h][1][grp][c1] + smem_S[warp_h][2][grp][c1] + smem_S[warp_h][3][grp][c1]) * sc0;
            float r02 = (smem_S[warp_h][0][grp][c2] + smem_S[warp_h][1][grp][c2] + smem_S[warp_h][2][grp][c2] + smem_S[warp_h][3][grp][c2]) * sc0;
            float r03 = (smem_S[warp_h][0][grp][c3] + smem_S[warp_h][1][grp][c3] + smem_S[warp_h][2][grp][c3] + smem_S[warp_h][3][grp][c3]) * sc0;
            float r10 = (smem_S[warp_h][0][grp + 8][c0] + smem_S[warp_h][1][grp + 8][c0] + smem_S[warp_h][2][grp + 8][c0] + smem_S[warp_h][3][grp + 8][c0]) * sc1;
            float r11 = (smem_S[warp_h][0][grp + 8][c1] + smem_S[warp_h][1][grp + 8][c1] + smem_S[warp_h][2][grp + 8][c1] + smem_S[warp_h][3][grp + 8][c1]) * sc1;
            float r12 = (smem_S[warp_h][0][grp + 8][c2] + smem_S[warp_h][1][grp + 8][c2] + smem_S[warp_h][2][grp + 8][c2] + smem_S[warp_h][3][grp + 8][c2]) * sc1;
            float r13 = (smem_S[warp_h][0][grp + 8][c3] + smem_S[warp_h][1][grp + 8][c3] + smem_S[warp_h][2][grp + 8][c3] + smem_S[warp_h][3][grp + 8][c3]) * sc1;

            if (!((hmask >> c0) & 1u)) { r00 = NEG_INF; r10 = NEG_INF; }
            if (!((hmask >> c1) & 1u)) { r01 = NEG_INF; r11 = NEG_INF; }
            if (!((hmask >> c2) & 1u)) { r02 = NEG_INF; r12 = NEG_INF; }
            if (!((hmask >> c3) & 1u)) { r03 = NEG_INF; r13 = NEG_INF; }

            float tm0 = fmaxf(fmaxf(r00, r01), fmaxf(r02, r03));
            float tm1 = fmaxf(fmaxf(r10, r11), fmaxf(r12, r13));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            float nm0 = fmaxf(m0, tm0), nm1 = fmaxf(m1, tm1);
            float alpha0 = expf(m0 - nm0), alpha1 = expf(m1 - nm1);
            float p00 = expf(r00 - nm0), p01 = expf(r01 - nm0), p02 = expf(r02 - nm0), p03 = expf(r03 - nm0);
            float p10 = expf(r10 - nm1), p11 = expf(r11 - nm1), p12 = expf(r12 - nm1), p13 = expf(r13 - nm1);

            float tl0 = p00 + p01 + p02 + p03;
            float tl1 = p10 + p11 + p12 + p13;
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
            tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
            tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);

            l0 = l0 * alpha0 + tl0; l1 = l1 * alpha1 + tl1;
            m0 = nm0; m1 = nm1;

            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                o_reg[dn][0] *= alpha0; o_reg[dn][1] *= alpha0;
                o_reg[dn][2] *= alpha1; o_reg[dn][3] *= alpha1;
            }
            u32 pa0 = pack_f16x2(p00, p01), pa1 = pack_f16x2(p10, p11);
            u32 pa2 = pack_f16x2(p02, p03), pa3 = pack_f16x2(p12, p13);

            #pragma unroll
            for (int dn = 0; dn < 16; dn++) {
                u32 vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, smem_u32(&smem_K[kb + ld_vrow][d_base + dn * 8]));
                mma_m16n8k16(o_reg[dn][0], o_reg[dn][1], o_reg[dn][2], o_reg[dn][3],
                             pa0, pa1, pa2, pa3, vb0, vb1,
                             o_reg[dn][0], o_reg[dn][1], o_reg[dn][2], o_reg[dn][3]);
            }
            __syncthreads();
        }
    }

    const float inv_l0 = 1.0f / l0, inv_l1 = 1.0f / l1;
    const int hpg = 64 / groups;
    const int g0 = h0 / hpg, hl0 = h0 - g0 * hpg;
    const int g1 = h1 / hpg, hl1 = h1 - g1 * hpg;
    const int wide = hpg * 512;
    u16 *out0 = out_bf16 + ((size_t)g0 * K + t) * wide + hl0 * 512 + d_base;
    u16 *out1 = out_bf16 + ((size_t)g1 * K + t) * wide + hl1 * 512 + d_base;

    #pragma unroll
    for (int dn = 0; dn < 16; dn++) {
        float v0 = o_reg[dn][0] * inv_l0, v1 = o_reg[dn][1] * inv_l0;
        float v2 = o_reg[dn][2] * inv_l1, v3 = o_reg[dn][3] * inv_l1;
        if (warp_d == 3 && dn >= dn_rot_start) {
            int p = (dn - dn_rot_start) * 4 + tgrp;
            float co = ct[p], si = -st[p];
            float u0 = v0*co - v1*si, u1 = v0*si + v1*co; v0 = u0; v1 = u1;
            float u2 = v2*co - v3*si, u3 = v2*si + v3*co; v2 = u2; v3 = u3;
        }
        *(u32 *)(out0 + dn * 8 + 2 * tgrp) = pack_bf16x2(v0, v1);
        *(u32 *)(out1 + dn * 8 + 2 * tgrp) = pack_bf16x2(v2, v3);
    }
}

// 18. 1-launch PAIR4 dequant -> BF16 (bit-identical to Prefill.open_pairs)
extern "C" __global__ void pf_open_pairs(
    int total_blocks, const u8 *codes, const u8 *scales, const float *lut, u16 *out_bf16
) {
    const int blk = blockIdx.x * 16 + (threadIdx.x >> 4);
    if (blk >= total_blocks) return;
    const int p = threadIdx.x & 15;   // 0..15 (1 byte -> 2 weights)
    const float sc = float_of(((u32)scales[blk] << 20) + (96u << 23));
    const int code = (int)codes[(size_t)blk * 16 + p];
    const float w0 = lut[2 * code] * sc;
    const float w1 = lut[2 * code + 1] * sc;
    ((u32 *)(out_bf16 + (size_t)blk * 32))[p] = pack_bf16x2(w0, w1);
}
"""

_PREFILL_GPU_ENTRIES = (
    "pf_unpack_expert_bf16", "pf_take_fast", "pf_hidden_gu_fast", "pf_add_f4",
    "pf_collapse_norm_bf16", "pf_norm_wide", "pf_spread_inplace", "pf_router_top6",
    "pf_norm_rope_fp16", "pf_norm_bf16", "pf_rope_inplace", "pf_engram_gate_add",
    "pf_shared_act", "pf_idx_score_f16", "pf_relu_iw_reduce", "pf_shortlist_select",
    "pf_mqa_attn_f16", "pf_open_pairs",
)

_PREFILL_GPU_SINGLETON = None


class _PrefillGpuKernels:
    """NVRTC-compiled fused CUDA kernels for Prefill."""

    def __init__(self):
        torch.zeros(1, device="cuda")
        maj, mn = torch.cuda.get_device_capability(0)
        lib = mode_b_bench.nvrtc_library()
        prog = ctypes.c_void_p()
        if lib.nvrtcCreateProgram(ctypes.byref(prog), _PREFILL_GPU_SRC.encode(), b"prefill_gpu.cu", 0, None, None):
            raise RuntimeError("nvrtcCreateProgram failed")
        opts = [f"--gpu-architecture=compute_{maj}{mn}".encode(), b"--fmad=false", b"--prec-div=true", b"--ftz=false"]
        code = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        sz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
        log = ctypes.create_string_buffer(max(sz.value, 1))
        lib.nvrtcGetProgramLog(prog, log)
        if code:
            lib.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError("nvrtc prefill_gpu.cu: " + log.value.decode())
        lib.nvrtcGetPTXSize(prog, ctypes.byref(sz))
        ptx = ctypes.create_string_buffer(sz.value)
        lib.nvrtcGetPTX(prog, ptx)
        lib.nvrtcDestroyProgram(ctypes.byref(prog))

        self.driver = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        self.check(self.driver.cuModuleLoadData(ctypes.byref(self.module), ptx.value))
        self.entry = {}
        for name in _PREFILL_GPU_ENTRIES:
            fn = ctypes.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode()))
            self.entry[name] = fn
        self._pair4_lut = None

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    def launch(self, name, grid, block, *args):
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(
            self.entry[name], int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]), 0, stream, params, None,
        ))

    def pair4_lut(self, device):
        if self._pair4_lut is None or self._pair4_lut.device != device:
            from blood.colab.hybrid.fast import PAIR4_TABLE
            with torch.inference_mode(False):
                self._pair4_lut = torch.from_numpy(PAIR4_TABLE.reshape(-1).astype("float32")).to(device).contiguous()
        return self._pair4_lut


def _get_prefill_gpu_kernels():
    global _PREFILL_GPU_SINGLETON
    if _PREFILL_GPU_SINGLETON is None:
        _PREFILL_GPU_SINGLETON = _PrefillGpuKernels()
    return _PREFILL_GPU_SINGLETON


def P(t):
    return ctypes.c_void_p(t.data_ptr())


I, U = ctypes.c_int, ctypes.c_uint64


def times(a, b):
    """a @ b with the sums and the result in float: on tensor cores for BF16 and FP16, whose products are exact there."""
    if a.dtype == torch.float32 or a.device.type == "cpu":
        return torch.matmul(a.float(), b.float())
    try:
        return (torch.mm if a.dim() == 2 else torch.bmm)(a, b, out_dtype=torch.float32)
    except TypeError:       # torch before 2.8: the result is rounded once more
        return torch.matmul(a, b).float()


def half_times(a, b):
    """a @ b in FP16 with the result in FP16 as well."""
    return torch.matmul(a, b) if a.device.type == "cuda" else torch.matmul(a.float(), b.float()).half()


def product(w, x):
    """x [K, cols] times the matrix w [rows, cols] of the file: BF16 weights take a BF16 input."""
    return times(x.to(w.dtype), w.t())


def even(x):
    """x as FP16 with its largest value in 0.5..1, and the powers of two that were taken out, one for each x[i]."""
    e = torch.frexp(x.flatten(1).abs().amax(1)).exponent
    e = torch.ldexp(x.new_ones(len(x)), e).reshape(-1, *[1]*(x.dim() - 1))
    return (x/e).half(), e


# ---- memory ----

class Mover:
    """Bytes between ordinary host memory and the GPU at the speed of the bus: threads copy to or from pinned pieces."""

    def __init__(self, device, threads=12, pieces=6, size=32 << 20):
        self.cuda, self.size, self.pieces = device.type == "cuda", size, pieces
        self.pool = concurrent.futures.ThreadPoolExecutor(threads, "prefill-copy")
        self.stream, self.pinned = (torch.cuda.Stream(device) if self.cuda else None), None

    def copy(self, dst, src, parts=4):
        """Host to host, by several threads."""
        step = -(-len(src)//parts)
        one = lambda a: ctypes.memmove(dst.data_ptr() + a, src.data_ptr() + a, min(step, len(src) - a))
        list(self.pool.map(one, range(0, len(src), step)))

    def move(self, pairs, up):
        """All of [(device bytes, host bytes)], up to the device or down from it."""
        if not self.cuda:
            for d, h in pairs:
                (d if up else h).copy_(h if up else d)
            return
        torch.cuda.current_stream().synchronize()
        if self.pinned is None:
            with torch.inference_mode(False):
                self.pinned = torch.empty((self.pieces, self.size), dtype=torch.uint8, pin_memory=True)
        jobs = [(d[a:a + self.size], h[a:a + self.size]) for d, h in pairs for a in range(0, len(d), self.size)]
        busy = [None]*self.pieces       # down: what still has to leave the piece; up: the event behind its last use
        for i, (d, h) in enumerate(jobs):
            k = i % self.pieces
            room = self.pinned[k][:len(d)]
            self.settle(busy[k], up)
            if up:
                self.copy(room, h)
            with torch.cuda.stream(self.stream):
                (d if up else room).copy_(room if up else d, non_blocking=True)
                busy[k] = self.stream.record_event(), h, room
        for k in range(self.pieces):
            self.settle(busy[(len(jobs) + k) % self.pieces], up)

    def settle(self, job, up):
        if job:
            job[0].synchronize()
            if not up:
                self.copy(job[1], job[2])

    def close(self):
        self.pool.shutdown()


SHM = Path("/dev/shm")


def _loan_dir():
    directory = SHM/f"blood-lent-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    stage._verify_private_dir(directory)
    return directory


def _place(layout):
    """Where the bytes lent by the experts of a holder wait, and which holder it is. None if the weights are of this process alone."""
    home = getattr(layout, "holder_path", None)
    if home is None:
        return None
    s = os.stat(Path(home)/"holder.sock")
    key = hashlib.sha256(str(home).encode()).hexdigest()[:16]
    directory = _loan_dir()
    legacy = _marker(SHM/f"{directory.name}-{key}")
    if os.path.lexists(legacy):
        raise RuntimeError(f"legacy loan marker {legacy}: recover with the previous engine before using this holder")
    return directory/key, f"{s.st_ino}-{s.st_ctime_ns}"


def _born(pid):
    """When a process began, None if it is gone. One that has ended and waits for its parent has closed the GPU before."""
    try:
        state, *rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if state in "ZX" else int(rest[18])


def _check_file(fd, path):
    info = os.fstat(fd)
    if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise PermissionError(f"unsafe loan file or owner: {path}")


def _lock(path, wait):
    """The file, open and locked: one engine at a time lends the memory of a holder."""
    end = time.monotonic() + wait
    while True:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(fd), os.lstat(path)):       # else the one before removed it since the open
                    _check_file(fd, path)
                    return fd
        except BlockingIOError:
            if time.monotonic() > end:
                os.close(fd)
                raise RuntimeError("another engine uses the memory of this holder's experts") from None
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
        time.sleep(0.05)


def _unlock(fd):
    fcntl.flock(fd, fcntl.LOCK_UN)      # mappings of the file would hold the lock behind the close
    os.close(fd)


def _sums(hot):
    """A sum for each expert of a layer. They tell whether a copy is still that of these weights: holder.swap changes them."""
    return hot.view(len(hot), -1).view(torch.int64).sum(1).tolist()


def _marker(path):
    return path.with_name(path.name + ".marker")


def recover(layout, wait=30.0):
    """Call it behind every holder.attach, before the weights are read. If an engine died while it had lent memory of experts,
    their bytes are put back from the file it left; returns those layers. Waits until the dead process is off the GPU."""
    place = _place(layout)
    if place is None or not os.path.lexists(_marker(place[0])):
        return []
    path, holder = place
    marker, fd = _marker(path), _lock(path, wait)
    try:
        try:
            with os.fdopen(os.open(marker, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "r") as f:
                _check_file(f.fileno(), marker)
                note = json.load(f)
        except FileNotFoundError:
            return []           # another engine was faster
        if note["holder"] != holder:            # those weights are gone with their holder
            marker.unlink()
            path.unlink()
            return []
        end = time.monotonic() + wait
        while _born(note["pid"]) == note["born"]:
            if time.monotonic() > end:
                raise RuntimeError(f"process {note['pid']} has lent memory of the experts and still runs")
            time.sleep(0.05)
        mover = Mover(layout.hot[0].device)
        try:
            layers = {int(l): at for l, at in note["at"].items()}
            mover.move([(layout.hot[l].view(-1), _window(fd, at, layout.hot[l].numel())) for l, at in layers.items()], up=True)
        finally:
            mover.close()
        wrong = [l for l in layers if _sums(layout.hot[l]) != note["sums"][str(l)]]
        if wrong:
            raise RuntimeError(f"the hot experts of layers {wrong} are lost: load the weights again")
        marker.unlink()
        path.unlink()           # gigabytes of RAM
        return sorted(layers)
    finally:
        _unlock(fd)


def _window(fd, at, size):
    return torch.frombuffer(mmap.mmap(fd, size, offset=at), dtype=torch.uint8)


class Loan:
    """Memory of hot experts, lent to a prompt. Their bytes wait in host RAM. Weights of a holder outlive this process, so there the
    bytes are in a file in /dev/shm, and a marker beside it exists from before the first byte is overwritten until all are back:
    recover() ends what a dead engine began. The copy stays for the next prompt, which checks it by its sums."""

    def __init__(self, layout, mover):
        self.layout, self.mover, self.copies, self.out, self.fd, self.place = layout, mover, {}, [], None, None

    def open(self):
        if self.fd is None and _place(self.layout):
            recover(self.layout)
            self.place = _place(self.layout)
            fd = _lock(self.place[0], 5)
            try:
                if os.path.lexists(_marker(self.place[0])):
                    raise RuntimeError("another engine has just died with memory of the experts: attach again")
                os.ftruncate(fd, 0)
            except BaseException:
                _unlock(fd)
                raise
            self.fd = fd
            atexit.register(self.close)         # else the file would keep its gigabytes of RAM

    def room(self, size):
        """Host memory for one more layer: (its bytes, where in the file)."""
        free = canary.available_ram()
        if self.fd is not None:
            s = os.fstatvfs(self.fd)
            free = min(free, s.f_bavail*s.f_frsize)
        if free < size + (size >> 3):
            raise MemoryError(f"no room in host RAM for {size/1e9:.1f} GB of lent experts, {free/1e9:.1f} GB are free")
        with torch.inference_mode(False):
            if self.fd is None:
                return mode_b_bench.host_bytes(size), 0
            at = os.fstat(self.fd).st_size
            os.ftruncate(self.fd, at + -(-size//mmap.ALLOCATIONGRANULARITY)*mmap.ALLOCATIONGRANULARITY)
            return _window(self.fd, at, size), at

    def take(self, layers):
        """The hot experts' bytes of these layers as flat tensors, to be written over until give_back."""
        self.open()
        for l in layers:
            hot = self.layout.hot[l]
            sums = _sums(hot)
            if l not in self.copies:
                self.copies[l] = [None, *self.room(hot.numel())]
            if self.copies[l][0] != sums:
                self.copies[l][0] = None
                self.mover.move([(hot.view(-1), self.copies[l][1])], up=False)
                self.copies[l][0] = sums
        self.mark(self.out + list(layers))
        self.out += layers
        return [self.layout.hot[l].view(-1) for l in layers]

    def mark(self, layers):
        if self.fd is None:
            return
        marker = _marker(self.place[0])
        if not layers:
            marker.unlink()
            return
        note = dict(holder=self.place[1], pid=os.getpid(), born=_born(os.getpid()), at={l: self.copies[l][2] for l in layers},
                    sums={l: self.copies[l][0] for l in layers})
        new = marker.with_name(marker.name + ".new")
        new.unlink(missing_ok=True)  # stale temporary left before the atomic replace, under the lock
        with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w") as f:
            json.dump(note, f)
        os.replace(new, marker)

    def give_back(self, layers=None):
        layers = [l for l in self.out if layers is None or l in layers]
        if layers:
            self.mover.move([(self.layout.hot[l].view(-1), self.copies[l][1]) for l in layers], up=True)
            wrong = [l for l in layers if _sums(self.layout.hot[l]) != self.copies[l][0]]
            if wrong:
                raise RuntimeError(f"the hot experts of layers {wrong} did not come back whole")
            rest = [l for l in self.out if l not in layers]
            self.mark(rest)
            self.out = rest

    def close(self):
        """Frees the copies. The file goes too: nothing is lent."""
        self.give_back()
        self.copies = {}
        if self.fd is not None:
            self.place[0].unlink(missing_ok=True)
            _unlock(self.fd)
            self.fd = None
            atexit.unregister(self.close)


class Spans:
    """What every token has between two layers, for the tokens first..first + count, in pieces of `each` tokens."""

    def __init__(self, fields, first, count, each, buffers):
        self.first, self.count, self.each, self.parts = first, count, each, []
        for buffer in buffers:
            at, part = 0, {}
            for name, (shape, kind) in fields.items():
                size = each*math.prod(shape)*kind.itemsize
                part[name] = buffer[at:at + size].view(kind).view(each, *shape)
                at += -(-size//256)*256
            self.parts.append(part)

    @staticmethod
    def size(fields, each):
        return sum(-(-each*math.prod(shape)*kind.itemsize//256)*256 for shape, kind in fields.values())

    def cut(self, a, b, step):
        """a..b as (a, b, {name: view}), none longer than step or across two pieces."""
        while a < b:
            p, at = divmod(a - self.first, self.each)
            end = min(b, a + step, a - at + self.each)
            yield a, end, {k: v[at:at + end - a] for k, v in self.parts[p].items()}
            a = end

    def bases(self, name, device):
        return torch.tensor([p[name].data_ptr() for p in self.parts], dtype=torch.int64, device=device)


# ---- cold experts ----

class Feed:
    """The experts of a layer one after another on the GPU: hot ones from their place, cold ones through a ring of slots that some
    threads keep full. Cold expert number i goes through slot i % slots, when the GPU is done with number i - slots."""

    def __init__(self, size, device, mover, slots=16, threads=12):
        self.device, self.mover, self.cuda, self.threads = device, mover, device.type == "cuda", min(threads, slots)
        with torch.inference_mode(False):
            self.near = torch.empty((slots, size), dtype=torch.uint8, device=device)
            self.host = torch.empty((slots, size), dtype=torch.uint8, pin_memory=True) if self.cuda else self.near
        self.sent, self.used = [None]*slots, [None]*slots       # events: the upload into a slot, the last use of what was in it
        self.bytes = 0
        self.pool = concurrent.futures.ThreadPoolExecutor(self.threads, "prefill-feed")
        self._cur_release = None

    def release(self):
        fn = self._cur_release
        if fn is not None:
            self._cur_release = None
            fn()

    def close(self):
        self.pool.shutdown(wait=False)

    def upload(self, k):
        s = self.mover.stream
        with torch.cuda.stream(s):
            if self.used[k]:
                s.wait_event(self.used[k])
            self.near[k].copy_(self.host[k], non_blocking=True)
            self.sent[k] = s.record_event()

    def run(self, layout, l, experts):
        """Yields (expert, its bytes on the device) in the order given. The caller uses each before it asks for the next."""
        rows = [layout.slot(l, e)[1] for e in experts if layout.slot(l, e)[0] == "cold"]
        slots, change, ready, state = len(self.near), threading.Condition(), set(), dict(done=0, failed=None)

        def fill(first):
            try:
                for i in range(first, len(rows), self.threads):
                    k = i % slots
                    with change:
                        change.wait_for(lambda: state["failed"] or i < state["done"] + slots)
                        if state["failed"]:
                            return
                    if self.sent[k]:
                        self.sent[k].synchronize()
                    ctypes.memmove(self.host[k].data_ptr(), layout.cold[l][rows[i]].data_ptr(), self.near.shape[1])
                    if self.cuda:
                        self.upload(k)
                    with change:
                        ready.add(i)
                        change.notify_all()
            except BaseException as x:
                with change:
                    state["failed"] = x
                    change.notify_all()
        futs = [self.pool.submit(fill, t) for t in range(min(self.threads, len(rows)))]
        i = 0
        try:
            for e in experts:
                side, row = layout.slot(l, e)
                if side == "hot":
                    self._cur_release = None
                    yield e, layout.hot[l][row]
                    continue
                with change:
                    change.wait_for(lambda: state["failed"] or i in ready)
                    if state["failed"]:
                        raise RuntimeError("a cold expert could not be copied") from state["failed"]
                k = i % slots
                if self.cuda:
                    torch.cuda.current_stream().wait_event(self.sent[k])
                idx_now = i

                def _rel(slot_k=k, next_done=idx_now + 1):
                    self.used[slot_k] = torch.cuda.current_stream().record_event() if self.cuda else None
                    self.bytes += self.near.shape[1]
                    with change:
                        state["done"] = next_done
                        change.notify_all()

                self._cur_release = _rel
                yield e, self.near[k]
                self.release()
                i += 1
        finally:
            self._cur_release = None
            with change:
                state["failed"] = state["failed"] or GeneratorExit()
                change.notify_all()
            for f in futs:
                f.result()


# ---- the work ----

NONE = 2**31 - 1        # a place of the chosen rows that no row has: behind all others in ascending order
FEW = 6                 # up to this many times the rows to choose, all are scored in float and sorted
BLOCK = 64              # tokens are laid out in pieces that are a multiple of it
View = collections.namedtuple("View", "aux hidden index")


class Prefill:
    """One for a model and its layout; the pinned memory and the copy of the lent experts stay for the next prompt.

    work      bytes of VRAM for a block of tokens and a batch of an expert, beside what is lent and the ring of cold experts;
              None: 60% of what is free, 1 GiB at most
    lend      bytes that hot experts lend at most, and so host RAM for their copy. A longer prompt goes through layers 0 to 20 in parts,
              one after another, each of which brings the cold experts over the bus once more
    experts   "dense": r3 as BF16 matrices, inputs as one BF16 number each. "two": inputs as the sum of two. "ordered": the kernel of
              step(), bit for bit, a (token, expert) pair at a time: for checks"""

    def __init__(self, model, layout, work=None, experts="dense", slots=16, lend=12 << 30, fast=True):
        with torch.inference_mode(False):
            assert experts in ("dense", "two", "ordered")
            self.model, self.layout, self.lend, self.opened = model, layout, lend, {}
            self.pieces = dict(dense=1, two=2, ordered=0)[experts]
            self.c = c = facts(model.cfg)
            m = layout.meta
            if m["format"] != "r3":
                raise ValueError("prefill takes r3 experts")
            self.n, self.ff, self.layers, self.experts = m["n"], m["ff"], m["layers"], m["experts"]
            self.device = self.t("token_embd.weight", self.n).device
            self.cuda = self.device.type == "cuda"
            self.fast = bool(fast and self.cuda)
            self.gpu = _get_prefill_gpu_kernels() if self.fast else None
            self.heads = self.t("blk.0.attn_sinks.weight").numel()
            self.head = self.t("blk.0.attn_kv_a_norm.weight").numel()
            self.idx_head = self.t(f"blk.{c.sources[0]}.indexer.k_norm.weight").numel()
            self.idx_heads = len(self.t(f"blk.{c.scoring[0]}.indexer.proj.weight", self.n))
            if c.pick >= 0 and c.blocks*c.block < c.top + c.block:
                raise ValueError("fewer candidate rows than rows to choose")
            self.source = [max((s for s in c.sources if s <= l), default=-1) if c.ratios[l] else -1 for l in range(self.layers)]
            # The states the drafter reads: before the layer behind the last source and before the last three; rows of the last two choices.
            self.last = max(c.sources)
            self.taps = [self.last + 1, *range(self.layers - 3, self.layers)]
            self.chose = c.scoring[:-3:-1]
            self.module, self.launch = launcher(self.device)
            self.mover = Mover(self.device)
            self.loan, self.feed = Loan(layout, self.mover), Feed(m["expert_bytes"], self.device, self.mover, slots)
            self.work = work or self.free_work()
            self.pair = self.module.HotKernel(self.n, self.ff, 256, self.device, self.launch) if not self.pieces else None
            self.marks, self.spent, self.spare = [], collections.Counter(), []
            self.rescored = 0

    def t(self, name, cols=None):
        """A tensor of the file as [rows, cols], or flat."""
        kind, _, t = self.layout.dense[name]
        if kind == "PAIR4":
            if name not in self.opened:
                here = name.split(".")[1]           # those of one layer at a time
                self.opened = {k: v for k, v in self.opened.items() if k.split(".")[1] == here}
                with torch.inference_mode(False):
                    self.opened[name] = self.open_pairs(t)
            t = self.opened[name]
        if t.dtype == torch.uint8:
            t = t.view({"BF16": torch.bfloat16, "F32": torch.float32}[kind])
        return t.reshape(-1) if cols is None else t.reshape(-1, cols)

    @staticmethod
    def open_pairs(m):
        """A matrix that holder.py keeps packed, two weights a byte, rounded to BF16. Packing was
        lossy (8% off the file for an attn_q_b), so the results are those of the packed weights, not of the file's."""
        if m.codes.is_cuda:
            gpu = _get_prefill_gpu_kernels()
            out = torch.empty((m.rows, m.cols), dtype=torch.bfloat16, device=m.codes.device)
            total_blocks = m.rows * (m.cols // 32)
            codes_c, scales_c = m.codes.contiguous(), m.scales.contiguous()
            gpu.launch(
                "pf_open_pairs", ((total_blocks + 15) // 16, 1, 1), (256, 1, 1),
                I(total_blocks), P(codes_c), P(scales_c), P(gpu.pair4_lut(m.codes.device)), P(out),
            )
            return out
        from blood.colab.hybrid.fast import PAIR4_TABLE
        pair = torch.from_numpy(PAIR4_TABLE.reshape(256, 2).astype("float32")).to(m.codes.device)
        out = torch.empty((m.rows, m.cols), dtype=torch.bfloat16, device=m.codes.device)
        for i in range(0, m.rows, 512):
            scale = ((m.scales[i:i + 512].int() << 20) + (96 << 23)).view(torch.float32)
            out[i:i + 512] = (pair[m.codes[i:i + 512].int()].view(len(scale), -1, 32)*scale[..., None]).flatten(1)
        return out

    def free_work(self):
        if not self.cuda:
            return 640 << 20
        free = torch.cuda.mem_get_info(self.device)[0] + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        if free < 512 << 20:
            raise MemoryError(f"a prompt needs 0.5 GiB of VRAM at least, {free/2**30:.2f} are free")
        return min(1 << 30, free*6//10)

    def free(self):
        """VRAM the driver has left. What torch keeps is in pieces that a block of tokens may not fit."""
        return torch.cuda.mem_get_info(self.device)[0] if self.cuda else 1 << 40

    def opened_bytes(self):
        """VRAM the packed matrices of a layer take when open. They stay until the next layer."""
        size = collections.Counter()
        for name, (kind, _, m) in self.layout.dense.items():
            if kind == "PAIR4":
                size[name.split(".")[1]] += 2*m.rows*m.cols
        return max(size.values(), default=0)

    # ---- time ----

    @contextlib.contextmanager
    def part(self, name):
        """What the GPU does in here counts as name. Read at the end of the layer, so that nothing waits for it."""
        if not self.cuda:
            start = time.perf_counter()
            yield
            self.spent[name] += time.perf_counter() - start
            return
        pair = self.spare.pop() if self.spare else [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        pair[0].record()
        yield
        pair[1].record()
        self.marks.append((name, pair))

    def settle(self):
        if self.cuda:
            torch.cuda.synchronize()
        for name, pair in self.marks:
            self.spent[name] += pair[0].elapsed_time(pair[1])/1e3
            self.spare.append(pair)
        self.marks = []

    # ---- pieces of a layer ----

    def norm(self, x, w=None):
        x = x*torch.rsqrt(x.square().mean(-1, keepdim=True) + self.c.eps)
        return x if w is None else x*w

    def turns(self, T, first=0):
        """cos and sin by position, [T - first, rot/2], of the window-only and of the compressed layers, with the engine's float steps."""
        c, f = self.c, np.float32
        if hasattr(self.model, "_rope_cos_sin"):        # what step() uses, to the bit
            at = torch.arange(first, T, device=self.device)
            return [t.cpu() for far in (False, True) for t in self.model._rope_cos_sin(at, far)]
        out = []
        for far in (False, True):
            base = f(c.far_base if far else c.base)
            step, theta, all_ = f(float(base)**(-2/c.rot)), np.arange(first, T, dtype=np.float32), []
            if far:
                at = lambda beta: c.rot*math.log(c.context/(beta*2*math.pi))/(2*math.log(base))
                low, high = f(max(0, math.floor(at(c.fast)))), f(min(c.rot - 1, math.ceil(at(c.slow))))
            for k in range(c.rot//2):
                if far:
                    mix = f(1) - min(f(1), max(f(0), (f(k) - low)/max(f(0.001), high - low)))
                    slow = theta*f(1/c.factor)
                    all_.append((slow.astype(np.float64)*(f(1) - mix) + (theta*mix)).astype(np.float32))
                else:
                    all_.append(theta)
                theta = theta*step
            angle = torch.from_numpy(np.stack(all_, 1))
            out += [angle.cos(), angle.sin()]
        return out

    def turn(self, x, cs, back=False):
        """RoPE on the last rot values of x [K, ..., width], a position for each x[i]."""
        cos, sin = [v.reshape(len(x), *[1]*(x.dim() - 2), -1) for v in cs]
        sin = -sin if back else sin
        a, b = x[..., -self.c.rot::2], x[..., 1 - self.c.rot::2]
        a, b = a*cos - b*sin, a*sin + b*cos
        return torch.cat([x[..., :-self.c.rot], torch.stack([a, b], -1).flatten(-2)], -1)

    def mix(self, l, half, x, out=None):
        """[K, 24]: pre, post, comb."""
        w = self.t(f"blk.{l}.hc_{half}_fn.weight", 4*self.n)
        if self.fast:
            is_bf16 = 1 if w.dtype == torch.bfloat16 else 0
            xn = torch.empty((len(x), 4*self.n), dtype=w.dtype, device=self.device)
            self.gpu.launch("pf_norm_wide", (len(x), 1, 1), (512, 1, 1),
                            I(len(x)), I(4*self.n), I(is_bf16), P(x), ctypes.c_float(self.c.eps), P(xn))
            raw = times(xn, w.t()).contiguous()
        else:
            raw = product(w, self.norm(x.flatten(1))).contiguous()
        if out is None:
            out = torch.empty_like(raw)
        self.launch("mixes", len(x), P(raw), P(self.t(f"blk.{l}.hc_{half}_base.weight")), P(self.t(f"blk.{l}.hc_{half}_scale.weight")),
                    ctypes.c_float(self.c.hc_eps), I(2*self.c.sinkhorn - 1), P(out))
        return out

    @staticmethod
    def collapse(x, pre):
        return torch.bmm(pre[:, None], x)[:, 0]

    @staticmethod
    def spread(y, x, mix):
        x.copy_(torch.baddbmm(y[:, None]*mix[:, 4:8, None], mix[:, 8:].reshape(-1, 4, 4).transpose(1, 2), x))

    def add_engram(self, l, a, b, s):
        rows = self.job.rows(l, a - self.first, b - self.first)
        with self.part("engram"):
            n, x = self.n, s["x"]
            kv = product(self.t(f"blk.{l}.engram_kv.weight", rows.shape[1]), rows).view(-1, 5, n)
            gate = self.t(f"blk.{l}.engram_gate.weight", n)
            if self.fast:
                self.gpu.launch("pf_engram_gate_add", (4, len(x), 1), (256, 1, 1),
                                I(len(x)), I(4), I(n), ctypes.c_float(self.c.eps),
                                ctypes.c_float(1.0 / math.sqrt(n)), P(kv), P(gate), P(x))
            else:
                dot = (self.norm(x)*self.norm(kv[:, :4])*gate).sum(2, dtype=torch.float64).float()/math.sqrt(n)
                root = dot.abs().clamp(min=1e-6).sqrt()
                x += kv[:, 4:]*torch.sigmoid(torch.where(dot < 0, -root, root))[:, :, None]

    def front(self, l, a, b, s, full):
        """The keys of tokens a..b, the compressor inputs and the compressed rows they complete. For full also q_a and the mixes."""
        c, p, out, k = self.c, f"blk.{l}.", {}, b - a
        with self.part("streams, mixes, norms, router"):
            x = s["x"]
            if full:
                out["mix"] = self.mix(l, "attn", x)
            if self.fast:
                xa = torch.empty((k, self.n), dtype=torch.bfloat16, device=self.device)
                self.gpu.launch("pf_collapse_norm_bf16", (k, 1, 1), (256, 1, 1),
                                I(k), I(self.n), I(0 if l == 0 else 1), I(4), P(x),
                                P(s["pre"]) if l > 0 else ctypes.c_void_p(0),
                                P(self.t(p + "attn_norm.weight")), ctypes.c_float(c.eps), P(xa))
            else:
                xa = self.norm(x[:, 0] if l == 0 else self.collapse(x, s["pre"]), self.t(p + "attn_norm.weight")).bfloat16()
        cs = self.cs(l, s)
        with self.part("q_a, kv, q_b, out_a, out_b"):
            kv_raw = product(self.t(p + "attn_kv.weight", self.n), xa)
            if self.fast and self.head <= 1024:
                key = torch.empty((k, self.head), dtype=torch.float16, device=self.device)
                self.gpu.launch("pf_norm_rope_fp16", (k, 1, 1), (256, 1, 1),
                                I(k), I(self.head), I(c.rot), I(s["turn"].stride(0)),
                                P(kv_raw), P(self.t(p + "attn_kv_a_norm.weight")),
                                P(cs[0]), P(cs[1]), ctypes.c_float(c.eps), P(key))
            else:
                key = self.turn(self.norm(kv_raw, self.t(p + "attn_kv_a_norm.weight")), cs).half()
            if full:
                qa_raw = product(self.t(p + "attn_q_a.weight", self.n), xa)
                if self.fast:
                    qr = torch.empty(qa_raw.shape, dtype=torch.bfloat16, device=self.device)
                    self.gpu.launch("pf_norm_bf16", (k, 1, 1), (256, 1, 1),
                                    I(k), I(qa_raw.shape[1]), P(qa_raw),
                                    P(self.t(p + "attn_q_a_norm.weight")), ctypes.c_float(c.eps), P(qr))
                    out["qr"] = qr
                else:
                    out["qr"] = self.norm(qa_raw, self.t(p + "attn_q_a_norm.weight")).bfloat16()
        before = c.window - 1
        self.roll = torch.cat([self.roll[-before:] if self.roll is not None else key.new_zeros(before, self.head), key]) if before else key
        ring = self.state.raw[l]
        last = max(a, b - len(ring))
        ring[torch.arange(last, b, device=self.device) % len(ring)] = key[last - a:]
        if l in c.scoring:
            out["xa"] = xa
        if l in c.sources:
            with self.part("compressed rows"):
                self.compress(l, a, b, xa)
        return out

    def compress(self, l, a, b, xa):
        c, p, r, slot, state = self.c, f"blk.{l}.", self.c.ratios[l], self.c.sources.index(l), self.state
        kv = product(self.t(p + "attn_compressor_kv.weight", self.n), xa)
        gate = product(self.t(p + "attn_compressor_gate.weight", self.n), xa) if r > 1 else torch.zeros_like(kv)
        for ring, v in ((state.st_kv[slot], kv), (state.st_gate[slot], gate))[:1 + (r > 1)]:
            last = max(a, b - len(ring))
            ring[torch.arange(last, b, device=self.device) % len(ring)] = v[last - a:]
        if self.rest is not None:
            kv, gate = torch.cat([self.rest[0], kv]), torch.cat([self.rest[1], gate])
        first, end = a//r, b//r         # rows; the inputs begin with token first*r
        done = (end - first)*r
        self.rest = kv[done:].clone(), gate[done:].clone()
        if end == first:
            return
        kv, gate = kv[:done].view(-1, r, self.head), gate[:done].view(-1, r, self.head)
        row_raw = (kv*gate.softmax(1)).sum(1, dtype=torch.float64).float()
        row = self.norm(row_raw, self.t(p + "attn_compressor_norm.weight"))
        idx_raw = product(self.t(p + "indexer.attn_k.weight", self.head), row.bfloat16())
        cs = [t[first*r - self.angle_at:end*r - self.angle_at:r].to(self.device).contiguous() for t in self.table[2:]]
        if self.fast and self.head <= 1024 and self.idx_head <= 1024:
            nb = end - first
            row_c, idx_c = row_raw.contiguous(), idx_raw.contiguous()
            self.gpu.launch("pf_norm_rope_fp16", (nb, 1, 1), (256, 1, 1),
                            I(nb), I(self.head), I(c.rot), I(cs[0].stride(0)),
                            P(row_c), P(self.t(p + "attn_compressor_norm.weight")),
                            P(cs[0]), P(cs[1]), ctypes.c_float(c.eps), P(state.comp[slot][first:end]))
            self.gpu.launch("pf_norm_rope_fp16", (nb, 1, 1), (256, 1, 1),
                            I(nb), I(self.idx_head), I(c.rot), I(cs[0].stride(0)),
                            P(idx_c), P(self.t(p + "indexer.k_norm.weight")),
                            P(cs[0]), P(cs[1]), ctypes.c_float(c.eps), P(state.index[slot][first:end]))
        else:
            idx = self.norm(idx_raw, self.t(p + "indexer.k_norm.weight"))
            state.comp[slot][first:end], state.index[slot][first:end] = self.turn(row, cs).half(), self.turn(idx, cs).half()

    def cs(self, l, s):
        far = 2 if self.c.ratios[l] else 0
        return s["turn"][:, far], s["turn"][:, far + 1]

    # ---- which compressed rows ----

    def query(self, l, qr, xa, cs):
        """[K, heads, idx_head] and the heads' weights [K, heads]."""
        p = f"blk.{l}.indexer."
        iq = product(self.t(p + "attn_q_b.weight", qr.shape[1]), qr).view(len(qr), self.idx_heads, self.idx_head)
        if self.fast:
            self.gpu.launch("pf_rope_inplace", (self.idx_heads, len(qr), 1), (min(256, self.c.rot // 2), 1, 1),
                            I(len(qr)), I(self.idx_heads), I(self.idx_head), I(self.c.rot),
                            I(cs[0].stride(0)), I(0), P(iq), P(cs[0]), P(cs[1]))
            return iq, product(self.t(p + "proj.weight", self.n), xa)/math.sqrt(self.idx_heads*self.idx_head)
        return self.turn(iq, cs), product(self.t(p + "proj.weight", self.n), xa)/math.sqrt(self.idx_heads*self.idx_head)

    @staticmethod
    def score(iq, iw, keys):
        """sum over the heads of max(q.k, 0)*w, for the rows keys [R, D] of all tokens or [K, R, D]: [K, R]."""
        k, h, d = iq.shape
        dot = half_times if iq.dtype == torch.float16 else times
        s = dot(iq.reshape(-1, d), keys.t()).view(k, h, -1) if keys.dim() == 2 else dot(iq, keys.transpose(1, 2))
        return times(iw[:, None], s.clamp_(min=0))[:, 0]

    def scores(self, iq, iw, keys, nv, tile):
        if self.fast:
            k, h, d = iq.shape
            R = len(keys)
            out = torch.empty((k, R), dtype=torch.float32, device=self.device)
            nv32 = nv.int().contiguous()
            dot = half_times if iq.dtype == torch.float16 else times
            s_is_f16 = 1 if iq.dtype == torch.float16 else 0
            iw_is_f16 = 1 if iw.dtype == torch.float16 else 0
            iq2 = iq.reshape(-1, d)
            iwc = iw.contiguous()
            for r in range(0, R, tile):
                kt = keys[r:r + tile].to(iq.dtype)
                tlen = len(kt)
                s = dot(iq2, kt.t()).contiguous()
                self.gpu.launch("pf_relu_iw_reduce", ((tlen + 127) // 128, k, 1), (128, 1, 1),
                                I(k), I(h), I(tlen), I(R), I(r), I(s_is_f16), P(s),
                                I(iw_is_f16), P(iwc), P(nv32), P(out))
            return out
        out = torch.cat([self.score(iq, iw, keys[r:r + tile].to(iq.dtype)) for r in range(0, len(keys), tile)], 1)
        return out.masked_fill_(torch.arange(len(keys), device=self.device) >= nv[:, None], -math.inf)

    @staticmethod
    def best(score, rows, k):
        """The k best as ascending row numbers, NONE behind them where fewer have a score."""
        if score.shape[1] < k:
            fill = k - score.shape[1]
            score = torch.nn.functional.pad(score, (0, fill), value=-math.inf)
            rows = rows if rows is None else torch.nn.functional.pad(rows, (0, fill), value=NONE)
        top, at = score.topk(k, 1, sorted=False)
        at = at if rows is None else rows.gather(1, at)
        return at.masked_fill(top == -math.inf, NONE).sort(1).values.int()

    def select(self, l, a, b, s, f):
        """The compressed rows tokens a..b attend to, into s["sel"]; for the layer that picks also the candidate blocks."""
        c, slot = self.c, self.c.sources.index(self.source[l])
        r, k, pick = c.ratios[l], c.top, l == c.pick
        seen, blocks = b//r, -(-(b//r)//max(c.block, 1))
        if seen <= k and not (pick and blocks > c.blocks):
            s["sel"].copy_(torch.arange(k, device=self.device))
            if pick:
                self.cand[a - self.cand_at:b - self.cand_at] = torch.arange(c.blocks, device=self.device)
            return
        keys = self.state.index[slot][:seen]
        nv = torch.arange(a + 1, b + 1, device=self.device)//r
        iq, iw = self.query(l, f["qr"], f["xa"], self.cs(l, s))
        if 0 <= c.pick < l:
            step = max(1, min(64, self.work//8//(c.blocks*c.block*(4*self.idx_head + 8*self.idx_heads))))
            for i in range(0, b - a, step):
                cand = self.cand[a + i - self.cand_at:min(a + i + step, b) - self.cand_at].long()
                rows = (cand[:, :, None]*c.block + torch.arange(c.block, device=self.device)).flatten(1)
                near = keys[rows.clamp(max=seen - 1)].float()
                score = self.score(iq[i:i + step], iw[i:i + step], near).masked_fill_(rows >= nv[i:i + step, None], -math.inf)
                s["sel"][i:i + step] = self.best(score, rows, k)
            return
        coarse = not pick and seen > self.few
        step = max(1, min(256, self.work//8//(4*seen + 1), b - a))
        tile = max(256, self.work//16//(step*self.idx_heads*4))
        for i in range(0, b - a, step):
            q, w, v = iq[i:i + step], iw[i:i + step], nv[i:i + step]
            if coarse:
                s["sel"][i:i + step] = self.shortlist(q, w, keys, v, tile)
                continue
            score = self.scores(q, w, keys, v, tile)
            s["sel"][i:i + step] = self.best(score, None, k)
            if pick:
                best = torch.nn.functional.pad(score, (0, max(blocks, c.blocks)*c.block - seen), value=-math.inf)
                best = best.view(len(q), -1, c.block).amax(2).clamp(min=-3.4028234663852886e38)
                new = ((v - 1)//c.block).clamp(min=0)[:, None]
                best.scatter_(1, new, torch.where(v[:, None] > 0, 1e30, best.gather(1, new)))      # the newest block is always one
                self.cand[a + i - self.cand_at:a + i + len(q) - self.cand_at] = best.topk(c.blocks, 1, sorted=False).indices.sort(1).values.int()

    def shortlist(self, iq, iw, keys, nv, tile):
        """best(scores in float) from scores in FP16. A sort of 100,000 rows for every token would take longer than the scores, so a bound
        is found by bisection that K + K/16 to K + K/2 rows reach; those are scored again in float. The bound proves the choice where
        the K-th float score is above it by twice the largest difference seen between both kinds of scores; other tokens
        are scored again in float with all rows (counted in rescored)."""
        k, dev, inf = self.c.top, self.device, math.inf
        least, most = k + k//16, k + k//2
        if self.fast:
            nv32 = nv.int().contiguous()
            if iq.shape[1] == 32 and iq.shape[2] == 128 and keys.dtype == torch.float16:
                hq, eq = even(iq.flatten(1))
                hq_c, iw_s, keys_c = hq.contiguous(), (iw * eq).contiguous(), keys.contiguous()
                c = torch.empty((len(iq), len(keys)), dtype=torch.float32, device=dev)
                self.gpu.launch("pf_idx_score_f16", ((len(keys) + 1023)//1024, (len(iq) + 3)//4, 1), (128, 1, 1),
                                I(len(iq)), I(len(keys)), P(hq_c), P(iw_s), P(keys_c), P(nv32), P(c))
                unit = None
            else:
                (hq, eq), (hw, ew) = even(iq.flatten(1)), even(iw)
                unit = eq * ew
                c = self.scores(hq.view_as(iq), hw, keys, nv, tile)
            bound = torch.empty((len(iq),), dtype=torch.float32, device=dev)
            good_u8 = torch.empty((len(iq),), dtype=torch.uint8, device=dev)
            rows_i32 = torch.empty((len(iq), most), dtype=torch.int32, device=dev)
            self.gpu.launch("pf_shortlist_select", (len(iq), 1, 1), (256, 1, 1),
                            I(len(iq)), I(len(keys)), I(least), I(most), I(NONE),
                            P(c), P(nv32), P(bound), P(good_u8), P(rows_i32))
            rows = rows_i32.long()
            good = good_u8.bool()
            there = rows != NONE
            near = keys[torch.where(there, rows, 0)].float()
            fine = self.score(iq, iw, near).masked_fill_(~there, -inf)
            again = c.gather(1, torch.where(there, rows, 0))
            if unit is not None:
                again = again * unit
            off = (fine - again).abs().masked_fill_(~there, 0).amax(1)
            kth = fine.topk(k, 1).values[:, -1]
            bnd_sc = bound if unit is None else bound * unit[:, 0]
            good &= kth > bnd_sc + 2*off
            out = self.best(fine, rows, k)
            bad = (~good).nonzero()[:, 0]
            self.rescored += len(bad)
            for i in range(0, len(bad), 16):
                j = bad[i:i + 16]
                out[j] = self.best(self.scores(iq[j], iw[j], keys, nv[j], tile), None, k)
            return out
        (hq, eq), (hw, ew) = even(iq.flatten(1)), even(iw)
        unit = eq*ew
        c = self.scores(hq.view_as(iq), hw, keys, nv, tile)
        # Where to look: ranks of a sample, 5 standard deviations to both sides of the rank wanted.
        every = max(1, len(keys)//2048)
        sample = c[:, ::every].sort(1, descending=True).values
        want = (least + most)/2/every
        rank = lambda x: min(max(int(x), 0), sample.shape[1] - 1)
        high, low = sample[:, rank(want - 5*math.sqrt(want) - 1)], sample[:, rank(want + 5*math.sqrt(want) + 1)]
        high = torch.where(high == low, c.amax(1), high)
        low = low.nan_to_num(neginf=-3e4)
        bound = (low + high)/2
        for _ in range(12):
            count = (c >= bound[:, None]).sum(1)
            low, high = torch.where(count >= least, bound, low), torch.where(count <= most, bound, high)
            bound = torch.where((count >= least) & (count <= most), bound, (low + high)/2)
        reach = c >= bound[:, None]
        count = reach.sum(1)
        good = (count >= least) & (count <= most)
        reach &= good[:, None]
        who, row = reach.nonzero(as_tuple=True)
        count = torch.where(good, count, 0)
        place = torch.arange(len(who), device=dev) - (count.cumsum(0) - count)[who]
        rows = torch.full((len(iq), most), NONE, dtype=torch.int64, device=dev)
        rows[who, place] = row
        there = rows != NONE
        near = keys[torch.where(there, rows, 0)].float()
        fine = self.score(iq, iw, near).masked_fill_(~there, -inf)
        again = c.gather(1, torch.where(there, rows, 0))*unit
        off = (fine - again).abs().masked_fill_(~there, 0).amax(1)
        kth = fine.topk(k, 1).values[:, -1]
        good &= kth > bound*unit[:, 0] + 2*off
        out = self.best(fine, rows, k)
        bad = (~good).nonzero()[:, 0]
        self.rescored += len(bad)
        for i in range(0, len(bad), 16):
            j = bad[i:i + 16]
            out[j] = self.best(self.scores(iq[j], iw[j], keys, nv[j], tile), None, k)
        return out

    # ---- a block of tokens ----

    def attention(self, l, a, b, s, f):
        """From the queries to the streams behind attention."""
        c, p, k = self.c, f"blk.{l}.", b - a
        cs, r = self.cs(l, s), c.ratios[l]
        if (
            self.fast
            and self.heads == 64
            and self.head == 512
            and (0 < c.rot <= 128)
            and (c.rot % 16 == 0)
            and (c.window % 32 == 0)
            and (r == 0 or c.top % 32 == 0)
            and (64 % c.groups == 0)
        ):
            with self.part("q_a, kv, q_b, out_a, out_b"):
                q = product(self.t(p + "attn_q_b.weight", f["qr"].shape[1]), f["qr"]).contiguous()
            with self.part("attention, window + chosen rows"):
                wide = self.heads * self.head // c.groups
                y = torch.empty((c.groups, k, wide), dtype=torch.bfloat16, device=self.device)
                roll_base = len(self.roll) - k - c.window + 1
                comp = self.state.comp[c.sources.index(self.source[l])] if r else None
                sel = s["sel"] if r else None
                roll_c = self.roll.contiguous()
                self.gpu.launch(
                    "pf_mqa_attn_f16", (2, k, 1), (256, 1, 1),
                    I(k), I(a), I(c.window), I(roll_base), I(r), I(c.top), I(c.groups), I(c.rot), I(s["turn"].stride(0)),
                    P(q), P(roll_c),
                    P(comp) if comp is not None else ctypes.c_void_p(0),
                    P(sel) if sel is not None else ctypes.c_void_p(0),
                    P(self.t(p + "attn_sinks.weight")), P(cs[0]), P(cs[1]), P(y),
                )
                del q
            with self.part("q_a, kv, q_b, out_a, out_b"):
                y = times(y, self.t(p + "attn_output_a.weight", wide).view(c.groups, -1, wide).transpose(1, 2)).transpose(0, 1).reshape(k, -1)
                y = product(self.t(p + "attn_output_b.weight", y.shape[1]), y)
            with self.part("streams, mixes, norms, router"):
                self.gpu.launch("pf_spread_inplace", ((self.n + 255)//256, k, 1), (256, 1, 1),
                                I(k), I(self.n), I(0), P(y), ctypes.c_void_p(0), P(f["mix"]), P(s["x"]), ctypes.c_void_p(0))
            return
        with self.part("q_a, kv, q_b, out_a, out_b"):
            q = self.turn(product(self.t(p + "attn_q_b.weight", f["qr"].shape[1]), f["qr"]).view(k, self.heads, self.head), cs)
        with self.part("attention, window + chosen rows"):
            q, e = even(q)
            e = e/math.sqrt(self.head)
            near = self.roll.unfold(0, c.window, 1)[-k:]         # [K, head, window] in place, without a copy
            s1 = times(q, near)*e
            if a < c.window - 1:
                gone = torch.arange(a, b, device=self.device)[:, None] - c.window + 1 + torch.arange(c.window, device=self.device) < 0
                s1.masked_fill_(gone[:, None], -math.inf)
            sink = self.t(p + "attn_sinks.weight")[None, :, None]
            top = torch.maximum(s1.amax(2, keepdim=True), sink)
            if r:
                sel, nv = s["sel"], torch.arange(a + 1, b + 1, device=self.device)[:, None]//r
                gone = sel >= nv
                far = self.state.comp[c.sources.index(self.source[l])].index_select(0, torch.where(gone, 0, sel).flatten()).view(k, -1, self.head)
                s2 = (times(q, far.transpose(1, 2))*e).masked_fill_(gone[:, None], -math.inf)
                top = torch.maximum(top, s2.amax(2, keepdim=True))
                s2 = (s2 - top).exp_()
            s1 = (s1 - top).exp_()
            total = s1.sum(2, keepdim=True) + (sink - top).exp()
            if r:
                total += s2.sum(2, keepdim=True)
            y = times((s1/total).half(), near.transpose(1, 2))
            if r:
                y += times((s2/total).half(), far)
            y = self.turn(y, cs, back=True)
            del q, s1, near
        with self.part("q_a, kv, q_b, out_a, out_b"):
            wide = self.heads*self.head//c.groups
            y = y.reshape(k, c.groups, wide).transpose(0, 1).bfloat16()
            y = times(y, self.t(p + "attn_output_a.weight", wide).view(c.groups, -1, wide).transpose(1, 2)).transpose(0, 1).reshape(k, -1)
            y = product(self.t(p + "attn_output_b.weight", y.shape[1]), y)
        with self.part("streams, mixes, norms, router"):
            self.spread(y, s["x"], f["mix"])

    def route(self, l, s, f):
        """The expert half up to the choice of experts."""
        p = f"blk.{l}."
        with self.part("streams, mixes, norms, router"):
            if self.fast and self.experts <= 1024:
                k = len(s["x"])
                self.mix(l, "ffn", s["x"], out=s["mix"])
                self.gpu.launch("pf_collapse_norm_bf16", (k, 1, 1), (256, 1, 1),
                                I(k), I(self.n), I(1), I(24), P(s["x"]), P(f["mix"]),
                                P(self.t(p + "ffn_norm.weight")), ctypes.c_float(self.c.eps), P(s["in"]))
                logit = product(self.t(p + "ffn_gate_inp.weight", self.n), s["in"])
                self.gpu.launch("pf_router_top6", (k, 1, 1), (128, 1, 1),
                                I(k), I(self.experts), I(mode_b_bench.TOP), ctypes.c_float(self.c.scale),
                                P(logit), P(self.t(p + "exp_probs_b.bias")), P(s["ids"]), P(s["w"]))
                return
            s["mix"].copy_(self.mix(l, "ffn", s["x"]))
            x = self.norm(self.collapse(s["x"], f["mix"][:, :4]), self.t(p + "ffn_norm.weight")).bfloat16()
            s["in"].copy_(x)
            logit = product(self.t(p + "ffn_gate_inp.weight", self.n), x)
            score = torch.where(logit > 20, logit, logit.exp().double().log1p().float()).sqrt()
            ids = (score + self.t(p + "exp_probs_b.bias")).topk(mode_b_bench.TOP, 1).indices
            w = score.gather(1, ids)
            s["ids"].copy_(ids)
            s["w"].copy_(w/(w.sum(1, keepdim=True) + 1e-20)*self.c.scale)

    def finish(self, l, s):
        """The shared expert, which comes last in the sum, and the streams behind the layer."""
        p = f"blk.{l}."
        if self.fast:
            k = len(s["x"])
            with self.part("experts, 6 routed and shared"):
                g, u = (product(self.t(p + f"ffn_{j}_shexp.weight", self.n), s["in"]) for j in ("gate", "up"))
                dw = self.t(p + "ffn_down_shexp.weight", self.ff)
                h = torch.empty(g.shape, dtype=dw.dtype, device=self.device)
                self.gpu.launch("pf_shared_act", ((g.numel() + 255)//256, 1, 1), (256, 1, 1),
                                I(g.numel()), I(1 if dw.dtype == torch.bfloat16 else 0), P(g), P(u), P(h))
                down_out = times(h, dw.t())
            with self.part("streams, mixes, norms, router"):
                self.gpu.launch("pf_spread_inplace", ((self.n + 255)//256, k, 1), (256, 1, 1),
                                I(k), I(self.n), I(1), P(down_out), P(s["sum"]), P(s["mix"]), P(s["x"]), P(s["pre"]))
            return
        with self.part("experts, 6 routed and shared"):
            g, u = (product(self.t(p + f"ffn_{k}_shexp.weight", self.n), s["in"]) for k in ("gate", "up"))
            h = torch.nn.functional.silu(g.clamp_(max=10)).mul_(u.clamp_(-10, 10))
            y = (s["sum"] + product(self.t(p + "ffn_down_shexp.weight", self.ff), h)).bfloat16().float()
        with self.part("streams, mixes, norms, router"):
            self.spread(y, s["x"], s["mix"])
            s["pre"].copy_(s["mix"][:, :4])

    # ---- experts ----

    def dense(self, data):
        """gate, up [ff, n] and down [n, ff] of an expert in BF16, unrounded."""
        n, ff, size, at, out = self.n, self.ff, mode_b_bench.r3_size, 0, []
        for rows, cols in ((ff, n), (n, ff), (ff, n)):
            m = torch.empty((rows, cols), dtype=torch.bfloat16, device=self.device)
            self.launch("unpack", rows*cols//32, ctypes.c_void_p(data.data_ptr() + at), I(cols//32), P(m))
            at += size(rows, cols)
            out.append(m)
        return out[0], out[2], out[1]

    def routed(self, l, spans, a, b):
        """All tokens of an expert together, experts in ascending number: that is the order of the engine's sum."""
        n, ff, launch, pieces = self.n, self.ff, self.launch, self.pieces
        with self.part("experts, 6 routed and shared"):
            cut = list(spans.cut(a, b, spans.each))
            for _, _, s in cut:
                s["sum"].zero_()
            ids = torch.cat([s["ids"] for _, _, s in cut]).flatten()
            weights = torch.cat([s["w"] for _, _, s in cut]).flatten()
            order = ids.sort(stable=True).indices
            token = (order//mode_b_bench.TOP + a - spans.first).int()
            weights = weights[order]
            into, onto = spans.bases("in", self.device), spans.bases("sum", self.device)
            each = I(spans.each)
        counts = torch.bincount(ids, minlength=self.experts).tolist()
        batch = max(1, min(8192, self.work//2//(8*ff + 4*n + 2*max(pieces, 1)*(n + ff)))) if pieces else self.pair.most
        experts = [e for e in range(self.experts) if counts[e]]
        starts = [0, *itertools.accumulate(counts)]
        fast_exp = self.fast and pieces > 0 and (n % 32 == 0) and (ff % 32 == 0)
        if fast_exp:
            gu_buf = torch.empty((2 * ff, n), dtype=torch.bfloat16, device=self.device)
            dn_buf = torch.empty((n, ff), dtype=torch.bfloat16, device=self.device)
            max_m = min(batch, max(counts, default=1))
            x_buf = torch.empty((pieces, max_m, n), dtype=torch.bfloat16, device=self.device)
            h_buf = torch.empty((pieces, max_m, ff), dtype=torch.bfloat16, device=self.device)
            off_d = mode_b_bench.r3_size(ff, n)
            off_u = off_d + mode_b_bench.r3_size(n, ff)
            n_tiles_g = (ff // 16) * (n // 32)
            n_tiles_d = (n // 16) * (ff // 32)
            n_tiles_tot = 2 * n_tiles_g + n_tiles_d
        with self.part("experts, 6 routed and shared"), contextlib.closing(self.feed.run(self.layout, l, experts)) as feed:
            for e, data in feed:
                if fast_exp:
                    self.gpu.launch("pf_unpack_expert_bf16", (n_tiles_tot, 1, 1), (256, 1, 1),
                                    I(n_tiles_g), I(n_tiles_d), I(ff), I(n), P(data), U(off_d), U(off_u), P(gu_buf), P(dn_buf))
                    self.feed.release()
                    for i in range(starts[e], starts[e + 1], batch):
                        end = min(i + batch, starts[e + 1])
                        m, which, w = end - i, token[i:end], weights[i:end]
                        x = x_buf[:, :m]
                        tb_x = m * (n // 32)
                        self.gpu.launch("pf_take_fast", ((tb_x + 7)//8, 1, 1), (256, 1, 1),
                                        I(tb_x), P(into), each, P(which), I(n), I(pieces), U(x.stride(0)), P(x))
                        gu = times(x[0], gu_buf.t())
                        if pieces > 1:
                            gu = gu + times(x[1], gu_buf.t())
                        h = h_buf[:, :m]
                        tb_h = m * (ff // 32)
                        self.gpu.launch("pf_hidden_gu_fast", ((tb_h + 7)//8, 1, 1), (256, 1, 1),
                                        I(tb_h), P(gu), P(w), I(ff), I(pieces), U(h.stride(0)), P(h))
                        y = times(h[0], dn_buf.t())
                        if pieces > 1:
                            y = y + times(h[1], dn_buf.t())
                        tot_f4 = m * (n // 4)
                        self.gpu.launch("pf_add_f4", ((tot_f4 + 255)//256, 1, 1), (256, 1, 1),
                                        I(tot_f4), P(y), P(which), I(n), P(onto), each)
                    continue
                if pieces:
                    gate, up, down = self.dense(data)
                for i in range(starts[e], starts[e + 1], batch):
                    end = min(i + batch, starts[e + 1])
                    m, which, w = end - i, token[i:end], weights[i:end]
                    x = torch.empty((max(pieces, 1), m, n), dtype=torch.bfloat16, device=self.device)
                    launch("take", m*n//32, P(into), each, P(which), I(n), I(pieces), U(m*n), P(x))
                    if pieces:
                        g, u = (functools.reduce(torch.add, [times(v, w_.t()) for v in x]) for w_ in (gate, up))
                        h = torch.empty((pieces, m, ff), dtype=torch.bfloat16, device=self.device)
                        launch("hidden", m*ff//32, P(g), P(u), P(w), I(ff), I(pieces), U(m*ff), P(h))
                        y = functools.reduce(torch.add, [times(v, down.t()) for v in h])
                    else:
                        plan = torch.zeros((3, batch), dtype=torch.int32, device=self.device)
                        plan[1, :m], plan[2, :m] = torch.arange(m, device=self.device), w.view(torch.int32)
                        y = torch.empty((m, n), device=self.device)
                        self.pair.run(data[None], range(m), plan, x[0].float(), y)
                    launch("add", m*n, P(y), P(which), I(n), P(onto), each)

    # ---- the prompt ----

    def fields(self):
        n, f = self.n, torch.float32
        return dict(x=((4, n), f), sum=((n,), f), pre=((4,), f), mix=((24,), f), w=((mode_b_bench.TOP,), f), turn=((4, self.c.rot//2), f),
                    ids=((mode_b_bench.TOP,), torch.int32), sel=((self.c.top,), torch.int32), **{"in": ((n,), torch.bfloat16)})

    def token_bytes(self):
        """VRAM a token of a block takes while it passes attention, about."""
        if (
            self.fast
            and self.heads == 64
            and self.head == 512
            and (0 < self.c.rot <= 128)
            and (self.c.rot % 16 == 0)
            and (self.c.window % 32 == 0)
            and (self.c.top % 32 == 0)
            and (64 % self.c.groups == 0)
        ):
            return 24*self.n + 10*self.heads*self.head + 4*self.experts
        rows = self.c.window + self.c.top
        return 24*self.n + 14*self.heads*self.head + 14*self.heads*rows + 4*self.c.top*self.head + 4*self.experts

    def room(self, T, most, tail):
        """(buffers, tokens in each, [first token of every part of the prompt, T]). The buffers are of this process if they take no more
        than most bytes, else lent by the hot experts of the last layers, which no part needs before all are through."""
        f = self.fields()
        whole = -(-T//BLOCK)*BLOCK
        if Spans.size(f, whole) <= most:
            return [torch.empty(Spans.size(f, whole), dtype=torch.uint8, device=self.device)], whole, [0, T]
        free = self.layout.hot[-1].numel()
        each = free//Spans.size(f, BLOCK)*BLOCK
        count = min(-(-T//each), self.lend//free, self.layers - 1 - self.last) if each else 0
        parts = -(-T//(count*each)) if count else 0
        size = -(-T//max(parts, 1)//BLOCK)*BLOCK
        cuts = [*range(0, T, size), T]
        if not count or T - cuts[-2] < tail:
            raise MemoryError(f"{T} tokens do not fit: hot experts may lend {self.lend/2**30:.1f} GiB, {free/2**30:.2f} a layer")
        return self.loan.take(list(range(self.layers - 1, self.layers - 1 - -(-size//each), -1))), each, cuts

    def begin(self, spans, ids):
        embed = self.t("token_embd.weight", self.n)
        for a, b, s in spans.cut(spans.first, spans.first + spans.count, 4096):
            s["x"].copy_(embed[ids[a - self.first:b - self.first].to(self.device)].float()[:, None])
            s["turn"].copy_(torch.stack([t[a - self.angle_at:b - self.angle_at] for t in self.table], 1))

    def tail(self, spans, count):
        """A copy of the last count tokens, and the memory of the last layers' experts back. The first layers are done and lend theirs."""
        f, T = self.fields(), spans.first + spans.count
        whole, each, lent = -(-count//BLOCK)*BLOCK, min(spans.each, -(-count//BLOCK)*BLOCK), list(self.loan.out)
        layers = list(range(-(-count//each)))
        if layers[-1] < self.last:
            buffers = self.loan.take(layers)
        else:
            each, buffers = whole, [torch.empty(Spans.size(f, whole), dtype=torch.uint8, device=self.device)]
        new = Spans(f, T - count, count, each, buffers)
        for a, b, s in spans.cut(T - count, T, spans.each):
            for i, j, to in new.cut(a, b, each):
                for k, v in s.items():
                    to[k].copy_(v[i - a:j - a])
        self.settle()
        self.loan.give_back(lent)
        return new

    def layer(self, l, spans, a, m, T, swap=None):
        """Layer l for the tokens before T: a..m give keys and compressed rows only, m..T go through all of it.
        swap(spans) between the two may move those that stay. Returns the spans."""
        c = self.c
        step = self.step
        self.roll = self.rest = None
        # A short continuation needs the previous window even above the last
        # source. Deeper inside the cone, front() supplies the window itself.
        if a and (a == self.first or (a == spans.first and l <= self.last)):
            ring = self.state.raw[l]
            self.roll = ring[torch.arange(a - c.window + 1, a, device=self.device) % len(ring)]
            if a < c.window - 1:
                self.roll[:c.window - 1 - a].zero_()
        if l in c.sources and a % c.ratios[l]:
            # Read an unfinished group before front() can wrap either ring.
            slot = c.sources.index(l)
            pos = torch.arange(a - a % c.ratios[l], a, device=self.device)
            self.rest = tuple(r[pos % len(r)] for r in (self.state.st_kv[slot], self.state.st_gate[slot]))
        if l in c.engram:
            for i, j, s in spans.cut(a, T, step):
                self.add_engram(l, i, j, s)
            if T == self.T:
                self.job.drop(l)
        for i, j, s in spans.cut(a, m, 4*step):
            self.front(l, i, j, s, False)
        if swap:
            spans = swap(spans)
        if l == c.pick:
            self.cand, self.cand_at = torch.empty((T - m, c.blocks), dtype=torch.int32, device=self.device), m
        for i, j, s in spans.cut(m, T, step):
            f = self.front(l, i, j, s, True)
            if l in c.scoring:
                with self.part("indexer scores"):
                    self.select(l, i, j, s, f)
            self.attention(l, i, j, s, f)
            self.route(l, s, f)
        self.roll = None
        if m == T:
            return spans
        self.opened.clear()
        self.routed(l, spans, m, T)
        for i, j, s in spans.cut(m, T, 4*step):
            self.finish(l, s)
        return spans

    def tap(self, spans, a, T):
        return torch.cat([s["x"].mean(1).bfloat16() for _, _, s in spans.cut(a, T, 512)])

    @torch.inference_mode()
    def run(self, state, ids, progress=None):
        """progress(dict) after every layer: part of the prompt and how many there are, layer, of, tokens in it, seconds since the
        start, spent {name: seconds}."""
        ids = torch.as_tensor(ids, dtype=torch.int64).cpu().reshape(-1)
        # Spans, attention, compression and row selection use absolute positions.
        # Only embeddings, the Engram job and temporary buffers are suffix-local.
        self.first = state.length
        count, c, start = len(ids), self.c, time.perf_counter()
        T = self.first + count
        if not count:
            raise ValueError("a prompt must add tokens")
        rows = [T//c.ratios[l] for l in c.sources]
        if any(r > len(room) for r, room in zip(rows, state.comp)):
            raise ValueError(f"the State has no room for {T} tokens")
        self.state, self.spent, self.rescored, self.feed.bytes = state, collections.Counter(), 0, 0
        self.few, self.T = FEW*c.top, T
        ring = max(len(state.raw[0]), len(state.st_kv[0]))
        plan = cone(count, self.layers, c.sources, c.window, VIEW, ring)
        last, views = self.last, min(VIEW, count)
        opened, token = self.opened_bytes(), self.token_bytes()
        self.angle_at = min(self.first - self.first % c.ratios[l] for l in c.sources)
        self.table = self.turns(T, self.angle_at)
        waited = self.model.engram.stats()["waited"] if c.engram else 0
        self.job = None
        if c.engram:
            history = state.tokens[-self.model.engram.hash.orders:] if self.first and hasattr(self.model.engram, "hash") else ()
            self.job = self.model.engram.prefetch(ids.tolist(), history)
        aux, index = {}, {}
        try:
            # Buffers of our own must leave room for the open matrices and a block of 256 tokens, or hot experts lend theirs.
            buffers, each, cuts = self.room(count, min(self.work//2, self.free() - opened - 256*token), plan[last][0])
            self.step = max(1, min(1024, min(self.work, self.free() - opened)//token))
            cuts = [self.first + i for i in cuts]
            self.settle()
            self.spent["memory lent by hot experts, out and back"] += time.perf_counter() - start

            def swap(spans):
                self.settle()
                then = time.perf_counter()
                new = self.tail(spans, plan[last][0])
                self.spent["memory lent by hot experts, out and back"] += time.perf_counter() - then
                return new
            for part, (first, end) in enumerate(zip(cuts, cuts[1:])):
                spans = Spans(self.fields(), first, end - first, each, buffers)
                self.begin(spans, ids)
                for l, (out, _, into) in enumerate(plan if end == T else plan[:last + 1]):
                    if l in self.taps:
                        aux[l] = self.tap(spans, T - views, T)
                    a, m = max(first, T - into), max(first, T - out)
                    spans = self.layer(l, spans, a, m if end == T or l < last else end, end, swap if l == last and end == T and self.loan.out else None)
                    if l in self.chose:
                        nv = torch.arange(T - views + 1, T + 1, device=self.device)[:, None]//c.ratios[l]
                        sel = torch.cat([s["sel"] for _, _, s in spans.cut(T - views, T, views)])
                        index[l] = torch.where(sel < nv, sel, -1)
                    self.settle()
                    if progress:
                        if c.engram:
                            self.spent["waiting for the Engram disk"] = self.model.engram.stats()["waited"] - waited
                        progress(dict(part=part, parts=len(cuts) - 1, layer=l, of=self.layers, tokens=end - a,
                                      seconds=round(time.perf_counter() - start, 3), spent={k: round(v, 3) for k, v in self.spent.items()}))
            cut = list(spans.cut(T - views, T, views))
            x = self.collapse(torch.cat([s["x"] for _, _, s in cut]), torch.cat([s["pre"] for _, _, s in cut]))
            hidden = self.norm(x, self.t("output_norm.weight")).bfloat16()
            logits = product(self.t("output.weight", self.n), hidden[-1:])[0]
            state.length = T
            state._high = max(T, getattr(state, "_high", 0))
            if self.first:
                state.tokens.extend(ids.tolist())
            else:
                state.tokens = ids.tolist()
            return logits, View(torch.stack([aux[l] for l in self.taps], 1), hidden, torch.stack([index[l] for l in self.chose], 1).int())
        finally:
            if self.cuda:
                torch.cuda.synchronize()
            try:
                self.loan.give_back()
            finally:
                if self.job:
                    self.job.stop()
            self.state = self.roll = self.rest = self.cand = self.job = self.table = None

    def close(self):
        self.loan.close()
        self.feed.close()
        self.mover.close()


def log_to(path):
    """A progress function that adds a line of JSON a layer to a file and shows it: a notebook that lost its connection reads the file."""
    def progress(info):
        line = json.dumps(info)
        with open(path, "a") as f:
            f.write(line + "\n")
        print(f"part {info['part'] + 1}/{info['parts']}, layer {info['layer'] + 1}/{info['of']}: {info['tokens']} tokens, {info['seconds']} s", flush=True)
    return progress


def prefill(model, layout, state, ids, progress=None, **options):
    """See the top. options: those of Prefill, which is made at the first call and stays with the model."""
    kept = getattr(model, "prefill_state", None)
    if kept is None or kept[0] is not layout or kept[1] != options:
        if kept:
            kept[2].close()
        with torch.inference_mode(False):
            kept = model.prefill_state = layout, options, Prefill(model, layout, **options)
    return kept[2].run(state, ids, progress)


class NoEngram:
    """Rows of zeros at once: the time of the GPU without the disk."""

    def __init__(self, width, device):
        self.zero = torch.zeros((1, width), dtype=torch.bfloat16, device=device)

    def prefetch(self, ids, history=()):
        return self

    def rows(self, layer, a, b):
        return self.zero.expand(b - a, -1)

    def drop(self, layer):
        pass

    stop = lambda self: None
    stats = lambda self: dict(waited=0.0)


def empty_state(c, dense, cap, device):
    """What prefill fills of a model.State."""
    size = lambda name: dense[name][2].numel()//(1 if dense[name][0] == "F32" or dense[name][2].dtype != torch.uint8 else 2)
    head, idx = size("blk.0.attn_kv_a_norm.weight"), size(f"blk.{c.sources[0]}.indexer.k_norm.weight")
    half = lambda rows, cols: torch.zeros((rows, cols), dtype=torch.float16, device=device)
    rings = lambda: [torch.zeros((RING - c.window + c.ratios[l], head), device=device) for l in c.sources]
    return argparse.Namespace(raw=[half(RING, head) for _ in c.ratios], comp=[half(cap//c.ratios[l], head) for l in c.sources],
                              index=[half(cap//c.ratios[l], idx) for l in c.sources], st_kv=rings(), st_gate=rings(), length=0)


def ram():
    """Bytes of RAM that are of this process alone, pinned memory among them, with what it keeps in /dev/shm."""
    own = next(int(x.split()[1])*1024 for x in open("/proc/self/status") if x.startswith("RssAnon"))
    return own + sum(f.lstat().st_blocks*512 for f in _loan_dir().iterdir())


def measure(a):
    """The prompt on the weights of a holder, time by time, and what its parts took beside the budget."""
    from blood.colab.hybrid import engram, holder
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))      # as an exception, behind which lent memory goes back
    layout = holder.attach(a.holder, writer=True)
    try:
        print(json.dumps(dict(recovered=recover(layout), H=layout.meta["H"])), flush=True)
        device, kv = layout.hot[0].device, json.loads((engram.INDEX/"metadata.json").read_text())
        c = facts(kv)
        rows = engram.Engram(None, a.engram, engram.with_token_map(kv), device) if a.engram else NoEngram(REAL["table"], device)
        model = argparse.Namespace(cfg=kv, engram=rows)
        ids = json.loads(Path(a.ids).read_text())[:a.time] if a.ids else np.random.default_rng(0).integers(1000, 120000, a.time).tolist()
        kept = {}
        for mode in a.experts.split(","):
            for again in range(a.repeat):
                state = empty_state(c, layout.dense, len(ids), device)
                torch.cuda.reset_peak_memory_stats()
                last, most, log = {}, [ram()], log_to(a.log) if a.log else None

                def progress(info):
                    last.update(info)
                    most[0] = max(most[0], ram())
                    if log:
                        log(info)
                start = time.perf_counter()
                logits, view = prefill(model, layout, state, ids, progress,
                                       experts=mode, fast=not getattr(a, "no_fast", False),
                                       **({"work": a.work << 20} if a.work else {}), lend=int(a.lend*2**30))
                torch.cuda.synchronize()
                job = model.prefill_state[2]
                print(json.dumps(dict(tokens=len(ids), experts=mode, run=again, seconds=round(time.perf_counter() - start, 3), parts=last["parts"],
                                      spent=last["spent"], rescored=job.rescored, cold_gb=round(job.feed.bytes/1e9, 2), work_mb=job.work >> 20,
                                      block=job.step, vram_peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 2), ram_peak_gb=round(most[0]/1e9, 2),
                                      engram={k: round(v, 2) for k, v in rows.stats().items()}, top=logits.topk(3).indices.tolist())), flush=True)
            kept[mode] = [logits.float(), view.hidden.float(), *[t.float() for k in ("raw", "comp", "index") for t in getattr(state, k)]]
        names = list(kept)
        for other in names[1:]:
            far = [round(((x - y).norm()/x.norm().clamp(min=1e-9)).item(), 6) for x, y in zip(kept[names[0]], kept[other])]
            print(json.dumps(dict(compared=[names[0], other], logits=far[0], hidden=far[1], states_median=sorted(far[2:])[len(far)//2 - 1], states_worst=max(far[2:]))))
        if getattr(model, "prefill_state", None):
            model.prefill_state[2].close()
    finally:
        if hasattr(layout, "close"):
            layout.close()


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--budget", type=int, metavar="TOKENS")
    a.add_argument("--time", type=int, metavar="TOKENS", help="run a prompt of random tokens, or --ids, on the weights of --holder")
    a.add_argument("--holder", help="directory of a running blood.colab.hybrid.holder")
    a.add_argument("--ids", help="JSON list of token IDs")
    a.add_argument("--engram", help="packed table; without it rows of zeros, for the time of the GPU alone")
    a.add_argument("--experts", default="dense", help="dense, two or both with a comma, which are compared")
    a.add_argument("--repeat", type=int, default=1)
    a.add_argument("--work", type=int, help="MiB")
    a.add_argument("--lend", type=float, default=12, help="GiB")
    a.add_argument("--log", help="file for a line of JSON a layer")
    a.add_argument("--no-fast", action="store_true", help="disable fused CUDA prefill kernels (baseline)")
    a = a.parse_args()
    if a.time:
        if not a.holder:
            raise SystemExit("--time needs --holder")
        measure(a)
    if a.budget:
        for name, (macs, size, s) in budget(a.budget).items():
            print(f"{name:42s} {macs:8.1e} MAC {size/1e9:8.0f} GB {s:6.2f} s")


if __name__ == "__main__":
    main()
