"""DSpine2-b8 on the GPU: after a confirmed token it guesses up to eight more from the main model's own states.

The arithmetic is that of blood/phase3/dspine2_ref.py; blood/engine/layer/dspine.blood is the CPU engine's version, and its
header says what is read of the main model. With the token at position p drafted from, positions 0..p-1 have been observed.

WEIGHTS come straight from the pinned public checkpoint, nothing is written. In VRAM, for the real one:
    routed experts    r3, for the kernel of mode_b_bench.py      5,520,752,640 bytes     (as FP4 in the file 7,219,445,760)
    dense             BF16, the file's FP8 widened exactly       1,589,756,416           (as FP8 in the file 1,103,741,440)
    F32 of the file, the norms widened to F32, and the rows of the output matrix of the core tokens    about 0.1 GB
The r3 experts are smaller, and there is a kernel for them that reads nothing but the packed bytes. FP4 would need one of its own.
r3 is lossy, as in the CPU engine's fast4_r3. experts="exact" keeps the file's values as BF16, 27 GB for the real one: it is for
the comparison with the reference.

ON THE GPU a draft of n is recorded once as a CUDA graph and replayed: no Python between its kernels, and the host waits only for
the ids. The graph has the addresses of the State's rings and rows in it, so another State records again.

BETWEEN RUNS the weights can stay in VRAM, in a process like the one of holder.py: every run maps the same memory.
    python3 -m blood.colab.hybrid.drafter hold --path DIR       prints "ready", stays until it gets SIGTERM
    python3 -m blood.colab.hybrid.drafter bench [--weights DIR] [--holder DIR]      checks and times, on random states
"""
import argparse
import collections
import concurrent.futures
import importlib.util
import json
import math
import os
import signal
import statistics
import time
import types
from pathlib import Path

import numpy as np
import torch

from blood.colab import mode_b_bench, stage
from blood.fleet import fetch
from blood.phase3 import convert_dspine2 as convert
from blood.phase3.dspine2_ref import DSpine2Config, _build_alibi_slopes

BLOCK = 8
KEEP = 32               # positions a rewind may go back, as in model.py
HC = 4
MIX = HC + HC + HC*HC
SHORT = 64              # of the core tokens, scored again in float. BF16 products round too much for a softmax this sharp
SWEEPS = 2              # over the tail's slots in a draft, before it is asked whether they have settled. Then after each one more
CARE = 0.2              # a slot that is reached with a smaller chance than this need not settle
SCORE = 320             # columns of a row to be scored that a thread takes
# Parts of the drafter by what their matrices' names contain, and the formats a draft reads them in.
LARGE = {"attention": (".attn_q_a.w", ".attn_q_b.", ".attn_kv.", ".attn_output_"), "shared": ("_shexp.",), "tail": ("tail.", "tail_down_proj"),
         "hop": (".read_gate.", ".read_down.", ".read_up.", ".spine_pfx_", ".write_projs."), "core": ("output.core",),
         "block": (".eh_proj.", ".ctx_slot_init.down.", "ctx_up"), "mix": ("hc_attn_fn.", "hc_ffn_fn."),
         "router": ("ffn_gate_inp.",),
         "observe": ("aux_hidden_fusion.down.", "aux_hidden_fusion.gate.w", "aux_hidden_fusion.up.", ".attn_swa_wkv.")}
SMALL = {**dict.fromkeys(("attention", "shared", "core", "block", "tail", "hop"), "pair4"), "mix": "fast8", "router": "fast8"}
WAITS = 4               # blocks of 32 columns that a thread of a small product takes one after another
PARTS = {"w1": "gate", "w2": "down", "w3": "up"}

# The mixing weights of a hyper-connection from its 24 products: 39 rounds of Sinkhorn on 4x4 numbers. In torch's own
# operations these are 700 kernels a draft.
MIX_KERNEL = r"""
#ifdef HOST
#define UNROLL
#else
#define UNROLL _Pragma("unroll")
#endif
ENTRY mix(int count, const float *raw, const float *base, const float *scale, float eps, int rounds, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    const float *r = raw + 24*i;
    float *o = out + 24*i, m[16];       // in registers: every index below is a constant
    for (int k = 0; k < 4; k++) {
        o[k] = 1.0f/(1.0f + expf(-(r[k]*scale[0] + base[k]))) + eps;
        o[4 + k] = 2.0f/(1.0f + expf(-(r[4 + k]*scale[1] + base[4 + k])));
    }
    UNROLL for (int s = 0; s < 4; s++) {
        float x[4], top = -INFINITY, sum = 0.0f;
        for (int d = 0; d < 4; d++) { x[d] = r[8 + 4*s + d]*scale[2] + base[8 + 4*s + d]; top = x[d] > top ? x[d] : top; }
        for (int d = 0; d < 4; d++) { x[d] = expf(x[d] - top); sum += x[d]; }
        for (int d = 0; d < 4; d++) m[4*s + d] = x[d]/sum + eps;
    }
    for (int k = 0; k < rounds; k++) {
        if (k & 1) {                                            // even: a destination, odd: a source
            UNROLL for (int a = 0; a < 4; a++) {
                float up = 1.0f/(eps + m[4*a] + m[4*a + 1] + m[4*a + 2] + m[4*a + 3]);
                UNROLL for (int b = 0; b < 4; b++) m[4*a + b] *= up;
            }
        } else {
            UNROLL for (int a = 0; a < 4; a++) {
                float up = 1.0f/(eps + m[a] + m[a + 4] + m[a + 8] + m[a + 12]);
                UNROLL for (int b = 0; b < 4; b++) m[a + 4*b] *= up;
            }
        }
    }
    UNROLL for (int a = 0; a < 16; a++) o[8 + a] = m[a];
}
#ifdef HOST
struct Four { float x, y, z, w; }; struct Codes { u32 x, y, z, w; };
#else
typedef float4 Four; typedef uint4 Codes;
#endif
// Row ids[k] of a BF16 matrix times x[k/each], a thread for each of its `parts`: in float, and without a copy of the rows.
ENTRY score(int count, const u8 *m, const long long *ids, const float *x, int each, int n, int parts, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int rows = count/parts, k = (int)(i%rows), part = (int)(i/rows), size = n/parts, at = part*size;
    const Codes *w = (const Codes *)(m + 2*((u64)ids[k]*n + at));
    const Four *v = (const Four *)(x + (u64)(k/each)*n + at);
    float sum = 0.0f;
    for (int j = 0; j < size/8; j++) {
        Codes c = w[j];
        Four a = v[2*j], b = v[2*j + 1];
        sum = fmaf(float_of(c.x << 16), a.x, fmaf(float_of(c.x & 0xffff0000u), a.y, sum));
        sum = fmaf(float_of(c.y << 16), a.z, fmaf(float_of(c.y & 0xffff0000u), a.w, sum));
        sum = fmaf(float_of(c.z << 16), b.x, fmaf(float_of(c.z & 0xffff0000u), b.y, sum));
        sum = fmaf(float_of(c.w << 16), b.z, fmaf(float_of(c.w & 0xffff0000u), b.w, sum));
    }
    out[(u64)k*parts + part] = sum;
}
// In some kernels 256 threads share a row: MINE goes over a thread's part of it, and total_of and top_of take what all have. On the
// host the first of the 256 does it all.
#ifdef HOST
#define WHOLE(x) x
#define SHARED static thread_local
#define SYNC
#define MINE(j, n) for (int j = 0; j < (n); j++)
#define ROW if (i >= (u64)count || i%256) return; const int me = 0; const u64 row = i/256;
FN float total_of(float x, int me) { return x; }
FN float top_of(float x, int me) { return x; }
#else
#define WHOLE(x) whole_of(x)
#define SHARED __shared__
#define SYNC __syncthreads();
#define MINE(j, n) for (int j = me; j < (n); j += 256)
#define ROW if (i >= (u64)count) return; const int me = (int)(i%256); const u64 row = i/256;
FN float whole_of(float x) { for (int h = 16; h; h >>= 1) x += __shfl_xor_sync(0xffffffffu, x, h); return x; }
FN float total_of(float x, int me) {
    __shared__ float part[8];
    x = whole_of(x);
    if (!(me & 31)) part[me/32] = x;
    __syncthreads();
    x = part[0];
    UNROLL for (int k = 1; k < 8; k++) x += part[k];
    __syncthreads();
    return x;
}
FN float top_of(float x, int me) {
    __shared__ float part[8];
    for (int h = 16; h; h >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, h));
    if (!(me & 31)) part[me/32] = x;
    __syncthreads();
    UNROLL for (int k = 0; k < 8; k++) x = fmaxf(x, part[k]);
    __syncthreads();
    return x;
}
#endif
FN u32 eight(float x) { return bits_of(x + 12582912.0f) & 255u; }
#ifndef HOST
// Four values a of thread j of a row, whose neighbours up to 32 values take part: every thread has to call it, `in` if it has some.
FN void pack(Four a, int in, int j, signed char *q, float *unit) {
    float top = in ? fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))) : 0.0f;
    for (int h = 4; h; h >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, h));
    if (!in) return;
    float up = top < 1e-30f ? 0.0f : 127.0f/top;
    ((u32 *)q)[j] = eight(a.x*up) | eight(a.y*up) << 8 | eight(a.z*up) << 16 | eight(a.w*up) << 24;
    if (!(j & 7)) unit[j/8] = top*(1.0f/127.0f);
}
#endif
// What `quantize` gives, for rows of d values with 256 threads each.
ENTRY bytes(int count, const float *x, int d, signed char *q, float *unit) {
    u64 i = INDEX;
    ROW
    x += row*d; q += row*d; unit += row*(d/32);
#ifdef HOST
    for (int k = 0; k < d/32; k++) {
        float top = 0.0f;
        for (int j = 32*k; j < 32*k + 32; j++) top = fmaxf(top, fabsf(x[j]));
        float up = top < 1e-30f ? 0.0f : 127.0f/top;
        for (int j = 32*k; j < 32*k + 32; j++) q[j] = (signed char)eight(x[j]*up);
        unit[k] = top*(1.0f/127.0f);
    }
#else
    for (int j = me; j < ((d/4 + 255) & ~255); j += 256) {
        Four a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j < d/4) a = ((const Four *)x)[j];
        pack(a, j < d/4, j, q, unit);
    }
#endif
}
// norm() of the rows of x, 256 threads for each, and if there is a q the result in eight bits as `quantize` gives it.
ENTRY normed(int count, const float *x, const float *w, int d, float eps, signed char *q, float *unit, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int me = (int)(i%256), many = d/4;
    u64 row = i/256;
    const Four *v = (const Four *)(x + row*d);
#ifdef HOST
    if (me) return;
    float total = 0.0f;
    for (int j = 0; j < many; j++) { Four a = v[j]; total = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, total)))); }
    float by = 1.0f/sqrtf(total/(float)d + eps);
    float *o = out + row*d;
    for (int j = 0; j < d; j++) o[j] = w ? x[row*d + j]*by*w[j] : x[row*d + j]*by;
    if (q) for (int k = 0; k < d/32; k++) {
        float top = 0.0f;
        for (int j = 32*k; j < 32*k + 32; j++) { float a = fabsf(o[j]); top = a > top ? a : top; }
        float up = top < 1e-30f ? 0.0f : 127.0f/top;
        for (int j = 32*k; j < 32*k + 32; j++) q[row*d + j] = (signed char)eight(o[j]*up);
        unit[row*(d/32) + k] = top*(1.0f/127.0f);
    }
#else
    float sum = 0.0f;
    MINE(j, many) { Four a = v[j]; sum = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sum)))); }
    float by = 1.0f/sqrtf(total_of(sum, me)/(float)d + eps);
    Four *o = (Four *)(out + row*d);
    const Four *f = (const Four *)w;
    for (int j = me; j < ((many + 255) & ~255); j += 256) {            // all threads take part in every round
        Four a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (j < many) {
            a = v[j];
            a.x *= by; a.y *= by; a.z *= by; a.w *= by;
            if (w) { Four b = f[j]; a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; }
            o[j] = a;
        }
        if (q) pack(a, j < many, j, q + row*d, unit + row*(d/32));
    }
#endif
}
// turn() of x [count/d, d], where `each` rows have one angle.
ENTRY turned(int count, const float *x, const float *cosine, const float *sine, int each, int d, int rot, float sign, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int j = (int)(i%d) - (d - rot);
    if (j < 0) { out[i] = x[i]; return; }
    u64 at = i/d/each*(rot/2) + j/2;
    float a = x[i - (j & 1)], b = x[i - (j & 1) + 1], c = cosine[at], s = sine[at]*sign;
    out[i] = j & 1 ? a*s + b*c : a*c - b*s;
}
// What every head of a token gives to `many` keys, of which `away` [tokens, many] hides some: a softmax with a sink, which takes
// weight and is left out. 256 threads for a head.
ENTRY soft(int count, const float *x, const u8 *away, const float *sinks, int heads, int many, float scale, float *out) {
    u64 i = INDEX;
    ROW
    const u8 *hide = away + row/heads*many;
    float sink = sinks[row%heads], top = sink, total = 0.0f;
    x += row*many; out += row*many;
    MINE(k, many) if (!hide[k]) top = fmaxf(top, x[k]*scale);
    top = top_of(top, me);
    MINE(k, many) if (!hide[k]) total += expf(x[k]*scale - top);
    total = total_of(total, me) + expf(sink - top);
    MINE(k, many) out[k] = hide[k] ? 0.0f : expf(x[k]*scale - top)/total;
}
// From the logits of a token's experts [tokens, experts] the plan that the experts' kernels read: experts, tokens, weights.
ENTRY route(int count, const float *x, const float *bias, int experts, int top, int most, float factor, int *plan) {
    u64 i = INDEX;
    ROW
    SHARED float score[1024];
    x += row*experts;
    MINE(k, experts) score[k] = sqrtf(x[k] > 20.0f ? x[k] : log1pf(expf(x[k])));
    SYNC
    int *use = plan + row*top, pick[16];
    float total = 1e-20f;
    for (int j = 0; j < top; j++) {
        float best = -INFINITY, first = -INFINITY;
        MINE(k, experts) {
            int taken = 0;
            for (int l = 0; l < j; l++) taken |= pick[l] == k;
            if (!taken) best = fmaxf(best, score[k] + bias[k]);
        }
        best = top_of(best, me);
        MINE(k, experts) {
            int taken = 0;
            for (int l = 0; l < j; l++) taken |= pick[l] == k;
            if (!taken && score[k] + bias[k] == best) first = fmaxf(first, -(float)k);
        }
        pick[j] = (int)-top_of(first, me);
        total += score[pick[j]];
    }
    if (!me) for (int j = 0; j < top; j++) { use[j] = pick[j]; use[most + j] = (int)row; use[2*most + j] = (int)bits_of(score[pick[j]]/total*factor); }
}
// What the `top` experts of a token say, and the shared one.
ENTRY joined(int count, const float *y, const float *shared, int top, int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    float sum = shared[i];
    const float *v = y + i/d*top*d + i%d;
    for (int j = 0; j < top; j++) sum += v[(u64)j*d];
    out[i] = sum;
}
// A softmax met one value at a time: nothing has to be kept but the sum so far, in units of the largest one's.
FN void meet(float a, float y, float &top, float &total, float &sum) {
    float f = expf(a > top ? top - a : a - top);
    if (a > top) { total = total*f + 1.0f; sum = sum*f + y; top = a; }
    else { total += f; sum += f*y; }
}
// Row 0 is the token's own; every other the mean of the rows of m for the `keep` best of its core tokens.
ENTRY said(int count, const u8 *m, const long long *core, const long long *some, int short_, const long long *best, const float *score, int keep,
           const float *temp, const float *token, int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int c = (int)(i%d), t = (int)(i/d) - 1;
    if (t < 0) { out[i] = token[c]; return; }
    float top = -INFINITY, total = 0.0f, sum = 0.0f;
    for (int j = 0; j < keep; j++) {
        u64 id = core[some[(u64)t*short_ + best[t*keep + j]]];
        meet(score[t*keep + j]*temp[0], float_of((u32)((const unsigned short *)m)[id*d + c] << 16), top, total, sum);
    }
    out[i] = sum/total;
}
// The spine's attention over the slots up to a token's own, whose weight falls with the distance, and what the last hop left.
ENTRY spine(int count, const float *q, const float *k, const float *v, const float *slopes, const float *last, const float *gate, int heads, int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int c = (int)(i%d), t = (int)(i/d), size = d/heads, h = c/size;
    float top = -INFINITY, total = 0.0f, sum = 0.0f, scale = 1.0f/sqrtf((float)size);
    for (int b = 0; b <= t; b++) {
        float a = 0.0f;
        for (int j = h*size; j < (h + 1)*size; j++) a = fmaf(q[(u64)t*d + j], k[(u64)b*d + j], a);
        meet(a*scale - slopes[h]*(float)(t - b), v[(u64)b*d + c], top, total, sum);
    }
    out[i] = sum/total + (last ? gate[c]*last[i] : 0.0f);
}
// Adds to the four streams x of a slot what a hop says, in the size of its state h and over the weight the streams are read with.
ENTRY written(int count, const float *h, const float *add, const float *pre, int stride, const float *scale, int d, float *x) {
    u64 i = INDEX;
    ROW
    h += row*d; add += row*d; pre += row*stride; x += 4*row*d;
    float sum = 0.0f, weight = pre[0] + pre[1] + pre[2] + pre[3];
    MINE(j, d) sum = fmaf(h[j], h[j], sum);
    float by = sqrtf(fmaxf(total_of(sum, me)/(float)d, 1e-6f))*scale[0]/fmaxf(weight, 1e-6f);
    MINE(j, d) { float a = add[j]*by; UNROLL for (int k = 0; k < 4; k++) x[(u64)k*d + j] += a; }
}
// h + scale*y in the size that h had.
ENTRY sized(int count, const float *h, const float *y, const float *scale, const float *size, int d, float *out) {
    u64 i = INDEX;
    ROW
    h += row*d; y += row*d; out += row*d;
    float sum = 0.0f;
    MINE(j, d) { float a = h[j] + scale[0]*y[j]; sum = fmaf(a, a, sum); }
    float by = size[row]/sqrtf(fmaxf(total_of(sum, me)/(float)d, 1e-8f));
    MINE(j, d) out[j] = (h[j] + scale[0]*y[j])*by;
}
// cache_fp8() of `size` values, 32 or the whole key if it is shorter.
ENTRY cached(int count, const float *x, int size, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    const float *v = x + i*size;
    float top = 1e-4f;
    for (int j = 0; j < size; j++) { float a = fabsf(v[j]); top = a > top ? a : top; }
    u32 bits = bits_of(top*(float)(1.0/448.0));
    float unit = float_of(((bits >> 23) + ((bits & 0x7fffffu) != 0u)) << 23);
    for (int j = 0; j < size; j++) {
        float a = fabsf(v[j])/unit;
        a = a > 448.0f ? 448.0f : a;
        u32 e = bits_of(a) >> 23;
        float step = float_of(((e < 121u ? 121u : e) - 3u) << 23), y = rintf(a/step)*step*unit;
        out[i*size + j] = v[j] < 0.0f ? -y : y;
    }
}
// The streams [tokens, 4, d] behind a part of the block that gave y; m [tokens, 24] is what `mix` gives.
ENTRY spread(int count, const float *x, const float *y, const float *m, int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int c = (int)(i%d), a = (int)(i/d%4);
    u64 t = i/d/4;
    const float *w = m + 24*t, *v = x + 4*t*d + c;
    out[i] = y[t*d + c]*w[4 + a] + w[8 + a]*v[0] + w[12 + a]*v[d] + w[16 + a]*v[2*(u64)d] + w[20 + a]*v[3*(u64)d];
}
// The four streams as one, by weights [tokens, stride].
ENTRY collapse(int count, const float *x, const float *pre, int stride, int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    const float *w = pre + i/d*stride, *v = x + i/d*4*d + i%d;
    out[i] = w[0]*v[0] + w[1]*v[d] + w[2]*v[2*(u64)d] + w[3]*v[3*(u64)d];
}
// cos and sin of the angles of the positions behind args[1], in double as far as it matters.
// Between the device and pinned memory of the host. A copy would queue behind the hot set's, which start when a draft does.
ENTRY carried(int count, const u64 *from, u64 *to) { u64 i = INDEX; if (i < (u64)count) to[i] = from[i]; }
ENTRY angles(int count, const long long *args, const double *freq, int half, float *cosine, float *sine) {
    u64 i = INDEX; if (i >= (u64)count) return;
    double a = (double)(args[1] + (long long)(i/half))*freq[i%half];
    cosine[i] = (float)cos(a); sine[i] = (float)sin(a);
}
// Which keys a draft at position args[1] reads. rows [most]: all of the first list of the token before, behind them what only the second
// has, in its order; -1 where there is none. away [tokens, near + most + tokens]: what a token does not see: positions of the window
// before args[2], rows that are not there or not whole yet, and the block's own later tokens.
ENTRY listed(int count, const long long *args, const long long *index, int cap, int top, int most, int near, int tokens, int ratio, int held,
             u8 *away, long long *rows) {
    u64 i = INDEX;
    ROW
    if (row) return;
    SHARED int first[2048], fresh[2048];
    long long pos = args[1];
    index += (pos - 1)%cap*2*top;
    MINE(j, top) first[j] = (int)index[j];
    SYNC
    MINE(j, top) {
        int v = (int)index[top + j], old = v < 0;
        for (int k = 0; k < top; k++) old |= first[k] == v;
        fresh[j] = old ? -1 : v;
    }
    SYNC
    MINE(j, most) rows[j] = j < top ? first[j] : -1;
    SYNC
    MINE(j, top) if (fresh[j] >= 0) {
        int at = top;
        for (int k = 0; k < j; k++) at += fresh[k] >= 0;
        if (at < most) rows[at] = fresh[j];
    }
    SYNC
    int all = near + most + tokens;
    MINE(j, tokens*all) {
        int t = j/all, k = j%all;
        if (k < near) { long long at = pos - near + k; away[j] = at < 0 || at < args[2]; }
        else if (k < near + most) { long long at = rows[k - near]; away[j] = at < 0 || (at + 1)*ratio > pos || at >= held; }
        else away[j] = k - near - most > t;
    }
}
FN float half_of(u32 h) { float a = float_of((h & 0x7fffu) << 13)*float_of(0x77800000u); return h & 0x8000u ? -a : a; }     // finite ones
// Those keys, [3, near + most + tokens, d] with room for the block's own: of the window the model's of a layer and the drafter's added.
ENTRY gathered(int count, const long long *args, const u8 *away, const long long *rows, const unsigned short *raw0, const unsigned short *raw1,
               const unsigned short *raw2, int raw_d, const float *own, int cap, const unsigned short *comp, int comp_d, int near, int most, int tokens,
               int d, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int c = (int)(i%(d/4))*4, k = (int)(i/(d/4)%(near + most)), s = (int)(i/(d/4)/(near + most));
    float *o = out + ((u64)s*(near + most + tokens) + k)*d + c;
    if (away[k]) { for (int j = 0; j < 4; j++) o[j] = 0.0f; return; }
    if (k < near) {
        u64 slot = (u64)(args[1] - near + k)%cap;
        const unsigned short *raw = (s == 0 ? raw0 : s == 1 ? raw1 : raw2) + slot*raw_d + c;
        const float *mine = own + ((u64)s*cap + slot)*d + c;
        for (int j = 0; j < 4; j++) o[j] = half_of(raw[j]) + mine[j];
    } else {
        const unsigned short *raw = comp + (u64)rows[k - near]*comp_d + c;
        for (int j = 0; j < 4; j++) o[j] = half_of(raw[j]);
    }
}
// The block's inputs as four equal streams: slot 0 is given, the others are a mask with an offset in slot 0's size and one in the token's.
ENTRY filled(int count, const float *first, const float *token, const float *mask, const float *offset, const float *more, int d, float *out) {
    u64 i = INDEX;
    ROW
    out += row*4*d;
    if (!row) { MINE(j, d) UNROLL for (int k = 0; k < 4; k++) out[(u64)k*d + j] = first[j]; return; }
    float a = 0.0f, b = 0.0f;
    MINE(j, d) { a = fmaf(first[j], first[j], a); b = fmaf(token[j], token[j], b); }
    a = sqrtf(fmaxf(total_of(a, me)/(float)d, 1e-6f)); b = sqrtf(fmaxf(total_of(b, me)/(float)d, 1e-6f));
    offset += (row - 1)*d; more += (row - 1)*d;
    MINE(j, d) { float y = mask[j] + a*offset[j] + b*more[j]; UNROLL for (int k = 0; k < 4; k++) out[(u64)k*d + j] = y; }
}
// silu(a + b)*(c + d), without a b and d if there are none, and no part beyond a limit.
ENTRY gated(int count, const float *a, const float *b, const float *c, const float *d, float limit, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    float g = b ? a[i] + b[i] : a[i], u = d ? c[i] + d[i] : c[i];
    g = fminf(g, limit); u = fmaxf(-limit, fminf(u, limit));
    out[i] = g/(1.0f + expf(-g))*u;
}
#define EACH for (int t = 0; t < T; t++)
#define TOKENS(f) switch (tokens) { case 1: f(1) case 2: f(2) case 3: f(3) case 4: f(4) case 5: f(5) case 6: f(6) case 7: f(7) case 8: f(8) case 9: f(9) }
// The number of tokens is a constant in both kernels: an array with a running index would live in memory.
template <int T> FN void fp8_of(u64 i, u64 count, const u8 *m, const u8 *scale, const float *x, int groups, int rows, int cols, int size, float *out) {
    int parts = (cols + size - 1)/size, all = groups*rows, r = (int)(i%all), part = (int)(i/all), at = part*size, g = r/rows;
    int end = at + size < cols ? at + size : cols, blocks = (cols + 31)/32;
    const Codes *w = (const Codes *)(m + (u64)r*cols);
    const Four *v = (const Four *)(x + (u64)g*cols);
    float sum[T];
    EACH sum[t] = 0.0f;
    for (int j = at; j < end; j += 16) {
        float unit = float_of(((u32)scale[(u64)(r/32)*blocks + j/32] + 120u) << 23);     // 2^120 makes a float of the seven bits
        Codes c = w[j/16];
        u32 four[4] = {c.x, c.y, c.z, c.w};
        for (int k = 0; k < 4; k++) {
            float a[4];
            for (int l = 0; l < 4; l++) a[l] = float_of((four[k] >> 8*l & 0x7fu) << 20 | (four[k] >> 8*l & 0x80u) << 24)*unit;
            EACH {
                Four y = v[(u64)t*groups*(cols/4) + j/4 + k];
                sum[t] = fmaf(a[0], y.x, fmaf(a[1], y.y, fmaf(a[2], y.z, fmaf(a[3], y.w, sum[t]))));
            }
        }
    }
    EACH out[((u64)t*all + r)*parts + part] = sum[t];
}
// An FP8 matrix as the file has it, one power of two for 32x32 weights, times the x of all tokens. A thread reads `size` of a
// row's columns once for all tokens, and its neighbours the same x. groups: so many matrices of rows x cols, each with its x.
ENTRY fp8(int count, const u8 *m, const u8 *scale, const float *x, int tokens, int groups, int rows, int cols, int size, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
#define FP8(T) fp8_of<T>(i, count, m, scale, x, groups, rows, cols, size, out); break;
    TOKENS(FP8)
}
#ifdef HOST
#define STEP 1
#else
#define STEP 32
#endif
template <int T, int PAIR> FN void small_of(int row, int lane, int parts, const u8 *codes, const u8 *scale, const unsigned short *lut, const signed char *q,
                                            const float *unit, int groups, int rows, int blocks, float *out) {
    int g = row/rows;
    u64 first = (u64)row*blocks;
    float sum[T];
    EACH sum[t] = 0.0f;
    for (int k = lane; k < blocks; k += STEP*parts) {
        float s = float_of(((u32)scale[first + k] << 20) + (96u << 23));
        u32 w[8];
        if (PAIR) {
            Codes c = ((const Codes *)codes)[first + k];
            u32 four[4] = {c.x, c.y, c.z, c.w};
            for (int v = 0; v < 4; v++) {
                w[2*v] = lut[four[v] & 255u] | (u32)lut[four[v] >> 8 & 255u] << 16;
                w[2*v + 1] = lut[four[v] >> 16 & 255u] | (u32)lut[four[v] >> 24] << 16;
            }
        } else {
            Codes a = ((const Codes *)codes)[2*(first + k)], b = ((const Codes *)codes)[2*(first + k) + 1];
            w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
        }
        EACH {
            u64 at = ((u64)t*groups + g)*blocks + k;
            const Codes *x = (const Codes *)(q + 32*at);
            Codes y = x[0], z = x[1];
            int a = dot4(w[3], y.w, dot4(w[2], y.z, dot4(w[1], y.y, dot4(w[0], y.x, 0))));
            a = dot4(w[7], z.w, dot4(w[6], z.z, dot4(w[5], z.y, dot4(w[4], z.x, a))));
            sum[t] = fmaf((float)a*unit[at], s, sum[t]);
        }
    }
    EACH sum[t] = WHOLE(sum[t]);
#ifndef HOST
    if (parts > 1) {
        __shared__ float some[8][T];
        int warp = threadIdx.x/32;
        if (!(lane & 31)) EACH some[warp][t] = sum[t];
        __syncthreads();
        if (!lane) for (int k = 1; k < parts; k++) EACH sum[t] += some[warp + k][t];
    }
#endif
    if (!lane) EACH out[(u64)t*groups*rows + row] = sum[t];
}
// A matrix in fast.py's fast8 (pair = 0) or pair4 times the quantized x of all tokens: 32*parts threads for a row,
// 1, 2, 4 or 8, which add up what they have. A thread waits for the memory at each of its blocks: a long row needs many.
ENTRY small(int count, int pair, const u8 *codes, const u8 *scale, const unsigned short *lut, const signed char *q, const float *unit,
            int tokens, int groups, int rows, int blocks, int parts, float *out) {
    u64 i = INDEX;
#ifndef HOST
    __shared__ unsigned short near[256];
    if (pair) { near[threadIdx.x] = lut[threadIdx.x]; __syncthreads(); lut = near; }
#endif
    if (i >= (u64)count) return;
    int row = (int)(i/(32*parts)), lane = (int)(i%(32*parts));
#ifdef HOST
    if (lane) return;
    parts = 1;
#endif
#define SMALL(T) if (pair) small_of<T, 1>(row, lane, parts, codes, scale, lut, q, unit, groups, rows, blocks, out); \
                 else small_of<T, 0>(row, lane, parts, codes, scale, lut, q, unit, groups, rows, blocks, out); break;
    TOKENS(SMALL)
}
template <int T> FN void rough_of(u64 i, u64 count, const u8 *m, const signed char *q, const float *unit, int blocks, int parts, float *out) {
    int rows = (int)(count/parts), row = (int)(i%rows), part = (int)(i/rows), r = row%16, size = blocks/parts, at = part*size;
    const u8 *strip = m + (u64)(row/16)*208*blocks;
    float sum[T];
    EACH sum[t] = 0.0f;
    for (int k = at; k < at + size; k++) {
        const u32 *b = (const u32 *)(strip + 192*k + 4*r);
        u32 l0 = b[0], l1 = b[16], h = b[32], w[8];
        for (int v = 0; v < 4; v++) { w[v] = weights(l0 >> 2*v, h >> v); w[v + 4] = weights(l1 >> 2*v, h >> (v + 4)); }
        float s = float_of(((u32)strip[192*blocks + 16*k + r] << 20) + (96u << 23));
        EACH {
            const Codes *x = (const Codes *)(q + ((u64)t*blocks + k)*32);
            Codes y = x[0], z = x[1];
            int a = dot4(w[3], y.w, dot4(w[2], y.z, dot4(w[1], y.y, dot4(w[0], y.x, 0))));
            a = dot4(w[7], z.w, dot4(w[6], z.z, dot4(w[5], z.y, dot4(w[4], z.x, a))));
            sum[t] = fmaf((float)a*unit[t*blocks + k], s, sum[t]);
        }
    }
    EACH out[((u64)t*rows + row)*parts + part] = sum[t];
}
// The first scores of all tokens at once: an r3 matrix times quantized x, a thread for each of the `parts` of a row.
ENTRY rough(int count, const u8 *m, const signed char *q, const float *unit, int tokens, int blocks, int parts, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
#define ROUGH(T) rough_of<T>(i, count, m, q, unit, blocks, parts, out); break;
    TOKENS(ROUGH)
}
"""


def kernels(device):
    """mode_b_bench's launcher with the kernel above beside its own: a copy of the module, whose text is another."""
    spec = importlib.util.spec_from_file_location("blood_drafter_kernels", mode_b_bench.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.KERNEL += "#ifndef INFINITY\n#define INFINITY float_of(0x7f800000u)\n#endif\n" + MIX_KERNEL
    m.ENTRIES += ("mix", "score", "fp8", "small", "rough", "normed", "bytes", "turned", "soft", "route", "joined", "said", "spine", "written", "sized", "angles", "listed", "gathered", "filled", "carried", "cached", "spread", "collapse", "gated")
    return m, m.GpuLaunch() if device.type == "cuda" else m.HostLaunch()


# ---- weights ----

SPREAD = np.array([(b & 15) | (b >> 4) << 8 for b in range(256)], dtype="<u2")


def gguf_mxfp4(weight, scale):
    """convert.pack_mxfp4_interleaved_to_gguf, several times faster."""
    rows, blocks = scale.shape
    half = SPREAD[weight.reshape(rows, blocks, 2, 8)]
    out = np.empty((rows, blocks, 17), np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = (half[:, :, 0] | half[:, :, 1] << 4).view(np.uint8).reshape(rows, blocks, 16)
    return out


class Fp8:
    """A matrix [.., rows, cols] in the file's own bytes."""

    def __init__(self, codes, scale):
        self.codes, self.scale, self.shape = codes, scale, codes.shape


class Small:
    """A matrix [.., rows, cols] in one of fast.py's formats with a scale for every 32 weights of a row, for inputs of eight bits."""

    def __init__(self, kind, codes, scale):
        self.kind, self.codes, self.scale = kind, codes, scale
        self.shape = (*scale.shape[:-1], 32*scale.shape[-1])

    def __getitem__(self, rows):
        return Small(self.kind, self.codes[rows], self.scale[rows])

    @classmethod
    def pack(cls, w, kind, fast):
        w = whole(w) if isinstance(w, Fp8) else w.bfloat16().contiguous()
        m = fast.pack_dense(w.reshape(-1, w.shape[-1]), kind)
        return cls(kind, m.codes.reshape(*w.shape[:-1], w.shape[-1]//32, -1), m.scales.reshape(*w.shape[:-1], -1))


def whole(w):
    """An Fp8 in BF16, which holds each of its numbers."""
    code = np.arange(256)
    size, low = code >> 3 & 15, (code & 7)/8
    table = np.where(code & 128, -1.0, 1.0)*np.where(size, (1 + low)*2.0**(size - 7), low*2.0**-6)
    codes = w.codes.reshape(-1, w.shape[-1])
    unit = torch.exp2(w.scale.float() - 127).repeat_interleave(32, 0)[:len(codes)].repeat_interleave(32, 1)[:, :w.shape[-1]]
    return (torch.from_numpy(table.astype(np.float32)).to(codes.device)[codes.long()]*unit).bfloat16().reshape(w.shape)


def pack_r3(m):
    """float or BF16 [rows, cols] in the format of mode_b_bench.decode, uint8 [rows/16, 208*cols/32]. The scale of every 32
    values is the best of a few below the one that fits the largest."""
    rows, nb = m.shape[0], m.shape[1]//32
    v = m.float().reshape(rows, nb, 32)
    top = v.abs().amax(2).clamp(min=2.0**-30)
    least = None
    for share in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        code = ((top*(share/12)).view(torch.int32) + (1 << 19) - (96 << 23) >> 20).clamp(0, 255)
        unit = ((code << 20) + (96 << 23)).view(torch.float32)[:, :, None]
        a = v.abs()/unit
        level = (a > 2.5).int() + (a > 5.5) + (a > 9.5)
        whole = 1 + 3*level + 2*(level == 3)
        miss = ((a - whole)*unit).square().sum(2)
        if least is None:
            least, best, scale = miss, level, code
        else:
            better = miss < least
            least = torch.where(better, miss, least)
            best, scale = torch.where(better[:, :, None], level, best), torch.where(better, code, scale)
    low, sign = best.reshape(rows, nb, 8, 4), (v < 0).int().reshape(rows, nb, 8, 4)
    bits = torch.stack([sum(low[:, :, k] << 2*k for k in range(4)), sum(low[:, :, k + 4] << 2*k for k in range(4)),
                        sum(sign[:, :, k] << k for k in range(8))], 2)              # [rows, nb, 3, 4]
    bits = bits.reshape(rows//16, 16, nb, 3, 4).permute(0, 2, 3, 1, 4).reshape(rows//16, -1)
    return torch.cat([bits, scale.reshape(rows//16, 16, nb).transpose(1, 2).reshape(rows//16, -1)], 1).byte()


class Weights:
    """The drafter's tensors on a device, under the names convert_dspine2.py gives them.

    t         {name: tensor}: matrices BF16, vectors and the hyper-connections F32
    experts   [stage]: r3 uint8 [experts, bytes], or with exact {"gate", "down", "up"} BF16 [experts, rows, cols]"""

    def __init__(self, config, device="cuda", experts="r3"):
        assert experts in ("r3", "exact", None)         # None: somebody else brings them
        self.config = config
        self.cfg = c = DSpine2Config.from_hf_config(config)
        text = config.get("text_config", config)
        d = text.get("dspine2_config", config.get("dspine2_config", {}))
        for key, want in dict(hybrid_swa="residual", block_attention_mode="causal", multi_index="union_l32_l36", mtp_fusion="slot0",
                              sample_from_anchor=True, aux_hidden_fusion=True, slot_embed_only=True, ctx_slot_init=True,
                              protect_slot0=True, tail_protect_slot0=True).items():
            if d.get(key) != want:
                raise ValueError(f"drafter: {key} is {d.get(key)!r}, not {want!r}")
        if experts == "r3" and (c.swiglu_limit != 10 or c.hidden_size % 32 or c.ff_size % 32):
            raise ValueError("the r3 experts clamp at 10 and need widths in 32s")
        self.device, self.kind, self.t, self.held = torch.device(device), experts, {}, {}
        n, ff = c.hidden_size, c.ff_size
        self.shape = {"gate": (ff, n), "down": (n, ff), "up": (ff, n)}
        size = {p: mode_b_bench.r3_size(*s) for p, s in self.shape.items()}
        self.at = {"gate": (0, size["gate"]), "down": (size["gate"], size["down"]), "up": (size["gate"] + size["down"], size["up"])}
        self.missing = set()
        if not experts:
            return
        new = lambda shape, kind: torch.empty(shape, dtype=kind, device=self.device)
        self.experts = [new((c.n_experts, sum(size.values())), torch.uint8) if experts == "r3" else
                        {p: new((c.n_experts, *s), torch.bfloat16) for p, s in self.shape.items()} for _ in range(c.num_stages)]
        self.missing = {(s, e, p) for s in range(c.num_stages) for e in range(c.n_experts) for p in PARTS.values()}

    def bytes(self):
        packs = [t for x in self.experts for t in (x.values() if isinstance(x, dict) else [x])]
        dense = [x for t in self.t.values() for x in ((t.codes, t.scale) if isinstance(t, Fp8) else (t,))]
        return sum(t.numel()*t.element_size() for t in [*dense, *packs])

    def put(self, name, kind, shape, data, scale):
        """One tensor of the file with its scales, if it has any. Called from several threads."""
        m = convert._EXPERT_RE.match(name)
        if m:
            s, e, part = int(m[1]), int(m[2]), PARTS[m[3]]
            rows, cols = self.shape[part]
            packed = gguf_mxfp4(data.reshape(rows, cols//2), scale.reshape(rows, cols//32))
            if self.kind == "r3":
                at, size = self.at[part]
                self.experts[s][e, at:at + size].copy_(torch.from_numpy(stage.pack3_from_mxfp4(packed.reshape(-1), rows, cols, threads=1)))
            else:
                self.experts[s][part][e].copy_(torch.from_numpy(convert.decode_gguf_mxfp4(packed.tobytes(), rows, cols)))
            self.missing.discard((s, e, part))
            return
        if kind == "F8_E4M3":
            if shape[1] % 16 or int(scale.max()) > 134:
                raise ValueError(f"drafter: {name} is not a matrix for the FP8 kernel")
            on = lambda x, size: torch.from_numpy(x.copy()).reshape(size).to(self.device)
            self.t[convert.map_tensor_name(name, self.cfg.num_stages)] = Fp8(
                on(data, shape), on(scale, ((shape[0] + 31)//32, (shape[1] + 31)//32)))
            return
        else:
            t = torch.from_numpy(data.copy()).view({"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[kind]).reshape(shape)
        if kind == "BF16" and len(shape) == 1:
            t = t.float()
        self.t[convert.map_tensor_name(name, self.cfg.num_stages)] = t.to(self.device)

    def read(self, chunks, pool):
        """All tensors of one safetensors file, in the file's order, from (offset, bytes) in order."""
        reader = stage._Reader(chunks)
        head = np.empty(8, np.uint8)
        reader.fill(0, head)
        size = int(head.view("<u8")[0])
        head = np.empty(size, np.uint8)
        reader.fill(8, head)
        entries = json.loads(head.tobytes())
        entries.pop("__metadata__", None)
        held, jobs = self.held, collections.deque()         # the halves may be in different files
        for name, e in sorted(entries.items(), key=lambda x: x[1]["data_offsets"][0]):
            a, b = e["data_offsets"]
            data = np.empty(b - a, np.uint8)
            reader.fill(8 + size + a, data)
            scale = None
            if e["dtype"] in ("F8_E8M0", "F8_E4M3", "I8"):      # goes with its other half, whichever comes first
                other = name[:-6] + ".weight" if name.endswith(".scale") else name[:-7] + ".scale"
                if other not in held:
                    held[name] = e, data
                    continue
                f, more = held.pop(other)
                if e["dtype"] == "F8_E8M0":
                    name, e, data, scale = other, f, more, data
                else:
                    scale = more
            jobs.append(pool.submit(self.put, name, e["dtype"], tuple(e["shape"]), data, scale))
            while len(jobs) > 32:
                jobs.popleft().result()
        for j in jobs:
            j.result()
        reader.drain()          # the SHA-256 of the whole file is checked at its end

    def close(self):
        """What a draft reads in another shape than the file's, and a check that everything is there."""
        if self.held:
            raise ValueError(f"drafter: half of a matrix is missing: {sorted(self.held)[:4]}")
        if self.missing:
            raise ValueError(f"drafter: {len(self.missing)} expert matrices are missing: {sorted(self.missing)[:4]}")
        c, t = self.cfg, self.t
        for s in range(c.num_stages):
            a = t[f"blk.{s}.attn_output_a.weight"]
            if isinstance(a, Fp8):
                a.codes = a.codes.reshape(c.o_groups, c.o_lora_rank, -1)
                a.shape = a.codes.shape
            else:
                t[f"blk.{s}.attn_output_a.weight"] = a.reshape(c.o_groups, c.o_lora_rank, -1)
        t["ctx_up"] = torch.stack([t.pop(f"mtp.0.ctx_slot_init.up.{i}.weight") for i in range(c.block_size - 1)])
        t["aux_norms"] = torch.stack([t.pop(f"aux_hidden_fusion.aux_norms.{i}.weight") for i in range(4)])
        t["slot_embed"] = t.pop("mtp.0.slot_conv.slot_embed").t().float().contiguous()
        for key, size in dict(raw_inv_temp=2, read_res_scales=2, write_scales=2, tail_scales=3, rec_gate_biases=c.qsp_spine_dim).items():
            x = t.pop(f"selected_prefix_bridge.fp32_controls.{key}")
            t[key] = x.float().reshape(-1, size).mean(0)        # one set for each of the trained copies
        return self

    @classmethod
    def from_dir(cls, path, device="cpu", experts="r3"):
        path = Path(path)

        def chunks(file):
            at = 0
            with file.open("rb") as f:
                while data := f.read(32 << 20):
                    yield at, np.frombuffer(data, np.uint8)
                    at += len(data)
        w = cls(json.loads((path/"config.json").read_text()), device, experts)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for file in sorted(path.glob("*.safetensors")):
                w.read(chunks(file), pool)
        return w.close()

    @classmethod
    def from_hub(cls, device="cuda", base_url=fetch.DSPINE_BASE, files=fetch.DSPINE_FILES, workers=8):
        """The pinned checkpoint, from the network into VRAM. Every file has to have its SHA-256."""
        by_name = {f["name"]: f for f in files}
        config = fetch.download(by_name["config.json"], 0, by_name["config.json"]["size"], base_url + "config.json")
        if mode_b_bench.hashlib.sha256(config).hexdigest() != by_name["config.json"]["sha"]:
            raise IOError("SHA256 mismatch: config.json of the drafter")
        shards = [f for f in files if f["name"].endswith(".safetensors")]
        w = cls(json.loads(config), device)
        stage.get_pack3_lib()
        net = stage._Transfer(sum(f["size"] for f in shards), 5, 1.0)
        plan = types.SimpleNamespace(chunk_bytes=32 << 20, workers=workers, max_inflight=2*workers)
        try:
            with concurrent.futures.ThreadPoolExecutor(min(16, stage._usable_cpus())) as pool:
                for f in shards:
                    w.read(stage._stream_shard(dict(f, header=0), plan, dict(base_url=base_url), net), pool)
        finally:
            net.stop.set()
        w.close()
        if w.device.type == "cuda":
            torch.cuda.empty_cache()
        return w

    # ---- in a process of their own ----

    def layout(self):
        """As holder.py passes weights on: the experts as hot ones, all the rest as dense. It knows two types, so everything goes
        as the bits of floats, with its own type and shape in its name."""
        dense = {}
        for name, t in self.t.items():
            for part, x in (("codes", t.codes), ("scale", t.scale)) if isinstance(t, Fp8) else (("", t),):
                shape, kind = list(x.shape), str(x.dtype).removeprefix("torch.")
                x = x.contiguous().view(torch.uint8).flatten()
                x = torch.nn.functional.pad(x, (0, -len(x) % 4)).view(torch.float32)
                dense[json.dumps([name, part, kind, shape])] = "F32", tuple(x.shape), x
        meta = dict(layers=len(self.experts), experts=self.cfg.n_experts, H=self.cfg.n_experts, cold_floor=self.cfg.n_experts,
                    expert_bytes=self.experts[0].shape[1], config=self.config)
        return stage.StageLayout(meta=meta, rank=[list(range(self.cfg.n_experts))]*len(self.experts), hot=self.experts, cold=[], dense=dense)

    @classmethod
    def from_layout(cls, layout):
        w = cls(layout.meta["config"], layout.hot[0].device, experts=None)
        w.experts, w.kind, w.owner = layout.hot, "r3", layout
        halves = {}
        for key, (_, _, x) in layout.dense.items():
            name, part, kind, shape = json.loads(key)
            kind = getattr(torch, kind)
            x = x.view(torch.uint8)[:math.prod(shape)*torch.empty((), dtype=kind).element_size()].view(kind).reshape(shape)
            if part:
                halves.setdefault(name, {})[part] = x
            else:
                w.t[name] = x
        w.t |= {name: Fp8(**x) for name, x in halves.items()}
        return w

    @classmethod
    def attach(cls, path):
        """The weights of a running `drafter hold`, without a copy."""
        from blood.colab.hybrid import holder
        return cls.from_layout(holder.attach(path))


def hold(path):
    from blood.colab.hybrid import holder

    def load(args, fd):
        os.ftruncate(fd, 1)             # no cold experts, but the file is mapped
        return Weights.from_hub("cuda").layout()
    holder._load = load                 # the socket, the export and the end of the process are the same
    os.umask(0o077)
    signal.signal(signal.SIGTERM, holder._stop)
    holder.serve(types.SimpleNamespace(path=Path(path), command="serve", spares=0))


# ---- the drafter ----

def norm(x, w, eps):
    return x*torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)*w


def rms(x, floor):
    return x.square().mean(-1, keepdim=True).clamp(min=floor).sqrt()


def turn(x, angle, back=False):
    """Rotates the last values of x [n, .., d] by angle (cos, sin), each [n, rot/2]."""
    cos, sin = (a.reshape(len(a), *[1]*(x.dim() - 2), -1) for a in angle)
    if back:
        sin = -sin
    rot = 2*cos.shape[-1]
    a, b = x[..., -rot::2], x[..., 1 - rot::2] if rot > 1 else x[..., -1:]
    return torch.cat([x[..., :-rot], torch.stack([a*cos - b*sin, a*sin + b*cos], -1).flatten(-2)], -1)


def cache_fp8(x):
    """A key as the block's own cache holds it: by 32 values one power of two and E4M3 numbers, ties to even."""
    d = x.shape[-1]
    g = torch.nn.functional.pad(x, (0, -d % 32)).reshape(*x.shape[:-1], -1, 32)
    bits = (g.abs().amax(-1, keepdim=True).clamp(min=1e-4)*(1/448)).view(torch.int32)
    scale = ((bits >> 23) + ((bits & 0x7fffff) != 0).int() << 23).view(torch.float32)
    v = (g.abs()/scale).clamp(max=448)
    # Steps of 1/8 of the power of two below, and no smaller than those of 2^-6.
    step = (((v.view(torch.int32) >> 23).clamp(min=121) - 3) << 23).view(torch.float32)
    return (torch.round(v/step)*step*scale*g.sign()).flatten(-2)[..., :d]


def dense_matrix(model, name, n):
    kind, _, t = model.dense[name]
    if t.dtype == torch.uint8:
        t = t.view({"BF16": torch.bfloat16, "F32": torch.float32}[kind])
    return t.reshape(-1, n)


class Drafter:
    """model gives .dense, for the token table and the output matrix, and .cfg.

    products   "bf16": inputs and outputs of the large products are rounded to BF16, as in model.py. "float": not, for the comparison
               with the reference; on the GPU it widens every matrix it reads.
    fast       a FastKernels, whose kernels for r3 experts give the same bits sooner. The model's own will do.
    small      with fast, {part: format}: which matrices to hold again in a smaller format, by the parts of LARGE."""

    def __init__(self, weights, model, device=None, products="bf16", graphs=None, fast=None, small=None):
        assert products in ("bf16", "float")
        vector = lambda k, v: isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 and (
            v.dim() == 1 or k.endswith(("_fn.weight", "_norm.weight", "_norms.weight", "sinks.weight", "ffn_gate_inp.weight")))
        self.w, self.cfg = weights, weights.cfg
        self.t = {k: v.float() if vector(k, v) else v for k, v in weights.t.items()}     # not once for every use
        c = self.cfg
        self.device = torch.device(device or weights.device)
        self.float = products == "float"
        self.embed, self.head = (dense_matrix(model, x, c.hidden_size) for x in ("token_embd.weight", "output.weight"))
        if len(self.embed) != c.vocab_size or len(self.head) != c.vocab_size:
            raise ValueError(f"the drafter is for {c.vocab_size} tokens, the model has {len(self.head)}")
        sources = getattr(model.cfg, "kv_source_layers", None)
        self.slot = list(sources).index(c.global_kv_layer) if sources else -1
        ratios = getattr(model.cfg, "compress_ratios", None)
        self.ratio = max(1, ratios[c.global_kv_layer]) if ratios else 1
        self.module, self.launch = kernels(self.device)
        self.small, self.seen = [], None
        n, d, dev = c.hidden_size, c.head_dim, self.device
        self.most = BLOCK*c.top_k
        if weights.kind == "r3":
            if fast is None:
                self.hot = self.module.HotKernel(n, c.ff_size, self.most, dev, self.launch)
            else:
                from blood.colab.hybrid.fast import HotKernelFast
                self.hot = HotKernelFast(n, c.ff_size, self.most, str(dev), fast)
        core, b, half = self.t["selected_prefix_bridge.core_ids"], "selected_prefix_bridge.", c.hidden_size
        for k in ("gate", "up"):            # the first half reads a state, the second a token
            w = self.t.pop(f"{b}tail_{k}_proj.weight")
            self.t |= {f"tail.{k}.state": w[:, :half], f"tail.{k}.token": w[:, half:]}
        # The candidates come from a small copy of the output matrix, and the choice among them from the matrix itself.
        self.rough = None
        if not self.float and n % 128 == 0 and c.vocab_size % 16 == 0:
            self.rough = torch.cat([pack_r3(self.head[i:i + 512]) for i in range(0, c.vocab_size, 512)])
        self.core_out = self.head.index_select(0, core)
        self.t["output.core"] = self.core_out
        if fast is not None and not self.float:
            self.lut = fast._pair4_lut
            for part, kind in (SMALL if small is None else small).items():
                for name in [k for k in self.t if any(x in k for x in LARGE[part]) and self.t[k].shape[-1] % 32 == 0]:
                    self.t[name] = Small.pack(self.t[name], kind, fast)
                    self.small.append(self.t[name])
        self.mask = self.embed[c.mask_token_id].float()
        self.temp = 0.5 + 11.5*torch.sigmoid(self.t["raw_inv_temp"])
        self.slopes = torch.from_numpy(_build_alibi_slopes(c.qsp_spine_heads)).float().to(dev)
        self.keep = torch.sigmoid(self.t["rec_gate_biases"]).float().contiguous()
        # In double: at far positions a float angle is off by more than a key's last bits.
        self.freq = 1/c.rope_freq_base**(torch.arange(0, c.qk_rope_head_dim, 2, dtype=torch.float64, device=dev)/c.qk_rope_head_dim)
        self.args = torch.zeros(3, dtype=torch.int64, device=dev)            # token, its position, first position observed
        self.args_host = torch.zeros(3, dtype=torch.int64, pin_memory=dev.type == "cuda")
        self.out_host = torch.zeros(3*BLOCK, dtype=torch.float64, pin_memory=dev.type == "cuda")
        self.graphs, self.pool, self.recorded = {}, None, None
        self.graphed = dev.type == "cuda" if graphs is None else graphs
        self.cap = 0
        self.length = self.low = 0
        self.confidence, self.care = [], CARE

    def bytes(self):
        """VRAM held: weights, rows of the output matrix, rings. The model's own matrices are not counted."""
        own = [self.core_out, self.mask, *(x for w in self.small for x in (w.codes, w.scale)), *([self.fused, self.own, self.index] if self.cap else []),
               *([] if self.rough is None else [self.rough])]
        if self.w.kind == "r3":
            own += [getattr(self.hot, k) for k in ("q", "unit", "hid", "hq", "hu") if hasattr(self.hot, k)]
        return self.w.bytes() + sum(t.numel()*t.element_size() for t in own)

    def eight(self, x):
        """x in eight bits and its units. Two products in a row often read the same."""
        if self.seen is None or self.seen[0] is not x:
            y = x.float().contiguous()
            q, unit = torch.empty(y.shape, dtype=torch.int8, device=self.device), torch.empty((*y.shape[:-1], y.shape[-1]//32), device=self.device)
            self.kernel("bytes", unit, 256*(y.numel()//y.shape[-1]), y, y.shape[-1], q)
            self.seen = x, q, unit
        return self.seen[1:]

    def product(self, w, x):
        if isinstance(w, Small):
            if x.shape[-2] > BLOCK + 1:
                return torch.cat([self.product(w, y) for y in x.split(BLOCK + 1, -2)], -2)
            groups, rows, cols = (1, *w.shape) if len(w.shape) == 2 else w.shape
            q, unit = self.eight(x if len(w.shape) == 2 else x.transpose(0, 1))
            out = torch.empty((len(q), *w.shape[:-1]), device=self.device)
            parts = next((k for k in (1, 2, 4) if cols <= 1024*k*WAITS), 8)
            self.kernel("small", out, 32*parts*groups*rows, int(w.kind == "pair4"), w.codes, w.scale, self.lut, q, unit, len(q), groups, rows, cols//32, parts)
            return out if len(w.shape) == 2 else out.transpose(0, 1)
        if isinstance(w, Fp8):          # in float whatever the setting is
            if x.shape[-2] > BLOCK + 1:
                return torch.cat([self.product(w, y) for y in x.split(BLOCK + 1, -2)], -2)
            groups, rows, cols = (1, *w.shape) if len(w.shape) == 2 else w.shape
            x = (x if len(w.shape) == 2 else x.transpose(0, 1)).float().contiguous()
            # Measured: the fastest is a size that gives about 80,000 threads.
            size = min(512, max(32, 1 << max(1, groups*rows*cols//80000).bit_length() - 1))
            tokens, parts, p, ct = x.shape[0], -(-cols//size), self.module.HotKernel.p, self.module.ctypes
            out = torch.empty((tokens, *w.shape[:-1], parts), device=self.device)
            self.launch("fp8", groups*rows*parts, p(w.codes), p(w.scale), p(x), *map(ct.c_int, (tokens, groups, rows, cols, size)), p(out))
            out = out.sum(-1)
            return out if len(w.shape) == 2 else out.transpose(0, 1)
        if self.float or w.dtype != torch.bfloat16:
            return torch.matmul(x, w.float().transpose(-1, -2))
        return torch.matmul(x.bfloat16(), w.transpose(-1, -2)).float()

    def angle(self, pos):
        a = pos.double()[:, None]*self.freq
        return a.cos().float(), a.sin().float()

    # ---- the main model's side ----

    def rings(self, top):
        """By position mod cap. As long as the model's own ring of keys, so that both go back equally far."""
        c = self.cfg
        self.cap, self.top = c.sliding_window + KEEP, top
        new = lambda shape, kind: torch.zeros(shape, dtype=kind, device=self.device)
        self.fused = new((self.cap, c.hidden_size), torch.float32)
        self.own = new((c.num_stages, self.cap, c.head_dim), torch.float32)
        self.index = new((self.cap, 2, top), torch.int64)
        self.wrap = torch.arange(2*self.cap, device=self.device) % self.cap

    @torch.inference_mode()
    def observe(self, view, end=None, *, reserve=0):
        """The states of the tokens behind the last one observed, or of those before position end."""
        c, t = self.cfg, self.t
        count = len(view.hidden)
        end = self.length + count if end is None else end
        # A serving prefill can keep earlier keys too, for a prompt whose tail changes.
        last = min(count, c.sliding_window + min(reserve, KEEP))
        if not last:
            return
        hidden, aux = view.hidden[-last:].float(), view.aux[-last:].float()
        lat = torch.nn.functional.silu(self.product(t["aux_hidden_fusion.down.weight"], norm(aux, t["aux_norms"], c.rms_norm_eps).flatten(1)))
        gate = self.product(t["aux_hidden_fusion.gate.weight"], norm(hidden, t["aux_hidden_fusion.l40_norm.weight"], c.rms_norm_eps))
        fused = hidden + self.product(t["aux_hidden_fusion.up.weight"], lat*torch.sigmoid(gate + t["aux_hidden_fusion.gate.bias"]))
        self.store(fused, view.index[-last:], end)

    @torch.inference_mode()
    def store(self, fused, index, end):
        c, t, start = self.cfg, self.t, end - len(fused)
        if not self.cap:
            self.rings(index.shape[-1])
        at = self.wrap[start % self.cap:][:len(fused)]
        angle = self.angle(torch.arange(start, end, device=self.device))
        for s in range(c.num_stages):
            p = f"blk.{s}.attn_swa_"
            key = self.product(t[p + "wkv.weight"], norm(fused, t[p + "in_norm.weight"], c.rms_norm_eps))
            self.own[s].index_copy_(0, at, turn(norm(key, t[p + "kv_norm.weight"], c.rms_norm_eps)*t[p + "gate"], angle))
        self.fused.index_copy_(0, at, fused)
        index = index.long()
        self.index.index_copy_(0, at, torch.where(index > 0x7ffffffe, -1, index))       # all bits set in u32: none
        self.low = max(self.low, end - self.cap) if self.low <= start <= self.length else start
        self.length = end

    def rewind(self, length):
        """Forget everything from position length on."""
        if length > self.length or length < self.low:
            raise ValueError(f"cannot go from {self.length} to {length}, states start at {self.low}")
        self.length = length

    # ---- drafting ----

    @torch.inference_mode()
    def draft(self, state, token, n):
        """n guesses for the tokens behind `token`, which is at position state.length and has not been run."""
        if not 1 <= n <= min(BLOCK, self.cfg.block_size):
            raise ValueError(f"a draft has 1 to {self.cfg.block_size} guesses, not {n}")
        if state.length != self.length or self.length <= self.low:
            raise ValueError(f"the model is at {state.length}, the drafter has states of {self.low}..{self.length}")
        if any(len(state.raw[l]) != self.cap for l in self.cfg.window_kv_layers):
            raise ValueError(f"the model keeps {len(state.raw[self.cfg.window_kv_layers[0]])} keys of a layer, the drafter {self.cap} states")
        self.args_host.copy_(torch.tensor([token, self.length, self.low]))      # the last draft has waited, so nothing reads the old ones
        try:
            first, rest = self.graph(state, n) if self.graphed else (lambda: self.run(state, n), self.finish)
            out = self.settle(first, rest, n)
        except BaseException:
            if self.device.type == "cuda":
                torch.cuda.synchronize()        # kernels may be queued that read args_host or write out_host
            raise
        self.confidence = out[1].tolist()
        return [int(x) for x in out[0].tolist()]

    def settle(self, first, again, n):
        """run(), and finish() until the ids stay as they are, or those that matter do.

        Each sweep makes one more slot final, so n-1 of them always settle all. A slot whose guess stayed, with all before it, has
        its last guess, and so has the first one that moved: it was scored behind a guess that is final. What is behind that one
        counts only if all up to it are right. With care = 0 the ids are those of one slot after another."""
        out, self.sweeps = first().cpu(), min(n - 1, SWEEPS)
        self.settled = bool(out[2].all())
        while self.sweeps < n - 1 and not out[2].all():
            stay, sure = out[2].tolist(), out[1].tolist()
            final = max(stay.index(0.0) + 1, self.sweeps + 1)
            if final >= n or math.prod(sure[:final]) < self.care:
                break
            out = again().cpu()
            self.sweeps += 1
        return out

    def reads(self, state):
        return [state.raw[l] for l in self.cfg.window_kv_layers] + [state.comp[self.slot]]

    def graph(self, state, n):
        """Two functions that replay run() and finish()."""
        where = [t.data_ptr() for t in self.reads(state)]
        if where != self.recorded:
            self.graphs, self.recorded, self.pool = {}, where, None
        if n not in self.graphs:
            def record(f):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool):
                    out = f()
                    self.kernel("carried", self.out_host, out.numel(), out)
                self.pool = self.pool or g.pool()

                def replay():
                    g.replay()
                    torch.cuda.current_stream().synchronize()
                    return self.out_host[:out.numel()].view(out.shape).clone()
                return replay
            self.run(state, n)                  # what a library allocates or compiles at its first call must not be in a graph
            if n - 1 > SWEEPS:
                self.finish()
            self.seen = self.tail = self.first = self.cands = self.scores = self.base = self.ids = None
            torch.cuda.synchronize()
            torch.cuda.empty_cache()            # a graph has memory of its own
            first = record(lambda: self.run(state, n))
            seen = [self.first, self.cands, self.scores]
            self.graphs[n] = first, record(self.finish) if n - 1 > SWEEPS else None, seen
        return self.graphs[n][:2]

    def keys(self, state, n):
        """The keys of a block of n, [stage, window + sparse + n, head] with the last n open, and which ones a token does not read."""
        c, near, most, top = self.cfg, self.cfg.sliding_window, self.cfg.sparse_topk, self.top
        new = lambda *shape, kind: torch.empty(shape, dtype=kind, device=self.device)
        comp, raw = state.comp[self.slot], [state.raw[l] for l in c.window_kv_layers]
        assert len(raw) == c.num_stages == 3 and top <= 2048 and c.head_dim % 4 == 0 and {x.dtype for x in (comp, *raw)} == {torch.half}
        away, rows = new(n, near + most + n, kind=torch.uint8), new(most, kind=torch.int64)
        self.kernel("listed", rows, 256, self.args, self.index, self.cap, top, most, near, n, self.ratio, len(comp), away)
        keys = new(3, near + most + n, c.head_dim, kind=torch.float32)
        self.kernel("gathered", keys, 3*(near + most)*c.head_dim//4, self.args, away, rows, *raw, raw[0].shape[1], self.own, self.cap, comp,
                    comp.shape[1], near, most, n, c.head_dim)
        return keys, away

    def block(self, token, prev, n):
        """The block's inputs, [n, 4, hidden]."""
        c, t = self.cfg, self.t
        p, q, eps = "mtp.0.mtp_fusion.", "mtp.0.ctx_slot_init.", c.rms_norm_eps
        pair = torch.cat([self.norm(token, t[p + "enorm.weight"], eps), self.norm(prev, t[p + "hnorm.weight"], eps)], 1)
        first = token + self.product(t[p + "eh_proj.weight"], pair)*t[p + "gate"]
        if n == 1:
            return first[:, None].repeat(1, HC, 1)
        pair = torch.cat([self.norm(token, t[q + "enorm.weight"], eps), self.norm(prev, t[q + "hnorm.weight"], eps)], 1)
        lat = torch.nn.functional.silu(self.product(t[q + "down.weight"][:(n - 1)*c.ctx_slot_rank], pair)).reshape(n - 1, 1, -1)
        more = self.product(t["ctx_up"][:n - 1], lat)[:, 0]
        return self.kernel("filled", torch.empty((n, HC, c.hidden_size), device=self.device), 256*n, first.contiguous(), token, self.mask,
                           t["slot_embed"], more.contiguous(), c.hidden_size)

    def kernel(self, name, out, count, *args):
        p, ct = self.module.HotKernel.p, self.module.ctypes
        self.launch(name, count, *(p(x) if isinstance(x, torch.Tensor) else ct.c_int(x) if isinstance(x, int) else
                            ct.c_float(x) if isinstance(x, float) else x for x in args), p(out))
        return out

    def norm(self, x, w, eps):
        """norm() of [n, d] with the same w for all, or None."""
        x, d = x.contiguous(), x.shape[-1]
        assert d % 4 == 0 and (w is None or w.dtype == torch.float32 and w.shape == (d,))
        none = self.module.ctypes.c_void_p()
        q = unit = none
        if self.small and d % 32 == 0:      # most of what is normed goes into a product next
            q, unit = torch.empty(x.shape, dtype=torch.int8, device=self.device), torch.empty((len(x), d//32), device=self.device)
        out = self.kernel("normed", torch.empty_like(x), 256*len(x), x, none if w is None else w, d, float(eps), q, unit)
        if q is not none:
            self.seen = out, q, unit
        return out

    def turn(self, x, angle, back=False):
        x, d = x.contiguous(), x.shape[-1]
        return self.kernel("turned", torch.empty_like(x), x.numel(), x, *angle, x.numel()//d//len(angle[0]), d, 2*angle[0].shape[1], -1.0 if back else 1.0)

    def cached(self, x, out):
        size = min(32, x.shape[-1])
        assert x.shape[-1] % size == 0
        return self.kernel("cached", out, x.numel()//size, x, size)

    def mix(self, name, x):
        """[n, 24] for the streams x: pre [4], post [4], comb [from, to]."""
        t = self.t
        raw = self.product(t[name + "_fn.weight"], self.norm(x.flatten(1), None, self.cfg.rms_norm_eps)).contiguous()
        return self.kernel("mix", torch.empty_like(raw), len(x), raw, t[name + "_base.weight"], t[name + "_scale.weight"], float(self.cfg.hc_eps),
                           2*self.cfg.hc_sinkhorn_iters - 1)

    def score(self, matrix, ids, x):
        """matrix[ids[k]] times x[k], [slots, ids of a slot], in float."""
        n = x.shape[1]
        assert n % 8 == 0
        parts, p, ct = n//SCORE if n % SCORE == 0 else 1, self.module.HotKernel.p, self.module.ctypes
        out = torch.empty((*ids.shape, parts), device=self.device)
        ids, x = ids.contiguous(), x.contiguous()
        self.launch("score", out.numel(), p(matrix), p(ids), p(x), ct.c_int(ids.shape[1]), ct.c_int(n), ct.c_int(parts), p(out))
        return out.sum(2)

    def collapse(self, x, m):
        n, _, d = x.shape
        return self.kernel("collapse", torch.empty((n, d), device=self.device), n*d, x, m, m.shape[1], d)

    def spread(self, y, x, m):
        y = y.contiguous()
        return self.kernel("spread", torch.empty_like(x), x.numel(), x, y, m, x.shape[2])

    def attention(self, s, x, angle, keys, away):
        c, t, n, p = self.cfg, self.t, len(x), f"blk.{s}.attn_"
        q = self.norm(self.product(t[p + "q_a.weight"], x), t[p + "q_a_norm.weight"], c.rms_norm_eps)
        q = self.turn(self.product(t[p + "q_b.weight"], q).reshape(n*c.n_heads, c.head_dim), angle)
        self.cached(self.turn(self.norm(self.product(t[p + "kv.weight"], x), t[p + "kv_a_norm.weight"], c.rms_norm_eps), angle), keys[-n:])
        score = torch.matmul(q, keys.t()).contiguous()
        self.kernel("soft", score, 256*len(q), score, away, t[p + "sinks.weight"], c.n_heads, len(keys), c.head_dim**-0.5)
        o = self.turn(torch.matmul(score, keys), angle, back=True)
        o = o.reshape(n, c.o_groups, -1).transpose(0, 1)
        return self.product(t[p + "output_b.weight"], self.product(t[p + "output_a.weight"], o).transpose(0, 1).reshape(n, -1))

    def swiglu(self, gate, up, down, x):
        lim = self.cfg.swiglu_limit
        return self.product(down, self.gated(self.product(gate, x), None, self.product(up, x), None, lim))

    def gated(self, a, b, c, d, limit=math.inf):
        a, b, c, d = (self.module.ctypes.c_void_p() if x is None else x.contiguous() for x in (a, b, c, d))
        return self.kernel("gated", torch.empty_like(a), a.numel(), a, b, c, d, float(limit))

    def moe(self, s, x):
        c, t, n, p = self.cfg, self.t, len(x), f"blk.{s}."
        shared = self.swiglu(*(t[f"{p}ffn_{k}_shexp.weight"] for k in ("gate", "up", "down")), x)
        logits = self.product(t[p + "ffn_gate_inp.weight"], x).contiguous()
        uses, pack = n*c.top_k, self.w.experts[s]
        assert logits.shape[1] <= 1024 and c.top_k <= 16
        plan = torch.empty(3*self.most, dtype=torch.int32, device=self.device)
        self.kernel("route", plan, 256*n, logits, t[p + "exp_probs_b.bias"], logits.shape[1], c.top_k, self.most, float(c.routed_scaling_factor))
        if self.w.kind == "exact":
            w = plan[2*self.most:2*self.most + uses].view(torch.float32)
            pick = [pack[k].index_select(0, plan[:uses]) for k in ("gate", "up", "down")]
            y = self.swiglu(*pick, x.repeat_interleave(c.top_k, 0)[:, None])[:, 0]*w[:, None]
        else:
            y = torch.empty((uses, x.shape[1]), device=self.device)
            if self.small and hasattr(self.hot, "run_quantized"):
                self.hot.run_quantized(pack, uses, None, plan, *self.eight(x), y)
            else:
                self.hot.run(pack, range(uses), plan, x.bfloat16().float().contiguous(), y)
        return self.kernel("joined", torch.empty_like(x), x.numel(), y.contiguous(), shared.contiguous(), c.top_k, x.shape[1])

    def hop(self, k, x, pre, token, last):
        """Adds what the spine says to the streams of the slots behind the first. Its state."""
        c, t, n, b = self.cfg, self.t, len(x), "selected_prefix_bridge."
        eps = c.bridge_rms_norm_eps
        h = self.collapse(x, pre)
        ask = self.norm(h[:-1], t[f"{b}read_norms.{k}.weight"], eps)
        low = self.gated(self.product(t[f"{b}read_gate.{k}.weight"], ask), None, self.product(t[f"{b}read_down.{k}.weight"], ask), None)
        ask = ask + t["read_res_scales"][k]*self.product(t[f"{b}read_up.{k}.weight"], low)
        some = self.product(t["output.core"], ask).topk(min(max(SHORT, c.qsp_top_m), c.core_vocab), 1).indices
        best = self.score(self.core_out, some, ask).topk(min(c.qsp_top_m, c.core_vocab), 1)
        words = self.kernel("said", torch.empty((n, x.shape[2]), device=self.device), n*x.shape[2], self.embed, t[b + "core_ids"], some, some.shape[1],
                            best.indices, best.values, best.values.shape[1], self.temp[k:k + 1], token, x.shape[2])
        words = self.norm(words, t[f"{b}emb_norms.{k}.weight"], eps)
        read = lambda name, y: self.product(t[f"{b}spine_pfx_{name}.weight"], y).contiguous()
        key, value, none = read("k", words), read("v", words), self.module.ctypes.c_void_p()
        q = read("q", self.norm(h, t[f"{b}state_norms.{k}.weight"], eps))
        u = self.kernel("spine", torch.empty_like(q), q.numel(), q, key, value, self.slopes, none if last is None else last, self.keep, c.qsp_spine_heads, q.shape[1])
        add = self.product(t[f"{b}write_projs.{k}.weight"], u[1:]).contiguous()
        self.kernel("written", x[1:], 256*(n - 1), h[1:], add, pre[1:], pre.shape[1], t["write_scales"][k:k + 1], x.shape[2])
        return u

    def walk(self, h):
        """The guesses in order: the one before a slot corrects its state, which then scores the slot's candidates again.

        A slot at a time that reads the tail's 157 MB for each. All slots at once cost the same as one, so they start from the
        first scores' best and are swept until nothing changes. Every sweep makes at least one more slot final."""
        c, t, n, b, eps = self.cfg, self.t, len(h), "selected_prefix_bridge.", self.cfg.bridge_rms_norm_eps
        self.first = self.product(self.head, h) if self.rough is None else self.roughly(h)
        self.cands = cand = self.first.topk(min(c.refine_k if n > 1 else min(c.refine_k, SHORT), c.vocab_size), 1).indices
        ids, sure, score = self.pick(cand[:1], h[:1])
        self.scores = score
        if n == 1:
            return torch.stack([ids.double(), sure.double(), torch.ones_like(sure, dtype=torch.float64)])
        hn = self.norm(h[1:], t[b + "tail_h_norm.weight"], eps)
        self.tail = h[1:], self.product(t["tail.gate.state"], hn), self.product(t["tail.up.state"], hn), rms(h[1:], 1e-8), cand[1:], sure, score
        self.ids = torch.cat([ids, cand[1:, 0]])
        return self.sweep(min(n - 1, SWEEPS), n - 1 <= SWEEPS)

    def roughly(self, h):
        n, p, ct = len(h), self.module.HotKernel.p, self.module.ctypes
        x, blocks, parts = h.contiguous(), h.shape[1]//32, 4
        q, unit = torch.empty(x.shape, dtype=torch.int8, device=self.device), torch.empty((n, blocks), device=self.device)
        out = torch.empty((n, self.cfg.vocab_size, parts), device=self.device)
        self.launch("bytes", 256*n, p(x), ct.c_int(h.shape[1]), p(q), p(unit))
        self.launch("rough", self.cfg.vocab_size*parts, p(self.rough), p(q), p(unit), *map(ct.c_int, (n, blocks, parts)), p(out))
        return out.sum(2)

    def pick(self, cand, state):
        score = self.score(self.head, cand, state)
        best = score.argmax(1, keepdim=True)
        return cand.gather(1, best)[:, 0], score.softmax(1).gather(1, best)[:, 0], score

    def sweep(self, times, final):
        c, t, b = self.cfg, self.t, "selected_prefix_bridge."
        h, g_h, u_h, size, cand, sure0, score0 = self.tail
        gate, up, down = t["tail.gate.token"], t["tail.up.token"], t[b + "tail_down_proj.weight"]
        ids = self.ids
        for _ in range(times):
            before = ids
            e = self.norm(self.embed.index_select(0, before[:-1]).float(), t[b + "tail_embed_norm.weight"], c.bridge_rms_norm_eps)
            m = self.product(down, self.gated(g_h, self.product(gate, e), u_h, self.product(up, e))).contiguous()
            m = self.kernel("sized", torch.empty_like(m), 256*len(m), h, m, t["tail_scales"][1:2], size, m.shape[1])
            score = self.score(self.head, cand, m)
            best = score.argmax(1, keepdim=True)
            ids = torch.cat([before[:1], cand.gather(1, best)[:, 0]])
        sure = score.softmax(1).gather(1, best)[:, 0]
        self.scores = torch.cat([torch.nn.functional.pad(score0, (0, score.shape[1] - score0.shape[1]), value=-math.inf), score])
        stay = torch.ones_like(ids, dtype=torch.bool) if final else ids == before
        self.ids.copy_(ids)             # where finish() goes on
        return torch.stack([ids.double(), torch.cat([sure0, sure]).double(), stay.double()])

    def finish(self):
        """One more sweep."""
        return self.sweep(1, False)

    def run(self, state, n):
        """[3, n] on the device: the ids, how sure each one is, and whether the last sweep left it as it was. Every shape follows from n alone."""
        c, t = self.cfg, self.t
        self.kernel("carried", self.args, 3, self.args_host)
        pos = self.args[1:2]
        token = self.embed.index_select(0, self.args[:1]).float()
        keys, away = self.keys(state, n)
        x = self.block(token, self.fused.index_select(0, (pos - 1) % self.cap), n)
        pre = torch.zeros((n, HC), device=self.device)
        pre[:, 0] = 1
        last, cosine = None, torch.empty((n, len(self.freq)), device=self.device)
        angle = cosine, self.kernel("angles", torch.empty_like(cosine), cosine.numel(), self.args, self.freq, len(self.freq), cosine)
        for s in range(c.num_stages):
            p = f"blk.{s}."
            m = self.mix(p + "hc_attn", x)
            y = self.attention(s, self.norm(self.collapse(x, pre), t[p + "attn_norm.weight"], c.rms_norm_eps), angle, keys[s], away)
            x, pre = self.spread(y, x, m), m
            if s in c.qsp_hop_stages and n > 1:
                last = self.hop(c.qsp_hop_stages.index(s), x, pre, token, last)
            m = self.mix(p + "hc_ffn", x)
            y = self.moe(s, self.norm(self.collapse(x, pre), t[p + "ffn_norm.weight"], c.rms_norm_eps))
            x, pre = self.spread(y, x, m), m
        self.base, self.seen = self.norm(self.collapse(x, pre), t["output_norm.weight"], c.rms_norm_eps), None
        return self.walk(self.base)


# ---- live ----

def bench(a):
    """The real drafter on the GPU. The main model's side is random: states, keys, rows, and without --holder its two matrices."""
    gb = lambda x: round(x/1e9, 3)
    used = lambda: torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
    dev = torch.device("cuda")
    before = used()
    torch.cuda.synchronize()
    print("GPU", torch.cuda.get_device_name(0), "| in use before", gb(before), "| this process' context", gb(used() - before), flush=True)
    t = time.perf_counter()
    w = Weights.attach(a.weights) if a.weights else (a.made_up or Weights.from_hub)("cuda")
    torch.cuda.empty_cache()
    print(f"weights {w.bytes()} bytes in {time.perf_counter() - t:.1f} s", "attached" if a.weights else "from the hub", flush=True)
    g, c = torch.Generator(dev).manual_seed(1), w.cfg
    rand = lambda *shape: torch.randn(shape, generator=g, device=dev)
    if a.holder:
        from blood.colab.hybrid import holder
        layout = holder.attach(a.holder)
        dense = layout.dense
    else:           # one for both: there may be no room for two
        one = torch.empty((c.vocab_size, c.hidden_size), dtype=torch.bfloat16, device=dev)
        for i in range(0, len(one), 8192):
            one[i:i + 8192] = rand(len(one[i:i + 8192]), c.hidden_size)*0.02
        dense = {k: ("BF16", None, one) for k in ("token_embd.weight", "output.weight")}
    torch.cuda.empty_cache()
    others = 0 if a.holder else one.numel()*2
    model = types.SimpleNamespace(dense=dense, cfg=types.SimpleNamespace(kv_source_layers=[2, 8, 14, 20], compress_ratios=[2]*20 + [1]*20))
    d = Drafter(w, model)
    torch.cuda.empty_cache()
    pos, rows = 200_000, 200_040
    comp = torch.empty((rows, c.head_dim), dtype=torch.half, device=dev)
    for i in range(0, rows, 20000):
        comp[i:i + 20000] = norm(rand(len(comp[i:i + 20000]), c.head_dim), 1.0, 0)
    state = types.SimpleNamespace(raw={l: norm(rand(c.sliding_window + KEEP, c.head_dim), 1.0, 0).half() for l in c.window_kv_layers},
                                  comp=[None]*3 + [comp], length=pos)
    others += comp.numel()*2 + sum(x.numel()*2 for x in state.raw.values())

    def view(k):
        index = torch.stack([torch.randperm(pos - 10, generator=g, device=dev)[:512] for _ in range(2*k)]).reshape(k, 2, 512)
        return types.SimpleNamespace(aux=rand(k, 4, c.hidden_size).bfloat16(), hidden=rand(k, c.hidden_size).bfloat16(), index=index.int())
    d.observe(view(c.sliding_window), pos)

    # The mixing kernel, on the GPU and as the host compiles it, with the trained offsets.
    raw, cpu = rand(4096, MIX), kernels(torch.device("cpu"))[1]
    worst = 0.0
    for s in range(c.num_stages):
        for part in ("attn", "ffn"):
            out = []
            for launch, where in ((d.launch, dev), (cpu, "cpu")):
                x, b, k = (y.to(where).contiguous() for y in (raw, w.t[f"blk.{s}.hc_{part}_base.weight"], w.t[f"blk.{s}.hc_{part}_scale.weight"]))
                y, p, ct = torch.empty_like(x), d.module.HotKernel.p, d.module.ctypes
                launch("mix", len(x), p(x), p(b), p(k), ct.c_float(c.hc_eps), ct.c_int(2*c.hc_sinkhorn_iters - 1), p(y))
                out.append(y.cpu())
            worst = max(worst, float(((out[0] - out[1]).abs()/out[1].abs()).max()))
    print(f"mixing kernel, GPU against host: largest relative difference {worst:.1e} of {6*raw.numel()} numbers", flush=True)

    del out, raw, x, y
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()        # what this bench made up is not the drafter's
    sizes, tokens = (1, 2, 4, 8), [5, 1234, 77777, 128000]
    with torch.inference_mode():
        def eagerly(n):
            return d.settle(lambda: d.run(state, n), d.finish, n)
        plain = {}
        for n in sizes:
            for token in tokens:
                d.args_host.copy_(torch.tensor([token, d.length, d.low]))
                plain[n, token] = eagerly(n)
        eager = torch.cuda.max_memory_reserved()
        t = time.perf_counter()
        for n in range(1, BLOCK + 1):
            d.draft(state, 5, n)
        print(f"{len(d.graphs)} graphs recorded in {time.perf_counter() - t:.1f} s")
        same = settled = 0
        for n in sizes:
            for token in tokens:
                ids = d.draft(state, token, n)
                settled += d.settled
                same += ids == plain[n, token][0].int().tolist() and d.confidence == plain[n, token][1].tolist()
        print(f"graph and no graph: {same} of {len(plain)} drafts with the same ids and the same confidence. "
              f"{settled} had settled after {SWEEPS} sweeps", flush=True)
        lost = 0
        for i in range(16):
            d.args_host.copy_(torch.tensor([(tokens[i % 4] + 1001*i) % w.cfg.vocab_size, d.length, d.low]))
            small, d.rough = d.rough, None
            whole = eagerly(8)[0].tolist()
            d.rough = small
            lost += whole != eagerly(8)[0].tolist()
        print(f"candidates from the small matrix: {16 - lost} of 16 drafts have the ids that the whole matrix gives", flush=True)
        # And once the model has gone on, through the same graphs.
        d.observe(view(9))
        d.rewind(pos + 4)
        state.length = pos + 4
        ids = d.draft(state, 99, 8)
        d.args_host.copy_(torch.tensor([99, d.length, d.low]))
        print("after 9 more observed and 5 taken back:", ids == eagerly(8)[0].int().tolist(), ids)
        for n in sizes:
            took = {"graph": [], "eager": []}
            sweeps = collections.Counter()
            for k in range(25):
                d.args_host.copy_(torch.tensor([k, d.length, d.low]))
                torch.cuda.synchronize()
                t = time.perf_counter()
                eagerly(n)
                took["eager"].append(time.perf_counter() - t)
                t = time.perf_counter()
                d.draft(state, k, n)
                took["graph"].append(time.perf_counter() - t)
                sweeps[d.sweeps] += 1
            print(f"n={n}  draft ms: " + "  ".join(f"{k} median {statistics.median(v[5:])*1e3:.2f} (min {min(v[5:])*1e3:.2f}, max {max(v[5:])*1e3:.2f})"
                                                   for k, v in took.items()) + f"  sweeps: {dict(sorted(sweeps.items()))}", flush=True)
        v, took = view(9), []
        for _ in range(25):
            torch.cuda.synchronize()
            t = time.perf_counter()
            d.observe(v, d.length)
            torch.cuda.synchronize()
            took.append(time.perf_counter() - t)
        print(f"observe of 9: {statistics.median(took[5:])*1e3:.2f} ms")
        if a.profile:
            profile(d, state, a.profile)
    torch.cuda.empty_cache()
    shared = w.bytes() if a.weights else 0
    print(f"VRAM: drafter's tensors {gb(d.bytes())}, torch peak {gb(torch.cuda.max_memory_reserved() + shared - others)} without the random main "
          f"model ({gb(others)}), before the graphs {gb(eager + shared - others)}; this process now {gb(used() - before + shared - others)} with its context")


def profile(d, state, n, runs=5):
    """GPU ms of one draft without a graph, by part of the draft and by kernel."""
    from torch.profiler import ProfilerActivity, profile as record, record_function
    parts = collections.defaultdict(float)
    with record(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for name in ("keys", "block", "mix", "attention", "moe", "hop", "walk"):
            def wrapped(*args, _f=getattr(type(d), name), _name=name):
                with record_function("part " + _name):
                    return _f(d, *args)
            setattr(d, name, wrapped)
        for _ in range(runs):
            d.run(state, n)
        torch.cuda.synchronize()
    for name in ("keys", "block", "mix", "attention", "moe", "hop", "walk"):
        delattr(d, name)
    # The kernels run in the order they are launched, so the k-th kernel belongs to the part that launched the k-th.
    raw = p.profiler.kineto_results.events()
    launches, spans, kernels_ = {}, [], []
    for e in raw:
        if e.name().startswith("part "):
            spans.append((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()[5:]))
        elif "Launch" in e.name() or "Memcpy" in e.name() and str(e.device_type()).endswith("CPU") or e.name() in ("cudaMemcpyAsync", "cudaMemsetAsync"):
            launches[e.correlation_id()] = e.start_ns()
        elif str(e.device_type()).endswith("CUDA"):
            kernels_.append((e.correlation_id(), e.name(), e.duration_ns()))
    count, by = collections.Counter(), collections.defaultdict(lambda: [0, 0.0])
    for link, name, ns in kernels_:
        if name.startswith("part "):
            continue
        at = launches.get(link)
        part = next((x for a, b, x in spans if at is not None and a <= at < b), "rest")
        parts[part] += ns/1e6/runs
        count[part] += 1
        name = name.replace("void ", "").replace("at::native::", "").replace("(anonymous namespace)::", "")[:90]
        by[part, name][0] += 1
        by[part, name][1] += ns/1e6/runs
    print(f"GPU ms of a draft of {n}, sum {sum(parts.values()):.2f}: " + "  ".join(f"{k} {v:.2f} ({count[k]//runs})" for k, v in sorted(parts.items(), key=lambda x: -x[1])))
    for (part, name), (k, v) in sorted(by.items(), key=lambda x: -x[1][1])[:40]:
        print(f"  {v:6.3f} ms {k//runs:4d}x {part:10s}{name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("hold").add_argument("--path", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--weights", metavar="DIR", help="of a running `hold`; without it from the hub")
    b.add_argument("--holder", metavar="DIR", help="of a running holder.py, for the token table and the output matrix")
    b.add_argument("--profile", type=int, metavar="N", help="also the cost of every operation of a draft of N")
    p.set_defaults(made_up=None)
    a = p.parse_args()
    return hold(a.path) if a.what == "hold" else bench(a)


if __name__ == "__main__":
    main()
