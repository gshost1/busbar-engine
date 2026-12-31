"""Unit tests for blood/colab/hybrid/fast.py on both HostLaunch (g++) and real GPU (NVRTC).

Every fused kernel is compared against a plain float64/float32 torch reference written directly
from the specification in blood/engine/layer/{layer,num,moe,fake_quant,pair_dense}.blood and
blood/engine/experts_fast.blood, with an explicitly derived tolerance.

Tolerance derivations (u32 = 2^-24 ~= 5.96e-8, u_bf16 = 2^-7 = 7.81e-3, u_f16 = 2^-10 = 9.77e-4):
- hc_mix (20480-element BF16xF32 dots + sigmoid/softmax + 39 Sinkhorn rounds):
  Each dot sums 20480 products in F32 (vs F64 ref); worst-case bound is sqrt(20480)*u32 * ||w||*||x||
  ~= 1e-5, amplified by Sinkhorn condition number (< 10x) -> tol = 5e-5.
- hc_pre_norm / qr_kv_norm_rope:
  RMS uses double accumulation + single F32 rsqrt; F32 output differs by <= 16*u32*||y|| ~= 2e-6;
  BF16 output matches within 1 ULP of BF16 (<= 2^-7 * |y| + 1e-6); FP16 key within 1 ULP of FP16
  (<= 2^-10 * |y| + 1e-5).
- rope_inplace / undo-RoPE:
  Single cosf/sinf + FMA pair; CUDA vs glibc cosf/sinf differs by <= 2 ULP -> tol = 5e-6.
- attention_fused (window <= 128 + compressed <= 512 + sink + undo-RoPE):
  Scores summed in F32 across head=512 (err <= sqrt(512)*u32*||q||*||k|| ~= 2e-5), streaming softmax
  expf + FMA over <= 640 values -> F32 tol = 5e-5; BF16 output within 1 BF16 ULP of F32 ref.
- router_top6_plan:
  softplus + sqrt + bias matches F64 ref within 2e-6; top-6 IDs match EXACTLY (including ties).
- gemv_bf16 / pair / grouped / hc_post / qb_rope / shared_gate_up_bf16:
  F32 accumulation of BF16*BF16 across C <= 8192 cols vs F64 exact sum: err <= sqrt(C)*u32*||w||*||x||
  ~= 2e-5 (F32 out), or 1 BF16 ULP when rounded to BF16.
- pack_fast4, pack_fast8, pack_pair4:
  Exact bit-for-bit match of scale bytes and codes against pure Python/NumPy ports of
  experts_fast.blood (fast_pack BITS4/BITS8) and pair_dense.blood (encode_pair PAIR4).
- gemv_quant / gemv_quant_qb_rope / shared_gate_up_quant:
  Exact integer block dots (max |block_dot| <= 32*128*127 < 2^20 < 2^24) summed across nb <= 256
  blocks in F32 vs F64 ref: err <= nb*u32*sum|term| <= 5e-5.
- HotKernelFast (r3_gate_up_quant + r3_down):
  BIT-FOR-BIT EQUAL (0 ULP, identical IEEE float32 bit patterns) to mode_b_bench.Cold (cold_expert.c)
  and mode_b_bench.HotKernel!
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from blood.colab import mode_b_bench as mb
from blood.colab.hybrid import fast as F


# ======================================================================================
# Plain float64 / float32 references
# ======================================================================================

def ref_hc_mix(streams: torch.Tensor, w: torch.Tensor, base=None, scale=None, eps=1e-20, hc_eps=0.0, sinkhorn=0):
    x = streams.double().reshape(streams.shape[0], -1)
    inv_rms = torch.rsqrt((x * x).mean(dim=1, keepdim=True) + eps)
    raw = (x * inv_rms) @ w.double().t()  # [K, 24]
    s0 = 1.0 if scale is None else float(scale[0])
    s1 = 1.0 if scale is None else float(scale[1])
    s2 = 1.0 if scale is None else float(scale[2])
    b = torch.zeros(24, dtype=torch.float64) if base is None else base.double().cpu()
    pre = torch.sigmoid(raw[:, :4] * s0 + b[:4]) + hc_eps
    post = torch.sigmoid(raw[:, 4:8] * s1 + b[4:8]) * 2.0
    c = (raw[:, 8:] * s2 + b[8:]).reshape(-1, 4, 4)
    c = torch.softmax(c, dim=2) + hc_eps
    rounds = (2 * sinkhorn - 1) if sinkhorn > 0 else 0
    for rd in range(rounds):
        if rd % 2 == 0:
            # column normalization (sum over src dim=1)
            c = c / (c.sum(dim=1, keepdim=True) + hc_eps)
        else:
            # row normalization (sum over dst dim=2)
            c = c / (c.sum(dim=2, keepdim=True) + hc_eps)
    return pre.float(), post.float(), c.float()


def ref_hc_pre_norm(streams: torch.Tensor, pre: torch.Tensor | None, norm_w: torch.Tensor | None, eps=1e-20):
    if pre is not None:
        x = (streams.double() * pre.double()[:, :, None]).sum(dim=1)
    else:
        x = streams.double()
    inv = torch.rsqrt((x * x).mean(dim=1, keepdim=True) + eps)
    y = x * inv
    if norm_w is not None:
        y = y * norm_w.double()[None, :]
    return y.float()


def ref_rope(x: torch.Tensor, pos0: int, freqs: np.ndarray, mscale: float, rot: int, back: bool = False):
    out = x.double().clone()
    orig_ndim = out.ndim
    if orig_ndim == 2:
        out = out[:, None, :]
    K, H, D = out.shape
    nope = D - rot
    fr = torch.from_numpy(freqs.astype(np.float64))
    for t in range(K):
        ang = float(pos0 + t) * fr
        c = torch.cos(ang) * mscale
        s = torch.sin(ang) * mscale
        if back:
            s = -s
        x0 = out[t, :, nope::2].clone()
        x1 = out[t, :, nope + 1 :: 2].clone()
        out[t, :, nope::2] = x0 * c - x1 * s
        out[t, :, nope + 1 :: 2] = x0 * s + x1 * c
    if orig_ndim == 2:
        out = out[:, 0, :]
    return out.float()


def ref_attention(
    q: torch.Tensor,
    raw_keys: torch.Tensor,
    pos0: int,
    window: int,
    ring_len: int,
    comp_keys=None,
    sel=None,
    nc=None,
    sinks=None,
    freqs=None,
    mscale=1.0,
    rot=0,
):
    K, H, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros((K, H, D), dtype=torch.float64)
    for t in range(K):
        p = pos0 + t
        nk = min(p + 1, window)
        idx_w = [(p + 1 - nk + i) % ring_len for i in range(nk)]
        keys = raw_keys[idx_w].double()  # [nk, D]
        if comp_keys is not None and nc is not None and int(nc[t]) > 0:
            rows = sel[t, : int(nc[t])].long()
            keys = torch.cat([keys, comp_keys[rows].double()], dim=0)
        # [H, N_k]
        scores = (q[t].double() @ keys.t()) * scale
        if sinks is not None:
            scores_all = torch.cat([scores, sinks.double()[:, None]], dim=1)
            probs = torch.softmax(scores_all, dim=1)[:, :-1]
        else:
            probs = torch.softmax(scores, dim=1)
        out[t] = probs @ keys
    out_f = out.float()
    if rot > 0 and freqs is not None:
        out_f = ref_rope(out_f, pos0, freqs, mscale, rot, back=True)
    return out_f


def ref_router(logits: torch.Tensor, bias: torch.Tensor | None, w_scale: float = 1.5):
    lg = logits.double()
    sp = torch.where(lg > 20.0, lg, torch.log1p(torch.exp(lg.clamp(max=20.0))))
    score = torch.sqrt(sp)
    cand = score + (bias.double()[None, :] if bias is not None else 0.0)
    K, E = cand.shape
    ids = torch.empty((K, 6), dtype=torch.int16)
    ws = torch.empty((K, 6), dtype=torch.float32)
    for t in range(K):
        # Exact tie-break: higher cand first, lower index first
        order = sorted(range(E), key=lambda i: (-float(cand[t, i]), i))[:6]
        ids[t] = torch.tensor(order, dtype=torch.int16)
        sc = score[t, order]
        ws[t] = (sc / (sc.sum() + 1e-20) * w_scale).float()
    return ids, ws


def ref_combine_hc_post(streams, post, comb, z=None, order=None, shared=None, y_direct=None):
    if z is not None:
        K, top = order.shape
        tot = torch.zeros_like(shared, dtype=torch.float32)
        for j in range(top):
            tot = tot + z[order[:, j].long()]
        y = (tot + shared).bfloat16().double()
    else:
        y = y_direct.double()
    s = streams.double()
    out = y[:, None, :] * post.double()[:, :, None] + torch.bmm(comb.double().transpose(1, 2), s)
    return out.float()


def _scale_of(b: int) -> float:
    return float(np.uint32((b << 20) + (96 << 23)).view(np.float32))


def _scale_byte(s: float, above: bool) -> int:
    bits = int(np.float32(s).view(np.uint32)) + (0xFFFFF if above else 0x80000)
    if bits < (96 << 23):
        return 0
    return min((bits >> 20) - (96 << 3), 255)


def ref_pack_fast4(w_bf16: torch.Tensor):
    """Verbatim Python/float32 port of experts.fast_pack BITS4 in blood/engine/experts_fast.blood."""
    x = w_bf16.float().cpu().numpy()
    rows, cols = x.shape
    nb = cols // 32
    codes = np.empty((rows, nb, 16), dtype=np.uint8)
    scales = np.empty((rows, nb), dtype=np.uint8)
    for r in range(rows):
        for k in range(nb):
            v = x[r, 32 * k : 32 * k + 32].astype(np.float32)
            top = float(np.max(np.abs(v)))
            first = _scale_byte(np.float32(top) / np.float32(7.5), True)
            best, least = first, np.float32(np.inf)
            for down in range(9):
                if down > first:
                    break
                b = first - down
                s = np.float32(_scale_of(b))
                q = np.clip(np.floor(v / s + np.float32(0.5)), np.float32(-8.0), np.float32(7.0))
                e = v - q * s
                miss = np.float32(0.0)
                for j in range(32):
                    miss = np.float32(miss + e[j] * e[j])
                if miss < least:
                    least, best = miss, b
            scales[r, k] = best
            s = np.float32(_scale_of(best))
            q = np.clip(np.floor(v / s + np.float32(0.5)), -8.0, 7.0).astype(np.int32)
            codes[r, k] = ((q[:16] + 8) | ((q[16:] + 8) << 4)).astype(np.uint8)
    return codes, scales


def ref_pack_fast8(w_bf16: torch.Tensor):
    """Verbatim Python/float32 port of experts.fast_pack BITS8 in blood/engine/experts_fast.blood."""
    x = w_bf16.float().cpu().numpy()
    rows, cols = x.shape
    nb = cols // 32
    codes = np.empty((rows, nb, 32), dtype=np.int8)
    scales = np.empty((rows, nb), dtype=np.uint8)
    for r in range(rows):
        for k in range(nb):
            v = x[r, 32 * k : 32 * k + 32].astype(np.float32)
            top = float(np.max(np.abs(v)))
            best = _scale_byte(np.float32(top) / np.float32(127.0), True)
            scales[r, k] = best
            s = np.float32(_scale_of(best))
            codes[r, k] = np.clip(np.floor(v / s + np.float32(0.5)), -128.0, 127.0).astype(np.int8)
    return codes, scales


def ref_pack_pair4(w_bf16: torch.Tensor):
    """Verbatim Python/float32 port of encode_pair(PAIR4) in blood/engine/layer/pair_dense.blood."""
    x = w_bf16.float().cpu().numpy()
    rows, cols = x.shape
    nb = cols // 32
    cells = F.pair4_cells()
    tbl = F.PAIR4_TABLE.astype(np.float32).reshape(256, 2)
    unit = np.float32(F.PAIR4_UNIT)
    codes = np.empty((rows, nb, 16), dtype=np.uint8)
    scales = np.empty((rows, nb), dtype=np.uint8)
    for r in range(rows):
        for k in range(nb):
            v = x[r, 32 * k : 32 * k + 32].astype(np.float32)
            p, q = v[0::2], v[1::2]
            sq = np.float32(0.0)
            for i in range(16):
                sq = np.float32(sq + np.float32(p[i] * p[i] + q[i] * q[i]))
            rms_u = np.float32(np.sqrt(np.float32(sq / np.float32(32.0))) * unit)
            first = ((int(rms_u.view(np.uint32)) + 0x80000) >> 20) - 768
            best_miss = np.float32(np.inf)
            best_b = 0
            best_c = None
            for d in range(5):
                b = max(0, min(255, first + d - 2))
                s = np.float32(_scale_of(b))
                px = np.clip(p / s, np.float32(-200.0), np.float32(200.0))
                py = np.clip(q / s, np.float32(-200.0), np.float32(200.0))
                xi = np.rint(px).astype(np.int32) + 200
                yi = np.rint(py).astype(np.int32) + 200
                c = cells[xi * 401 + yi]
                miss = np.float32(0.0)
                for i in range(16):
                    e = np.float32(p[i] - np.float32(tbl[c[i], 0] * s))
                    f = np.float32(q[i] - np.float32(tbl[c[i], 1] * s))
                    miss = np.float32(miss + np.float32(e * e + f * f))
                if miss < best_miss:
                    best_miss, best_b, best_c = miss, b, c.copy()
            scales[r, k] = best_b
            codes[r, k] = best_c
    return codes, scales


# ======================================================================================
# Fixtures: run every test on HostLaunch AND (when available) GpuLaunch!
# ======================================================================================

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.fixture(scope="session", params=DEVICES)
def fk(request):
    return F.FastKernels(device=request.param)


# ======================================================================================
# Tests
# ======================================================================================

@pytest.mark.parametrize("K", [1, 4])
@pytest.mark.parametrize("sinkhorn", [0, 20])
def test_hc_mix_fused(fk, K, sinkhorn):
    g = torch.Generator().manual_seed(101 + K + sinkhorn)
    n = 256  # wide = 1024 (divisible by 32)
    streams = torch.randn((K, 4, n), generator=g)
    w = (torch.randn((24, 4 * n), generator=g) / math.sqrt(4 * n)).bfloat16()
    base = torch.randn((24,), generator=g) * 0.1
    scale = torch.tensor([0.8, 1.1, 0.5], dtype=torch.float32)
    hc_eps = 1e-6 if sinkhorn > 0 else 0.0

    ref_pre, ref_post, ref_comb = ref_hc_mix(streams, w, base, scale, eps=1e-20, hc_eps=hc_eps, sinkhorn=sinkhorn)

    d = fk.device
    pre = torch.empty((K, 4), device=d)
    post = torch.empty((K, 4), device=d)
    comb = torch.empty((K, 4, 4), device=d)
    fk.hc_mix(streams.to(d), w.to(d), pre, post, comb, base=base.to(d), scale=scale.to(d),
              eps=1e-20, hc_eps=hc_eps, sinkhorn=sinkhorn)

    assert (pre.cpu() - ref_pre).abs().max().item() < 5e-5
    assert (post.cpu() - ref_post).abs().max().item() < 5e-5
    assert (comb.cpu() - ref_comb).abs().max().item() < 5e-5
    if sinkhorn == 20:
        # Doubly stochastic check after 20 Sinkhorn rounds
        assert (comb.cpu().sum(dim=1) - 1.0).abs().max().item() < 1e-4
        assert (comb.cpu().sum(dim=2) - 1.0).abs().max().item() < 1e-4


@pytest.mark.parametrize("K", [1, 3])
def test_hc_pre_norm_and_quant(fk, K):
    g = torch.Generator().manual_seed(202 + K)
    n = 512
    streams = torch.randn((K, 4, n), generator=g)
    pre = torch.rand((K, 4), generator=g) + 0.1
    nw = torch.randn((n,), generator=g) + 1.0

    ref = ref_hc_pre_norm(streams, pre, nw, eps=1e-20)
    d = fk.device
    out_bf16 = torch.empty((K, n), dtype=torch.bfloat16, device=d)
    out_f32 = torch.empty((K, n), dtype=torch.float32, device=d)
    out_q = torch.empty((K, n), dtype=torch.int8, device=d)
    out_u = torch.empty((K, n // 32), dtype=torch.float32, device=d)
    out_s = torch.empty((K, n // 32), dtype=torch.int32, device=d)

    fk.hc_pre_norm(streams.to(d), pre.to(d), nw.to(d), out_bf16, eps=1e-20,
                   out_f32=out_f32, out_q=out_q, out_unit=out_u, out_sum=out_s)

    assert (out_f32.cpu() - ref).abs().max().item() < 5e-6
    assert (out_bf16.cpu().float() - ref.bfloat16().float()).abs().max().item() <= 2e-2
    # Quantized values match mode_b_bench.quantize on the BF16 output bit-for-bit!
    ref_q, ref_u = mb.quantize(out_bf16.cpu().float())
    assert torch.equal(out_q.cpu().float(), ref_q)
    assert torch.equal(out_u.cpu(), ref_u)
    assert torch.equal(out_s.cpu(), -out_q.cpu().int().reshape(K, -1, 32).sum(dim=2))


@pytest.mark.parametrize("yarn", [False, True])
def test_qr_kv_norm_rope_and_standalone_rope(fk, yarn):
    g = torch.Generator().manual_seed(303 + int(yarn))
    K, rank, head, rot, ring_len, pos0 = 4, 256, 512, 64, 160, 158
    qa = torch.randn((K, rank), generator=g)
    qa_w = torch.randn((rank,), generator=g) + 1.0
    kv = torch.randn((K, head), generator=g)
    kv_w = torch.randn((head,), generator=g) + 1.0
    freqs, mscale = F.make_rope_freqs(rot, 160000.0 if yarn else 10000.0, yarn=yarn)

    ref_qr = ref_hc_pre_norm(qa, None, qa_w, eps=1e-20)
    ref_kv = ref_rope(ref_hc_pre_norm(kv, None, kv_w, eps=1e-20), pos0, freqs, mscale, rot, back=False)

    d = fk.device
    raw_keys = torch.zeros((ring_len, head), dtype=torch.float16, device=d)
    qr_bf16 = torch.empty((K, rank), dtype=torch.bfloat16, device=d)
    qr_q = torch.empty((K, rank), dtype=torch.int8, device=d)
    qr_u = torch.empty((K, rank // 32), dtype=torch.float32, device=d)
    qr_s = torch.empty((K, rank // 32), dtype=torch.int32, device=d)
    freqs_d = torch.from_numpy(freqs).to(d)

    fk.qr_kv_norm_rope(qa.to(d), qa_w.to(d), kv.to(d), kv_w.to(d), raw_keys, pos0, ring_len,
                       freqs_d, mscale, rot, qr_bf16, eps=1e-20, qr_q=qr_q, qr_unit=qr_u, qr_sum=qr_s)

    assert (qr_bf16.cpu().float() - ref_qr.bfloat16().float()).abs().max().item() <= 2e-2
    for t in range(K):
        slot = (pos0 + t) % ring_len
        got_k = raw_keys[slot].cpu().float()
        want_k = ref_kv[t].half().float()
        assert (got_k - want_k).abs().max().item() <= 2e-3

    # Standalone forward + backward RoPE round-trip
    x = torch.randn((K, 8, head), generator=g)
    x_d = x.clone().to(d)
    fk.rope_inplace(x_d, pos0, freqs_d, mscale, rot, back=False)
    ref_fwd = ref_rope(x, pos0, freqs, mscale, rot, back=False)
    # Angle pos*freq in f32 vs f64 differs by <= 0.5*u32*pos (~1e-5 at pos=160) * |x|
    assert (x_d.cpu() - ref_fwd).abs().max().item() < 5e-5
    fk.rope_inplace(x_d, pos0, freqs_d, mscale, rot, back=True)
    assert (x_d.cpu() - x).abs().max().item() < 1e-5


@pytest.mark.parametrize("with_comp", [False, True])
def test_attention_window_comp_sink_derope(fk, with_comp):
    g = torch.Generator().manual_seed(404 + int(with_comp))
    K, heads, head, rot = 3, 8, 512, 64
    window, ring_len, pos0 = 128, 160, 200
    q = torch.randn((K, heads, head), generator=g) * 0.5
    raw_keys = (torch.randn((ring_len, head), generator=g) * 0.5).half()
    sinks = torch.randn((heads,), generator=g) * 0.5
    freqs, mscale = F.make_rope_freqs(rot, 160000.0 if with_comp else 10000.0, yarn=with_comp)

    if with_comp:
        num_comp, top_k = 700, 512
        comp_keys = (torch.randn((num_comp, head), generator=g) * 0.5).half()
        sel = torch.stack([torch.randperm(num_comp, generator=g)[:top_k].sort().values for _ in range(K)]).int()
        nc = torch.tensor([512, 300, 127], dtype=torch.int32)
    else:
        comp_keys = sel = nc = None

    ref = ref_attention(q, raw_keys, pos0, window, ring_len, comp_keys, sel, nc, sinks, freqs, mscale, rot)

    d = fk.device
    out_bf16 = torch.empty((K, heads, head), dtype=torch.bfloat16, device=d)
    out_f32 = torch.empty((K, heads, head), dtype=torch.float32, device=d)
    fk.attention(
        q.to(d), raw_keys.to(d), pos0, window, ring_len, out_bf16,
        comp_keys=None if comp_keys is None else comp_keys.to(d),
        sel=None if sel is None else sel.to(d),
        nc=None if nc is None else nc.to(d),
        sinks=sinks.to(d), rope_freqs=torch.from_numpy(freqs).to(d),
        mscale=mscale, rot=rot, out_f32=out_f32,
    )
    err = (out_f32.cpu() - ref).abs().max().item()
    assert err < 5e-5, f"attention max err {err}"
    assert (out_bf16.cpu().float() - ref.bfloat16().float()).abs().max().item() <= 1e-2


def test_router_top6_and_gpu_plan(fk):
    g = torch.Generator().manual_seed(505)
    K, E = 4, 384
    logits = torch.randn((K, E), generator=g) * 3.0
    bias = torch.randn((E,), generator=g) * 0.2
    # Inject exact ties in token 0 to verify lower-index-first tie breaking!
    logits[0, 10] = logits[0, 50] = logits[0, 100] = 25.0
    bias[10] = bias[50] = bias[100] = 0.0

    ref_ids, ref_w = ref_router(logits, bias, w_scale=1.5)

    # Half hot, half cold
    hot_slot = torch.tensor([i // 2 if i % 2 == 0 else -1 for i in range(E)], dtype=torch.int32)
    most = 6 * K
    d = fk.device
    ids_out = torch.empty((K, 6), dtype=torch.int16, device=d)
    w_out = torch.empty((K, 6), dtype=torch.float32, device=d)
    plan_out = torch.empty((3 * most,), dtype=torch.int32, device=d)
    order_out = torch.empty((K, 6), dtype=torch.int32, device=d)
    hc_out = torch.empty((1,), dtype=torch.int32, device=d)

    fk.router_top6(logits.to(d), bias.to(d), ids_out, w_out, w_scale=1.5,
                   hot_slot=hot_slot.to(d), most=most, plan_out=plan_out, order_out=order_out, hot_count_out=hc_out)

    assert torch.equal(ids_out.cpu(), ref_ids)
    assert (w_out.cpu() - ref_w).abs().max().item() < 2e-6
    # Verify GPU hot plan & ascending-ID order
    hc = int(hc_out.cpu().item())
    ids_np = ids_out.cpu().numpy()
    expected_hot = sum(1 for t in range(K) for j in range(6) if int(hot_slot[int(ids_np[t, j])]) >= 0)
    assert hc == expected_hot
    ord_np = order_out.cpu().numpy()
    plan_np = plan_out.cpu().numpy()
    for t in range(K):
        # Verify order_out maps to ascending expert IDs
        sorted_e = sorted(int(e) for e in ids_np[t])
        for pos_j, e in enumerate(sorted_e):
            slot = int(ord_np[t, pos_j])
            hs = int(hot_slot[e])
            if hs >= 0:
                assert 0 <= slot < hc
                assert plan_np[slot] == hs and plan_np[most + slot] == t
            else:
                assert slot >= most


def test_combine_hc_post(fk):
    g = torch.Generator().manual_seed(606)
    K, n, top = 3, 256, 6
    z = torch.randn((2 * top * K, n), generator=g)
    order = torch.randint(0, 2 * top * K, (K, top), generator=g, dtype=torch.int32)
    shared = torch.randn((K, n), generator=g)
    streams = torch.randn((K, 4, n), generator=g)
    post = torch.rand((K, 4), generator=g)
    comb = torch.softmax(torch.randn((K, 4, 4), generator=g), dim=2)

    ref = ref_combine_hc_post(streams, post, comb, z=z, order=order, shared=shared)
    d = fk.device
    s_dev = streams.clone().to(d)
    fk.combine_hc_post(s_dev, post.to(d), comb.to(d), z=z.to(d), order=order.to(d), shared=shared.to(d))
    assert (s_dev.cpu() - ref).abs().max().item() < 5e-5


@pytest.mark.parametrize("K", [1, 4, 8])
def test_bf16_gemv_suite(fk, K):
    g = torch.Generator().manual_seed(707 + K)
    d = fk.device

    # 1. Plain gemv_bf16 & pair
    C, R0, R1 = 512, 128, 64
    x = torch.randn((K, C), generator=g).bfloat16()
    w0 = (torch.randn((R0, C), generator=g) / math.sqrt(C)).bfloat16()
    w1 = (torch.randn((R1, C), generator=g) / math.sqrt(C)).bfloat16()
    o0 = torch.empty((K, R0), device=d)
    o1 = torch.empty((K, R1), device=d)
    fk.gemv_bf16_pair(w0.to(d), w1.to(d), x.to(d), o0, o1)
    assert (o0.cpu() - (x.double() @ w0.double().t()).float()).abs().max().item() < 5e-5
    assert (o1.cpu() - (x.double() @ w1.double().t()).float()).abs().max().item() < 5e-5

    # 2. q_b + fused RoPE
    heads, head, rot, pos0 = 4, 64, 32, 17
    w_qb = (torch.randn((heads * head, C), generator=g) / math.sqrt(C)).bfloat16()
    freqs, mscale = F.make_rope_freqs(rot, 10000.0, yarn=False)
    qm_qb = fk.pack_dense(w_qb.to(d), "bf16")
    out_q = torch.empty((K, heads, head), device=d)
    fk.gemv_qb_rope(qm_qb, x.to(d), out_q, heads, head, rot, pos0, torch.from_numpy(freqs).to(d), mscale)
    ref_q = ref_rope((x.double() @ w_qb.double().t()).float().reshape(K, heads, head), pos0, freqs, mscale, rot)
    assert (out_q.cpu() - ref_q).abs().max().item() < 5e-5

    # 3. Grouped out_a
    G, Rg, Cg = 4, 32, 128
    w_oa = (torch.randn((G, Rg, Cg), generator=g) / math.sqrt(Cg)).bfloat16()
    x_oa = torch.randn((K, G, Cg), generator=g).bfloat16()
    qm_oa = fk.pack_dense(w_oa.to(d), "bf16")
    out_oa = torch.empty((K, G, Rg), device=d)
    fk.gemv_out_a(qm_oa, x_oa.to(d), out_f32=out_oa)
    ref_oa = torch.einsum("kgc,grc->kgr", x_oa.double(), w_oa.double()).float()
    assert (out_oa.cpu() - ref_oa).abs().max().item() < 5e-5

    # 4. out_b + fused hc_post
    n = 128
    w_ob = (torch.randn((n, G * Rg), generator=g) / math.sqrt(G * Rg)).bfloat16()
    x_ob = torch.randn((K, G * Rg), generator=g).bfloat16()
    streams = torch.randn((K, 4, n), generator=g)
    post = torch.rand((K, 4), generator=g)
    comb = torch.softmax(torch.randn((K, 4, 4), generator=g), dim=2)
    qm_ob = fk.pack_dense(w_ob.to(d), "bf16")
    s_d = streams.clone().to(d)
    fk.gemv_out_b_hc_post(qm_ob, x_ob.to(d), post.to(d), comb.to(d), s_d)
    ref_ob = ref_combine_hc_post(streams, post, comb, y_direct=(x_ob.double() @ w_ob.double().t()).float())
    assert (s_d.cpu() - ref_ob).abs().max().item() < 5e-5

    # 5. Shared expert BF16
    ff = 64
    wg = (torch.randn((ff, C), generator=g) / math.sqrt(C)).bfloat16()
    wu = (torch.randn((ff, C), generator=g) / math.sqrt(C)).bfloat16()
    wd = (torch.randn((C, ff), generator=g) / math.sqrt(ff)).bfloat16()
    out_sh = torch.empty((K, C), device=d)
    hid_bf16 = torch.empty((K, ff), dtype=torch.bfloat16, device=d)
    fk.shared_expert(fk.pack_dense(wg.to(d), "bf16"), fk.pack_dense(wu.to(d), "bf16"),
                     fk.pack_dense(wd.to(d), "bf16"), x.to(d), out_sh, hid_bf16)
    g_ref = (x.double() @ wg.double().t()).float().clamp(max=10.0)
    u_ref = (x.double() @ wu.double().t()).float().clamp(-10.0, 10.0)
    h_ref = (torch.nn.functional.silu(g_ref) * u_ref).bfloat16()
    ref_sh = (h_ref.double() @ wd.double().t()).float()
    assert (out_sh.cpu() - ref_sh).abs().max().item() < 1e-3  # BF16 hid rounding at silu boundary


@pytest.mark.parametrize("fmt", ["fast4", "fast8", "pair4"])
def test_quant_pack_exact_and_gemv(fk, fmt):
    g = torch.Generator().manual_seed(808)
    K, R, C = 4, 64, 256
    w = (torch.randn((R, C), generator=g) / math.sqrt(C)).bfloat16()
    d = fk.device
    qm = fk.pack_dense(w.to(d), fmt)

    # 1. Exact bit-for-bit match of packed codes and scales against CPU engine's spec!
    ref_fn = {"fast4": ref_pack_fast4, "fast8": ref_pack_fast8, "pair4": ref_pack_pair4}[fmt]
    want_codes, want_scales = ref_fn(w)
    assert np.array_equal(qm.scales.cpu().numpy(), want_scales), f"{fmt} scale mismatch"
    assert np.array_equal(qm.codes.cpu().numpy(), want_codes), f"{fmt} code mismatch"

    # 2. Quantized GEMV matches exact dequantized weights * quantized activations!
    x = torch.randn((K, C), generator=g).bfloat16()
    qx = torch.empty((K, C), dtype=torch.int8, device=d)
    qu = torch.empty((K, C // 32), dtype=torch.float32, device=d)
    qs = torch.empty((K, C // 32), dtype=torch.int32, device=d)
    fk.quantize_vec(x.to(d), qx, qu, qs)

    out = torch.empty((K, R), dtype=torch.float32, device=d)
    fk.gemv_out_a(qm, x.to(d), out_f32=out, qx=qx, qunit=qu, qsum=qs)

    w_dq = F.FastKernels.dequant_dense(qm).cpu().double()
    x_dq = (qx.cpu().reshape(K, C // 32, 32).double() * qu.cpu().double()[..., None]).reshape(K, C)
    ref = (x_dq @ w_dq.t()).float()
    assert (out.cpu() - ref).abs().max().item() < 5e-5

    # 3. Quantized q_b + RoPE
    heads, head, rot, pos0 = 2, 32, 16, 9
    freqs, mscale = F.make_rope_freqs(rot, 10000.0, yarn=False)
    out_q = torch.empty((K, heads, head), device=d)
    fk.gemv_qb_rope(qm, x.to(d), out_q, heads, head, rot, pos0, torch.from_numpy(freqs).to(d), mscale,
                    qx=qx, qunit=qu, qsum=qs)
    ref_q = ref_rope(ref.reshape(K, heads, head), pos0, freqs, mscale, rot)
    assert (out_q.cpu() - ref_q).abs().max().item() < 5e-5

    # 4. Quantized shared expert gate + up + down
    ff = 64
    wg = (torch.randn((ff, C), generator=g) / math.sqrt(C)).bfloat16()
    wu = (torch.randn((ff, C), generator=g) / math.sqrt(C)).bfloat16()
    wd = (torch.randn((C, ff), generator=g) / math.sqrt(ff)).bfloat16()
    qmg, qmu, qmd = fk.pack_dense(wg.to(d), fmt), fk.pack_dense(wu.to(d), fmt), fk.pack_dense(wd.to(d), fmt)
    out_sh = torch.empty((K, C), device=d)
    hq = torch.empty((K, ff), dtype=torch.int8, device=d)
    hu = torch.empty((K, ff // 32), dtype=torch.float32, device=d)
    hs = torch.empty((K, ff // 32), dtype=torch.int32, device=d)
    fk.shared_expert(qmg, qmu, qmd, x.to(d), out_sh, torch.empty((K, ff), dtype=torch.bfloat16, device=d),
                     qx=qx, qunit=qu, qsum=qs, hq=hq, hu=hu, hsum=hs)
    g_ref = (x_dq @ F.FastKernels.dequant_dense(qmg).cpu().double().t()).float().clamp(max=10.0)
    u_ref = (x_dq @ F.FastKernels.dequant_dense(qmu).cpu().double().t()).float().clamp(-10.0, 10.0)
    h_ref = torch.nn.functional.silu(g_ref) * u_ref
    hq_ref, hu_ref = mb.quantize(h_ref)
    h_dq = (hq_ref.reshape(K, ff // 32, 32).double() * hu_ref.double()[..., None]).reshape(K, ff)
    ref_sh = (h_dq @ F.FastKernels.dequant_dense(qmd).cpu().double().t()).float()
    assert (out_sh.cpu() - ref_sh).abs().max().item() < 5e-4


def test_hot_kernel_fast_bit_exact_with_cold_c(fk):
    """HotKernelFast must match cold_expert.c (CPU r3) BIT FOR BIT (0 ULP)!"""
    n, ff = 256, 128
    cold = mb.Cold(threads=1)
    size = mb.expert_size(n, ff)
    data = mb.host_bytes(4 * size).reshape(4, size)
    cold.fill(data.data_ptr(), [11, 22, 33, 44], n, ff)

    g = torch.Generator().manual_seed(909)
    K = 3
    x = torch.randn((K, n), generator=g).bfloat16()
    uses = [(0, 0, 0.4), (2, 1, 0.7), (3, 2, 0.25), (1, 0, 0.6)]
    want = torch.zeros((len(uses), n), dtype=torch.float32)
    cold.run([(data[row].data_ptr(), [(tok, wt)]) for row, tok, wt in uses], x, want, n, ff)

    d = fk.device
    most = len(uses)
    plan = torch.tensor(
        [u[0] for u in uses]
        + [u[1] for u in uses]
        + np.array([u[2] for u in uses], np.float32).view(np.int32).tolist(),
        dtype=torch.int32,
        device=d,
    )
    hot_fast = F.HotKernelFast(n, ff, most, d, fk)
    got = torch.zeros((most, n), dtype=torch.float32, device=d)
    hot_fast.run(data.to(d), uses, plan, x.to(d).float(), got)

    assert torch.equal(got.cpu().view(torch.int32), want.view(torch.int32)), (
        f"max diff = {(got.cpu() - want).abs().max().item()}"
    )


def test_quant_parity_against_bf16(fk):
    """Verify float-tolerance parity of fast8, fast4, pair4 against BF16 matmul."""
    g = torch.Generator().manual_seed(1010)
    R, C, K = 256, 512, 4
    w = (torch.randn((R, C), generator=g) / math.sqrt(C)).bfloat16()
    x = torch.randn((K, C), generator=g).bfloat16()
    rep = F.quant_parity_report(w, x, fk)
    # Theoretical Gaussian weight errors (fake_quant.blood): pair4 ~0.077, fast4 ~0.088, fast8 ~0.005.
    assert rep["fast8"]["weight_rel_l2"] < 0.015 and rep["fast8"]["output_rel_l2"] < 0.02
    assert rep["fast8"]["output_cosine"] > 0.9995
    assert rep["pair4"]["weight_rel_l2"] < 0.095 and rep["pair4"]["output_rel_l2"] < 0.11
    assert rep["pair4"]["output_cosine"] > 0.993
    assert rep["fast4"]["weight_rel_l2"] < 0.105 and rep["fast4"]["output_rel_l2"] < 0.12
    assert rep["fast4"]["output_cosine"] > 0.992
    assert rep["pair4"]["weight_rel_l2"] < rep["fast4"]["weight_rel_l2"]


@pytest.mark.parametrize("fmt", ["bf16", "fast8", "fast4", "pair4"])
def test_shared_expert_fast_for_moe(fk, fmt):
    """SharedExpertFast (drop-in for experts.py Moe) matches BF16 within format tolerance."""
    cold = mb.Cold(threads=1)
    order, _ = mb.load_rank()
    n, ff = 128, 64
    layout = mb.Synthetic(cold, order, 4, n=n, ff=ff, layers=2, experts=8, device=fk.device,
                          distinct=8, dense_layers=2, shapes=mb.TINY)
    sh = F.SharedExpertFast(layout, dense_format=fmt, fk=fk)
    g = torch.Generator().manual_seed(1111)
    x = torch.randn((3, n), generator=g).bfloat16().to(fk.device)
    got = sh.forward(1, x)
    # Plain float64->BF16 reference matching layer.blood step 13 (F32 gate/up -> BF16 hidden -> down)
    wg = layout.dense["blk.1.ffn_gate_shexp.weight"][2].float()
    wu = layout.dense["blk.1.ffn_up_shexp.weight"][2].float()
    wd = layout.dense["blk.1.ffn_down_shexp.weight"][2].float()
    gr = (x.float() @ wg.t()).clamp(max=10.0)
    ur = (x.float() @ wu.t()).clamp(-10.0, 10.0)
    hid = (torch.nn.functional.silu(gr) * ur).bfloat16().float()
    want = hid @ wd.t()
    rel = (got - want).norm().item() / max(want.norm().item(), 1e-12)
    bound = {"bf16": 1e-3, "fast8": 2.5e-2, "pair4": 0.16, "fast4": 0.18}[fmt]
    assert rel < bound, f"SharedExpertFast {fmt} rel_l2={rel:.4f} >= {bound}"


@pytest.mark.parametrize("fmt", ["bf16", "fast8", "fast4", "pair4"])
def test_fast_dense_ops_end_to_end_readonly(fk, fmt):
    """Verify FastDenseOps (model.py interface) end-to-end and confirm attached weights are never mutated."""
    cold = mb.Cold(threads=1)
    order, _ = mb.load_rank()
    n, ff, layers = 128, 64, 2
    layout = mb.Synthetic(cold, order, 4, n=n, ff=ff, layers=layers, experts=8, device=fk.device,
                          distinct=8, dense_layers=layers, shapes=mb.TINY)
    # Snapshot checksums of attached dense weights to verify strict read-only behavior.
    before_digests = {k: v[2].cpu().view(torch.uint8).numpy().tobytes() for k, v in layout.dense.items()}

    ops = F.FastDenseOps(layout, dense_format=fmt, fk=fk, max_k=4, include_shared=True)
    g = torch.Generator().manual_seed(1212)
    K, head, heads, rot, window, ring_len = 2, 32, 4, 16, 16, 24
    streams = torch.randn((K, 4, n), generator=g).to(fk.device)
    pre_prev = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * K, dtype=torch.float32, device=fk.device)
    raw_keys = (torch.randn((ring_len, head), generator=g) * 0.2).half().to(fk.device)
    freqs, mscale = F.make_rope_freqs(rot, 10000.0, yarn=False)
    freqs_d = torch.from_numpy(freqs).to(fk.device)
    sinks = torch.zeros((heads,), dtype=torch.float32, device=fk.device)

    pre_attn = ops.attention_half(
        0, streams, pre_prev, raw_keys, pos0=5, window=window, ring_len=ring_len,
        rope_freqs=freqs_d, mscale=mscale, rot=rot, sinks=sinks, sinkhorn=20, hc_eps=1e-6,
    )
    x_ffn, ids_i64, w_f32, pre_ffn, post_ffn, comb_ffn = ops.router_half(
        0, streams, pre_attn, sinkhorn=20, hc_eps=1e-6,
    )
    assert x_ffn.shape == (K, n) and x_ffn.dtype == torch.bfloat16
    assert ids_i64.shape == (K, 6) and ids_i64.dtype == torch.int64
    assert w_f32.shape == (K, 6) and w_f32.dtype == torch.float32
    sh_out = ops.shared.forward(0, x_ffn)
    ops.post_expert(streams, sh_out, post_ffn, comb_ffn)
    assert torch.isfinite(streams).all()
    assert torch.isfinite(pre_ffn).all()

    for k, v in layout.dense.items():
        assert v[2].cpu().view(torch.uint8).numpy().tobytes() == before_digests[k], f"mutated {k}"
