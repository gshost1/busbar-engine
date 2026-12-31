"""Production-size CUDA parity checks for attention mix and routing."""

import ctypes as ct

import pytest
import torch

from blood.colab.hybrid.fast import FastKernels, make_rope_freqs
from blood.colab.hybrid.fastmodel import FastModelGpuLaunch, _ptr


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return FastModelGpuLaunch()


@pytest.mark.parametrize("k", [1, 6, 9])
def test_attn_finish_matches_separate_launches(gpu, k):
    n, splits = 5120, 32
    gen = torch.Generator(device="cuda").manual_seed(1300 + k)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda")

    x = rand(k, 4, n)
    fn = rand(24, n * 4) * 0.01
    if k == 6:
        fn = fn.bfloat16()
    base, scale, norm = rand(24), rand(3), rand(n)
    previous = None if k == 1 else rand(k, 4)
    dots = torch.empty((k, 24, splits), device="cuda")
    squares = torch.empty((k, splits), device="cuda", dtype=torch.float64)
    done = torch.zeros(k, device="cuda", dtype=torch.int32)
    i, f = ct.c_int, ct.c_float
    eps, hc_eps = f(1e-6), f(1e-6)

    def run(fused, planes, threads):
        pre, post, comb = rand(k, 4), rand(k, 4), rand(k, 16)
        out = torch.empty((k, n), device="cuda", dtype=torch.bfloat16)
        dots.fill_(float("nan"))
        squares.fill_(float("nan"))
        gpu.launch(
            "hc_mix_any_fm", (splits, 6, planes), (threads, 1, 1),
            i(k), i(n * 4), i(splits), i(fn.dtype == torch.float32),
            _ptr(x), _ptr(fn), _ptr(base), _ptr(scale), eps, hc_eps, i(20),
            _ptr(dots), _ptr(squares), _ptr(None if fused else done),
            _ptr(pre), _ptr(post), _ptr(comb), _ptr(None),
        )
        args = (i(k), i(n), i(4), i(previous is not None), _ptr(x), _ptr(previous),
                _ptr(norm), eps, _ptr(out), _ptr(None), _ptr(None))
        if fused:
            gpu.launch(
                "hc_attn_finish_fm", (k, 2, 1), (512, 1, 1), *args,
                i(splits), _ptr(base), _ptr(scale), hc_eps, i(20), _ptr(dots),
                _ptr(squares), _ptr(pre), _ptr(post), _ptr(comb),
            )
        else:
            gpu.launch("hc_pre_norm_fm", (k, 1, 1), (512, 1, 1), *args)
        return pre, post, comb, out

    reference = run(False, 1, 256)
    for fused in (False, True):
        for expected, actual in zip(reference, run(fused, k, 160)):
            assert torch.isfinite(actual).all()
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert not done.any()


def test_router_stable_ties_across_warps(gpu):
    logits = torch.zeros((2, 384), device="cuda")
    logits[1, [383, 128, 32, 0, 67, 21, 35]] = 3.0
    bias = torch.full((384,), -4.0, device="cuda")
    ids = torch.empty((2, 6), device="cuda", dtype=torch.int64)
    weights = torch.empty((2, 6), device="cuda")
    gpu.launch(
        "router_top6_fm", (2, 1, 1), (128, 1, 1),
        ct.c_int(2), ct.c_int(384), ct.c_int(6), ct.c_float(1.5),
        _ptr(logits), _ptr(bias), _ptr(ids), _ptr(weights),
    )
    assert ids.tolist() == [list(range(6)), [0, 21, 32, 35, 67, 128]]
    torch.testing.assert_close(weights, torch.full_like(weights, 0.25))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_router_grid_preserves_row_reduction(gpu, dtype):
    k, n, experts = 6, 5120, 384
    gen = torch.Generator(device="cuda").manual_seed(1306)
    x = torch.randn(k, n, dtype=torch.bfloat16, device="cuda", generator=gen)
    w = torch.randn(experts, n, dtype=dtype, device="cuda", generator=gen)
    outputs = []
    for rows in (1, k):
        logits = torch.full((k, experts), float("nan"), device="cuda")
        gpu.launch(
            "gemv_router_fm", (experts // 2, rows, 1), (64, 1, 1),
            ct.c_int(k), ct.c_int(experts), ct.c_int(n), ct.c_int(dtype == torch.float32),
            _ptr(w), _ptr(x), _ptr(logits),
        )
        outputs.append(logits.view(torch.int32))
    assert torch.equal(*outputs)


@pytest.mark.parametrize("k", [1, 3, 4, 5, 6, 9])
def test_route_mix_matches_separate_kernels(gpu, k):
    gen = torch.Generator(device="cuda").manual_seed(1420 + k)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    n = 5120
    i, f = ct.c_int, ct.c_float
    gate = rand(384, n)
    fn = rand(24, n * 4) * 0.01
    if k == 5:
        gate, fn = gate.bfloat16(), fn.bfloat16()
    gf, mf = i(gate.dtype == torch.float32), i(fn.dtype == torch.float32)
    x, xf = rand(k, 4, n), rand(k, n).bfloat16()
    bias, base, scale = rand(384), rand(24), rand(3)

    def run(fused):
        dots = rand(k, 24, 32)
        squares = rand(k, 32).double()
        logits, weights = rand(k, 384), rand(k, 6)
        ids = torch.full((k, 6), -1, device="cuda", dtype=torch.long)
        pre, post, comb = rand(k, 4), rand(k, 4), rand(k, 16)
        top = (f(1.5), _ptr(logits), _ptr(bias), _ptr(ids), _ptr(weights))
        mix = (_ptr(base), _ptr(scale), f(1e-20), f(1e-6), i(20), _ptr(dots), _ptr(squares))
        out = (_ptr(pre), _ptr(post), _ptr(comb))
        if fused:
            gpu.launch(
                "route_dots_fm", (77 + 6 * 32, 1, k), (160, 1, 1),
                gf, _ptr(gate), _ptr(xf), _ptr(logits), mf, _ptr(x), _ptr(fn), _ptr(dots), _ptr(squares),
            )
            gpu.launch("route_finish_fm", (k, 2, 1), (128, 1, 1), i(k), *top, *mix, *out)
        else:
            done = torch.zeros(k, dtype=torch.int32, device="cuda")
            gpu.launch(
                "gemv_router_fm", (192, k, 1), (64, 1, 1),
                i(k), i(384), i(n), gf, _ptr(gate), _ptr(xf), _ptr(logits),
            )
            gpu.launch("router_top6_fm", (k, 1, 1), (128, 1, 1), i(k), i(384), i(6), *top)
            gpu.launch(
                "hc_mix_any_fm", (32, 6, k), (160, 1, 1),
                i(k), i(n * 4), i(32), mf, _ptr(x), _ptr(fn), *mix, _ptr(done), *out, _ptr(None),
            )
        return logits, ids, weights, dots, squares, pre, post, comb

    for a, b in zip(run(False), run(True)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize(
    ("has_pre", "has_comp", "has_gate"),
    [
        pytest.param(False, False, False, id="no_pre"),
        pytest.param(True, False, False, id="no_comp"),
        pytest.param(True, True, False, id="comp"),
        pytest.param(True, True, True, id="comp_gate"),
    ],
)
def test_attn_dots_and_norm_finish_match_separate_launches(gpu, k, has_pre, has_comp, has_gate):
    n, rank, head, hc, splits, rot, ring_len, pos0 = 5120, 1280, 512, 4, 32, 64, 160, 1000
    gen = torch.Generator(device="cuda").manual_seed(1500 + k * 10 + int(has_pre) + 2 * int(has_comp) + 4 * int(has_gate))

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    x = rand(k, hc, n)
    fn = rand(24, n * hc) * 0.01
    if k == 4:
        fn = fn.bfloat16()
    base, scale, attn_norm = rand(24), rand(3), rand(n)
    previous = rand(k, hc) if has_pre else None
    wq = (rand(rank, n) * 0.05).bfloat16()
    wk = (rand(head, n) * 0.05).bfloat16()
    wc = (rand(head, n) * 0.05).bfloat16() if has_comp else None
    wg = (rand(head, n) * 0.05).bfloat16() if has_gate else None
    qaw, kvw = rand(rank), rand(head)
    freqs_np, mscale = make_rope_freqs(rot, yarn=has_comp)
    freqs = torch.from_numpy(freqs_np).to("cuda")
    fk = FastKernels(device="cuda", max_k=4)

    i, i64, f = ct.c_int, ct.c_int64, ct.c_float
    eps, hc_eps = f(1e-20), f(1e-6)
    mf = i(fn.dtype == torch.float32)

    def run(fused):
        dots = torch.full((k, 24, splits), float("nan"), device="cuda")
        squares = torch.full((k, splits), float("nan"), device="cuda", dtype=torch.float64)
        pre = torch.full((k, hc), float("nan"), device="cuda")
        post = torch.full((k, hc), float("nan"), device="cuda")
        comb = torch.full((k, hc * hc), float("nan"), device="cuda")
        xa = torch.zeros((k, n), device="cuda", dtype=torch.bfloat16)
        qa = torch.full((k, rank), float("nan"), device="cuda")
        kv = torch.full((k, head), float("nan"), device="cuda")
        ckv = torch.full((k, head), float("nan"), device="cuda") if has_comp else None
        gate = torch.full((k, head), float("nan"), device="cuda") if has_gate else None
        qr_bf = torch.zeros((k, rank), device="cuda", dtype=torch.bfloat16)
        qr_q = torch.zeros((k, rank), device="cuda", dtype=torch.int8)
        qr_u = torch.full((k, rank // 32), float("nan"), device="cuda")
        qr_s = torch.zeros((k, rank // 32), device="cuda", dtype=torch.int32)
        raw_keys = torch.zeros((ring_len, head), device="cuda", dtype=torch.float16)

        norm_args = (
            i(k), i(n), i(hc), i(previous is not None), _ptr(x), _ptr(previous),
            _ptr(attn_norm), eps, _ptr(xa), _ptr(None), _ptr(None),
        )
        qr_kv_args = (
            i(k), i(rank), i(head), i(rot), i64(pos0), i(ring_len),
            _ptr(qa), _ptr(qaw), _ptr(kv), _ptr(kvw), _ptr(freqs), f(mscale), eps,
            _ptr(qr_bf), _ptr(None), _ptr(qr_q), _ptr(qr_u), _ptr(qr_s), _ptr(raw_keys), _ptr(None),
        )
        if fused:
            gpu.launch("hc_pre_norm_fm", (k, 1, 1), (512, 1, 1), *norm_args)
            blocks = (rank + head + (head if has_comp else 0) + (head if has_gate else 0) + 4) // 5
            gpu.launch(
                "attn_dots_fm", (blocks + k * 192, 1, 1), (160, 1, 1),
                i(k), i(blocks), mf, _ptr(x), _ptr(fn), _ptr(dots), _ptr(squares), _ptr(xa),
                _ptr(wq), _ptr(wk), _ptr(wc), _ptr(wg), _ptr(qa), _ptr(kv), _ptr(ckv), _ptr(gate),
            )
            gpu.launch(
                "attn_norm_finish_fm", (3, k, 1), (256, 1, 1), *qr_kv_args,
                _ptr(base), _ptr(scale), hc_eps, i(20), _ptr(dots), _ptr(squares),
                _ptr(pre), _ptr(post), _ptr(comb),
            )
        else:
            done = torch.zeros(k, device="cuda", dtype=torch.int32)
            gpu.launch(
                "hc_mix_any_fm", (splits, 6, k), (160, 1, 1),
                i(k), i(n * hc), i(splits), mf, _ptr(x), _ptr(fn), _ptr(base), _ptr(scale),
                eps, hc_eps, i(20), _ptr(dots), _ptr(squares), _ptr(done),
                _ptr(pre), _ptr(post), _ptr(comb), _ptr(None),
            )
            gpu.launch("hc_pre_norm_fm", (k, 1, 1), (512, 1, 1), *norm_args)
            fk.gemv_bf16_pair(wq, wk, xa, qa, kv)
            if has_comp and has_gate:
                assert wc is not None and wg is not None and ckv is not None and gate is not None
                fk.gemv_bf16_pair(wc, wg, xa, ckv, gate)
            elif has_comp:
                assert wc is not None and ckv is not None
                fk.gemv_bf16(wc, xa, out_f32=ckv)
            gpu.launch("qr_kv_norm_rope_fm", (2, k, 1), (256, 1, 1), *qr_kv_args)

        out = [xa, pre, post, comb, qa, kv, qr_bf, qr_q, qr_u, qr_s, raw_keys]
        if ckv is not None:
            out.append(ckv)
        if gate is not None:
            out.append(gate)
        return out

    for expected, actual in zip(run(False), run(True)):
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

