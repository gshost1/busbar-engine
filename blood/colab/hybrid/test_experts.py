"""Exercise the actual queue, CPU copy/compute streams and host-compiled CUDA source."""
import ctypes as ct
import hashlib
import threading
import time

import pytest
import torch

from blood.colab.hybrid.experts import Moe, kernel, mb, check


def layout(cold, h):
    return mb.Synthetic(cold, [list(reversed(range(12)))], h, 128, 64, 1, 12,
                        distinct=12, shapes=mb.TINY)


def inputs(k):
    g = torch.Generator().manual_seed(1234)
    return (torch.randn(k, 128, generator=g).bfloat16(),
            torch.tensor([[9, 3, 11, 0, 7, 5]]).repeat(k, 1),
            torch.rand(k, 6, generator=g))


def routed(cold, weights, x, ids, w):
    # Each use individually, then a sum in ascending id order. The CPU
    # arithmetic itself has an independent numpy reference in test_mode_b.
    z = torch.empty(len(x) * 6, 128)
    groups = [(weights.pool[0][weights.content(0, int(ids[t, i]))].data_ptr(), [(t, float(w[t, i]))])
              for t in range(len(x)) for i in ids[t].argsort(stable=True)]
    cold.run(groups, x, z, 128, 64)
    total = torch.zeros_like(x, dtype=torch.float32)
    for a in z.view(len(x), 6, 128).unbind(1):
        total += a
    return total


def reference(cold, weights, x, ids, w):
    total = routed(cold, weights, x, ids, w)
    gate, up, down = [weights.dense[f"blk.0.ffn_{name}_shexp.weight"][2] for name in ("gate", "up", "down")]
    g = (x @ gate.T).float().clamp(max=10)
    u = (x @ up.T).float().clamp(-10, 10)
    return total + ((torch.nn.functional.silu(g) * u).bfloat16() @ down.T).float()


@pytest.mark.parametrize("threads", [1, 4, 8])
def test_splits(threads):
    if threads > len(mb.cores(getattr(mb.Cold, "home", mb.allowed_cpus()))):
        pytest.skip("too few cores")
    c = mb.Cold(threads)
    try:
        weights = layout(c, 0)
        cases = [inputs(k) for k in range(1, 10)]
        cases[-2][1][1, 0] = 3  # duplicate id with a different route weight
        expected = [reference(c, weights, *case) for case in cases]
        for h in (0, 5, 12):
            with Moe(layout(c, h), c, trace=True) as moe:
                for args, want in zip(cases, expected):
                    moe.begin(0, *args)
                    got = moe.end()
                    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
                assert moe.stats[-1][0] + moe.sent[-1] == {0: 6, 5: 3, 12: 0}[h]
    finally:
        c.release()


def outputs(moe, cases):
    out = []
    for args in cases:
        moe.begin(0, *[a.to(moe.device) for a in args])
        out.append(moe.end().clone())
    moe.synchronize()
    return torch.cat(out).cpu().view(torch.int32)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_overflow(device, fast):
    """Any number of cold experts may be computed on the device's side, by either set of kernels."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    fast = pytest.importorskip("blood.colab.hybrid.fast").FastKernels(device) if fast else None
    c = mb.Cold(2)
    try:
        cases = [inputs(k) for k in range(1, 10)]
        cases += [(x, (ids + torch.arange(len(x))[:, None] * 5) % 12, w) for x, ids, w in cases]  # 12 experts, uneven uses
        cases[4][1][1, 0] = 3
        want = None
        for h in (0, 5, 11, 12):
            weights = mb.Synthetic(c, [list(reversed(range(12)))], h, 128, 64, 1, 12, distinct=12, device=device, shapes=mb.TINY)
            for most in (0, 1, 3, 16):
                with Moe(weights, c, trace=True, overflow=most, overflow_from=1, copy_ns=0, fast=fast) as moe:
                    got = outputs(moe, cases)
                    want = got if want is None else want
                    assert torch.equal(got, want)
                    assert moe.fallback is None
                    unique = [r[0] + sent for r, sent in zip(moe.stats, moe.sent)]
                    assert moe.sent == [min(u, most) for u in unique] and max(unique) == 12 - h
        weights = layout(c, 0)
        if device == "cpu":     # the arithmetic itself
            assert torch.equal(want, torch.cat([reference(c, weights, *a) for a in cases]).view(torch.int32))
    finally:
        c.release()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fast_shared(device):
    """Near torch's shared expert, and the same for every split."""
    fast = pytest.importorskip("blood.colab.hybrid.fast").FastKernels
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c = mb.Cold(2)
    try:
        got, cases = [], [inputs(k) for k in range(1, 10)]
        for h, args in ((5, {}), (5, dict(fast_shared=True)), (0, dict(fast_shared=True))):
            weights = mb.Synthetic(c, [list(reversed(range(12)))], h, 128, 64, 1, 12, distinct=12, device=device, shapes=mb.TINY)
            with Moe(weights, c, overflow=3, overflow_from=1, copy_ns=0, fast=fast(device), **args) as moe:
                got.append(outputs(moe, cases))
        assert torch.equal(got[1], got[2])
        a, b = got[0].view(torch.float32), got[1].view(torch.float32)
        assert (a - b).norm() < .02 * a.norm()
    finally:
        c.release()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_overflow_behind_a_long_queue():
    """The device stands still while the launches run ahead, among many of the engine's own. This does not
    provoke the hang that bounds ahead (see Moe): that took production sizes."""
    c = mb.Cold(2)
    try:
        case = [a.cuda() for a in inputs(9)]
        weights = mb.Synthetic(c, [list(reversed(range(12)))], 5, 128, 64, 1, 12, distinct=12, device="cuda", shapes=mb.TINY)
        with Moe(weights, c, overflow=3, copy_ns=0, timeout=4.) as moe:
            want = outputs(moe, [case])
            gate = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            word = ct.c_uint64()
            mb.GpuLaunch.check(moe.driver.cuMemHostGetDevicePointer_v2(ct.byref(word), ct.c_void_p(gate.data_ptr()), 0))
            mb.GpuLaunch.check(moe.signals.wait(moe.stream, word, 1, 1))
            release = threading.Timer(1, lambda: ct.c_int.from_address(gate.data_ptr()).__setattr__("value", 1))
            release.start()
            other = torch.zeros(1, device="cuda")
            got = []
            for _ in range(60):
                for _ in range(80):     # the engine's own launches
                    other.add_(1)
                moe.begin(0, *case)
                got.append(moe.end())
            moe.synchronize()
            release.join()
            assert all(torch.equal(a.cpu().view(torch.int32), want) for a in got)
    finally:
        c.release()


def test_overflow_balance():
    """A slow way over PCIe is left alone, and few tokens too if asked."""
    c = mb.Cold(1)
    try:
        for args in (dict(copy_ns=10**9), dict(copy_ns=0, overflow_from=3)):
            with Moe(layout(c, 0), c, trace=True, overflow=4, **args) as moe:
                outputs(moe, [inputs(2)])
                assert moe.sent == [0]
    finally:
        c.release()


def test_cold_ns_resists_preemption_spikes():
    """A preempted layer (12 ms spike) must not inflate team->cold_ns and trigger excess PCIe overflow."""
    import ctypes
    c = mb.Cold(1)
    try:
        c.lib.moe_cold_ns_observe.argtypes = [ctypes.c_void_p, ctypes.c_double]
        c.lib.moe_cold_ns_observe.restype = ctypes.c_double
        c.lib.moe_cold_ns_get.argtypes = [ctypes.c_void_p]
        c.lib.moe_cold_ns_get.restype = ctypes.c_double
        with Moe(layout(c, 0), c, trace=True, overflow=5, overflow_from=1, copy_ns=500_000) as moe:
            t = moe.team
            # Even if the very first layer is a 12 ms preemption spike, prior resists it.
            assert c.lib.moe_cold_ns_observe(t, 12_000_000.0) == pytest.approx(100_000.0)
            # Normal 70 us layers converge cleanly.
            for _ in range(15):
                c.lib.moe_cold_ns_observe(t, 70_000.0)
            assert c.lib.moe_cold_ns_get(t) == pytest.approx(70_000.0)
            # Five consecutive 12 ms preemption spikes must not poison cold_ns or trigger PCIe overflow.
            for _ in range(5):
                c.lib.moe_cold_ns_observe(t, 12_000_000.0)
            assert c.lib.moe_cold_ns_get(t) == pytest.approx(70_000.0)
            outputs(moe, [inputs(1)])
            assert moe.sent == [0]
            # Non-positive / NaN samples are ignored.
            assert c.lib.moe_cold_ns_observe(t, -1.0) == pytest.approx(70_000.0)
            assert c.lib.moe_cold_ns_observe(t, float("nan")) == pytest.approx(70_000.0)
            # Genuine steady shift to 300 us converges within 8 samples.
            for _ in range(8):
                c.lib.moe_cold_ns_observe(t, 300_000.0)
            assert c.lib.moe_cold_ns_get(t) == pytest.approx(300_000.0)
    finally:
        c.release()


@pytest.mark.parametrize("bad", ["negative", "large", "weight", "input", "shared"])
def test_error(bad):
    c = mb.Cold(1)
    try:
        with Moe(layout(c, 6), c) as moe:
            x, ids, w = inputs(1)
            if bad == "negative":
                ids[0, 0] = -1
            elif bad == "large":
                ids[0, 1] = 2**32
            elif bad == "weight":
                w[0, 0] = torch.inf
            elif bad == "input":
                x[0, 0] = torch.nan
            else:
                moe.shared[0][0].fill_(torch.nan)
            with pytest.raises(IndexError if bad in ("negative", "large") else RuntimeError):
                moe.begin(0, x, ids, w)
                moe.end()
    finally:
        c.release()


def test_missing_input_releases_both_waits():
    c = mb.Cold(1)
    try:
        with Moe(layout(c, 6), c, timeout=.1) as moe:
            slot = moe.slots[0]
            slot.job.k = 1
            start = time.monotonic()
            check(c.lib.moe_submit(moe.team, ct.byref(slot.job)))
            with pytest.raises(TimeoutError):
                check(c.lib.moe_wait(moe.team, ct.byref(slot.job), 32))
            assert time.monotonic() - start < 2
            assert slot.flags[16] == slot.flags[32] == 1
    finally:
        c.release()


def test_masked_ptx():
    try:
        mb.nvrtc_library()
    except RuntimeError:
        pytest.skip("no NVRTC")
    assert b"dp4a" in kernel().compile_ptx()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pair4_shared(device):
    """Compare prepared launches to a direct wide call plus the individual CPU expert uses."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from blood.colab.hybrid.fast import FastKernels, SharedExpertFast
    cold = mb.Cold(2)
    try:
        fk = FastKernels(device)
        cases = [inputs(k) for k in (1, 4, 9)]
        expected = []
        for h in range(13):
            weights = mb.Synthetic(cold, [list(reversed(range(12)))], h, 128, 64, 1, 12,
                                   distinct=12, device=device, shapes=mb.TINY)
            for part in ("gate", "up", "down"):
                key = f"blk.0.ffn_{part}_shexp.weight"
                _, shape, t = weights.dense[key]
                weights.dense[key] = "PAIR4", shape, fk.pack_dense(t, "pair4")
            if h == 0:
                for opts in ({}, dict(fast=fk)):
                    with pytest.raises(ValueError, match="PAIR4"):
                        Moe(weights, cold, **opts)
                s = SharedExpertFast(weights, "pair4", fk)
                for x, ids, w in cases:
                    inp = x.to(device)
                    out = torch.empty_like(inp, dtype=torch.float32)
                    fk.quantize_vec(inp, s.qx, s.qu, s.qs)
                    fk.shared_expert(*s.weights[0], inp, out, s.hid_bf16, s.qx, s.qu, s.qs,
                                     s.hq, s.hu, s.hs, s.hid_f32)
                    expected.append((routed(cold, weights, x, ids, w) + out.cpu()).view(torch.int32))
            with Moe(weights, cold, fast=fk, fast_shared=True, overflow=3, overflow_from=1, copy_ns=0) as moe:
                got = outputs(moe, cases * 2)
                assert torch.equal(got, torch.cat(expected * 2)), h
                assert all(len(shared) == 4 and sum(map(len, (shared, hot, over))) <= 11
                           for shared, hot, over in moe.ready.values())
        for want in expected:
            print(device, "PAIR4 K", len(want), "H=0..12", hashlib.sha256(want.numpy()).hexdigest())
    finally:
        cold.release()
