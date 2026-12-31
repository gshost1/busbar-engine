"""Mode B parity. The reference below is numpy written from the format's definition; it shares no code
with cold_expert.c or mode_b_bench.py."""
import ctypes
import ctypes.util

import numpy as np
import pytest
import torch

from blood.colab import mode_b_bench as mb

N, FF = 128, 64
torch.set_num_threads(1)     # more only spin, on matrices this small
fmaf = ctypes.CDLL(ctypes.util.find_library("m")).fmaf
fmaf.restype, fmaf.argtypes = ctypes.c_float, [ctypes.c_float]*3
fma = np.frompyfunc(fmaf, 3, 1)
F = np.float32


# ---- reference ----

def ref_matrix(data, rows, cols):
    """Whole weights [rows,cols] and scales [rows,cols/32] of an r3 matrix."""
    nb = cols//32
    data = data.reshape(rows//16, 208*nb)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    k, j, v = c//32, c % 32, c % 32//4
    at = 192*k + 4*(r % 16) + j % 4
    low = data[r//16, at + v//4*64] >> (2*(v % 4)) & 3
    sign = data[r//16, at + 128] >> v & 1
    whole = np.array([1, 4, 7, 12])[low]*(1 - 2*sign.astype(np.int64))
    b = data[:, 192*nb:].reshape(rows//16, nb, 16).transpose(0, 2, 1).reshape(rows, nb).astype(np.int64)
    scale = (1 + (b % 8)/8)*2.0**(b//8 - 31)
    return whole, scale.astype(F)


def ref_quant(x):
    v = x.reshape(-1, 32)
    top = np.abs(v).max(1)
    up = np.where(top < F(1e-30), F(0), F(127)/np.where(top == 0, F(1), top))
    return np.rint(v*up[:, None]).astype(np.int64), top*F(F(1)/F(127))


def ref_ints(whole, q):
    rows, cols = whole.shape
    return (whole.reshape(rows, cols//32, 32)*q[None]).sum(2)


def ref_dot(matrix, x, steps=None):
    whole, scale = matrix
    q, unit = ref_quant(x)
    a = ref_ints(whole, q)
    acc = np.zeros(len(whole), F)
    for k in range(a.shape[1]):
        acc = fma(a[:, k].astype(F)*unit[k], scale[:, k], acc).astype(F)
        if steps is not None:
            steps.append(acc)
    return acc


def ref_activate(g, u, weight):
    a, b = np.minimum(g, F(10)), np.clip(u, F(-10), F(10))
    x = np.where(a < F(-80), F(80), -a)
    k = np.rint(x*F(1.4426950408889634))
    r = (x - k*F(0.693359375)) + k*F(2.12194440e-4)
    p = np.full_like(r, F(1)/F(720))
    for c in (120, 24, 6, 2, 1, 1):
        p = p*r + F(1)/F(c)
    e = np.ldexp(p, k.astype(int)).astype(F)
    return a/(F(1) + e)*b*F(weight)


def ref_expert(data, x, weight, n=N, ff=FF):
    a, b = mb.r3_size(ff, n), mb.r3_size(ff, n) + mb.r3_size(n, ff)
    gate, down, up = ref_matrix(data[:a], ff, n), ref_matrix(data[a:b], n, ff), ref_matrix(data[b:], ff, n)
    return ref_dot(down, ref_activate(ref_dot(gate, x), ref_dot(up, x), weight))


# ---- fixtures ----

@pytest.fixture(scope="session", autouse=True)
def cold():
    return mb.Cold(threads=1)


def random_experts(count, seed=0, n=N, ff=FF):
    """Any byte is a valid code, and any scale byte is legal: this one covers them widely."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, (count, mb.expert_size(n, ff)), np.uint8)
    at = 0
    for rows, cols in ((ff, n), (n, ff), (ff, n)):
        nb = cols//32
        for _ in range(rows//16):
            data[:, at + 192*nb:at + 208*nb] = rng.integers(150, 200, (count, 16*nb))
            at += 208*nb
    return data


def activations(k, seed=1, n=N):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((k, n)).astype(F)*np.exp(rng.uniform(-8, 4, (k, n))).astype(F)
    x[:, :32] = 0           # a block of zeros
    x[-1, 32:64] = 1e-33    # and one below the smallest step
    return torch.from_numpy(x).bfloat16()


def bits(x):
    return np.asarray(x, F).view(np.uint32)


# ---- the C kernel ----

@pytest.mark.parametrize("isa", [0, 1, 2])
@pytest.mark.parametrize("threads", [1, 3])
def test_cold_matches_reference(isa, threads):
    if not mb.Cold.lib.cold_supports(isa):
        pytest.skip(f"no {mb.ISA[isa]} here")
    if threads > len(mb.cores(mb.Cold.home)):
        pytest.skip("too few cores")
    c = mb.Cold(threads=threads, isa=isa)
    assert c.isa == isa
    data = random_experts(3)
    memory = mb.host_bytes(data.size).reshape(data.shape)
    memory.copy_(torch.from_numpy(data))
    k = 17                  # calls of 8, 8 and 1 vectors, and of 2 and 4 below
    x = activations(k)
    users = [[(t, 0.1 + 0.05*t) for t in range(k)], [(2, 0.7)], [(t, 0.3) for t in (0, 3, 4, 9, 11, 16)]]
    out = torch.zeros(sum(map(len, users)), N)
    c.run([(memory[i].data_ptr(), users[i]) for i in range(3)], x, out, N, FF)
    row = 0
    for i in range(3):
        for t, w in users[i]:
            want = ref_expert(data[i], x[t].float().numpy(), w)
            assert np.array_equal(bits(out[row].numpy()), bits(want)), (i, t)
            row += 1
    assert out.abs().max() > 0


def test_production_size_expert():
    """n=5120, ff=2304 on every path of this CPU. The reference goes strip by strip to save memory."""
    n, ff = 5120, 2304
    size = mb.expert_size(n, ff)
    assert size == 14376960
    memory = mb.host_bytes(size)
    mb.Cold(threads=1).fill(memory.data_ptr(), [12345], n, ff)
    x, weight = torch.randn((1, n), generator=torch.Generator().manual_seed(3)).bfloat16(), 0.27
    at = 0

    def product(rows, cols, v):
        nonlocal at
        out = []
        for _ in range(rows//16):
            out.append(ref_dot(ref_matrix(memory.numpy()[at:at + cols//32*208], 16, cols), v))
            at += cols//32*208
        return np.concatenate(out)
    v = x[0].float().numpy()
    gate = product(ff, n, v)
    at += mb.r3_size(n, ff)
    up = product(ff, n, v)
    assert at == size
    at = mb.r3_size(ff, n)
    want = product(n, ff, ref_activate(gate, up, weight))
    assert 1e-3 < np.abs(want).max() < 1e3
    for isa in range(3):
        if mb.Cold.lib.cold_supports(isa):
            out = torch.zeros((1, n))
            mb.Cold(threads=1, isa=isa).run([(memory.data_ptr(), [(0, weight)])], x, out, n, ff)
            assert np.array_equal(bits(out[0].numpy()), bits(want)), mb.ISA[isa]


def test_cold_refuses():
    lib = mb.Cold.lib
    assert lib.cold_init(1, None, 3) == -1
    missing = [i for i in (1, 2) if not lib.cold_supports(i)]
    for i in missing:
        with pytest.raises(RuntimeError, match="lacks"):
            mb.Cold(threads=1, isa=i)
    c = mb.Cold(threads=1)
    data = mb.host_bytes(mb.expert_size(N, FF))
    x = torch.full((1, N), float("inf"), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="finite"):
        c.run([(data.data_ptr(), [(0, 1.0)])], x, torch.zeros(1, N), N, FF)
    with pytest.raises(RuntimeError, match="index"):
        c.run([(data.data_ptr(), [(1, 1.0)])], x, torch.zeros(1, N), N, FF)


def test_fill_is_a_function_of_the_id(cold):
    size = mb.expert_size(N, FF)
    a, b = mb.host_bytes(3*size), mb.host_bytes(size)
    cold.fill(a.data_ptr(), [5, 9, 7], N, FF)
    cold.fill(b.data_ptr(), [9], N, FF)
    assert torch.equal(a[size:2*size], b) and not torch.equal(a[:size], b)


# ---- the device kernels, on the CPU ----

def test_fma32_rounds_once():
    rng = np.random.default_rng(3)
    a = (rng.integers(-48768, 48769, 200000).astype(F)*rng.random(200000).astype(F))
    b = (rng.integers(8, 16, 200000)*2.0**rng.integers(-34, 0, 200000)).astype(F)
    c = (rng.standard_normal(200000)*2.0**rng.integers(-80, 20, 200000)).astype(F)
    # Ties of a*b that only a tiny c decides, which plain float64 gets wrong.
    a[:4], b[:4], c[:4] = F(1 + 2**-23), F(1.5), [2**-80, -2**-80, 2**-60, 0]
    got = mb.fma32(*map(torch.from_numpy, (a, b, c))).numpy()
    assert np.array_equal(bits(got), bits(fma(a, b, c)))
    plain = (a.astype(np.float64)*b + c).astype(F)
    assert not np.array_equal(bits(plain), bits(got))


def uses_of(k):
    return [(0, t, 0.2 + 0.1*t) for t in range(k)] + [(1, k - 1, 0.9), (3, 0, 0.4)]


def run_hot(impl, data, uses, x, device="cpu"):
    out = torch.full((len(uses) + 1, N), 7.0, device=device)
    most = len(uses)
    plan = torch.tensor([u[0] for u in uses] + [u[1] for u in uses]
                        + np.array([u[2] for u in uses], F).view(np.int32).tolist(), dtype=torch.int32, device=device)
    impl.run(torch.from_numpy(data).to(device), uses, plan, x.to(device).float(), out)
    assert (out[-1] == 7).all()
    return out[:most].cpu().numpy()


@pytest.fixture(scope="session")
def host_launch():
    return mb.HostLaunch()


@pytest.mark.parametrize("which", ["torch", "kernel"])
def test_hot_matches_reference(which, host_launch):
    data, k = random_experts(4, seed=5), 5
    x, uses = activations(k, seed=6), uses_of(k)
    impl = mb.HotTorch(N, FF) if which == "torch" else mb.HotKernel(N, FF, len(uses), "cpu", host_launch)
    got = run_hot(impl, data, uses, x)
    for i, (row, t, w) in enumerate(uses):
        assert np.array_equal(bits(got[i]), bits(ref_expert(data[row], x[t].float().numpy(), w))), i


def check_stage(device, launch=None):
    """Every matrix alone: whole sums equal, and the one-kernel sum within its bound."""
    worst = 0
    for seed in range(4):
        data = random_experts(1, seed=20 + seed)[0]
        x = activations(1, seed=30 + seed)[0].float()
        m = torch.from_numpy(data[:mb.r3_size(FF, N)].copy()).to(device)
        whole, _ = matrix = mb.decode(m, FF, N)
        q, unit = mb.quantize(x[None].to(device))
        ref = ref_matrix(m.cpu().numpy(), FF, N)
        want = ref_ints(ref[0], ref_quant(x.numpy())[0])
        assert np.array_equal(mb.block_sums(whole, q[0]).T.cpu().numpy(), want)
        if launch:
            out = torch.zeros((FF, N//32), dtype=torch.int32, device=device)
            qi = q[0].to(torch.int8)
            launch("sums", out.numel(), mb.HotKernel.p(m), ctypes.c_int(N//32), mb.HotKernel.p(qi), mb.HotKernel.p(out))
            assert np.array_equal(out.cpu().numpy(), want)
        y = ref_dot(ref, x.numpy())
        assert np.array_equal(bits(mb.dot(matrix, q[0], unit[0], True).cpu().numpy()), bits(y))
        miss = np.abs(mb.dot(matrix, q[0], unit[0], False).cpu().double().numpy() - y.astype(np.float64))
        bound = mb.sum_bound(matrix, q[0], unit[0]).cpu().numpy()
        assert (miss <= bound).all()
        assert (bound < 1e-5*np.abs(ref[0]).max()*np.abs(x.numpy()).max()*ref[1].max()*N).all()
        worst = max(worst, (miss/bound).max())
    return worst


def test_stage_ints_and_bound(host_launch):
    assert 0 < check_stage("cpu", host_launch) <= 1


def test_kernel_compiles_for_cuda():
    try:
        mb.nvrtc_library()
    except RuntimeError:
        pytest.skip("no libnvrtc")
    ptx = mb.compile_ptx().decode()
    assert "dp4a" in ptx and all(f".entry {name}(" in ptx for name in mb.ENTRIES)
    row = ptx[ptx.index(".entry gate_up("):ptx.index(".entry down(")]
    assert "div.rn.f32" in row and "fma.rn.f32" in row and ".ftz" not in ptx


# ---- the sampler ----

def test_routing_has_the_measured_coverage():
    order, counts = mb.load_rank()
    known = (64, 96, 110, 128, 142)
    for cover, want in (("heldout", (0.564, 0.675, 0.715, 0.758, 0.789)), ("insample", (0.664, 0.776, 0.814, 0.855, 0.881))):
        p = mb.inclusion(order, counts, cover)
        assert p.min() >= 0 and p.max() <= 1 + 1e-9 and np.allclose(p.sum(1), mb.TOP)
        ids = mb.sample(p, order, 40, 2, 1)
        assert all(len(set(v)) == mb.TOP for v in ids.reshape(-1, mb.TOP))
        for h, w in zip(known, want):
            assert abs(p[:, :h].sum()/p.sum() - w) < 2e-3
            hot = [np.isin(ids[:, l], order[l][:h]).mean() for l in range(40)]
            assert abs(np.mean(hot) - w) < 0.015


@pytest.mark.parametrize("h", [95, 105, 122, 133])
def test_coverage_between_the_measured_H(h):
    """The H of the plans for G4 and H100. The sampler and canary's projection agree there."""
    from blood.colab import canary
    order, counts = mb.load_rank()
    p = mb.inclusion(order, counts, "heldout")
    share = p[:, :h].sum()/p.sum()
    below, above = max(k for k, _ in canary.HELD if k <= h), min(k for k, _ in canary.HELD if k > h)
    assert dict(canary.HELD)[below] < share < dict(canary.HELD)[above]
    assert abs(share - canary.coverage(h)[0]) < 3e-3


# ---- whole layers ----

LAYERS = 4


def reference_run(layout, cold, ids, k):
    """One thread, one device, no hot or cold: numpy experts added in ascending number. The dense half
    is the engine's own code, which no H touches."""
    e = mb.Engine(layout, cold, mb.CpuDevice(1), None, k)
    e.reset(k)
    with torch.inference_mode():
        for step in ids:
            for l in range(LAYERS):
                e.dense(l, step[l])
                e.shared_expert(l)
                y = np.zeros((k, N), F)
                for t in range(k):
                    for x in sorted(step[l][t].tolist()):
                        side, row = layout.slot(l, x)
                        w = e.w[t][step[l][t].tolist().index(x)].item()
                        y[t] = y[t] + ref_expert(getattr(layout, side)[l][row].cpu().numpy(), e.x[t].float().numpy(), w)
                y = torch.from_numpy(y + e.shared.numpy())
                e.streams = e.spread(y.bfloat16().float(), e.streams, e.post, e.comb)
            e.pos += k
    return e.streams.numpy().copy()


@pytest.fixture(scope="session")
def routing():
    order, counts = mb.load_rank()
    return order, mb.inclusion(order, counts, "heldout")[:LAYERS]


def tiny_layout(cold, order, h, full, device="cpu"):
    return mb.Synthetic(cold, order, h, N, FF, LAYERS, device=device, distinct=50, full=full, shapes=mb.TINY)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("k", [1, 3])
def test_every_split_is_the_reference(k, full, routing, host_launch):
    cold = mb.Cold(threads=1)
    order, p = routing
    ids = torch.from_numpy(mb.sample(p, order, 2, k, 9))
    want = reference_run(tiny_layout(cold, order, 110, full), cold, ids, k)
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    dev = mb.CpuDevice(1)
    for h in (0, 1, 110, 142, 383, 384):
        layout = tiny_layout(cold, order, h, full)
        for hot in (mb.HotTorch(N, FF), mb.HotKernel(N, FF, mb.TOP*k, "cpu", host_launch)):
            for serial in (False, True):
                e = mb.Engine(layout, cold, dev, hot, k)
                e.reset(k)
                stats = dict.fromkeys(("hot", "cold", "cold_bytes", "down_bytes", "up_bytes"), 0)
                for step in ids:
                    e.step(step, stats, serial)
                dev.finish()
                assert np.array_equal(bits(e.streams.numpy()), bits(want)), (h, hot.name, serial)
                assert stats["hot"] + stats["cold"] == 2*LAYERS*k*mb.TOP
                assert (stats["cold"] == 0) == (h == 384) or 0 < h < 384
    dev.close()


def test_both_sides_run_at_once(routing, host_launch):
    """The graph allows it: a hot launch that waits for the cold call to begin still ends."""
    import threading
    cold = mb.Cold(threads=1)
    order, p = routing
    dev = mb.CpuDevice(1)
    layout = tiny_layout(cold, order, 110, False)
    e = mb.Engine(layout, cold, dev, mb.HotKernel(N, FF, 6*mb.TOP, "cpu", host_launch), 6)
    e.reset(6)
    started, met, run_cold, run_hot_ = threading.Event(), [], cold.run, e.hot_experts

    def cold_run(*a):
        started.set()
        out = run_cold(*a)
        return out

    def hot_run(l, uses):
        met.append(started.wait(20))
        started.clear()
        run_hot_(l, uses)
    cold.run, e.hot_experts = cold_run, hot_run
    e.step(torch.from_numpy(mb.sample(p, order, 1, 6, 2))[0])
    dev.finish()
    assert met == [True]*LAYERS
    dev.close()


# ---- a GPU ----

@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cuda_smoke(routing):
    cold = mb.Cold(threads=1)
    order, p = routing
    launch = mb.GpuLaunch()
    assert check_stage("cuda", launch) <= 1
    one = mb.host_bytes(mb.expert_size(N, FF))
    cold.fill(one.data_ptr(), [3], N, FF)
    seen = mb.verify(one, N, FF, cold, "cuda", launch)
    assert seen["ok"], seen
    dev = mb.CudaDevice(1)
    ids = torch.from_numpy(mb.sample(p, order, 2, 2, 9)).to("cuda")
    ends = []
    for h in (0, 110, 384):
        e = mb.Engine(tiny_layout(cold, order, h, False, "cuda"), cold, dev, mb.HotKernel(N, FF, 2*mb.TOP, "cuda", launch), 2)
        e.reset(2)
        for step in ids:
            e.step(step)
        dev.finish()
        ends.append(e.streams.cpu())
    assert all(torch.isfinite(v).all() for v in ends)
    # Bits may differ between the two processors; the size of a difference may not.
    assert all((v - ends[0]).abs().max() <= 1e-2*ends[0].abs().max() for v in ends)


def test_verify_rejects_zeroed_gate_up(cold, host_launch):
    one = mb.host_bytes(mb.expert_size(N, FF))
    cold.fill(one.data_ptr(), [3], N, FF)

    def broken(name, count, *args):
        if name == "gate_up":
            ctypes.memset(args[-1], 0, 4*count)
        else:
            host_launch(name, count, *args)

    assert mb.verify(one, N, FF, cold, "cpu", host_launch)["ok"]
    result = mb.verify(one, N, FF, cold, "cpu", broken)
    assert not result["kernel_bits_equal"] and not result["ok"]
