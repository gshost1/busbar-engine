import ctypes as ct
import json
import mmap
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from blood.colab.hybrid import hotset as hs
from blood.colab.hybrid.experts import Moe, mb

E, H, LAYERS, SPARES = 24, 9, 3, 3
# Copies behind each layer, behind the last one, or once the host has read the pass.
LAYER = dict(half_life=8, margin=0, fetch=1, back=6, burst=0)
STEP = dict(half_life=8, margin=0, fetch=0, back=0, burst=5, late=0)
READ = dict(STEP, late=1)


@pytest.fixture
def shm():
    with tempfile.TemporaryDirectory(dir="/dev/shm") as path:   # CUDA page-locks no file of a disk
        yield Path(path)


def full(cold, device="cpu"):
    rank = [np.random.default_rng(l).permutation(E).tolist() for l in range(LAYERS)]
    return mb.Synthetic(cold, rank, H, 128, 64, LAYERS, E, full=True, device=device, dense_layers=LAYERS, shapes=mb.TINY)


def batch(seed, k, device="cpu"):
    """A chat that uses eight of the experts, others every 40 seeds."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([(torch.randperm(8, generator=g)[:6] + seed//40*5) % E for _ in range(k)])
    return [a.to(device) for a in (torch.randn(k, 128, generator=g).bfloat16(), ids, torch.rand(k, 6, generator=g))]


def step(moe, seed, k=4):
    out = []
    for L in range(LAYERS):
        moe.begin(L, *batch(seed + L, k, moe.device))
        out.append(moe.end().clone())
    if moe.follow:
        moe.synchronize()
        moe.follow.read()
    return out


def bits(steps):
    return torch.stack([a for s in steps for a in s]).cpu().view(torch.int32)


def whole(weights, cold):
    """Every expert has its own bytes in the row where the layout says it is."""
    size = weights.meta["expert_bytes"]
    for L in range(LAYERS):
        want = torch.empty((E, size), dtype=torch.uint8)
        cold.fill(want.data_ptr(), [weights.content(L, e) for e in range(E)], 128, 64)
        rows = {weights.slot(L, e) for e in range(E)}
        assert rows == {("hot", i) for i in range(H)} | {("cold", i) for i in range(E - H)}
        for e in range(E):
            side, row = weights.slot(L, e)
            assert torch.equal(getattr(weights, side)[L][row].cpu(), want[e]), (L, e, side, row)


def sane(f):
    """Every expert has a row, no row has two, and as many are doubles as at the start."""
    v, r = f.state.table
    assert (np.maximum(v, r) >= 0).all()
    for a in (*v, *r):
        assert len(set(a[a >= 0])) == (a >= 0).sum()
    moving = f.state.c.layers*SPARES - ((v >= 0) & (r >= 0)).sum()
    assert moving == sum(f.state.rest[1])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("overflow_from", [1, 9])
@pytest.mark.parametrize("where", [LAYER, STEP, READ], ids=["layer", "step", "read"])
def test_following_keeps_every_bit(device, fast, overflow_from, where, shm):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if fast:
        from blood.colab.hybrid.fast import FastKernels
        fast = FastKernels(device)
    c = mb.Cold(2)
    try:
        weights = full(c, device)
        args = dict(overflow=4, overflow_from=overflow_from, copy_ns=0, fast=fast or None)
        with Moe(weights, c, **args) as moe:
            want = bits([a[:1] for a in step(moe, s, 1 + s % 4)] for s in range(120))
            all_of = bits(step(moe, 7, 9) for _ in range(3))
        f = hs.Follower(weights, spares=SPARES, path=shm/"hot", **where)
        with Moe(weights, c, follow=f, **args) as moe:
            assert moe.follow is f, moe.fallback
            got = bits([a[:1] for a in step(moe, s, 1 + s % 4)] for s in range(120))
            assert torch.equal(got, want)
            f._idle()
            sane(f)
            n = f.counts()
            assert n["uses"] == 6*LAYERS*sum(1 + s % 4 for s in range(120))
            assert n["fetched"] + n["sent"] > 20 and n["written"] > 20
            assert overflow_from > 1 or n["sent"]
            counts = np.zeros((LAYERS, E))
            counts[:, :H] = 1000
            f.replan(counts)
            sane(f)
            assert (f.state.vram[:, :H] >= 0).all()
            rate = f.state.rate.copy()
            with f.still():
                assert torch.equal(bits(step(moe, 7, 9) for _ in range(3)), all_of)
            assert (f.state.rate == rate).all()
            assert torch.equal(bits(step(moe, 7, 9) for _ in range(3)), all_of)
        whole(weights, c)
        assert not (shm/"hot"/"spare.bin").exists()
        # The next engine on the same rows, which only knows their first order.
        for L in range(LAYERS):
            hs._set(weights, L, list(range(E)))
        with pytest.raises(ValueError, match="recover"):
            Moe(weights, c, follow=hs.Follower(weights, spares=SPARES, path=shm/"hot"), **args)
        assert hs.recover(weights, shm/"hot")
        whole(weights, c)
        with Moe(weights, c, follow=hs.Follower(weights, spares=SPARES, path=shm/"hot"), **args) as moe:
            assert torch.equal(bits(step(moe, 7, 9) for _ in range(3)), all_of)
        whole(weights, c)
    finally:
        c.release()


@pytest.mark.parametrize("where", [LAYER, STEP, READ], ids=["layer", "step", "read"])
def test_the_chat_is_followed(where):
    c = mb.Cold(2)
    try:
        f = hs.Follower(full(c), spares=SPARES, **where)
        with Moe(f.layout, c, follow=f, overflow=4, copy_ns=0) as moe:
            for s in range(40):
                step(moe, 0)
            f._idle()
            before = f.counts()
            for s in range(10):
                step(moe, 0)
            f._idle()
            after = f.counts()
            used = [set(batch(L, 4)[1].flatten().tolist()) for L in range(LAYERS)]
            assert all((f.state.vram[L, list(u)] >= 0).all() for L, u in enumerate(used))
        assert after["hot_uses"] - before["hot_uses"] == after["uses"] - before["uses"] == 10*LAYERS*24
        assert after["cold"] == before["cold"]
    finally:
        c.release()


def test_a_burst_nobody_read_is_dropped():
    """The tables may change between a step and the next read, so that a burst owed before is stale."""
    c = mb.Cold(2)
    try:
        f = hs.Follower(full(c), spares=SPARES, **READ)
        with Moe(f.layout, c, follow=f, overflow=4, overflow_from=9, copy_ns=0) as moe:
            def unread():
                for L in range(LAYERS):
                    moe.begin(L, *batch(L, 4))
                    moe.end()

            def late():
                before = f.counts()
                f.read()
                f._idle()
                return {k for k, n in f.counts().items() if n != before[k]}
            unread()
            f.read()
            f._idle()
            assert f.counts()["fetched"]            # that much is worth it when it is read
            for rest in (f.reset, f.replan, f._idle):
                f.reset()
                unread()
                rest()
                assert not late(), rest
            f.reset()
            with f.still():
                unread()
            assert not late()
    finally:
        c.release()


def test_close_waits_for_the_copies_behind_a_layer():
    """The driver refuses a copy after the last job is done: close() says so, and does not fold tables whose copies never came."""
    c = mb.Cold(2)
    try:
        folded = []

        class Follower(hs.Follower):
            def start(self, moe):
                super().start(moe)

                @ct.CFUNCTYPE(ct.c_int, ct.c_uint64, ct.c_void_p, ct.c_size_t, ct.c_void_p)
                def refused(*_):
                    time.sleep(.3)
                    return 1
                self.kept = refused
                moe.over_c.copy = ct.cast(refused, ct.c_void_p)

            def close(self):
                folded.append(1)
        moe = Moe(full(c), c, overflow=4, overflow_from=9, copy_ns=0)
        moe.close()
        f = Follower(moe.layout, spares=SPARES, **STEP)
        moe = Moe(moe.layout, c, follow=f, overflow=4, overflow_from=9, copy_ns=0)
        for L in range(LAYERS):
            moe.begin(L, *batch(L, 4))
            moe.end()
        with pytest.raises(RuntimeError):
            moe.close()
        assert not folded and moe.team is None
    finally:
        c.release()


def test_the_copies_land_before_the_tables_are_read(monkeypatch):
    calls = []
    note = lambda name: lambda *_: calls.append(name) or 0
    f = hs.Follower.__new__(hs.Follower)
    f.moe = SimpleNamespace(cuda=True, side=SimpleNamespace(synchronize=note("in")), over_c=ct.c_int(), lib=SimpleNamespace(follow_round=note("reap")))
    f.back = SimpleNamespace(synchronize=note("out"))
    f.state, f.layout = SimpleNamespace(c=ct.c_int(), table=None), SimpleNamespace(meta=dict(expert_bytes=1))
    f.alias = f.path = f.spare = None
    monkeypatch.setattr(hs, "_fold", note("fold"))
    f.close()
    assert calls[:3] == ["in", "out", "reap"] and calls[-1] == "fold"


def test_shared_rows_only_move_in_the_tables():
    c = mb.Cold(1)
    try:
        weights = mb.Synthetic(c, [list(range(E))]*LAYERS, H, 128, 64, LAYERS, E, distinct=11, dense_layers=LAYERS, shapes=mb.TINY)
        with Moe(weights, c, overflow=0) as moe:
            want = bits(step(moe, s, 9) for s in range(60))
        f = hs.Follower(weights, spares=SPARES, **STEP)
        with Moe(weights, c, follow=f, overflow=4, copy_ns=0) as moe:
            assert torch.equal(bits(step(moe, s, 9) for s in range(60)), want)
            f._idle()
            sane(f)
            assert f.counts()["written"]
        assert f.layout.rank != [list(range(E))]*LAYERS
    finally:
        c.release()


def mapped(weights, path):
    """The rows of a layout in files, which outlive the engine as those of a holder do."""
    new = not path.exists()
    path.mkdir(exist_ok=True)
    for side in ("hot", "cold"):
        rows = getattr(weights, side)
        for L, a in enumerate(rows):
            with open(path/f"{side}{L}", "w+b" if new else "r+b") as file:
                file.truncate(a.numel())
                b = torch.frombuffer(mmap.mmap(file.fileno(), a.numel()), dtype=torch.uint8).reshape(a.shape)
            if new:
                b.copy_(a)
            rows[L] = b
    return weights


def engine(path, where):
    """Runs until it is killed."""
    path = Path(path)
    c = mb.Cold(2)
    weights = mapped(full(c), path/"rows")
    hs.recover(weights, path/"hot")
    with Moe(weights, c, follow=hs.Follower(weights, spares=SPARES, path=path/"hot", **where), overflow=4, copy_ns=0) as moe:
        print("ready", flush=True)
        for s in range(10**9):
            step(moe, s % 1000)


def test_kill(shm):
    c = mb.Cold(2)
    try:
        moved = 0
        for i in range(4):          # each engine starts from what the last one left
            code = f"from blood.colab.hybrid.test_hotset import engine; engine({json.dumps(str(shm))}, {[LAYER, STEP][i % 2]})"
            p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
            try:
                assert p.stdout.readline() == "ready\n"
                time.sleep(.15 + .037*i)
            finally:
                p.send_signal(signal.SIGKILL)
                p.wait()
            weights = mapped(full(c), shm/"rows")
            first = [list(r) for r in weights.rank]
            assert hs.recover(weights, shm/"hot")
            whole(weights, c)
            moved += first != weights.rank
        assert moved
    finally:
        c.release()


def test_left_open_at_exit(shm):
    """Nobody closed the Moe: its __del__ brings the rows home while the interpreter goes, when nothing can be imported."""
    code = f"""
import torch
from blood.colab.hybrid import test_hotset as t
from pathlib import Path
c = t.mb.Cold(2)
weights = t.mapped(t.full(c), Path({str(shm)!r})/"rows")
moe = t.Moe(weights, c, follow=t.hs.Follower(weights, spares=t.SPARES, path=Path({str(shm)!r})/"hot", **t.STEP), overflow=4, copy_ns=0)
for s in range(60):
    t.step(moe, s)
import sys
sys.kept = moe, weights, c      # beyond the modules
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "Error" not in p.stderr, p.stderr
    c = mb.Cold(2)
    try:
        weights = mapped(full(c), shm/"rows")
        hs.recover(weights, shm/"hot")
        whole(weights, c)
    finally:
        c.release()


def test_torn_rows(shm):
    """The rows that a kill in the middle of a copy leaves half written are filled again, or refused."""
    c = mb.Cold(2)
    try:
        weights = full(c)
        f = hs.Follower(weights, spares=SPARES, path=shm)
        moe = Moe(weights, c, follow=f, overflow=4)
        f._idle()
        v, r = f.state.table
        for L in range(LAYERS):
            coming, leaving = np.flatnonzero((v[L] >= 0) & (r[L] >= 0))[:2]
            weights.hot[L][int(v[L, coming])] = 0xaa
            v[L, coming] = -1                       # its row was given to another
            f.spare[L][int(r[L, leaving]) - (E - H)] = 0xaa
            r[L, leaving] = -1
        assert hs.recover(weights, shm)
        whole(weights, c)
        table = np.load(shm/"slots.npy")
        table[:, 0, 0] = -1
        np.save(shm/"slots.npy", table)
        with pytest.raises(ValueError, match="load"):
            hs.recover(weights, shm)
        f.close = lambda: None
        moe.close()
    finally:
        c.release()


def test_refusals():
    c = mb.Cold(1)
    try:
        weights = full(c)
        with pytest.raises(TypeError):
            Moe(weights, c, follow=hs.Follower(weights, speed=3))
        with pytest.raises(ValueError):
            Moe(weights, c, overflow=0, follow=hs.Follower(weights))
        with pytest.raises(ValueError):
            hs.Follower(weights, spares=0)
        weights.holder_path = "x"
        with pytest.raises(ValueError, match="holder"):
            hs.Follower(weights)
        with pytest.raises(ValueError):
            hs.ranks_of([[0, 0, ~0, ~1]], 2)
        assert hs.ranks_of([[0, ~0, 1, ~1]], 2) == [[0, 2, 1, 3]]
    finally:
        c.release()


def test_replay():
    layers = 4
    lib = mb.Cold(1).lib
    rank = [list(range(384))]*layers
    share = 1/(np.arange(384) + 5.)
    p = np.tile(6*share/share.sum(), (layers, 1))
    trace, counts = hs.drifting(p, 120, 4, chat=1.5, drift=.01, prefill=512)
    prior = hs.prior_of(rank, p*1e5)
    fixed = hs.replay(lib, trace, rank, 133, prior, follow=False)
    follow = hs.replay(lib, trace, rank, 133, prior)
    known = hs.replay(lib, trace, rank, 133, prior, counts)
    best = hs.bound(trace, 133)
    assert best["ms"] < known["ms"] < follow["ms"] < fixed["ms"]
    assert best["hot"] > known["hot"] > follow["hot"] > fixed["hot"]
    # By hand: experts 0 to 2 are hot, 381 to 383 are not.
    small = np.array([0, 1, 2, 383, 382, 381]).reshape(1, 1, 1, 6)
    got = hs.replay(lib, small, rank[:1], 133, prior[:1], follow=False, cold_ms=1.)
    assert got["hot"] == .5 and got["ms"] == pytest.approx(3)
    assert hs.replay(lib, small, rank[:1], 133, prior[:1], cold_ms=1.)["ms"] == pytest.approx(3)
    assert hs.split(6, 5) == pytest.approx((.515, 1)) and hs.split(6, 0) == pytest.approx((.618, 0))
    # Steady routing: noise moves some, which is the price of following.
    trace, _ = hs.drifting(p, 120, 4, chat=0, drift=0)
    assert hs.replay(lib, trace, rank, 133, prior)["ms"] < 1.5*hs.replay(lib, trace, rank, 133, prior, follow=False)["ms"]
    for bad in (trace[0], trace.astype(float), np.full((1, 1, 1, 6), 384)):
        with pytest.raises(ValueError):
            hs.replay(lib, bad, rank, 133, prior)
