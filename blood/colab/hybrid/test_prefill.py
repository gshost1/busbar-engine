import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest
import torch

from blood.colab import mode_b_bench as mb
from blood.colab.hybrid import engram as E, prefill as F
from blood.colab.hybrid.test_engram import facts, write

KEEP = 32
torch.set_num_threads(4)
N, FF, HEADS, HEAD, RANK, GROUPS, OUT, IH, ID, EXPERTS, VOCAB = 64, 32, 4, 32, 64, 2, 32, 8, 16, 12, 50


def config(layers=9, window=8, top=32, blocks=12, block=4):
    """The real wiring, shorter: three sources, the last of ratio 1 and with the pick, and scoring layers behind it."""
    ratios = [0, 0, 2, 2, 2] + [1]*(layers - 5)
    d = {"attention.sliding_window": window, "attention.compress_ratios": ratios, "attention.kv_source_layers": [2, 4, 5],
         "attention.indexer.source_layers": [2, 4, 5, 6, 7], "attention.indexer.top_k": top, "attention.indexer.candidate_source_layer": 5,
         "attention.indexer.candidate_top_k_blocks": blocks, "attention.indexer.candidate_block_size": block,
         "attention.output_group_count": GROUPS, "rope.dimension_count": 8, "rope.freq_base": 10000.0,
         "attention.compress_rope_freq_base": 160000.0, "rope.scaling.factor": 16.0, "rope.scaling.original_context_length": 65536,
         "rope.scaling.yarn_beta_fast": 32.0, "rope.scaling.yarn_beta_slow": 1.0, "attention.layer_norm_rms_epsilon": 1e-20,
         "hyper_connection.epsilon": 1e-6, "hyper_connection.sinkhorn_iterations": 20, "expert_weights_scale": 1.5}
    return {**{"deepseek41." + k: v for k, v in d.items()}, **facts(layers=(1, 4), words=VOCAB, width=32)}


class Layout:
    """stage.StageLayout with synthetic r3 experts, the same whatever H is."""

    def __init__(self, cold, H, layers, home=None):
        size = mb.expert_size(N, FF)
        self.meta = dict(layers=layers, experts=EXPERTS, n=N, ff=FF, format="r3", expert_bytes=size, H=H)
        rng = np.random.default_rng(3)
        self.rank = [list(map(int, rng.permutation(EXPERTS))) for _ in range(layers)]
        self.hot, self.cold = [], []
        for l, order in enumerate(self.rank):
            every = mb.host_bytes(EXPERTS*size).reshape(EXPERTS, size)
            cold.fill(every.data_ptr(), [l*EXPERTS + e for e in order], N, FF)
            at = 0
            for rows, cols in ((FF, N), (N, FF), (FF, N)):      # so narrow an expert needs weights 8 times larger to matter
                every[:, at:at + mb.r3_size(rows, cols)].view(EXPERTS, rows//16, -1)[:, :, 6*cols:] += 24
                at += mb.r3_size(rows, cols)
            self.hot.append(every[:H].clone())
            self.cold.append(every[H:].clone())
        if home:        # weights that outlive a process, as those of holder.py
            for l, t in enumerate(self.hot):
                there = (home/f"hot{l}").exists()
                self.hot[l] = torch.from_file(str(home/f"hot{l}"), shared=True, size=t.numel(), dtype=torch.uint8).view(t.shape)
                if not there:
                    self.hot[l].copy_(t)
            (home/"holder.sock").touch()
            self.holder_path = home

    def slot(self, l, e):
        row, h = self.rank[l].index(e), self.meta["H"]
        return ("hot", row) if row < h else ("cold", row - h)


def dense(cfg, layers):
    g, get, out = torch.Generator().manual_seed(7), lambda k: cfg["deepseek41." + k], {}
    hw = HEADS*HEAD

    def matrix(name, rows, cols, kind="BF16", gain=1.0):
        t = torch.randn(rows, cols, generator=g)*gain/math.sqrt(cols)
        out[name] = kind, (cols, rows), t.bfloat16() if kind == "BF16" else t

    def vector(name, size, mean=1.0, spread=0.2):
        out[name] = "F32", (size,), mean + spread*torch.randn(size, generator=g)
    matrix("token_embd.weight", VOCAB, N)
    matrix("output.weight", VOCAB, N)
    vector("output_norm.weight", N)
    for l in range(layers):
        p = f"blk.{l}."
        for half in ("attn", "ffn"):
            matrix(p + f"hc_{half}_fn.weight", 24, 4*N, "F32")
            vector(p + f"hc_{half}_base.weight", 24, 0.0, 0.5)
            vector(p + f"hc_{half}_scale.weight", 3, 0.5, 0.1)
        for name, size in (("attn_norm", N), ("ffn_norm", N), ("attn_q_a_norm", RANK), ("attn_kv_a_norm", HEAD)):
            vector(p + name + ".weight", size)
        vector(p + "attn_sinks.weight", HEADS, 0.0)
        vector(p + "exp_probs_b.bias", EXPERTS, 0.0, 0.05)
        matrix(p + "attn_q_a.weight", RANK, N)
        matrix(p + "attn_kv.weight", HEAD, N)
        matrix(p + "attn_q_b.weight", hw, RANK, gain=2)
        matrix(p + "attn_output_a.weight", GROUPS*OUT, hw//GROUPS)
        matrix(p + "attn_output_b.weight", N, GROUPS*OUT)
        matrix(p + "ffn_gate_inp.weight", EXPERTS, N, "F32", gain=2)
        for k, (rows, cols) in dict(gate=(FF, N), up=(FF, N), down=(N, FF)).items():
            matrix(p + f"ffn_{k}_shexp.weight", rows, cols)
        if l in get("attention.kv_source_layers"):
            matrix(p + "attn_compressor_kv.weight", HEAD, N)
            if get("attention.compress_ratios")[l] > 1:
                matrix(p + "attn_compressor_gate.weight", HEAD, N)
            matrix(p + "indexer.attn_k.weight", ID, HEAD)
            vector(p + "attn_compressor_norm.weight", HEAD)
            vector(p + "indexer.k_norm.weight", ID)
        if l in get("attention.indexer.source_layers"):
            matrix(p + "indexer.attn_q_b.weight", IH*ID, RANK)
            matrix(p + "indexer.proj.weight", IH, N)
        if l in get("ple.layers"):
            matrix(p + "engram_kv.weight", 5*N, 3*2*32, gain=1e-4)       # the rows of the table are huge, and would drown all else
            vector(p + "engram_gate.weight", 4*N, 0.0, 1.0)
    return out


class State:
    def __init__(self, cfg, cap):
        get = lambda k: cfg["deepseek41." + k]
        sources, ratios = get("attention.kv_source_layers"), get("attention.compress_ratios")
        ring = get("attention.sliding_window") + KEEP
        self.raw = [torch.zeros(ring, HEAD, dtype=torch.float16) for _ in ratios]
        self.comp = [torch.zeros(cap//ratios[l], HEAD, dtype=torch.float16) for l in sources]
        self.index = [torch.zeros(cap//ratios[l], ID, dtype=torch.float16) for l in sources]
        self.st_kv, self.st_gate = ([torch.zeros(KEEP, HEAD) for _ in sources] for _ in range(2))
        self.length = 0


class Slow:
    """step() of one token, written from the step list of layer.blood alone: no batch, no kernel and no function of prefill.py."""

    def __init__(self, cfg, weights, layout, engram):
        self.cfg, self.dense, self.layout, self.engram, self.hot = cfg, weights, layout, engram, mb.HotTorch(N, FF)
        self.layers = layout.meta["layers"]

    def g(self, name):
        return self.cfg["deepseek41." + name]

    def w(self, name):
        return self.dense[name][2]

    def mul(self, name, x):
        """A BF16 product: the input is rounded, the sum is not."""
        w = self.w(name)
        return (w.double() @ (x.bfloat16() if w.dtype == torch.bfloat16 else x).double()).float()

    @staticmethod
    def norm(x, w=1.0):
        return x*(1/math.sqrt(x.double().square().mean().item() + 1e-20))*w

    def rope(self, x, pos, far, back=False):
        x, d, theta = x.clone(), self.g("rope.dimension_count"), np.float32(pos)
        base = self.g("attention.compress_rope_freq_base" if far else "rope.freq_base")
        for k in range(d//2):
            angle = float(theta)
            if far:
                at = lambda beta: d*math.log(self.g("rope.scaling.original_context_length")/(beta*2*math.pi))/(2*math.log(base))
                low, high = max(0, math.floor(at(self.g("rope.scaling.yarn_beta_fast")))), min(d - 1, math.ceil(at(self.g("rope.scaling.yarn_beta_slow"))))
                mix = 1 - min(1, max(0, (k - low)/max(0.001, high - low)))
                angle = angle/self.g("rope.scaling.factor")*(1 - mix) + angle*mix
            c, s = math.cos(angle), math.sin(angle)*(-1 if back else 1)
            i = len(x) - d + 2*k
            a, b = x[i].item(), x[i + 1].item()
            x[i], x[i + 1] = a*c - b*s, a*s + b*c
            theta = np.float32(theta*np.float32(base**(-2/d)))
        return x

    def mixes(self, l, half, x):
        p = f"blk.{l}.hc_{half}_"
        raw, base, scale = self.w(p + "fn.weight") @ self.norm(x.flatten()), self.w(p + "base.weight"), self.w(p + "scale.weight")
        eps = self.g("hyper_connection.epsilon")
        pre, post = torch.sigmoid(raw[:4]*scale[0] + base[:4]) + eps, 2*torch.sigmoid(raw[4:8]*scale[1] + base[4:8])
        comb = (raw[8:]*scale[2] + base[8:]).view(4, 4).softmax(1) + eps         # [from, to]
        for k in range(2*self.g("hyper_connection.sinkhorn_iterations") - 1):
            comb = comb/(comb.sum(k & 1, keepdim=True) + eps)
        return pre, post, comb

    def step(self, state, tok, history):
        g, pos = self.g, state.length
        ratios, sources = g("attention.compress_ratios"), g("attention.kv_source_layers")
        scoring, top, pick = g("attention.indexer.source_layers"), g("attention.indexer.top_k"), g("attention.indexer.candidate_source_layer")
        size, some = g("attention.indexer.candidate_block_size"), g("attention.indexer.candidate_top_k_blocks")
        x = self.w("token_embd.weight")[tok].float().repeat(4, 1)
        self.engram.start([tok], history)
        pre, aux, chosen, picked = None, {}, {}, None
        for l in range(self.layers):
            p, r = f"blk.{l}.", ratios[l]
            aux[l] = x.mean(0).bfloat16()
            if l in g("ple.layers"):
                kv = self.mul(p + "engram_kv.weight", self.engram.rows(l)[0]).view(5, N)
                for s in range(4):
                    d = (self.norm(x[s])*self.norm(kv[s])*self.w(p + "engram_gate.weight").view(4, N)[s]).double().sum().item()/math.sqrt(N)
                    x[s] += kv[4]*(1/(1 + math.exp(-math.copysign(math.sqrt(max(abs(d), 1e-6)), d))))
            apre, post, comb = self.mixes(l, "attn", x)
            xa = self.norm(x[0] if l == 0 else pre @ x, self.w(p + "attn_norm.weight"))
            qr = self.norm(self.mul(p + "attn_q_a.weight", xa), self.w(p + "attn_q_a_norm.weight"))
            ring = state.raw[l]
            ring[pos % len(ring)] = self.rope(self.norm(self.mul(p + "attn_kv.weight", xa), self.w(p + "attn_kv_a_norm.weight")), pos, r > 0).half()
            if l in sources:
                slot = sources.index(l)
                state.st_kv[slot][pos % KEEP] = self.mul(p + "attn_compressor_kv.weight", xa)
                state.st_gate[slot][pos % KEEP] = self.mul(p + "attn_compressor_gate.weight", xa) if r > 1 else 0
                if (pos + 1) % r == 0:
                    at = [q % KEEP for q in range(pos + 1 - r, pos + 1)]
                    row = (state.st_kv[slot][at].double()*state.st_gate[slot][at].double().softmax(0)).sum(0).float()
                    row = self.norm(row, self.w(p + "attn_compressor_norm.weight"))
                    key = self.norm(self.mul(p + "indexer.attn_k.weight", row), self.w(p + "indexer.k_norm.weight"))
                    state.comp[slot][pos//r] = self.rope(row, pos + 1 - r, True).half()
                    state.index[slot][pos//r] = self.rope(key, pos + 1 - r, True).half()
            keys = [ring[q % len(ring)] for q in range(max(0, pos + 1 - g("attention.sliding_window")), pos + 1)]
            if r:
                slot = max(i for i, s in enumerate(sources) if s <= l)
                nv = (pos + 1)//r
                if l in scoring:
                    iq = self.mul(p + "indexer.attn_q_b.weight", qr).view(IH, ID)
                    iq = torch.stack([self.rope(q, pos, True) for q in iq])
                    iw = self.mul(p + "indexer.proj.weight", xa)/math.sqrt(IH*ID)
                    score = ((state.index[slot][:nv].float() @ iq.t()).clamp(min=0) @ iw).tolist()
                    if l == pick:
                        best = [max(score[i:i + size]) for i in range(0, nv, size)]
                        edges = list(best)
                        if best:
                            best[-1] = math.inf
                        picked = sorted(sorted(range(len(best)), key=lambda i: -best[i])[:some])
                    rows = range(nv) if l <= pick else [i for i in range(nv) if i//size in picked]
                    sel = sorted(sorted(rows, key=lambda i: -score[i])[:top])
                    chosen[l] = sel, score, None if l <= pick else (picked, edges)
                keys += [state.comp[slot][i] for i in sel]
            keys = torch.stack(keys).float()
            q = self.mul(p + "attn_q_b.weight", qr).view(HEADS, HEAD)
            y = []
            for h in range(HEADS):
                a = torch.cat([keys @ self.rope(q[h], pos, r > 0)/math.sqrt(HEAD), self.w(p + "attn_sinks.weight")[h:h + 1]]).softmax(0)
                y.append(self.rope(a[:-1] @ keys, pos, r > 0, back=True))
            y = torch.cat(y).view(GROUPS, -1).bfloat16()
            y = torch.cat([(w.double() @ v.double()).float() for w, v in zip(self.w(p + "attn_output_a.weight").view(GROUPS, OUT, -1), y)])
            y = self.mul(p + "attn_output_b.weight", y)
            x = post[:, None]*y + comb.t() @ x
            fpre, post, comb = self.mixes(l, "ffn", x)
            xb = self.norm(apre @ x, self.w(p + "ffn_norm.weight")).bfloat16()
            s = torch.nn.functional.softplus(self.mul(p + "ffn_gate_inp.weight", xb.float())).sqrt()
            ids = sorted(sorted(range(EXPERTS), key=lambda e: -(s[e] + self.w(p + "exp_probs_b.bias")[e]).item())[:6])
            total = sum(s[e].item() for e in ids) + 1e-20
            y, z = torch.zeros(N), torch.empty(1, N)
            for e in ids:
                side, row = self.layout.slot(l, e)
                self.hot.run(getattr(self.layout, side)[l], [(row, 0, s[e].item()/total*1.5)], None, xb[None].float(), z)
                y = y + z[0]
            h = torch.nn.functional.silu(self.mul(p + "ffn_gate_shexp.weight", xb).clamp(max=10))*self.mul(p + "ffn_up_shexp.weight", xb).clamp(-10, 10)
            y = (y + self.mul(p + "ffn_down_shexp.weight", h)).bfloat16().float()
            x = post[:, None]*y + comb.t() @ x
            pre = fpre
        hidden = self.norm(pre @ x, self.w("output_norm.weight"))
        state.length += 1
        return self.mul("output.weight", hidden), aux, hidden, chosen


@pytest.fixture(scope="module")
def cold():
    yield mb.Cold(threads=1)
    mb.Cold.release()


class World:
    def __init__(self, cold, path, H=5, home=None, **shape):
        self.cfg = config(**shape)
        write(path, self.cfg)
        self.layers = shape.get("layers", 9)
        self.weights, self.cold, self.path, self.home, self.cap = dense(self.cfg, self.layers), cold, path, home, 246
        self.at(H)

    def at(self, H):
        self.layout = Layout(self.cold, H, self.layers, self.home)
        self.layout.dense = self.weights
        self.engram = E.Engram(None, self.path, self.cfg, device="cpu", threads=4, ram=1 << 16)
        self.model = types.SimpleNamespace(cfg=self.cfg, engram=self.engram)
        return self

    def run(self, ids, **options):
        state = State(self.cfg, self.cap)
        return (state, *F.prefill(self.model, self.layout, state, ids, **options))

    def noisy(self, ids, **options):
        self.layout.dense = shaken(self.weights)
        try:
            return self.run(ids, **options)
        finally:
            self.layout.dense = self.weights


@pytest.fixture(scope="module")
def world(cold, tmp_path_factory):
    return World(cold, tmp_path_factory.mktemp("engram")/"table")


def prompt(T, seed=0):
    return [int(v) for v in np.random.default_rng(seed).integers(0, VOCAB, T)]


def shaken(weights):
    """The same weights with the last matrix of attention off by one rounding of BF16. What that does to a result is the noise by
    which two right ways may differ: 8 bit experts and close choices make it 100 times larger on the way through so small a model."""
    g, out = torch.Generator().manual_seed(5), dict(weights)
    for k, (kind, shape, t) in weights.items():
        if "attn_output_b" in k:
            out[k] = kind, shape, (t.float()*(1 + 2e-3*torch.randn(t.shape, generator=g))).bfloat16()
    return out


def limit(noise):
    return 3*noise + 0.01


@pytest.fixture(scope="module")
def slow(world):
    """States, logits and views after every token of one prompt, and the same of the shaken weights."""
    ids, both = prompt(230), []
    for weights in (world.weights, shaken(world.weights)):
        model, state, out = Slow(world.cfg, weights, world.layout, world.engram), State(world.cfg, 246), []
        for i, t in enumerate(ids):
            logits, *view = model.step(state, t, ids[:i])
            kept = types.SimpleNamespace(**{k: [t.clone() for t in v] if isinstance(v, list) else v for k, v in vars(state).items()})
            out.append((kept, logits, view))
        both.append(out)
    return ids, *both


def tensors(state):
    return {f"{k}{i}": t for k in ("raw", "comp", "index", "st_kv", "st_gate") for i, t in enumerate(getattr(state, k))}


def nearly(others, chosen, score):
    """How far the scores of others are from the last one chosen, as a share of the largest score."""
    edge = min((score[i] for i in chosen), default=0)
    return [abs(score[i] - edge)/max(map(abs, score)) for i in others]


def apart(a, b):
    return (a.float() - b.float()).norm().item()/max(b.float().norm().item(), 1e-9)


@pytest.mark.parametrize("T", [1, 2, 3, 7, 8, 9, 33, 41, 64, 97, 230])
@pytest.mark.parametrize("experts", ["ordered", "two", "dense"])
def test_a_prompt_leaves_what_its_steps_leave(world, slow, monkeypatch, T, experts):
    monkeypatch.setattr(F, "VIEW", 20)
    ids, steps, noisy = slow
    state, logits, view = world.run(ids[:T], experts=experts)
    (want, wanted, _), (other, others, _) = steps[T - 1], noisy[T - 1]
    assert state.length == want.length == T
    far = {k: (apart(t, tensors(want)[k]), limit(apart(tensors(other)[k], tensors(want)[k]))) for k, t in tensors(state).items()}
    far["logits"] = apart(logits, wanted), limit(apart(others, wanted))
    k = min(T, 20)
    assert view.aux.shape == (k, 4, N) and view.hidden.shape == (k, N) and view.index.shape == (k, 2, 32)
    tail = lambda some: [some[i][2] for i in range(T - k, T)]
    aux, hidden = (lambda some: torch.stack([torch.stack([v[0][l] for l in (6, 6, 7, 8)]) for v in tail(some)])), (
        lambda some: torch.stack([v[1] for v in tail(some)]))
    far["aux"] = apart(view.aux, aux(steps)), limit(apart(aux(noisy), aux(steps)))
    far["hidden"] = apart(view.hidden, hidden(steps)), limit(apart(hidden(noisy), hidden(steps)))
    for j, l in enumerate((7, 6)):
        off, noise = [0], [0]
        for i in range(k):
            got = [v for v in view.index[i, j].tolist() if v >= 0]
            want, score, blocks = steps[T - k + i][2][2][l]
            assert got == sorted(set(got)) and len(got) == len(want)
            for some, out in ((got, off), (noisy[T - k + i][2][2][l][0], noise)):
                if blocks and {r//4 for r in some} - set(blocks[0]):    # another block, where the two were equally good
                    out += nearly({r//4 for r in some} - set(blocks[0]), blocks[0][:-1], blocks[1])
                else:
                    out += nearly(set(some) ^ set(want), want, score)
        far[f"rows chosen in {l}"] = max(off), limit(max(noise))
    assert not {k: v for k, v in far.items() if v[0] >= v[1]}


def same(a, b, noisy=None):
    """Two results of World.run: equal bits, or no further apart than noisy, a result of shaken weights, allows."""
    parts = lambda r: {**tensors(r[0]), "logits": r[1], "aux": r[2].aux, "hidden": r[2].hidden}
    a_, b_ = parts(a), parts(b)
    if noisy is None:
        return all(torch.equal(a_[k], b_[k]) for k in a_) and torch.equal(a[2].index, b[2].index)
    c_ = parts(noisy)
    return not {k: v for k, v in a_.items() if apart(v, b_[k]) >= limit(apart(c_[k], b_[k]))}


def test_an_expert_is_what_the_reference_makes_of_it(cold):
    """Weights bit for bit, results within the rounding of the inputs, with codes and scales of all kinds."""
    n, ff, m = 96, 64, 9
    size, rng = mb.expert_size(n, ff), np.random.default_rng(11)
    data, at = torch.from_numpy(rng.integers(0, 256, size, dtype=np.uint8)), 0
    for rows, cols in ((ff, n), (n, ff), (ff, n)):       # scales within a factor of 8 of each other
        strips = data[at:at + mb.r3_size(rows, cols)].view(rows//16, -1)
        strips[:, 6*cols:] = torch.from_numpy(rng.integers(0x100, 0x118, (rows//16, cols//2)).astype(np.uint8))
        at += mb.r3_size(rows, cols)
    _, launch = F.launcher(torch.device("cpu"))
    at, got = 0, F.Prefill.dense(types.SimpleNamespace(n=n, ff=ff, device=torch.device("cpu"), launch=launch), data)
    for (rows, cols), mine in zip(((ff, n), (n, ff), (ff, n)), (got[0], got[2], got[1])):
        whole, scale = mb.decode(data[at:at + mb.r3_size(rows, cols)], rows, cols)
        assert torch.equal(mine.float(), (whole*scale[..., None]).transpose(0, 1).reshape(rows, cols))
        at += mb.r3_size(rows, cols)


def test_matrices_the_holder_packed_give_the_same_bits(world):
    from blood.colab.hybrid.fast import FastKernels, QUANT_TARGETS, QuantMatrix
    rng, packed, opened = np.random.default_rng(5), dict(world.weights), dict(world.weights)
    for k, (kind, shape, t) in world.weights.items():
        if k.split(".", 2)[-1] in QUANT_TARGETS:
            cols, rows = shape
            m = QuantMatrix("pair4", rows, cols, GROUPS if "output_a" in k else 1, codes=torch.from_numpy(
                rng.integers(0, 256, (rows, cols//32, 16), dtype=np.uint8)), scales=torch.from_numpy(rng.integers(180, 190, (rows, cols//32), dtype=np.uint8)))
            packed[k] = "PAIR4", shape, m
            opened[k] = kind, shape, FastKernels.dequant_dense(m).reshape(rows, cols).bfloat16()
    ids = prompt(70, 6)
    try:
        world.layout.dense = opened
        want = world.run(ids)
        world.layout.dense = packed
        assert packed != opened and same(world.run(ids), want)
    finally:
        world.layout.dense = world.weights


def test_the_experts_of_the_small_world_matter(world, slow):
    """Otherwise a wrong expert would pass the test of the whole prompt."""
    ids, steps, noisy = slow
    layout = world.layout
    try:
        layout.hot, layout.cold, kept = [t.flip(0) for t in layout.hot], [t.flip(0) for t in layout.cold], (layout.hot, layout.cold)
        state, logits, _ = world.run(ids[:97])
    finally:
        layout.hot, layout.cold = kept
        world.model.prefill_state = None
    want, other = steps[96], noisy[96]
    assert apart(logits, want[1]) > 1.2*limit(apart(other[1], want[1]))
    for l in range(1, 9):
        assert apart(state.raw[l], want[0].raw[l]) > 1.2*limit(apart(other[0].raw[l], want[0].raw[l])), l


@pytest.mark.parametrize("experts", ["dense", "two"])
def test_hot_or_cold_changes_no_bit(world, experts):
    ids = prompt(150, 1)
    try:
        want = world.at(0).run(ids, experts=experts, slots=2)
        for H in (1, 5, EXPERTS):
            assert same(world.at(H).run(ids, experts=experts, slots=3), want), H
    finally:
        world.at(5)


def test_the_short_way_to_the_best_rows_chooses_what_the_long_way_does(world):
    f = F.Prefill(world.model, world.layout)
    rng = torch.Generator().manual_seed(1)
    keys, nv = torch.randn(9000, ID, generator=rng).half(), torch.randint(7000, 9000, (20,), generator=rng)
    iq, iw = torch.randn(20, IH, ID, generator=rng)*37, torch.randn(20, IH, generator=rng).abs()*1e-3
    want = f.best(f.scores(iq, iw, keys, nv, 700), None, 32)
    assert torch.equal(f.shortlist(iq, iw, keys, nv, 1000), want) and f.rescored <= 1
    keys[::2] = iq[0].mean(0)/9     # thousands of equal scores, the best of token 0: no bound has 34 to 48 rows
    want = f.scores(iq, iw, keys, nv, 700)
    got = f.shortlist(iq, iw, keys, nv, 1000).long()
    # Some CPUs round a product by the size of its block, so one of the equal rows may be 1e-7 above the others.
    assert f.rescored > 0 and torch.allclose(want.gather(1, got).sort(1).values, want.topk(32, 1).values.sort(1).values, rtol=0, atol=1e-6)
    f.close()


def test_the_short_way_in_a_prompt(world, monkeypatch):
    ids = prompt(900, 2)
    world.cap = 900
    try:
        short = world.run(ids)
        assert world.model.prefill_state[2].few < 450
        monkeypatch.setattr(F, "FEW", 10**6)
        assert same(short, world.run(ids), world.noisy(ids))
    finally:
        world.cap = 246


SHAPE = dict(layers=24, window=2)
LEND = dict(work=600_000)


def lender(cold, tmp_path, home=None):
    monkey = pytest.MonkeyPatch()
    monkey.setattr(F, "BLOCK", 4)
    monkey.setattr(F, "VIEW", 6)
    monkey.setattr(F, "SHM", tmp_path)
    w = World(cold, tmp_path/"table", 10, home=home, **SHAPE)
    return w, monkey, [t.clone() for t in w.layout.hot]


def whole(w, hot):
    return all(torch.equal(a, b) for a, b in zip(w.layout.hot, hot))


@pytest.mark.parametrize("held", [False, True])
def test_hot_experts_lend_their_memory_and_get_it_back(cold, tmp_path, held):
    home = tmp_path/"home"
    home.mkdir()
    w, monkey, hot = lender(cold, tmp_path, home if held else None)
    with monkey.context():
        ids, layer, seen = prompt(200, 3), w.layout.hot[0].numel(), []
        want, noisy = w.run(ids), w.noisy(ids)       # in memory of their own
        assert not w.model.prefill_state[2].loan.copies
        for layers in (18, 10, 7):
            broken = []

            def progress(info):
                seen.append((layers, info["parts"]))
                broken.append(not whole(w, hot))
                assert not held or F._marker(F._place(w.layout)[0]).exists()
            assert same(w.run(ids, progress=progress, lend=layers*layer, **LEND), want, noisy)
            assert all(broken) and whole(w, hot)
            assert not list(tmp_path.glob("*.marker"))
        assert len({p for _, p in seen}) == 3, set(seen)

        def fail(info):
            if info["layer"] == 7:
                raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            w.run(ids, progress=fail, lend=10*layer, **LEND)
        assert whole(w, hot) and not list(tmp_path.glob("*.marker"))
        # holder.swap: the copy of layer 23 is of other weights now, and must not come back
        a, b = w.layout.hot[23][0].clone(), w.layout.cold[23][0].clone()
        w.layout.hot[23][0], w.layout.cold[23][0] = b, a
        w.layout.rank[23][0], w.layout.rank[23][10] = w.layout.rank[23][10], w.layout.rank[23][0]
        hot[23][0] = b
        assert same(w.run(ids, lend=10*layer, **LEND), want, noisy) and whole(w, hot)
        with pytest.raises(MemoryError):
            w.run(ids, lend=2*layer, **LEND)
        w.model.prefill_state[2].close()
        assert not list(tmp_path.glob("blood-lent-*/*"))


def test_a_prompt_takes_only_the_memory_that_is_free(cold, tmp_path, monkeypatch):
    """A follow-up of 2161 tokens ran out of VRAM on the G4: its buffers were its own, and its blocks as large as without them."""
    w, monkey, hot = lender(cold, tmp_path)
    with monkey.context():
        ids, seen = prompt(200, 3), []
        want, noisy = w.run(ids), w.noisy(ids)
        p = w.model.prefill_state[2]
        opened, token = 5000, p.token_bytes()
        monkeypatch.setattr(p, "opened_bytes", lambda: opened)
        own = F.Spans.size(p.fields(), 200)
        progress = lambda info: seen.append((bool(p.loan.out) and info["layer"] == 0, p.step))
        for left, lent in ((300, False), (256, False), (255, True)):
            seen.clear()
            calls = iter([opened + own + left*token])
            after = opened + (left*token if not lent else own + left*token)
            monkeypatch.setattr(p, "free", lambda: next(calls, after))
            assert same(w.run(ids, progress=progress), want, noisy) and whole(w, hot)
            assert w.model.prefill_state[2] is p
            assert seen[0] == (lent, min(1024, p.work//token, (after - opened)//token)), left


VICTIM = """
import os, signal, sys
from pathlib import Path
from blood.colab import mode_b_bench as mb
from blood.colab.hybrid import prefill as F, test_prefill as t
when, room = sys.argv[1], Path(sys.argv[2])
die = lambda: os.kill(os.getpid(), signal.SIGKILL)
w, _, _ = t.lender(mb.Cold(threads=1), room, room/"home")
move = F.Mover.move
def cut(self, pairs, up):
    if up == (when == "returning"):
        move(self, pairs[:len(pairs)//2], up)
        die()
    move(self, pairs, up)
if when in ("saving", "returning"):
    F.Mover.move = cut
w.run(t.prompt(230, 3), progress=lambda info: info["layer"] == dict(running=2, tail=9).get(when) and die(), lend=10*w.layout.hot[0].numel(), **t.LEND)
"""


@pytest.mark.parametrize("when", ["saving", "running", "tail", "returning"])
def test_an_engine_killed_with_lent_memory_is_repaired_by_the_next(cold, tmp_path, when):
    home = tmp_path/"home"
    home.mkdir()
    w, monkey, hot = lender(cold, tmp_path, home)
    with monkey.context():
        done = subprocess.run([sys.executable, "-c", VICTIM, when, str(tmp_path)], capture_output=True, text=True)
        assert done.returncode == -signal.SIGKILL, done.stderr
        marker = F._marker(F._place(w.layout)[0])
        assert marker.exists() == (not whole(w, hot)) == (when != "saving")
        layers = F.recover(w.layout)
        assert layers == ([] if when == "saving" else [0, 1, 2, 3, 4] if when == "tail" else layers) and (layers or when == "saving")
        assert whole(w, hot) and not marker.exists() and F.recover(w.layout) == []
        want, noisy = w.run(prompt(230, 3)), w.noisy(prompt(230, 3))
        assert same(w.run(prompt(230, 3), lend=10*hot[0].numel(), **LEND), want, noisy) and whole(w, hot)
        w.model.prefill_state[2].close()


def test_recover_leaves_the_living_and_other_holders_alone(cold, tmp_path):
    home = tmp_path/"home"
    home.mkdir()
    w, monkey, hot = lender(cold, tmp_path, home)
    with monkey.context():
        loan = F.Loan(w.layout, F.Mover(torch.device("cpu")))
        for t in loan.take([22, 23]):
            t.zero_()
        with pytest.raises(RuntimeError, match="another engine"):
            F.recover(w.layout, wait=0.1)
        F._unlock(loan.fd)      # its lock is gone, its process is not
        loan.fd = None
        with pytest.raises(RuntimeError, match="still runs"):
            F.recover(w.layout, wait=0.1)
        marker = F._marker(F._place(w.layout)[0])
        note = json.loads(marker.read_text())
        marker.write_text(json.dumps({**note, "born": 1, "sums": {**note["sums"], "22": [0]*10}}))
        with pytest.raises(RuntimeError, match="are lost"):
            F.recover(w.layout, wait=0.1)
        marker.write_text(json.dumps({**note, "born": 1}))
        assert F.recover(w.layout) == [22, 23] and whole(w, hot) and not F._place(w.layout)[0].exists()
        marker.write_text(json.dumps({**note, "born": 1, "holder": "one before"}))
        w.layout.hot[23][:] = 7
        assert F.recover(w.layout) == [] and (w.layout.hot[23] == 7).all() and not marker.exists()


def test_a_lock_on_a_removed_file_is_none(tmp_path):
    path, got = tmp_path/"lent", []
    first = F._lock(path, 1)
    waiting = threading.Thread(target=lambda: got.append(F._lock(path, 10)))
    waiting.start()
    time.sleep(0.3)
    path.unlink()
    F._unlock(first)
    waiting.join()
    with pytest.raises(RuntimeError, match="another engine"):
        F._lock(path, 0.1)
    F._unlock(got[0])


@pytest.mark.parametrize("first,T", [(0, 1), (0, 5), (0, 60), (0, 200), (3, 4), (5, 10), (73, 173)])
def test_the_real_model_goes_on_behind_a_prompt_as_behind_its_steps(cold, tmp_path, monkeypatch, first, T):
    M, world = pytest.importorskip("blood.colab.hybrid.model"), World(cold, tmp_path/"table", layers=10)
    monkeypatch.setattr(M, "VIEW_TAPS", (6, 7, 8, 9))
    monkeypatch.setattr(M, "VIEW_INDEX", (7, 6))
    from blood.colab.hybrid.experts import Moe
    meta = {**world.cfg, **{"deepseek41." + k: v for k, v in {
        "block_count": 10, "embedding_length": N, "vocab_size": VOCAB, "expert_feed_forward_length": FF, "expert_count": EXPERTS,
        "attention.head_count": HEADS, "attention.key_length": HEAD, "attention.q_lora_rank": RANK, "attention.output_lora_rank": OUT,
        "attention.indexer.head_count": IH, "attention.indexer.key_length": ID}.items()}}
    model, other = (M.Model(M.Config.load(meta), w, Moe(world.layout, cold), world.engram) for w in (world.weights, shaken(world.weights)))
    ids, (a, b, c) = prompt(T + 12, 4), (M.State(M.Config.load(meta), 246) for _ in range(3))
    if first:
        # Compare a step-built prefix plus a suffix prefill against a fresh
        # prefill, with the same bound from perturbed weights as below.
        def full(m, s, dense):
            with monkeypatch.context() as patch:
                patch.setattr(world.layout, "dense", dense)
                out, view = F.prefill(m, world.layout, s, ids[:T])
                return out[None], view
        want, noisy = full(model, a, world.weights), full(other, c, shaken(world.weights))
        for i in range(0, first, 5):
            model.step(b, ids[i:min(i + 5, first)])
    else:
        for i in range(0, T, 5):
            want, noisy = (m.step(state, ids[i:min(i + 5, T)]) for m, state in ((model, a), (other, c)))
    logits, view = F.prefill(model, world.layout, b, ids[first:T])
    assert apart(logits, want[0][-1]) < limit(apart(noisy[0][-1], want[0][-1])) and vars(b).keys() == vars(a).keys()
    assert (b.length, b._high, b.tokens) == (a.length, a._high, a.tokens)
    for name, t in tensors(b).items():
        assert t.dtype == tensors(a)[name].dtype and apart(t, tensors(a)[name]) < limit(apart(tensors(c)[name], tensors(a)[name])), name
    for k in ("aux", "hidden", "index"):
        mine, theirs = getattr(view, k)[-1], getattr(want[1], k)[-1]
        assert mine.dtype == theirs.dtype and mine.shape == theirs.shape
        shook = getattr(noisy[1], k)[-1]
        assert apart(mine, theirs) < limit(apart(shook, theirs)) if k != "index" else (
            len(set(mine[0].tolist()) ^ set(theirs[0].tolist())) <= 4 + 2*len(set(shook[0].tolist()) ^ set(theirs[0].tolist())))
    def on(ids):
        theirs, mine, shook = (m.step(state, ids)[0] for m, state in ((model, a), (model, b), (other, c)))
        assert apart(mine, theirs) < limit(apart(shook, theirs))
    for i in range(T, T + 12, 4):
        on(ids[i:i + 4])
    for state in (a, b, c):
        state.rewind(T + 3)
    on(ids[:3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused prefill kernels")
def test_cuda_fused_prefill_matches_baseline_and_pair4_shared(cold, tmp_path):
    """Fused CUDA prefill kernels match baseline fast=False on small world (incl. PAIR4 shared experts) and real-shape TC kernels."""
    from blood.colab.hybrid.fast import FastKernels, QUANT_TARGETS, QuantMatrix
    dev = torch.device("cuda")
    w = World(cold, tmp_path/"table_cuda", H=5)
    # Move layout weights & hot experts to CUDA
    w.layout.hot = [t.to(dev) for t in w.layout.hot]
    w.layout.dense = {k: (kind, sh, t.to(dev)) for k, (kind, sh, t) in w.weights.items()}
    w.engram.table = w.engram.table.to(dev)
    ids = prompt(150, 7)

    # 1. fast=True vs fast=False parity on CUDA (BF16 dense), bounded by shaken-weight noise
    st_ref = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    st_fast = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    st_noisy = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    res_ref = (st_ref, *F.prefill(w.model, w.layout, st_ref, ids, fast=False))
    res_fast = (st_fast, *F.prefill(w.model, w.layout, st_fast, ids, fast=True))
    saved_dense = w.layout.dense
    w.layout.dense = {k: (kind, sh, t.to(dev)) for k, (kind, sh, t) in shaken(w.weights).items()}
    res_noisy = (st_noisy, *F.prefill(w.model, w.layout, st_noisy, ids, fast=False))
    w.layout.dense = saved_dense
    assert apart(st_fast.raw[0], st_ref.raw[0]) < 1e-5
    assert same(res_fast, res_ref, res_noisy)
    # Also verify experts="two" (pieces=2) on CUDA
    st_r2 = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    st_f2 = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    res_r2 = (st_r2, *F.prefill(w.model, w.layout, st_r2, ids[:70], experts="two", fast=False))
    res_f2 = (st_f2, *F.prefill(w.model, w.layout, st_f2, ids[:70], experts="two", fast=True))
    w.layout.dense = {k: (kind, sh, t.to(dev)) for k, (kind, sh, t) in shaken(w.weights).items()}
    st_n2 = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    res_n2 = (st_n2, *F.prefill(w.model, w.layout, st_n2, ids[:70], experts="two", fast=False))
    w.layout.dense = saved_dense
    assert same(res_f2, res_r2, res_n2)

    # 2. PAIR4 dense INCLUDING shared experts (holder-v2 layout!) bit-identical to opened BF16
    rng = np.random.default_rng(19)
    packed, opened = dict(w.layout.dense), dict(w.layout.dense)
    targets = set(QUANT_TARGETS) | {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}
    for k, (kind, shape, t) in w.layout.dense.items():
        if k.split(".", 2)[-1] in targets:
            cols, rows = shape
            m = QuantMatrix(
                "pair4", rows, cols, GROUPS if "output_a" in k else 1,
                codes=torch.from_numpy(rng.integers(0, 256, (rows, cols//32, 16), dtype=np.uint8)).to(dev),
                scales=torch.from_numpy(rng.integers(180, 190, (rows, cols//32), dtype=np.uint8)).to(dev),
            )
            packed[k] = ("PAIR4", shape, m)
            opened[k] = (kind, shape, FastKernels.dequant_dense(m).reshape(rows, cols).bfloat16().to(dev))
    w.layout.dense = opened
    st_o = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    res_o = (st_o, *F.prefill(w.model, w.layout, st_o, ids[:70], fast=True))
    w.layout.dense = packed
    st_p = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    res_p = (st_p, *F.prefill(w.model, w.layout, st_p, ids[:70], fast=True))
    assert same(res_p, res_o)
    w.model.prefill_state[2].close()
    w.model.prefill_state = None

    # 3. Real-shape Tensor Core kernels: pf_idx_score_f16 + pf_shortlist_select + pf_mqa_attn_f16
    gpu = F._get_prefill_gpu_kernels()
    I, P = F.I, F.P
    torch.manual_seed(0)
    K, R = 16, 4096
    iq = torch.randn(K, 32, 128, device=dev) * 2.0
    iw = torch.randn(K, 32, device=dev).abs() * 0.05
    keys = torch.randn(R, 128, device=dev).half()
    nv = torch.randint(R - 200, R + 1, (K,), dtype=torch.int32, device=dev)
    hq, eq = F.even(iq.flatten(1))
    iw_s = (iw * eq).contiguous()
    c_out = torch.empty((K, R), dtype=torch.float32, device=dev)
    gpu.launch("pf_idx_score_f16", ((R + 1023)//1024, (K + 3)//4, 1), (128, 1, 1),
               I(K), I(R), P(hq.contiguous()), P(iw_s), P(keys), P(nv), P(c_out))
    c_ref = torch.bmm(iw[:, None], torch.matmul(iq.reshape(-1, 128), keys.float().t()).view(K, 32, R).clamp_(min=0))[:, 0]
    c_ref.masked_fill_(torch.arange(R, device=dev) >= nv[:, None], -math.inf)
    mask = torch.isfinite(c_ref)
    assert apart(c_out[mask], c_ref[mask]) < 2e-3

    # pf_shortlist_select parity (normal + tied keys)
    bnd = torch.empty((K,), dtype=torch.float32, device=dev)
    good_u8 = torch.empty((K,), dtype=torch.uint8, device=dev)
    rows_i32 = torch.empty((K, 768), dtype=torch.int32, device=dev)
    gpu.launch("pf_shortlist_select", (K, 1, 1), (256, 1, 1),
               I(K), I(R), I(544), I(768), I(F.NONE), P(c_out), P(nv), P(bnd), P(good_u8), P(rows_i32))
    assert good_u8.all()
    for t in range(K):
        got_rows = set(rows_i32[t][rows_i32[t] != F.NONE].tolist())
        want_top = set(c_out[t].topk(512).indices.tolist())
        assert want_top.issubset(got_rows)

    # pf_mqa_attn_f16 parity (rot=64 real DeepSeek 1214 AND rot=128, ratio=2 and ratio=0, a0 < window-1)
    K2, W, TOP, G = 8, 128, 512, 8
    for rot, ratio, a0 in ((64, 2, 1000), (64, 2, 10), (64, 0, 5), (128, 2, 1000)):
        q = torch.randn(K2, 64, 512, device=dev) * 0.5
        roll = torch.randn(K2 + W - 1, 512, device=dev).half() * 0.3
        comp = torch.randn(1024, 512, device=dev).half() * 0.3
        sel = torch.randint(0, 500, (K2, TOP), dtype=torch.int32, device=dev)
        sinks = torch.randn(64, device=dev) * 0.5
        ang = torch.randn(K2, rot // 2, device=dev)
        cos_t, sin_t = ang.cos().contiguous(), ang.sin().contiguous()
        y_out = torch.empty((G, K2, 4096), dtype=torch.bfloat16, device=dev)
        gpu.launch("pf_mqa_attn_f16", (2, K2, 1), (256, 1, 1),
                   I(K2), I(a0), I(W), I(0), I(ratio), I(TOP), I(G), I(rot), I(rot // 2),
                   P(q), P(roll), P(comp) if ratio else ctypes.c_void_p(0), P(sel) if ratio else ctypes.c_void_p(0),
                   P(sinks), P(cos_t), P(sin_t), P(y_out))
        def _turn(x, c_, s_, back=False):
            cc, ss = c_.reshape(len(x), 1, -1), (-s_ if back else s_).reshape(len(x), 1, -1)
            xa, xb = x[..., -rot::2], x[..., 1 - rot::2]
            return torch.cat([x[..., :-rot], torch.stack([xa*cc - xb*ss, xa*ss + xb*cc], -1).flatten(-2)], -1)
        qr = _turn(q, cos_t, sin_t)
        near = roll.unfold(0, W, 1)[-K2:]
        s1 = torch.bmm(qr, near.float()) / math.sqrt(512)
        if a0 < W - 1:
            gone1 = torch.arange(a0, a0 + K2, device=dev)[:, None] - W + 1 + torch.arange(W, device=dev) < 0
            s1.masked_fill_(gone1[:, None], -math.inf)
        sk = sinks[None, :, None]
        top = torch.maximum(s1.amax(2, keepdim=True), sk)
        if ratio:
            far = comp.index_select(0, sel.flatten()).view(K2, TOP, 512)
            nv2 = torch.arange(a0 + 1, a0 + K2 + 1, device=dev)[:, None] // ratio
            gone2 = sel >= nv2
            s2 = (torch.bmm(qr, far.float().transpose(1, 2)) / math.sqrt(512)).masked_fill(gone2[:, None], -math.inf)
            top = torch.maximum(top, s2.amax(2, keepdim=True))
            p2 = (s2 - top).exp()
        p1 = (s1 - top).exp()
        tot = p1.sum(2, keepdim=True) + (sk - top).exp() + (p2.sum(2, keepdim=True) if ratio else 0)
        y_ref = torch.bmm(p1 / tot, near.float().transpose(1, 2))
        if ratio:
            y_ref = y_ref + torch.bmm(p2 / tot, far.float())
        y_ref = _turn(y_ref, cos_t, sin_t, back=True).reshape(K2, G, 4096).transpose(0, 1).bfloat16().contiguous()
        assert apart(y_out.float(), y_ref.float()) < 5e-3, (ratio, a0, apart(y_out.float(), y_ref.float()))


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_prefill_first_called_inside_inference_mode(cold, tmp_path, device):
    """First call to prefill() inside torch.inference_mode() must not leave inference tensors in Feed/Mover/Loan."""
    dev = torch.device(device)
    w = World(cold, tmp_path/f"inf_{device}", H=3)
    if device == "cuda":
        w.layout.hot = [t.to(dev) for t in w.layout.hot]
        w.layout.dense = {k: (kind, sh, t.to(dev)) for k, (kind, sh, t) in w.weights.items()}
        w.engram.table = w.engram.table.to(dev)
    ids = prompt(70, 11)
    st1 = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    with torch.inference_mode():
        l1, _ = F.prefill(w.model, w.layout, st1, ids)
    st2 = F.empty_state(F.facts(w.cfg), w.layout.dense, 246, dev)
    l2, _ = F.prefill(w.model, w.layout, st2, ids)
    assert torch.equal(l1, l2)
    w.model.prefill_state[2].close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for per-kernel precision fixture")
def test_per_kernel_precision_bounds():
    """Per-kernel accuracy fixture: tight FP64/FP32 bounds for every fused CUDA kernel in prefill.py."""
    from blood.colab.hybrid.fast import FastKernels, QuantMatrix
    dev = torch.device("cuda")
    gpu = F._get_prefill_gpu_kernels()
    _, orig_launch = F.launcher(dev)
    I, U, P = F.I, F.U, F.P
    torch.manual_seed(42)

    K, N_r, FF_r = 16, 5120, 2304
    eps = 1e-6

    # 1. pf_collapse_norm_bf16 (use_pre=0 and use_pre=1, stride=24)
    x = torch.randn(K, 4, N_r, device=dev)
    mix = torch.randn(K, 24, device=dev) * 0.25
    w_n = torch.randn(N_r, device=dev) * 0.2 + 1.0
    for use_pre, pstride in ((0, 4), (1, 24)):
        out = torch.empty((K, N_r), dtype=torch.bfloat16, device=dev)
        gpu.launch("pf_collapse_norm_bf16", (K, 1, 1), (256, 1, 1),
                   I(K), I(N_r), I(use_pre), I(pstride), P(x), P(mix), P(w_n), ctypes.c_float(eps), P(out))
        col64 = x[:, 0].double() if not use_pre else torch.bmm(mix[:, :4].double()[:, None], x.double())[:, 0]
        ref = (col64 * torch.rsqrt(col64.square().mean(-1, keepdim=True) + eps) * w_n.double()).bfloat16()
        assert apart(out, ref) < 2e-4, ("pf_collapse_norm_bf16", use_pre, apart(out, ref))

    # 2. pf_norm_wide (BF16 and FP32)
    xf = x.flatten(1).contiguous()
    for mode, dt in ((1, torch.bfloat16), (0, torch.float32)):
        out = torch.empty((K, 4 * N_r), dtype=dt, device=dev)
        gpu.launch("pf_norm_wide", (K, 1, 1), (512, 1, 1), I(K), I(4 * N_r), I(mode), P(xf), ctypes.c_float(eps), P(out))
        x64 = xf.double()
        ref = (x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps)).to(dt)
        assert apart(out, ref) < (2e-4 if mode else 1e-5), ("pf_norm_wide", mode, apart(out, ref))

    # 3. pf_norm_rope_fp16 & pf_norm_bf16 & pf_rope_inplace
    D, rot = 512, 64
    v = torch.randn(K, D, device=dev)
    wv = torch.randn(D, device=dev) * 0.2 + 1.0
    ang = torch.randn(K, rot // 2, device=dev)
    co, si = ang.cos().contiguous(), ang.sin().contiguous()
    out_fp16 = torch.empty((K, D), dtype=torch.float16, device=dev)
    gpu.launch("pf_norm_rope_fp16", (K, 1, 1), (256, 1, 1),
               I(K), I(D), I(rot), I(rot // 2), P(v), P(wv), P(co), P(si), ctypes.c_float(eps), P(out_fp16))
    v64 = v.double()
    vn = v64 * torch.rsqrt(v64.square().mean(-1, keepdim=True) + eps) * wv.double()
    a64, b64 = vn[..., -rot::2], vn[..., 1 - rot::2]
    vr = torch.cat([vn[..., :-rot], torch.stack([a64 * co.double() - b64 * si.double(), a64 * si.double() + b64 * co.double()], -1).flatten(-2)], -1).half()
    assert apart(out_fp16, vr) < 5e-4, ("pf_norm_rope_fp16", apart(out_fp16, vr))

    v_qr = torch.randn(K, 1280, device=dev)
    w_qr = torch.randn(1280, device=dev) * 0.2 + 1.0
    out_qr = torch.empty((K, 1280), dtype=torch.bfloat16, device=dev)
    gpu.launch("pf_norm_bf16", (K, 1, 1), (256, 1, 1), I(K), I(1280), P(v_qr), P(w_qr), ctypes.c_float(eps), P(out_qr))
    qr64 = v_qr.double()
    ref_qr = (qr64 * torch.rsqrt(qr64.square().mean(-1, keepdim=True) + eps) * w_qr.double()).bfloat16()
    assert apart(out_qr, ref_qr) < 2e-4, ("pf_norm_bf16", apart(out_qr, ref_qr))

    iq_t = torch.randn(K, 32, 128, device=dev)
    iq_ref = iq_t.double()
    a64, b64 = iq_ref[..., -rot::2], iq_ref[..., 1 - rot::2]
    c64, s64 = co.double()[:, None, :], si.double()[:, None, :]
    iq_ref = torch.cat([iq_ref[..., :-rot], torch.stack([a64 * c64 - b64 * s64, a64 * s64 + b64 * c64], -1).flatten(-2)], -1)
    gpu.launch("pf_rope_inplace", (32, K, 1), (rot // 2, 1, 1), I(K), I(32), I(128), I(rot), I(rot // 2), I(0), P(iq_t), P(co), P(si))
    assert apart(iq_t, iq_ref) < 1e-6, ("pf_rope_inplace", apart(iq_t, iq_ref))

    # 4. pf_spread_inplace (add_sum=0 and add_sum=1 + pre_out)
    y_in = torch.randn(K, N_r, device=dev)
    sum_in = torch.randn(K, N_r, device=dev)
    for add_sum in (0, 1):
        xc = x.clone()
        pre_o = torch.empty((K, 4), dtype=torch.float32, device=dev)
        gpu.launch("pf_spread_inplace", ((N_r + 255) // 256, K, 1), (256, 1, 1),
                   I(K), I(N_r), I(add_sum), P(y_in), P(sum_in), P(mix), P(xc), P(pre_o) if add_sum else ctypes.c_void_p(0))
        yv = (sum_in + y_in).bfloat16().float() if add_sum else y_in
        ref_x = torch.baddbmm(yv[:, None] * mix[:, 4:8, None], mix[:, 8:].reshape(-1, 4, 4).transpose(1, 2), x)
        assert apart(xc, ref_x) < 1e-6, ("pf_spread_inplace", add_sum, apart(xc, ref_x))
        if add_sum:
            assert torch.equal(pre_o, mix[:, :4])

    # 5. pf_engram_gate_add
    xc = x.clone()
    kv_e = torch.randn(K, 5, N_r, device=dev)
    gate_e = torch.randn(4, N_r, device=dev)
    gpu.launch("pf_engram_gate_add", (4, K, 1), (256, 1, 1),
               I(K), I(4), I(N_r), ctypes.c_float(eps), ctypes.c_float(1.0 / math.sqrt(N_r)), P(kv_e), P(gate_e), P(xc))
    nx = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + eps)
    nk = kv_e[:, :4].double() * torch.rsqrt(kv_e[:, :4].double().square().mean(-1, keepdim=True) + eps)
    dot = (nx * nk * gate_e.double()).sum(2) / math.sqrt(N_r)
    rt = dot.abs().clamp(min=1e-6).sqrt()
    ref_e = x.double() + kv_e[:, 4:].double() * torch.sigmoid(torch.where(dot < 0, -rt, rt))[:, :, None]
    assert apart(xc, ref_e) < 1e-5, ("pf_engram_gate_add", apart(xc, ref_e))

    # 6. pf_router_top6 (384 experts, top 6)
    logits_r = torch.randn(K, 384, device=dev) * 2.0
    bias_r = torch.randn(384, device=dev) * 0.05
    ids_o = torch.empty((K, 6), dtype=torch.int32, device=dev)
    w_o = torch.empty((K, 6), dtype=torch.float32, device=dev)
    gpu.launch("pf_router_top6", (K, 1, 1), (128, 1, 1), I(K), I(384), I(6), ctypes.c_float(2.5), P(logits_r), P(bias_r), P(ids_o), P(w_o))
    l64 = logits_r.double()
    sc = torch.where(l64 > 20, l64, l64.exp().log1p()).sqrt()
    ref_ids = (sc + bias_r.double()).topk(6, 1).indices
    ref_w = sc.gather(1, ref_ids)
    ref_w = ref_w / (ref_w.sum(1, keepdim=True) + 1e-20) * 2.5
    assert torch.equal(ids_o.long(), ref_ids), "pf_router_top6 ids mismatch"
    assert apart(w_o, ref_w) < 1e-6, ("pf_router_top6 w", apart(w_o, ref_w))

    # 7. pf_shared_act
    g_s, u_s = torch.randn(K, FF_r, device=dev) * 4.0, torch.randn(K, FF_r, device=dev) * 4.0
    h_bf = torch.empty((K, FF_r), dtype=torch.bfloat16, device=dev)
    gpu.launch("pf_shared_act", ((g_s.numel() + 255) // 256, 1, 1), (256, 1, 1), I(g_s.numel()), I(1), P(g_s), P(u_s), P(h_bf))
    ref_h = (torch.nn.functional.silu(g_s.double().clamp(max=10)) * u_s.double().clamp(-10, 10)).bfloat16()
    assert apart(h_bf, ref_h) < 2e-4, ("pf_shared_act", apart(h_bf, ref_h))

    # 8. Expert kernels: bit-identical unpack, take, hidden, and exact add_f4
    rng = np.random.default_rng(7)
    raw_exp = torch.from_numpy(rng.integers(0, 256, mb.expert_size(N_r, FF_r), dtype=np.uint8)).to(dev)
    off_d = mb.r3_size(FF_r, N_r)
    off_u = off_d + mb.r3_size(N_r, FF_r)
    gu_buf = torch.empty((2 * FF_r, N_r), dtype=torch.bfloat16, device=dev)
    dn_buf = torch.empty((N_r, FF_r), dtype=torch.bfloat16, device=dev)
    ntg, ntd = (FF_r // 16) * (N_r // 32), (N_r // 16) * (FF_r // 32)
    gpu.launch("pf_unpack_expert_bf16", (2 * ntg + ntd, 1, 1), (256, 1, 1),
               I(ntg), I(ntd), I(FF_r), I(N_r), P(raw_exp), U(off_d), U(off_u), P(gu_buf), P(dn_buf))
    ref_g, ref_u, ref_d = F.Prefill.dense(types.SimpleNamespace(n=N_r, ff=FF_r, device=dev, launch=orig_launch), raw_exp)
    assert torch.equal(gu_buf[:FF_r], ref_g) and torch.equal(gu_buf[FF_r:], ref_u) and torch.equal(dn_buf, ref_d)

    x_src = torch.randn(K, N_r, device=dev).bfloat16()
    b_in = torch.tensor([x_src.data_ptr()], dtype=torch.int64, device=dev)
    which = torch.arange(K, dtype=torch.int32, device=dev)
    t0, t1 = torch.empty((1, K, N_r), dtype=torch.bfloat16, device=dev), torch.empty((1, K, N_r), dtype=torch.bfloat16, device=dev)
    orig_launch("take", K * N_r // 32, P(b_in), I(K), P(which), I(N_r), I(1), U(K * N_r), P(t0))
    gpu.launch("pf_take_fast", ((K * (N_r // 32) + 7) // 8, 1, 1), (256, 1, 1),
               I(K * (N_r // 32)), P(b_in), I(K), P(which), I(N_r), I(1), U(K * N_r), P(t1))
    assert torch.equal(t0, t1), "pf_take_fast must be bit-identical to take"

    gu_in = torch.randn(K, 2 * FF_r, device=dev) * 2.0
    g_c, u_c = gu_in[:, :FF_r].contiguous(), gu_in[:, FF_r:].contiguous()
    wt_e = torch.rand(K, device=dev)
    h0, h1 = torch.empty((1, K, FF_r), dtype=torch.bfloat16, device=dev), torch.empty((1, K, FF_r), dtype=torch.bfloat16, device=dev)
    orig_launch("hidden", K * FF_r // 32, P(g_c), P(u_c), P(wt_e), I(FF_r), I(1), U(K * FF_r), P(h0))
    gpu.launch("pf_hidden_gu_fast", ((K * (FF_r // 32) + 7) // 8, 1, 1), (256, 1, 1),
               I(K * (FF_r // 32)), P(gu_in), P(wt_e), I(FF_r), I(1), U(K * FF_r), P(h1))
    assert torch.equal(h0, h1), "pf_hidden_gu_fast must be bit-identical to hidden"

    # 9. pf_open_pairs bit-identical to FastKernels.dequant_dense().bfloat16()
    qm = QuantMatrix(
        "pair4", 256, 512, 1,
        codes=torch.from_numpy(rng.integers(0, 256, (256, 16, 16), dtype=np.uint8)).to(dev),
        scales=torch.from_numpy(rng.integers(180, 195, (256, 16), dtype=np.uint8)).to(dev),
    )
    assert torch.equal(F.Prefill.open_pairs(qm), FastKernels.dequant_dense(qm).reshape(256, 512).bfloat16().to(dev))

    # 10. pf_mqa_attn_f16 (rot=64, 64x512, W=128+512) <= 1.05x baseline FP16-attention error vs FP64
    K2, W, TOP, G = 8, 128, 512, 8
    q_m = torch.randn(K2, 64, 512, device=dev) * 0.5
    roll_m = torch.randn(K2 + W - 1, 512, device=dev).half() * 0.3
    comp_m = torch.randn(1024, 512, device=dev).half() * 0.3
    sel_m = torch.randint(0, 500, (K2, TOP), dtype=torch.int32, device=dev)
    sinks_m = torch.randn(64, device=dev) * 0.5
    ang_m = torch.randn(K2, 32, device=dev)
    co_m, si_m = ang_m.cos().contiguous(), ang_m.sin().contiguous()
    y_new = torch.empty((G, K2, 4096), dtype=torch.bfloat16, device=dev)
    gpu.launch("pf_mqa_attn_f16", (2, K2, 1), (256, 1, 1),
               I(K2), I(1000), I(W), I(0), I(2), I(TOP), I(G), I(64), I(32),
               P(q_m), P(roll_m), P(comp_m), P(sel_m), P(sinks_m), P(co_m), P(si_m), P(y_new))
    def _rot64(t_, c_, s_, back=False):
        cc, ss = c_.reshape(len(t_), 1, -1), (-s_ if back else s_).reshape(len(t_), 1, -1)
        xa, xb = t_[..., -64::2], t_[..., -63::2]
        return torch.cat([t_[..., :-64], torch.stack([xa * cc - xb * ss, xa * ss + xb * cc], -1).flatten(-2)], -1)
    qr64 = _rot64(q_m.double(), co_m.double(), si_m.double())
    near64 = roll_m.unfold(0, W, 1)[-K2:].double()
    far64 = comp_m.index_select(0, sel_m.flatten()).view(K2, TOP, 512).double()
    s1_64 = torch.bmm(qr64, near64) / math.sqrt(512)
    s2_64 = torch.bmm(qr64, far64.transpose(1, 2)) / math.sqrt(512)
    sk64 = sinks_m.double()[None, :, None]
    top64 = torch.maximum(torch.maximum(s1_64.amax(2, keepdim=True), sk64), s2_64.amax(2, keepdim=True))
    p1_64, p2_64 = (s1_64 - top64).exp(), (s2_64 - top64).exp()
    tot64 = p1_64.sum(2, keepdim=True) + p2_64.sum(2, keepdim=True) + (sk64 - top64).exp()
    y64 = _rot64(torch.bmm(p1_64 / tot64, near64.transpose(1, 2)) + torch.bmm(p2_64 / tot64, far64), co_m.double(), si_m.double(), back=True)
    y64 = y64.reshape(K2, G, 4096).transpose(0, 1)
    # Baseline fast=False attention on the same inputs
    qr_old, eq_old = F.even(_rot64(q_m, co_m, si_m))
    eq_old = eq_old / math.sqrt(512)
    near_o = roll_m.unfold(0, W, 1)[-K2:]
    far_o = comp_m.index_select(0, sel_m.flatten()).view(K2, TOP, 512)
    s1_o = F.times(qr_old, near_o) * eq_old
    s2_o = F.times(qr_old, far_o.transpose(1, 2)) * eq_old
    top_o = torch.maximum(torch.maximum(s1_o.amax(2, keepdim=True), sinks_m[None, :, None]), s2_o.amax(2, keepdim=True))
    p1_o, p2_o = (s1_o - top_o).exp(), (s2_o - top_o).exp()
    tot_o = p1_o.sum(2, keepdim=True) + p2_o.sum(2, keepdim=True) + (sinks_m[None, :, None] - top_o).exp()
    y_old = _rot64(F.times((p1_o / tot_o).half(), near_o.transpose(1, 2)) + F.times((p2_o / tot_o).half(), far_o), co_m, si_m, back=True)
    y_old = y_old.reshape(K2, G, 4096).transpose(0, 1).bfloat16()
    err_new_a, err_old_a = apart(y_new, y64), apart(y_old, y64)
    assert err_new_a < 2.5e-3 and err_new_a <= 1.05 * err_old_a, (err_new_a, err_old_a)

    # 11. pf_idx_score_f16 (32x128, R=4096) <= baseline FP16 coarse score error vs FP64
    R_i = 4096
    iq_i = torch.randn(K, 32, 128, device=dev) * 2.0
    iw_i = torch.randn(K, 32, device=dev).abs() * 0.05
    keys_i = torch.randn(R_i, 128, device=dev).half()
    nv_i = torch.full((K,), R_i, dtype=torch.int32, device=dev)
    hq_i, eq_i = F.even(iq_i.flatten(1))
    hq_ic, iw_sc = hq_i.contiguous(), (iw_i * eq_i).contiguous()
    c_new = torch.empty((K, R_i), dtype=torch.float32, device=dev)
    gpu.launch("pf_idx_score_f16", ((R_i + 1023) // 1024, (K + 3) // 4, 1), (128, 1, 1),
               I(K), I(R_i), P(hq_ic), P(iw_sc), P(keys_i), P(nv_i), P(c_new))
    c64 = torch.bmm(iw_i.double()[:, None], torch.matmul(iq_i.double().reshape(-1, 128), keys_i.double().t()).view(K, 32, R_i).clamp(min=0))[:, 0]
    (hq0, eq0), (hw0, ew0) = F.even(iq_i.flatten(1)), F.even(iw_i)
    c_old = F.times(hw0[:, None], F.half_times(hq0.view_as(iq_i).reshape(-1, 128), keys_i.t()).view(K, 32, R_i).clamp(min=0))[:, 0] * (eq0 * ew0)
    err_new_i, err_old_i = apart(c_new, c64), apart(c_old, c64)
    assert err_new_i < 5e-4 and err_new_i <= err_old_i, (err_new_i, err_old_i)





def test_loan_directory_and_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SHM", tmp_path)
    layout = types.SimpleNamespace(holder_path=tmp_path)
    (tmp_path/"holder.sock").touch()
    path, holder = F._place(layout)
    assert path.parent == tmp_path/f"blood-lent-{os.getuid()}"
    assert path.parent.stat().st_mode & 0o777 == 0o700
    path.parent.chmod(0o755)
    with pytest.raises(RuntimeError, match="mode"):
        F.recover(layout)
    path.parent.chmod(0o700)
    victim = tmp_path/"victim"
    victim.write_text("untouched")
    legacy = tmp_path/f"{path.parent.name}-{path.name}.marker"
    legacy.symlink_to(victim)
    with pytest.raises(RuntimeError, match="legacy loan marker"):
        F.recover(layout)
    legacy.unlink()
    marker = F._marker(path)
    marker.symlink_to(victim)
    with pytest.raises(OSError, match="symbolic links"):
        F.recover(layout)
    marker.unlink()
    path.unlink()
    path.symlink_to(victim)
    with pytest.raises(OSError, match="symbolic links"):
        F._lock(path, 1)
    path.unlink()
    loan = F.Loan(layout, None)
    loan.open()
    try:
        marker.with_name(marker.name + ".new").symlink_to(victim)
        loan.copies[0] = [[1], None, 0]
        loan.mark([0])
        assert json.loads(marker.read_text())["holder"] == holder
        assert marker.stat().st_mode & 0o777 == 0o600
        assert victim.read_text() == "untouched"
        loan.mark([])
    finally:
        loan.close()


def test_marker_owner_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SHM", tmp_path)
    layout = types.SimpleNamespace(holder_path=tmp_path)
    (tmp_path/"holder.sock").touch()
    path, _ = F._place(layout)
    marker = F._marker(path)
    marker.write_text("not JSON")
    real = os.fstat

    def foreign(fd):
        info = real(fd)
        if info.st_ino == marker.stat().st_ino:
            return types.SimpleNamespace(st_uid=info.st_uid+1)
        return info

    monkeypatch.setattr(os, "fstat", foreign)
    with pytest.raises(PermissionError, match="owner"):
        F.recover(layout)


def test_loan_checks_container_room(monkeypatch):
    monkeypatch.setattr(F.canary, "available_ram", lambda: 1024)
    with pytest.raises(MemoryError, match="lent experts"):
        F.Loan(None, None).room(1024)


@pytest.mark.parametrize("first,new", [(3, 1), (5, 5), (73, 1), (89, 5), (99, 100), (81, 700), (117, 3000)])
def test_continue_prefill(world, monkeypatch, first, new):
    """A fresh run cut at the very same position must compute identical rows.
    With a shorter suffix, the cone straddles the cut so use the usual noise bound."""
    total = first + new
    ids = prompt(total, 23)
    monkeypatch.setattr(world, "cap", total + 9)
    s, *_ = world.run(ids[:first])
    got = (s, *F.prefill(world.model, world.layout, s, ids[first:]))
    assert s.tokens == ids and s.length == s._high == total
    assert len(got[2].hidden) == min(new, F.VIEW)
    if new >= 700:
        room = F.Prefill.room
        def split(self, count, most, tail):
            buffers, each, _ = room(self, count, most, tail)
            assert new >= tail
            return buffers, each, [0, first, count]
        monkeypatch.setattr(F.Prefill, "room", split)
        assert same(got, world.run(ids))
    else:
        def tail(result):
            state, logits, view = result
            return state, logits, F.View(view.aux[-new:], view.hidden[-new:], view.index[-new:])
        want = tail(world.run(ids))
        assert same(got, want, tail(world.noisy(ids)))
        assert torch.equal(got[2].index, want[2].index)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused continuation")
def test_cuda_continue_prefill(cold, tmp_path):
    """Check fused kernels with nonzero absolute positions and a partial compressor group."""
    w = World(cold, tmp_path/"table", H=5)
    w.layout.hot = [t.cuda() for t in w.layout.hot]
    w.engram.table = w.engram.table.cuda()
    ids = prompt(799, 13)
    def run(weights, fast):
        w.layout.dense = {k: (kind, shape, t.cuda()) for k, (kind, shape, t) in weights.items()}
        s = F.empty_state(F.facts(w.cfg), w.layout.dense, len(ids), "cuda")
        for i, j in ((0, 93), (93, 94), (94, 99), (99, 799)):
            logits, view = F.prefill(w.model, w.layout, s, ids[i:j], fast=fast)
            assert s.tokens == ids[:j] and len(view.hidden) == min(F.VIEW, j - i)
        return s, logits, view
    assert same(run(w.weights, True), run(w.weights, False), run(shaken(w.weights), False))


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_continue_with_paused_follower(cold, tmp_path, device):
    from blood.colab.hybrid import generate, hotset, serve
    from blood.colab.hybrid.experts import Moe

    w = World(cold, tmp_path/"table", H=5)
    lay = w.layout
    lay.place = {}  # Follower.close publishes the final rank to synthetic layouts.
    lay.hot = [t.to(device) for t in lay.hot]
    lay.dense = {k: (kind, shape, t.to(device)) for k, (kind, shape, t) in w.weights.items()}
    w.engram.table = w.engram.table.to(device)
    def run(layout):
        s = F.empty_state(F.facts(w.cfg), lay.dense, 246, device)
        try:
            return (s, *F.prefill(w.model, layout, s, prompt(45)))
        finally:
            generate.close_prefill(w.model)

    want = run(lay)
    follower = hotset.Follower(lay, spares=2)
    x, ids, weights = torch.ones((1, N), device=device, dtype=torch.bfloat16), torch.arange(6, device=device)[None], torch.ones(1, 6, device=device)
    with Moe(lay, cold, follow=follower, copy_ns=0) as moe:
        assert moe.follow is follower
        def step():
            moe.begin(0, x, ids, weights)
            out = moe.end().clone()
            moe.synchronize()
            follower.read()
            return out
        expected = step()
        for start in (0, 5):
            counts = np.zeros((w.layers, EXPERTS))
            counts[:, start:start + 5] = 1000
            follower.replan(counts)
            live = serve.paused_layout(lay, moe)
            assert (follower.state.vram[:, start:start + 5] >= 0).all()
            assert same(run(live), want)
            assert torch.equal(step(), expected)
