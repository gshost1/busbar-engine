"""The drafter against blood/phase3/dspine2_ref.py on the tiny checkpoint, on the CPU. The kernels are the GPU's own text,
compiled for the host. Other tests take the stand-in for model.py from here."""
import functools
import http.server
import hashlib
import tempfile
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from blood.colab import mode_b_bench as mb
from blood.colab.hybrid import drafter as dr
from blood.phase3 import dspine2_ref as ref

torch.set_num_threads(1)
TOP = 12        # rows each of the two indexers chooses
View = types.SimpleNamespace


@functools.lru_cache(None)
def checkpoint(seed=42):
    path = tempfile.mkdtemp(prefix="dspine2-tiny-")
    return Path(path), ref.make_tiny_safetensors(path, seed)


@functools.lru_cache(None)
def weights(experts="r3", seed=42):
    return dr.Weights.from_dir(checkpoint(seed)[0], "cpu", experts)


def reference(experts="exact", seed=42):
    r = ref.DSpine2Reference.from_safetensors(checkpoint(seed)[0])
    if experts == "r3":         # the packed experts as floats, and what goes into them as the kernel rounds it: signed bytes
        w = weights("r3", seed)
        for part, (at, size) in w.at.items():
            rows, cols = w.shape[part]
            for s, pack in enumerate(w.experts):
                for e, row in enumerate(pack):
                    whole, scale = mb.decode(row[at:at + size], rows, cols)
                    r.w[f"blk.{s}.ffn_{part}_exps.weight"][e] = (whole*scale[:, :, None]).transpose(0, 1).reshape(rows, cols).numpy()

        def signed_bytes(x):
            q, unit = mb.quantize(torch.from_numpy(x))
            return (q.reshape(len(x), -1, 32)*unit[:, :, None]).reshape(x.shape).numpy()
        dense = r._swiglu_clamped

        def swiglu(x, w1, w3, w2):
            if not any(np.shares_memory(w1, r.w[f"blk.{s}.ffn_gate_exps.weight"]) for s in range(3)):
                return dense(x, w1, w3, w2)
            x = signed_bytes(torch.from_numpy(x).bfloat16().float().numpy())
            hid = ref._silu(np.minimum(x@w1.T, 10))*np.clip(x@w3.T, -10, 10)
            return signed_bytes(hid.astype(np.float32))@w2.T
        r._swiglu_clamped = swiglu
    return r


def half(x):
    return torch.from_numpy(np.asarray(x, np.float32)).bfloat16()


def same(a, b):
    if isinstance(a, dr.Fp8):
        return isinstance(b, dr.Fp8) and same(a.codes, b.codes) and same(a.scale, b.scale)
    return a.dtype == b.dtype and torch.equal(a, b)


class Stand:
    """In place of model.py: some function of all that a State holds, in double, the same whatever K is.

    A token reads the window of keys before it, the compressed rows that are complete, and itself. Whatever a wrong rewind
    leaves behind shows in its logits."""

    sources, ratios = [2, 8, 14, 20], {2: 2, 8: 2, 14: 2, 20: 1}

    def __init__(self, c, seed=3, sharp=6.0):
        g = torch.Generator().manual_seed(seed)
        rand = lambda *shape: torch.randn(shape, generator=g, dtype=torch.float64)
        self.c, self.n, self.sharp = c, c.hidden_size, sharp
        embed, head = ((rand(c.vocab_size, self.n)*0.35).bfloat16() for _ in range(2))
        # In the order and type that stage.py gives: (cols, rows), bytes.
        self.dense = {name: ("BF16", (self.n, c.vocab_size), t.view(torch.uint8).flatten())
                      for name, t in (("token_embd.weight", embed), ("output.weight", head))}
        self.cfg = types.SimpleNamespace(kv_source_layers=self.sources, compress_ratios=[self.ratios.get(l, 1) for l in range(40)])
        self.embed, self.head = embed.double(), head.double()
        self.key, self.mix = rand(3, self.n, c.head_dim)*0.3, rand(7, c.head_dim, self.n)*0.8
        self.aux, self.steps = rand(4, self.n, self.n)*0.1, []

    @staticmethod
    def weigh(x):       # both signs, or the mean of many keys hardly moves and the answer is one token over and over
        return 4*torch.cos(1.7*x[:, None] + 0.5)

    def state(self, cap=4096):
        d, most = self.c.head_dim, self.c.sliding_window + dr.KEEP
        zeros = lambda rows, kind: torch.full((rows, d), 7.0, dtype=kind)       # not 0, so that a row never written shows
        s = types.SimpleNamespace(raw={l: zeros(most, torch.half) for l in self.c.window_kv_layers},
                                  comp=[zeros(cap//self.ratios[l], torch.half) for l in self.sources],
                                  parts=[zeros(dr.KEEP + 2, torch.double) for _ in self.sources], length=0, rewinds=[], far=0)
        s.far = 0

        def rewind(length):
            assert 0 <= s.length - length and s.far - length <= dr.KEEP, "too far back"
            s.rewinds.append((s.length, length))
            s.length = length
        s.rewind = rewind
        return s

    def step(self, s, ids):
        c, out = self.c, []
        self.steps.append(list(ids))
        assert 1 <= len(ids) <= 9
        for t in ids:
            p, near = s.length, torch.arange(max(0, s.length - c.sliding_window + 1), s.length + 1)
            h = self.embed[t] + torch.sin(p*(1 + torch.arange(self.n))*0.618)
            for i, l in enumerate(c.window_kv_layers):
                s.raw[l][p % len(s.raw[l])] = (torch.tanh(h@self.key[i])).half()
                h += (s.raw[l][near % len(s.raw[l])].double()*self.weigh(p - near)).mean(0)@self.mix[i]
            for i, l in enumerate(self.sources):
                ratio = self.ratios[l]
                s.parts[i][p % len(s.parts[i])] = torch.tanh(h@self.key[i % 3])*(1 + i)
                if (p + 1) % ratio == 0:
                    s.comp[i][p//ratio] = s.parts[i][torch.arange(p + 1 - ratio, p + 1) % len(s.parts[i])].mean(0).half()
                full = (p + 1)//ratio
                rows = torch.arange(max(0, full - 40), full)
                if full:
                    h += (s.comp[i][rows].double()*self.weigh(rows)).mean(0)@self.mix[3 + i]
            s.length, s.far = p + 1, max(s.far, p + 1)
            index = torch.full((2, TOP), 0xffffffff, dtype=torch.int64)
            for k in range(2):
                rows = torch.arange(p, -1, -2 - k)[:TOP]
                index[k, :len(rows)] = rows
            out.append((h, h@self.head.t()*self.sharp, torch.stack([torch.tanh(h@a) for a in self.aux]), index))
        h, logits, aux, index = (torch.stack(x) for x in zip(*out))
        return logits, View(aux=aux.float(), hidden=h.float(), index=index)

    def prefill(self, s, ids):
        views = []
        for at in range(0, len(ids), 9):
            logits, v = self.step(s, ids[at:at + 9])
            views.append(v)
        self.steps.clear()
        s.far = s.length
        return logits[-1], View(**{k: torch.cat([getattr(v, k) for v in views])[-512:] for k in ("aux", "hidden", "index")})


def target(d, r, state, views, token):
    """The reference's inputs for a draft at state.length, from all the views there have been."""
    c, pos = d.cfg, state.length
    at = pos - c.sliding_window + np.arange(c.sliding_window)
    seen = at >= 0
    fused = np.stack([r._aux_hidden_fusion(views.hidden[p].numpy(), views.aux[p].numpy()) if p >= 0 else np.zeros(c.hidden_size, np.float32)
                      for p in at])
    index = np.where(views.index[pos - 1].numpy() > 2**31, -1, views.index[pos - 1].numpy())
    rows = ref.union_l32_l36_indices(index[0], index[1], c.sparse_topk)
    there = (rows >= 0) & (rows < pos)
    return ref.TargetView(
        anchor_token_id=token, anchor_pos=pos, hidden_l40=views.hidden[pos - 1].numpy(), aux_hiddens=views.aux[pos - 1].numpy(),
        win_kv=np.stack([state.raw[l][at % d.cap].float().numpy() for l in c.window_kv_layers]), win_visible=seen,
        glob_kv=state.comp[3][np.where(there, rows, 0)].float().numpy(), glob_visible=there,
        embed_tokens=d.embed.float().numpy(), lm_head=d.head.float().numpy(), swa_prev_hiddens=fused, swa_prev_positions=np.maximum(at, 0))


def error(d, out, n=8):
    """The largest relative error of a slot's scores: of all tokens in pass 1, and of its candidates behind the tail."""
    worst = 0.0
    for k in range(n):
        mine, his = d.first[k].numpy(), out.pass1_logits[k]
        worst = max(worst, np.linalg.norm(mine - his)/np.linalg.norm(his))
        his = dict(zip(out.tail_cand_ids[k].tolist(), out.tail_scores[k].tolist()))
        both = [(m, his[i]) for i, m in zip(d.cands[k].tolist(), d.scores[k].tolist()) if i in his and m > -np.inf]
        a, b = np.array(both).T
        worst = max(worst, np.linalg.norm(a - b)/np.linalg.norm(b))
    return worst


def chat(kind="exact", products="float", length=60, seed=42, stand=3):
    c = checkpoint(seed)[1]
    m = Stand(c, stand)
    d, s = dr.Drafter(weights(kind, seed), m, "cpu", products), m.state()
    d.care = 0              # the reference's ids, all of them
    ids = torch.randint(0, c.vocab_size, (length,), generator=torch.Generator().manual_seed(stand)).tolist()
    _, v = m.prefill(s, ids)
    return m, d, s, v


@pytest.mark.parametrize("kind", ["exact", "r3"])
def test_the_reference_fixture(kind):
    """The inputs of phase3's golden file. They are not those of a chat: 20 rows at position 12, and an anchor state of its own."""
    c = checkpoint()[1]
    tv, r = ref.make_tiny_target_view(c), reference(kind)
    out = r.forward(tv)
    m = Stand(c)
    m.dense = {"token_embd.weight": ("BF16", None, half(tv.embed_tokens)), "output.weight": ("BF16", None, half(tv.lm_head))}
    d, s = dr.Drafter(weights(kind), m, "cpu", "float"), m.state()
    d.care = 0
    d.ratio, s.length, pos = 0, tv.anchor_pos, tv.anchor_pos          # ratio 0: every row counts as complete
    index = torch.full((pos, 2, TOP), -1)
    index[-1] = torch.arange(c.sparse_topk).reshape(2, TOP)
    index[-1][index[-1] >= int(tv.glob_visible.sum())] = -1
    d.observe(View(aux=torch.from_numpy(tv.aux_hiddens)[None], hidden=torch.from_numpy(tv.hidden_l40)[None], index=index[-1:]), pos)
    anchor = d.fused[pos - 1].clone()
    d.store(torch.from_numpy(tv.swa_prev_hiddens[-pos:]), index, pos)
    with torch.inference_mode():
        d.fused[pos - 1] = anchor
    for i, l in enumerate(c.window_kv_layers):
        s.raw[l][:pos] = torch.from_numpy(tv.win_kv[i, -pos:]).half()
    s.comp[3][:c.sparse_topk] = torch.from_numpy(tv.glob_kv).half()
    # The fixture's keys are BF16 and a State's are half: some lose bits. The reference reads the same ones.
    tv.win_kv = tv.win_kv.astype(np.float16).astype(np.float32)
    tv.glob_kv = tv.glob_kv.astype(np.float16).astype(np.float32)
    out = r.forward(tv)
    assert d.draft(s, tv.anchor_token_id, 8) == out.draft_token_ids.tolist()
    e = error(d, out)
    print(f"fixture, {kind} experts, float products: relative error of the logits {e:.1e}")
    assert e < 2e-5
    np.testing.assert_allclose(d.confidence, out.confidence, rtol=1e-3)


@pytest.mark.parametrize("length", [3, 15, 60, 61, 700])
@pytest.mark.parametrize("kind", ["exact", "r3"])
def test_a_chat_against_the_reference(kind, length):
    m, d, s, v = chat(kind, length=length)
    r, every = reference(kind), v
    if length > 512:
        pad = lambda x: torch.cat([torch.zeros((length - 512, *x.shape[1:]), dtype=x.dtype), x])
        every = View(aux=pad(v.aux), hidden=pad(v.hidden), index=pad(v.index))
    d.observe(v, length)
    worst = 0.0
    for token in (5, 99):
        out = r.forward(target(d, r, s, every, token))
        assert d.draft(s, token, 8) == out.draft_token_ids.tolist()
        worst = max(worst, error(d, out))
    print(f"chat of {length}, {kind} experts, float products: relative error of the logits {worst:.1e}")
    assert worst < 4e-5     # float sums, which differ from one processor to the next


def test_the_products_of_the_live_run():
    """BF16 in and out of the products, r3 experts. A few slots of these random weights are very sensitive: the reference itself
    moves by 5% there when its input moves by 2^-8, against 0.3% elsewhere. So the median is what is held to a limit."""
    same, errors, r = 0, [], reference("r3")
    for stand in range(6):
        m, d, s, v = chat("r3", "bf16", stand=stand)
        d.observe(v)
        out = r.forward(target(d, r, s, v, 5))
        ids = d.draft(s, 5, 8)
        same += next((k for k in range(8) if ids[k] != out.draft_token_ids[k]), 8)      # behind it the inputs differ
        errors += [np.linalg.norm(a - b)/np.linalg.norm(b) for a, b in zip(d.first.numpy(), out.pass1_logits)]
    print(f"BF16 products: {same} of 48 tokens before a first difference, relative error of the logits: median "
          f"{np.median(errors):.1e}, largest {max(errors):.1e}")
    assert np.median(errors) < 0.02 and same >= 24


def test_sweeps_are_the_walk():
    """Whether the slots settle in the first sweeps or not, the ids are those of one slot after another."""
    settled = []
    for stand in range(8):
        m, d, s, v = chat("exact", "float", stand=stand)
        d.observe(v)
        out = reference().forward(target(d, reference(), s, v, 5))
        assert d.draft(s, 5, 8) == out.draft_token_ids.tolist()
        settled.append(d.settled)
    print(f"settled after {dr.SWEEPS} sweeps: {sum(settled)} of 8")
    assert 0 < sum(settled) < 8, "both ways have to be seen"


def test_slots_that_are_hardly_reached_need_not_settle():
    """The sweeps end early only for them: the ids in front are those of one slot after another."""
    saved = 0
    for stand in range(8):
        m, d, s, v = chat("exact", "float", stand=stand)
        d.observe(v)
        want, sure, most = d.draft(s, 5, 8), d.confidence, d.sweeps
        for care in (0.001, 0.2, 2.0):
            d.care = care
            got = d.draft(s, 5, 8)
            same = next((k for k in range(8) if got[k] != want[k]), 8)
            assert d.sweeps <= most and same > min(d.sweeps, 6)
            assert same == 8 or np.prod(sure[:same]) < care
            saved += most - d.sweeps
    assert saved > 0


def test_the_sweeps_end_where_nothing_more_can_change():
    """settle() alone, with sweeps made up: which slots are final, and when it asks for another one."""
    d = types.SimpleNamespace(care=0.3)

    def sweeps(n, *rows):
        rows, asked = [torch.tensor(r, dtype=torch.float64) for r in rows], []

        def again():
            asked.append(1)
            return rows[len(asked)]
        dr.Drafter.settle(d, lambda: rows[0], again, n)
        return len(asked)
    row = lambda sure, stay: [[0]*len(sure), sure, stay]
    end = row([0.9]*5, [1]*5)
    assert sweeps(5, end) == 0 and d.settled
    assert sweeps(5, row([0.9]*5, [1, 1, 1, 0, 1]), end) == 1 and not d.settled         # the last one, reached with 0.66
    assert sweeps(5, row([0.9, 0.5, 0.5, 0.9, 0.9], [1, 1, 0, 1, 1])) == 0              # reached with 0.23
    assert sweeps(5, row([0.9]*5, [1, 1, 1, 1, 0])) == 0                                # nothing behind the one that moved
    assert sweeps(5, row([0.9]*5, [1, 0, 0, 0, 0]), row([0.9]*5, [1, 1, 1, 0, 0]), end) == 2


def test_a_shorter_draft_is_the_start_of_a_longer_one():
    _, d, s, v = chat("r3", "float")
    d.observe(v)
    ids = d.draft(s, 5, 8)
    assert [d.draft(s, 5, n) for n in range(1, 9)] == [ids[:n] for n in range(1, 9)]
    with pytest.raises(ValueError):
        d.draft(s, 5, 9)


@pytest.mark.parametrize("back", [1, 7, 32])
def test_a_rewind_is_as_if_it_had_not_been(back):
    """Tokens run and taken back leave no trace in a draft, at every position of the rings."""
    m, d, s, v = chat("r3", "float", length=77)
    d.observe(v)
    for start in range(3):
        plain = d.draft(s, 5, 8)
        at = s.length
        for k in range(0, back, 8):
            _, w = m.step(s, [1]*min(8, back - k))
            d.observe(w)
        s.rewind(at)
        d.rewind(at)
        assert d.draft(s, 5, 8) == plain
        fresh = dr.Drafter(d.w, m, "cpu", "float")
        fresh.care = 0
        fresh.observe(v)
        for w in range(start):
            fresh.observe(kept[w])
        assert fresh.draft(s, 5, 8) == plain
        if not start:
            kept = []
        _, w = m.step(s, [9, 4, 2, 8, 8])
        s.far = s.length            # accepted: no further back than this from here
        kept.append(w)
        d.observe(w)


def test_what_cannot_be_drafted_is_refused():
    m, d, s, v = chat()
    d.observe(v)
    m.step(s, [1])
    with pytest.raises(ValueError, match="the model is at"):
        d.draft(s, 1, 2)
    with pytest.raises(ValueError, match="cannot go"):
        d.rewind(d.length + 1)
    with pytest.raises(ValueError, match="cannot go"):
        d.rewind(d.low - 1)


@pytest.mark.parametrize("groups", [0, 3])
def test_fp8_products(groups):
    """Every one of the 254 numbers, scales near both ends, widths that are no multiple of 256 or 32, one matrix and groups."""
    from blood.phase3 import convert_dspine2 as cv
    _, d, _, _ = chat()
    g, rows, cols = np.random.default_rng(5), 48, 304
    n = max(1, groups)
    codes = g.integers(0, 255, (n*rows, cols), np.uint8)
    codes[codes == 0x7f] = 0
    scale = g.integers(100, 135, ((n*rows + 31)//32, (cols + 31)//32), np.uint8)
    wide = torch.from_numpy(cv.bf16_u16_to_f32(cv.dequant_fp8_block32_to_bf16(codes, scale))).double().reshape(n, rows, cols)
    x = torch.from_numpy(g.standard_normal((n, 21, cols)).astype(np.float32))
    w = dr.Fp8(torch.from_numpy(codes).reshape((n, rows, cols) if groups else (rows, cols)), torch.from_numpy(scale))
    got, want = d.product(w, x if groups else x[0]), x.double()@wide.transpose(1, 2)
    size = x.double().abs()@wide.abs().transpose(1, 2)
    assert float(((got if groups else got[None]) - want).abs().div(size).max()) < 1e-6


def test_the_small_output_matrix():
    """pack_r3 writes what mode_b_bench reads, near the original, and its kernel gives the product with the quantized states."""
    m = torch.randn((128, 128), generator=torch.Generator().manual_seed(2))*torch.logspace(-3, 1, 128)[:, None]
    whole, unit = mb.decode(dr.pack_r3(m).flatten(), 128, 128)
    back = (whole*unit[:, :, None]).transpose(0, 1).reshape(128, 128)
    miss = (back - m).norm(dim=1)/m.norm(dim=1)
    assert float(miss.max()) < 0.25 and float(miss.mean()) < 0.2
    _, d, _, _ = chat()
    d.rough, d.cfg = dr.pack_r3(m), types.SimpleNamespace(vocab_size=128)
    x = torch.randn(3, 128)
    q, step = mb.quantize(x)
    want = (q.reshape(3, 4, 32)*step[:, :, None]).reshape(3, 128)@back.t()
    np.testing.assert_allclose(d.roughly(x).numpy(), want.numpy(), atol=1e-4*float(want.abs().max()))


def test_the_steps_of_a_cache_key():
    x = np.concatenate([np.random.default_rng(1).standard_normal((400, 32))*s for s in (1e-6, 1e-3, 0.3, 1, 500)]).astype(np.float32)
    x[0] = 0
    x[1, :4] = 448, 1, 0.5, -448
    np.testing.assert_array_equal(dr.cache_fp8(torch.from_numpy(x)).numpy(), ref.quantize_cache_fp8(x))
    np.testing.assert_array_equal(chat()[1].cached(torch.from_numpy(x), torch.empty(x.shape)).numpy(), ref.quantize_cache_fp8(x))


def test_kernels_in_place_of_many_operations():
    d, g = chat()[1], torch.Generator().manual_seed(4)
    rand = lambda *shape: torch.randn(shape, generator=g)
    near = lambda a, b: np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=3e-6, atol=3e-6)
    for size in (16, 128):
        x, w = rand(5, size)*torch.logspace(-3, 3, 5)[:, None], rand(size)
        near(d.norm(x, w, 1e-6), dr.norm(x, w, 1e-6))
        near(d.norm(x, None, 1e-6), dr.norm(x, 1.0, 1e-6))
    angle = rand(5, 4).cos(), rand(5, 4).sin()
    for shape in ((5, 16), (5, 3, 16), (5, 8)):
        x = rand(*shape)
        for back in (False, True):
            near(d.turn(x, angle, back), dr.turn(x, angle, back))
    x, y, m = rand(5, dr.HC, 16), rand(5, 16), rand(5, 24)
    near(d.collapse(x, m), torch.einsum("ta,tac->tc", m[:, :4], x))
    near(d.spread(y, x, m), torch.einsum("tc,ta->tac", y, m[:, 4:8]) + torch.einsum("tfa,tfc->tac", m[:, 8:].reshape(5, 4, 4), x))


def test_the_models_expert_kernels_give_the_same_bits():
    from blood.colab.hybrid.fast import FastKernels
    m, d, s, v = chat("r3", "bf16")
    other = dr.Drafter(weights("r3"), m, "cpu", "bf16", fast=FastKernels("cpu"), small={})
    other.care = 0
    d.observe(v)
    other.observe(v)
    for token in (5, 99, 17):
        assert d.draft(s, token, 8) == other.draft(s, token, 8) and d.confidence == other.confidence
        assert same(d.base, other.base) and same(d.scores, other.scores)


@pytest.mark.parametrize("kind", ("fast8", "pair4"))
def test_products_in_small_formats(kind):
    """The numbers the format holds times eight-bit inputs, for one matrix, some of its rows and groups; and FP8 is packed as it is."""
    from blood.colab.hybrid.fast import FastKernels
    from blood.phase3 import convert_dspine2 as cv
    fast, g = FastKernels("cpu"), np.random.default_rng(6)
    _, d, _, _ = chat()
    d.lut = fast._pair4_lut
    codes, scale = g.integers(0, 127, (3*48, 320), np.uint8) | g.integers(0, 2, (3*48, 320), np.uint8) << 7, g.integers(110, 125, (5, 10), np.uint8)
    codes[codes & 0x7f == 0x7f] = 0
    wide = dr.whole(dr.Fp8(torch.from_numpy(codes), torch.from_numpy(scale)))
    np.testing.assert_array_equal(wide.float().numpy(), cv.bf16_u16_to_f32(cv.dequant_fp8_block32_to_bf16(codes, scale)))
    small = dr.Small.pack(wide, kind, fast)
    held = fast.dequant_dense(fast.pack_dense(wide, kind))
    assert small.shape == (144, 320) and float((held - wide.float()).norm()/wide.float().norm()) < (0.01 if kind == "fast8" else 0.15)
    for tokens in (1, 5, 21):
        x = torch.from_numpy(g.standard_normal((tokens, 3, 320)).astype(np.float32))
        top = x.reshape(tokens, 3, 10, 32).abs().amax(3, keepdim=True)
        eight = (torch.round(x.reshape(tokens, 3, 10, 32)*(127/top))*(top/127)).reshape(x.shape)
        for got, w, y in ((d.product(small, x[:, 0]), held, eight[:, 0]), (d.product(small[:48], x[:, 1]), held[:48], eight[:, 1])):
            assert float((got - y@w.t()).abs().max()) < 1e-4*float((y.abs()@w.abs().t()).max())
        got = d.product(dr.Small.pack(wide.reshape(3, 48, 320), kind, fast), x.transpose(0, 1))
        want = torch.einsum("tgc,grc->gtr", eight, held.reshape(3, 48, 320))
        assert got.shape == want.shape and float((got - want).abs().max()) < 1e-4*float(want.abs().max())*10


def test_a_draft_with_small_matrices():
    """Every part has some, and the last states are near those of the exact ones. Factors 0.4% off in the vectors alone move them by 1%."""
    from blood.colab.hybrid.fast import FastKernels
    m, d, s, v = chat("r3", "bf16")
    other = dr.Drafter(weights("r3"), m, "cpu", "bf16", fast=FastKernels("cpu"), small=dict.fromkeys(dr.LARGE, "fast8"))
    names = [k for k, w in other.t.items() if isinstance(w, dr.Small)]
    assert all(any(x in k for x in part for k in names) for part in dr.LARGE.values()) and len(names) == len(other.small)
    d.observe(v)
    other.observe(v)
    d.draft(s, 5, 8), other.draft(s, 5, 8)
    assert 0 < float((d.base - other.base).norm()/d.base.norm()) < 0.1


def test_the_union_of_two_lists():
    d = chat()[1]
    g = np.random.default_rng(2)
    for most in (5, 12, 15, 20, 24, 30):
        for _ in range(20):
            a, b = (np.where(np.arange(12) < g.integers(0, 13), g.permutation(16)[:12], -1) for _ in range(2))
            got, away = torch.empty(most, dtype=torch.int64), torch.empty((2, most + 2), dtype=torch.uint8)
            d.kernel("listed", got, 256, torch.tensor([0, 11, 0]), torch.from_numpy(np.stack([a, b])), 1, 12, most, 0, 2, 1, 9, away)
            got = got.numpy()
            np.testing.assert_array_equal(away[:, :most].numpy(), [(got < 0) | (got > 8)]*2)
            assert away[:, most:].tolist() == [[0, 1], [0, 0]]
            want = ref.union_l32_l36_indices(a, b, most)
            np.testing.assert_array_equal(got[:len(want)], want)
            assert (got[len(want):] == -1).all()


def test_an_r3_expert_is_what_stage_packs():
    from blood.colab import stage
    from blood.phase3 import convert_dspine2 as cv
    g = np.random.default_rng(3)
    w, s = g.integers(0, 256, (32, 32), np.uint8), g.integers(110, 125, (32, 2), np.uint8)
    slow = np.frombuffer(cv.pack_mxfp4_interleaved_to_gguf(w, s), np.uint8)
    np.testing.assert_array_equal(dr.gguf_mxfp4(w, s).reshape(-1), slow)
    assert len(stage.pack3_from_mxfp4(slow, 32, 64)) == mb.r3_size(32, 64)


@pytest.fixture
def hub():
    """The tiny checkpoint behind HTTP with ranges, as two files, and its pins."""
    path = checkpoint()[0]
    files = {p.name: p.read_bytes() for p in path.iterdir()}
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_GET(self):
            data = files[self.path[1:]]
            a, b = self.headers["Range"][6:].split("-")
            b = min(int(b), len(data) - 1)
            asked.append(self.path)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(b + 1 - int(a)))
            self.end_headers()
            self.wfile.write(data[int(a):b + 1])
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pins = [dict(name=k, size=len(x), sha=hashlib.sha256(x).hexdigest()) for k, x in sorted(files.items())]
    yield f"http://127.0.0.1:{server.server_port}/", pins, files
    server.shutdown()


def test_weights_from_another_process():
    """What holder.py would pass on, through its description's types and shapes, gives the same drafter."""
    w = weights("r3")
    layout = w.layout()
    assert {kind for kind, _, _ in layout.dense.values()} == {"F32"}
    got = dr.Weights.from_layout(layout)
    assert got.t.keys() == w.t.keys() and all(same(got.t[k], w.t[k]) for k in w.t)
    m, d, s, v = chat("r3", "float")
    d.observe(v)
    other = dr.Drafter(got, m, "cpu", "float")
    other.care = 0
    other.observe(v)
    assert d.draft(s, 5, 8) == other.draft(s, 5, 8) and got.bytes() == w.bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_warps_give_what_the_host_gives():
    """The kernels whose threads work together are written twice. Sizes with and without a remainder of 256 threads."""
    from blood.colab.hybrid.fast import FastKernels
    g, sides = torch.Generator().manual_seed(4), []
    x, w, m = torch.randn(5, 20480, generator=g), torch.randn(20480, generator=g), torch.randn(48, 1056, generator=g)
    for where in ("cpu", "cuda"):
        d = types.SimpleNamespace(device=torch.device(where), small=[1], seen=None)
        d.module, d.launch = dr.kernels(d.device)
        fast = FastKernels(where)
        d.lut = fast._pair4_lut
        for name in ("kernel", "eight", "product", "norm"):
            setattr(d, name, types.MethodType(getattr(dr.Drafter, name), d))
        out = []
        for size in (32, 128, 1056, 5120, 20480):
            for scale in (w[:size].to(where), None):
                y = d.norm(x[:, :size].to(where), scale, 1e-6)
                out += [y, *(a.float() for a in d.seen[1:])]
        for kind in ("fast8", "pair4"):
            out.append(d.product(dr.Small.pack(m.to(where), kind, fast), x[:, :1056].to(where)))
        raw = x[:, :24].to(where).contiguous()
        out.append(d.kernel("mix", torch.empty_like(raw), 5, raw, w[:24].to(where).contiguous(), w[24:27].to(where).contiguous(), 1e-6, 39))
        for most in (128, 768):
            d.cfg = types.SimpleNamespace(top_k=3)
            out.append(d.kernel("route", torch.empty((3, 15), dtype=torch.int32, device=where), 256*5, x[:, :most].to(where).contiguous(),
                                w[:most].to(where).contiguous(), most, 3, 15, 1.5)[:2].float())
        y = x[:, :1056].to(where).contiguous()
        d.seen = None
        out += [a.float() for a in d.eight(y)]
        hide = torch.arange(4505).reshape(5, 901) % 7 == 2
        out.append(d.kernel("soft", torch.empty(30, 901, device=where), 256*30, *(a.to(where).contiguous() for a in (
            x[:, :5406].reshape(30, 901), hide, w[:6])), 6, 901, 3.0))
        sides.append([a.cpu() for a in out])
    for a, b in zip(*sides):
        whole = bool((a == a.round()).all())
        assert float((a - b).abs().max()) <= (1 if whole else 3e-6*float(a.abs().max()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("length", [3, 60, 700])
def test_on_the_gpu_with_graphs(length, monkeypatch):
    """The same comparison with the reference as on the CPU, by recorded graphs, and again after the model has gone on."""
    c, m = checkpoint()[1], Stand(checkpoint()[1])
    s = m.state()
    ids = torch.randint(0, c.vocab_size, (length,), generator=torch.Generator().manual_seed(3)).tolist()
    _, v = m.prefill(s, ids)
    pad = lambda x: torch.cat([torch.zeros((max(0, length - 512), *x.shape[1:]), dtype=x.dtype), x])
    every, cuda = View(**{k: pad(x) for k, x in vars(v).items()}), torch.device("cuda")
    there = types.SimpleNamespace(raw={l: t.to(cuda) for l, t in s.raw.items()}, comp=[t.to(cuda) for t in s.comp], length=length)
    m.dense = {k: (kind, shape, t.to(cuda)) for k, (kind, shape, t) in m.dense.items()}
    d = dr.Drafter(dr.Weights.from_dir(checkpoint()[0], "cuda"), m, "cuda", "float")
    d.care = 0
    d.observe(View(**{k: x.to(cuda) for k, x in vars(v).items()}), length)
    r = reference("r3")
    worst = 0.0
    for round in range(3):
        for token in (5, 99):
            tv = target(types.SimpleNamespace(cfg=c, cap=d.cap, embed=d.embed.cpu(), head=d.head.cpu()), r, s, every, token)
            out = r.forward(tv)
            assert d.draft(there, token, 8) == out.draft_token_ids.tolist()
            if d.settled:           # else the scores are those of the second graph
                first, cands, scores = (x.cpu() for x in d.graphs[8][2])
                worst = max(worst, error(types.SimpleNamespace(first=first, cands=cands, scores=scores), out))
        _, w = m.step(s, [1, 2, 3, 4, 5])
        s.rewind(s.length - 2)
        d.observe(View(**{k: x.to(cuda) for k, x in vars(w).items()}))
        d.rewind(s.length)
        every = View(**{k: torch.cat([getattr(every, k), getattr(w, k)[:3]]) for k in vars(w)})
        for a, b in [(there.raw[l], s.raw[l]) for l in s.raw] + list(zip(there.comp, s.comp)):
            a.copy_(b)
        there.length = s.length
    print(f"GPU, chat of {length}, r3 experts, float products, graphs: relative error of the logits {worst:.1e}")
    # Six drafts, and other rounding than the CPU's: more than there, and far below what BF16 products do (1e-2).
    assert len(d.graphs) == 1 and worst < 1e-4

    # A draft that fails leaves no kernel queued that reads or writes the host's memory.
    def fail(*_):
        raise RuntimeError("no draft")

    waits, real = [], torch.cuda.synchronize
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: (waits.append(1), real(*a))[1])
    monkeypatch.setattr(d, "settle", fail)
    with pytest.raises(RuntimeError, match="no draft"):
        d.draft(there, 5, 8)
    assert waits == [1]


def test_loading_from_the_network(hub):
    url, pins, files = hub
    w, want = dr.Weights.from_hub("cpu", url, pins), weights("r3")
    assert w.t.keys() == want.t.keys() and all(same(w.t[k], want.t[k]) for k in w.t)
    assert all(torch.equal(a, b) for a, b in zip(w.experts, want.experts)) and w.bytes() == want.bytes()


def test_a_changed_file_is_refused(hub):
    url, pins, files = hub
    name = next(k for k in files if k.endswith(".safetensors"))
    files[name] = files[name][:-1] + bytes([files[name][-1] ^ 1])
    with pytest.raises(Exception, match="(?i)sha"):
        dr.Weights.from_hub("cpu", url, pins)
