"""Speculative decoding is greedy decoding, with the stand-in for the model of test_drafter.py, whatever the drafter says."""
import json
import random
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest
import torch

from blood.colab.hybrid import generate as gen
from blood.colab.hybrid.test_drafter import Stand, chat, checkpoint, weights
from blood.colab.hybrid import drafter as dr

PROMPT = random.Random(4).choices(range(128), k=37)


def prefill(model, layout, state, ids, progress=None):
    return model.prefill(state, ids)


def greedy(model, ids, count):
    """The plain way: one token a step, no drafter, nothing taken back."""
    s = model.state()
    logits, _ = model.prefill(s, ids)
    out = [int(logits.argmax())]
    while len(out) < count:
        out.append(int(model.step(s, out[-1:])[0][0].argmax()))
    return out


class Told:
    """A drafter that is told what to say, and checks that it is kept at the model's position."""

    def __init__(self, say, base, chance=0.7):
        self.say, self.base, self.length, self.chance, self.confidence = say, base, 0, chance, []

    def observe(self, view, end=None):
        self.length = self.length + len(view.hidden) if end is None else end

    def rewind(self, length):
        assert self.length - 9 <= length <= self.length
        self.length = length

    def draft(self, state, token, n):
        assert state.length == self.length
        out = self.say(self.length + 1 - self.base, n)
        assert len(out) == n
        self.confidence = [self.chance]*n
        return out


def drafters(want, base):
    g = random.Random(1)
    right = lambda at, n: [want[i] if i < len(want) else 0 for i in range(at, at + n)]
    wrong = lambda at, n: [(t + 1) % 128 for t in right(at, n)]
    dice = lambda at, n: [t if g.random() < 0.7 else g.randrange(128) for t in right(at, n)]
    return {"right": Told(right, base, 0.99), "wrong": Told(wrong, base, 0.01), "random": Told(dice, base)}


@pytest.fixture(scope="module")
def model():
    return Stand(checkpoint()[1], seed=8)


@pytest.fixture(scope="module")
def want(model):
    out = greedy(model, PROMPT, 90)
    assert len(set(out)) > 20, "a test with a dull sequence says little"
    return out


@pytest.mark.parametrize("fixed", [None, 0, 1, 2, 3, 5, 8])
@pytest.mark.parametrize("kind", ["right", "wrong", "random"])
@pytest.mark.parametrize("length", [36, 37])       # rows of two tokens: complete at the end of the prompt, and not
def test_speculative_is_greedy(model, kind, fixed, length):
    want = greedy(model, PROMPT[:length], 80)
    d, s = drafters(want, length)[kind], model.state()
    run = gen.answer(model, None, s, d, PROMPT[:length], prefill, policy=gen.Policy(fixed), limit=80, reference=want)
    assert run.ids == want and run.compared() == dict(compared=80, equal=True, first_difference=None)
    assert s.length == length + 79          # the last token is chosen and not run
    if fixed is not None:
        if kind == "right":
            assert len(run.passes) == -(-79//(fixed + 1))
        if kind == "wrong":
            assert len(run.passes) == 79 and all(p[1] == 0 for p in run.passes)
    back = [a - b for a, b in s.rewinds]
    if kind == "random" and fixed == 8:     # odd and even ways back, from and to both halves of a row
        assert {(a % 2, b % 2) for a, b in s.rewinds if a != b} == {(0, 0), (0, 1), (1, 0), (1, 1)} and 8 in back


def test_what_is_taken_back_leaves_no_trace(model, want):
    """The state behind the loop is that of a plain run, in every row and key a later token can read."""
    a, b = model.state(), model.state()
    gen.answer(model, None, a, drafters(want, len(PROMPT))["random"], PROMPT, prefill, policy=gen.Policy(5), limit=61)
    model.prefill(b, PROMPT + want[:60])
    assert a.length == b.length == len(PROMPT) + 60
    near = torch.arange(a.length - model.c.sliding_window, a.length)
    for l in a.raw:
        at = near % len(a.raw[l])
        assert torch.equal(a.raw[l][at], b.raw[l][at])
    for i, l in enumerate(model.sources):
        rows = a.length//model.ratios[l]
        assert torch.equal(a.comp[i][:rows], b.comp[i][:rows])


def test_the_stand_in_notices(model, want):
    """One wrong key of the window or row of a source changes the logits, so the tests above would show it."""
    def logits(harm=None):
        s = model.state()
        model.prefill(s, PROMPT + want[:20])
        if harm:
            t, at = harm(s)
            t[at] = -t[at]
        return model.step(s, [want[20]])[0]
    right, last = logits(), len(PROMPT) + 19
    for l in model.c.window_kv_layers:
        for back in (0, 14):
            assert not torch.equal(logits(lambda s: (s.raw[l], (last - back) % len(s.raw[l]))), right)
    for i, l in enumerate(model.sources):
        assert not torch.equal(logits(lambda s: (s.comp[i], last//model.ratios[l] - 1)), right)


@pytest.mark.parametrize("products", ["float", "bf16"])
def test_with_the_real_drafter(model, want, products):
    """Random weights guess badly. That the guesses are the drafter's own is seen from a fresh one that has only observed."""
    d, s = dr.Drafter(weights("r3"), model, "cpu", products), model.state()
    run = gen.answer(model, None, s, d, PROMPT, prefill, policy=gen.Policy(4), limit=40)
    assert run.ids == want[:40] and d.length == s.length == len(PROMPT) + 39
    s2, fresh = model.state(), dr.Drafter(weights("r3"), model, "cpu", products)
    at = d.length - len(PROMPT)
    _, view = model.prefill(s2, PROMPT + want[:at])
    fresh.observe(view)
    s.rewind(d.length)
    assert d.draft(s, want[at], 8) == fresh.draft(s2, want[at], 8)


def test_the_drafter_waits_for_the_cold_worker():
    """Work that asks the driver for something while the worker still needs it can hang."""
    calls = []
    held = types.SimpleNamespace(moe=types.SimpleNamespace(synchronize=lambda: calls.append("worker")))
    assert gen.checked(held, torch.eye(4)[2], None, lambda: calls.append("drafter"))[0][0] == 2 and calls == ["worker", "drafter"]


@pytest.mark.parametrize("fixed", [0, 3, 8])
def test_the_end_of_an_answer(model, want, fixed):
    """An end token stops the answer even in the middle of accepted guesses, and max-tokens is exact."""
    at = next(i for i in range(20, 60) if want[i] not in want[:i])
    s = model.state()
    run = gen.answer(model, None, s, drafters(want, len(PROMPT))["right"], PROMPT, prefill, policy=gen.Policy(fixed), limit=80, eos=(want[at],))
    assert run.ids == want[:at + 1]
    for limit in (1, 2, 7, 8, 9, 10):
        run = gen.answer(model, None, model.state(), drafters(want, len(PROMPT))["right"], PROMPT, prefill, policy=gen.Policy(fixed), limit=limit)
        assert run.ids == want[:limit]


def test_the_first_difference(model, want):
    """Reported with its margin, and once only."""
    other = list(want)
    other[23] = (want[23] + 5) % 128
    other[40] = (want[40] + 5) % 128
    run = gen.answer(model, None, model.state(), drafters(want, len(PROMPT))["random"], PROMPT, prefill, limit=60, reference=other)
    d = run.compared()["first_difference"]
    s = model.state()
    logits, _ = model.prefill(s, PROMPT + want[:23])
    assert (d["index"], d["ours"], d["theirs"]) == (23, want[23], other[23]) and run.ids == want[:60]
    assert d["margin"] == pytest.approx(float(logits[want[23]] - logits[other[23]])) and d["margin"] >= d["margin_to_second"] > 0


def test_the_number_of_guesses():
    """HF, 210,000 tokens: 15.0 ms for one token, 17.8 for two, 33.7 for nine."""
    def policy(fixed=None):
        p = gen.Policy(fixed)
        for k, step in enumerate((15.0, 17.8, 19.8, 21.6, 23.2, 25.2, 29.8, 31.6, 33.7)):
            p.time(k, step, 4.6 if k else 0.0, 1)
        return p
    assert [policy().cut([x]*5) for x in (0.99, 0.05)] == [5, 0] and policy().cut([0.95, 0.9, 0.1, 0.9, 0.9]) == 2
    p = policy()
    assert p.choose() == 5 and p.choose(3) == 3 and p.choose(-1) == 0 and p.cut([0.99]*5) == 5 and p.choose() == 8
    assert policy(5).choose() == 5 and policy(5).choose(2) == 2 and policy(4).cut([0.01]*4, [0, 99, 99, 99, 99]) == 4
    with pytest.raises(ValueError):
        gen.Policy(9)
    # Rows from the disk are lost with a wrong guess only.
    sure = [0.95, 0.7, 0.7]
    assert policy().cut(sure, [0, 0, 0, 0]) == 3 and policy().cut(sure, [0, 0, 48, 48]) == 1 and policy().cut(sure, [48, 0, 0, 0]) == 3
    for _ in range(99):
        p.learn(0, 1, 0.5, 0.5, 0.0, 48)        # a disk that is much faster than thought
    assert p.read_ms < 0.05 and p.reads > 40
    # Steps that take longer than the calibration said, whatever is spent on them beside.
    p = policy()
    p.cut([0.9]*5)
    for _ in range(9):
        p.learn(3, 4, 21.6 + 8, 0.0, 5.0)
    assert p.report()["step_ms_by_K"][4] == pytest.approx(29.6, abs=1) and p.report()["step_ms_by_K"][5] > 28


def test_the_store_and_the_draft(model, want):
    """The disk begins with a token's rows before the draft, and the host's time between two passes is known."""
    seen = []

    class Disk:
        def ahead(self, ids, history):
            seen.append((list(ids), state.length))
    model.engram, state, base, report = Disk(), model.state(), len(PROMPT), gen.Report(None)
    state.history = lambda: []
    try:
        run = gen.answer(model, None, state, drafters(want, base)["right"], PROMPT, prefill, limit=60, report=report, policy=gen.Policy(4))
    finally:
        del model.engram
    assert run.ids == want[:60] and seen[0] == (want[:1], base) and all(want[at - base] == ids[0] for ids, at in seen)
    assert all(len(p) == 7 and p[6] >= 0 for p in run.passes) and report["host_ms_between_passes_median"] < 5
    assert report["tokens_mean_by_K"][5] == 5 and len(run.confidence) == len(run.passes)


def test_rows_from_the_disk(model, want):
    """An Engram that tells what is missing: the same tokens come out, and the waits have their place."""
    class Disk:
        stood = 0.0

        def missing(self, ids, history):
            self.stood += 0.004
            return [48*(k + 1) for k in range(len(ids))]

        def stats(self):
            return dict(reads=0, waited=self.stood, reads_a_second=0)
    assert gen.missing(Disk(), [1, 2, 3], []) == [48]*3
    assert gen.missing(object(), [1], []) is None
    model.engram, report, state = Disk(), gen.Report(None), model.state()
    state.history = lambda: []
    try:
        run = gen.answer(model, None, state, drafters(want, len(PROMPT))["random"], PROMPT, prefill, limit=60, report=report)
    finally:
        del model.engram
    assert run.ids == want[:60]
    assert report["policy"]["engram_reads_a_token"] > 5 and report["decode_engram"]["waited"] > 0


def test_a_signal_ends_it_cleanly():
    import os
    import signal
    before, done = signal.getsignal(signal.SIGTERM), []
    with pytest.raises(SystemExit) as e:
        with gen.ending():
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                signal.pause()
            finally:
                os.kill(os.getpid(), signal.SIGTERM)    # does not end the closing
                done.append(1)
    assert e.value.code == 143 and done == [1] and signal.getsignal(signal.SIGTERM) is before


def test_auto_finds_out_what_the_drafter_is_worth(model, want):
    """With steps whose time does not depend on K a good drafter gets long drafts, a useless one short ones when they cost time."""
    def times(kind, step, draft):
        p = gen.Policy()
        p.time = types.MethodType(lambda self, n, a, b, share: gen.Policy.time(self, n, step(n + 1), draft if n else 0.0, share), p)
        p.learn = types.MethodType(lambda self, n, kept, *_: gen.Policy.learn(self, n, kept, step(n + 1), beside=draft), p)
        run = gen.answer(model, None, model.state(), drafters(want, len(PROMPT))[kind], PROMPT, prefill, policy=p, limit=90)
        assert run.ids == want
        return [q[0] for q in run.passes]
    assert set(times("right", lambda k: 40, 3)[1:-2]) == {8}
    last = times("wrong", lambda k: 40 + 6*k, 3)[-20:]
    assert sorted(last)[10] == 0


def test_the_worker_ends_before_a_read(model, want):
    """A read that blocks in the driver behind a step hung on a GPU while the cold worker still had copies to send."""
    class Experts:
        def __init__(self):
            self.open = 0

        def synchronize(self):
            self.open = 0
    moe, step, read = Experts(), model.step, gen.best

    def stepped(*a):
        moe.open += 1
        return step(*a)

    def reading(*a):
        assert not moe.open
        return read(*a)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(model, "moe", moe, raising=False)
        m.setattr(model, "step", stepped)
        m.setattr(gen, "best", reading)

        def before(*a):                 # does not go through the experts
            out = prefill(*a)
            moe.open = 0
            return out
        run = gen.answer(model, None, model.state(), drafters(want, len(PROMPT))["random"], PROMPT, before, limit=30)
    assert run.ids == want[:30]


def test_the_times_of_the_prompt(tmp_path):
    """What the prefill stood still for is the disk's, the rest the GPU's."""
    def slow(model, layout, state, ids, progress):
        for layer in range(2):
            progress(dict(part=0, parts=1, layer=layer, spent={"waiting for the Engram disk": 0.5*layer}))
        return "logits", "view"
    report, log = gen.Report(None), tmp_path/"log"
    assert gen.prompted(slow, report, log)(None, None, None, [1]) == ("logits", "view")
    assert report["prefill_disk_s"] == 0.5 and report["prefill_gpu_s"] == report["prefill_s"] - 0.5 and len(log.read_text().splitlines()) == 2


def test_references(tmp_path):
    f = tmp_path/"r.json"
    for text, name in (("[3, 4]", ""), ('{"token_ids": [3, 4]}', ""), ('{"short": [3, 4], "long": [5]}', ":short"), ("3, 4\n", "")):
        f.write_text(text)
        assert gen.read_reference(f"{f}{name}") == [3, 4]
    f.write_text('{"short": [3]}')
    with pytest.raises(ValueError, match="it has short"):
        gen.read_reference(str(f))


def test_the_command(model, want, tmp_path, monkeypatch):
    """From arguments to JSON, with the stand-in behind load(). The JSON is there after every phase, also after one that fails."""
    module = types.ModuleType("blood.colab.hybrid.prefill")
    module.prefill = prefill
    monkeypatch.setitem(sys.modules, "blood.colab.hybrid.prefill", module)
    (tmp_path/"prompt.json").write_text(json.dumps(PROMPT))
    (tmp_path/"ref.json").write_text(json.dumps(want[:50]))
    out = tmp_path/"out.json"
    codec = types.SimpleNamespace(eos_id=-1, tokenizer=types.SimpleNamespace(decode=lambda ids, **_: " ".join(map(str, ids))))
    seen = []

    def load(a, report, closing, tokens):
        assert tokens >= len(PROMPT) + 30
        seen.append(json.loads(out.read_text()))
        return model, None, dr.Drafter(weights("r3"), model, "cpu"), None, model.state
    argv = ["--prompt", str(tmp_path/"prompt.json"), "--max-tokens", "30", "--draft", "3", "--reference", str(tmp_path/"ref.json"), "--json", str(out)]
    assert gen.main(argv, load, codec) == 0
    r = json.loads(out.read_text())
    assert [p["name"] for p in seen[0]["phases"]] == ["prompt"]
    assert [p["name"] for p in r["phases"]] == ["prompt", "prefill", "calibrate", "decode"]
    assert all("ram_available_bytes" in p for p in r["phases"])
    assert r["token_ids"] == want[:30] and r["token_ids_sha256"] == gen.digest(want[:30]) and r["reference"]["equal"]
    assert r["tokens_a_pass"] == pytest.approx(29/r["passes"]) and r["decode_tok_s"] == pytest.approx(29/r["decode_s"])
    for key in ("time_to_first_token_s", "prefill_tok_s", "draft_ms_median", "step_ms_median_by_K", "text"):
        assert r[key]

    def broken(*_):
        raise RuntimeError("no such luck")
    monkeypatch.setattr(model, "step", broken)
    with pytest.raises(RuntimeError):
        gen.main(argv, load, codec)
    r = json.loads(out.read_text())
    assert "no such luck" in r["error"] and r["prompt_tokens"] == len(PROMPT)


@pytest.mark.parametrize("length", (1, 8, 9, 10, 37))
def test_a_short_prompt_through_steps(model, length):
    """The same state, logits and views as those of prefill(), the experts open before it, and the same answer."""
    ids, (a, b), report, order = PROMPT[:length], (model.state(), model.state()), gen.Report(None), []
    logits, view = model.prefill(a, ids)
    got, seen = gen.stepped(report)(model, None, b, ids)
    assert torch.equal(got, logits) and a.length == b.length and report["prefill_steps"] == -(-length//9)
    assert all(torch.equal(getattr(view, k), getattr(seen, k)[-512:]) for k in ("aux", "hidden", "index"))
    with pytest.raises(ValueError, match="has tokens"):
        gen.stepped(report)(model, None, b, ids)
    first = gen.saved(gen.stepped(report), "unused", report)
    assert first.through_experts and not getattr(gen.prompted(prefill, report), "through_experts", False)
    run = gen.answer(model, None, model.state(), dr.Drafter(weights("r3"), model, "cpu"), ids, gen.stepped(report), limit=20, report=report,
                     moe=lambda: order.append(model.step))
    assert run.ids == greedy(model, ids, 20) and len(order) == 1 and [p["name"] for p in report["phases"]][:2] == ["open experts", "prefill"]


def state_of(cap, T, seed):
    """A State of the real class behind a prompt of T tokens, with numbers for all that one leaves, and the rest of prefill()'s result."""
    from blood.colab.hybrid.model import State, View
    cfg = types.SimpleNamespace(window=40, head=6, idx_head=5, layers=4, kv_source_layers=[1, 3], compress_ratios=[0, 4, 0, 16], gram=3)
    s, g = State(cfg, cap), torch.Generator().manual_seed(seed)
    if T:
        for k in gen.RINGS + gen.ROWS:
            for t in getattr(s, k):
                t.copy_(torch.randn(t.shape, generator=g))
        s.tokens, s.length, s._high = list(range(T)), T, T
    return s, torch.randn(50, generator=g), View(*(torch.randn(3, 2, 8, generator=g).bfloat16(), torch.randn(3, 8, generator=g).bfloat16(),
                                                   torch.arange(12).view(3, 2, 2).int()))


def test_a_state_in_a_file(tmp_path):
    file, (state, logits, view) = tmp_path/"s.pt", state_of(100, 70, 1)
    ids = list(state.tokens)
    gen.save_state(file, state, logits[None][0], view, ids, dense="pair4")
    assert [f.name for f in tmp_path.iterdir()] == ["s.pt"]
    other = state_of(300, 0, 2)[0]              # with room for a longer answer
    got, seen = gen.restore(gen.open_state(file, ids), other)
    assert torch.equal(got, logits) and all(torch.equal(getattr(seen, k), getattr(view, k)) and getattr(seen, k).dtype == getattr(view, k).dtype
                                            for k in ("aux", "hidden", "index"))
    for k in gen.RINGS:
        assert all(torch.equal(a, b) for a, b in zip(getattr(state, k), getattr(other, k), strict=True))
    for k in gen.ROWS:
        for a, b, ratio in zip(getattr(state, k), getattr(other, k), (4, 16), strict=True):
            assert torch.equal(a[:70//ratio], b[:70//ratio]) and not b[70//ratio:].any()
    assert (other.length, other._high, other.tokens) == (70, 70, ids) and other.history() == state.history()
    other.rewind(60)
    with pytest.raises(ValueError, match="another prompt"):
        gen.open_state(file, [*ids[:-1], 5])
    with pytest.raises(ValueError, match="has tokens"):
        gen.restore(gen.open_state(file, ids), other)
    small = state_of(66, 0, 3)[0]
    with pytest.raises(ValueError, match="comp of the file"):
        gen.restore(gen.open_state(file, ids), small)
    assert not any(t.any() for t in small.raw) and small.length == 0
    with pytest.raises(ValueError, match="not the prompt's"):
        gen.save_state(file, state, logits, view, ids[:-1])


def test_a_state_with_rows_too_few(tmp_path):
    """They would be read as zeros."""
    file, (state, logits, view) = tmp_path/"s.pt", state_of(100, 70, 1)
    gen.save_state(file, state, logits, view, state.tokens)
    for k in gen.ROWS:
        kept, other = gen.open_state(file, state.tokens), state_of(100, 0, 2)[0]
        kept[k][1] = kept[k][1][:-1]
        with pytest.raises(ValueError, match=f"{k} of the file"):
            gen.restore(kept, other)
        assert other.length == 0 and not any(t.any() for t in other.raw)


def test_a_state_of_other_weights():
    """What a file does not say is unknown and no reason to refuse it."""
    engine = dict(dense="pair4", weights="real")
    of = lambda **made: gen.made_with(dict(made=made), "s.pt", engine)
    assert of(**engine, model="fast") == dict(engine, model="fast")
    assert of(dense="pair4") == dict(dense="pair4", weights="unknown") and of() == dict(dense="unknown", weights="unknown")
    for other in (dict(engine, dense="bf16"), dict(engine, weights="synthetic"), dict(dense="bf16")):
        with pytest.raises(ValueError, match="was made with"):
            of(**other)
        with pytest.raises(ValueError, match="was made with"):      # before the engine does anything
            gen.loaded(dict(made=other), "s.pt", dict(engine))


def test_the_command_with_a_state(model, want, tmp_path, monkeypatch):
    """--save-state writes behind the prefill, --load-state makes none and gives the same answer; what is wrong is known before the weights."""
    module, prefills = types.ModuleType("blood.colab.hybrid.prefill"), []
    module.prefill = lambda *a: prefills.append(1) or prefill(*a)
    monkeypatch.setitem(sys.modules, "blood.colab.hybrid.prefill", module)
    monkeypatch.setattr(gen, "save_state", lambda path, state, logits, view, ids, **made: torch.save(dict(ids=ids, made=made), path))
    monkeypatch.setattr(gen, "open_state", lambda path, ids: torch.load(path))
    monkeypatch.setattr(gen, "restore", lambda kept, state: model.prefill(state, kept["ids"]))
    (tmp_path/"prompt.json").write_text(json.dumps(PROMPT))
    out, file = tmp_path/"out.json", tmp_path/"s.pt"
    codec = types.SimpleNamespace(eos_id=-1, tokenizer=types.SimpleNamespace(decode=lambda ids, **_: " ".join(map(str, ids))))
    load = lambda a, report, closing, tokens: (model, None, dr.Drafter(weights("r3"), model, "cpu"), None, model.state)
    argv = ["--prompt", str(tmp_path/"prompt.json"), "--max-tokens", "30", "--draft", "3", "--json", str(out), "--step-prompt", "0"]
    assert gen.main([*argv, "--save-state", str(file)], load, codec) == 0
    a = json.loads(out.read_text())
    assert gen.main([*argv, "--load-state", str(file)], load, codec) == 0
    b = json.loads(out.read_text())
    assert a["token_ids"] == b["token_ids"] == want[:30] and len(prefills) == 1
    assert a["state_bytes"] and a["prefill_tok_s"] and b["state_loaded"] == str(file) and not {"prefill_tok_s", "time_to_first_token_fresh_s"} & set(b)
    with pytest.raises(SystemExit):
        gen.arguments([*argv, "--save-state", str(tmp_path/"no"/"s.pt")])
    with pytest.raises(FileNotFoundError):
        gen.main([*argv, "--load-state", str(tmp_path/"none.pt")], lambda *a: pytest.fail("loads"), codec)


@pytest.mark.parametrize("most, way", [([], "steps"), (["--step-prompt", "0"], "prefill"), (["--step-prompt", "36"], "prefill"), (["--step-prompt", "300"], "steps")])
def test_which_way_a_prompt_goes(model, want, tmp_path, monkeypatch, most, way):
    """Short ones through steps by default, and any length either way if told. What prefill() sets up once has a phase of its own."""
    module, calls = types.ModuleType("blood.colab.hybrid.prefill"), []
    module.prefill = lambda *a: calls.append("prefill") or prefill(*a)
    # A run on a GPU reports what its feed has sent.
    module.Prefill = lambda *a: calls.append("set up") or types.SimpleNamespace(feed=types.SimpleNamespace(bytes=0), close=lambda: None)
    monkeypatch.setitem(sys.modules, "blood.colab.hybrid.prefill", module)
    (tmp_path/"prompt.json").write_text(json.dumps(PROMPT))
    out = tmp_path/"out.json"
    codec = types.SimpleNamespace(eos_id=-1, tokenizer=types.SimpleNamespace(decode=lambda ids, **_: ""))
    load = lambda a, report, closing, tokens: (model, "a layout", None, lambda: time.sleep(0.05), model.state)
    try:
        assert gen.main(["--prompt", str(tmp_path/"prompt.json"), "--max-tokens", "9", "--draft", "0", "--json", str(out), *most], load, codec) == 0
    finally:
        vars(model).pop("prefill_state", None)
    r = json.loads(out.read_text())
    assert r["token_ids"] == want[:9] and calls == ([] if way == "steps" else ["set up", "prefill"]) and ("prefill_steps" in r) == (way == "steps")
    took = {p["name"]: p["seconds"] for p in r["phases"]}
    assert ("set up prefill" in took) == (way == "prefill") and took["open experts"] >= 0.05
    assert r["time_to_first_token_fresh_s"] == pytest.approx(r["time_to_first_token_s"] + took["open experts"] + took.get("set up prefill", 0))


def loaded(monkeypatch, attach, argv=(), stats=None, dense=None, follower=None):
    """load() with stand-ins for all that needs a GPU: what they got, the report, and what closing did."""
    import contextlib
    from pathlib import Path
    from blood.colab import mode_b_bench, stage
    from blood.colab.hybrid import holder
    got, report, closed = {}, gen.Report(None), []
    layout = types.SimpleNamespace(meta=dict(H=128), dense=dense or {}, engram_path=Path("/e/file.engram8"), stats=stats)

    def fake(name, **k):
        module = types.SimpleNamespace(**k)
        monkeypatch.setitem(sys.modules, f"blood.colab.hybrid.{name}", module)
        # "from the package import name" takes this one, once some test has imported the real module.
        monkeypatch.setattr(sys.modules["blood.colab.hybrid"], name, module, raising=False)
    fake("engram", Engram=lambda cfg, path, kv, ram, shared: got.update(engram=path, kv=kv, store=(ram, shared)) or
         types.SimpleNamespace(close=lambda: closed.append("engram")),
         with_token_map=lambda meta: "with its map", token_map=lambda meta, file: f"with that of {file}")
    fake("experts", Moe=lambda layout, cold, **k: got.update(moe=k) or
         types.SimpleNamespace(close=lambda: closed.append("moe"), follow=k["follow"], fallback=None, over=5))
    made = lambda name: lambda *a, **k: got.update({name: k}) or types.SimpleNamespace(moe=a[2])
    fake("model", Config=types.SimpleNamespace(load=lambda meta: None), Model=made("plain"), State=None)
    fake("fastmodel", FastModel=made("fast"))
    fake("fast", FastKernels=lambda *a, **k: "kernels")
    fake("prefill", recover=lambda layout: got.update(recovered=got["path"]) or [39])
    fake("hotset", Follower=follower or (lambda layout, prior: "follower"), prior_of=lambda *a: None)
    monkeypatch.setattr(holder, "attach", attach(got, layout))
    monkeypatch.setattr(stage, "load", lambda *a: pytest.fail("loads"))
    monkeypatch.setattr(stage, "_plan_from_args", lambda *a, **k: pytest.fail("plans"))
    monkeypatch.setattr(mode_b_bench, "Cold", lambda threads: None)
    monkeypatch.setattr(dr.Weights, "attach", lambda path: got.update(drafter=path) or types.SimpleNamespace(bytes=lambda: 1))
    monkeypatch.setattr(dr, "Drafter", lambda w, model, device, fast=None: got.update(dense=model.dense) or types.SimpleNamespace(bytes=lambda: 2))
    a = gen.arguments(["--needle", "9", "--holder", "/content/holder", "--drafter-holder", "/content/d", *argv])
    with contextlib.ExitStack() as closing:
        model, same, _, experts, _ = gen.load(a, report, closing, 1000)
        assert same is layout and model.moe is None     # until the prompt is through
        model.prefill_state = None, None, types.SimpleNamespace(close=lambda: closed.append("prefill"))
        assert experts() is model.moe
        assert closed == ["prefill"] and model.prefill_state is None        # its RAM is free before the experts take theirs
    assert closed == ["prefill", "moe", "engram"]
    assert got["engram"] == layout.engram_path and got["kv"].startswith("with ") and got["store"] == (2 << 30, "/dev/shm/engram") and got["dense"] is layout.dense
    assert got["path"] == got["recovered"] == "/content/holder" and got["drafter"] == "/content/d" and report["recovered_layers"] == [39]
    return got, report


def readers(got, layout):
    return lambda path: got.update(path=path) or layout


def test_weights_that_stay_loaded(monkeypatch):
    """--holder takes the layout from the process that has it: no plan, no download, and its own Engram."""
    got, r = loaded(monkeypatch, readers, stats=dict(phases=dict(hot=1)))
    assert got["fast"] == dict(dense_format="bf16", max_k=9, max_index_rows=1000, fk="kernels")
    assert got["moe"] == dict(trace=True, fast="kernels", fast_shared=True, follow=None)
    assert (r["model"], r["dense"], r["weights"], r["hot_experts_a_layer"]) == ("fast", "bf16", "real", 128)
    assert r["hot_set"].startswith("fixed: this holder.py")
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/"tokenizer.json").write_text("{}")
        assert loaded(monkeypatch, readers, ["--tokenizer", d])[0]["kv"] == f"with that of {d}/tokenizer.json"
    got, r = loaded(monkeypatch, readers, ["--model", "plain"])
    assert got["plain"] == {} and "fast" not in got and got["moe"]["fast_shared"] is False and r["weights"] == "synthetic"
    assert loaded(monkeypatch, readers, dense=dict(a=("PAIR4", (1,), None)))[0]["fast"]["dense_format"] == "pair4"


def test_the_hot_set_follows_where_it_can(monkeypatch):
    def writers(got, layout):
        return lambda path, writer=False: got.update(path=path, writer=writer) or layout

    def refused(got, layout):
        def attach(path, writer=False):
            if writer:
                raise RuntimeError("holder does not support writer leases")
            return got.update(path=path, writer=writer) or layout
        return attach

    def broken(layout, prior):
        raise ValueError("no spare rows")
    got, r = loaded(monkeypatch, writers)
    assert got["writer"] and got["moe"]["follow"] == "follower" and r["hot_set"] == "follows the chat"
    got, r = loaded(monkeypatch, refused)
    assert not got["writer"] and got["moe"]["follow"] is None and "does not support" in r["hot_set"]
    got, r = loaded(monkeypatch, writers, ["--hot-set", "fixed"])
    assert not got["writer"] and got["moe"]["follow"] is None and "--hot-set fixed" in r["hot_set"]
    assert "no spare rows" in loaded(monkeypatch, writers, follower=broken)[1]["hot_set"]
