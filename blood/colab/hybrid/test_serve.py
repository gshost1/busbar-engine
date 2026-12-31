"""The real protocol, State, short drafter and decode loop, on a CPU."""
import asyncio
import json
import os
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from blood.colab.hybrid import drafter, generate, serve
from blood.colab.hybrid.model import State
from blood.colab.hybrid.test_drafter import Stand, checkpoint, weights
from blood.serve.engine import EngineConfig, EngineManager, parse_kv_line


class Tiny(Stand):
    def step(self, s, ids):
        out = super().step(s, ids)
        s.tokens.extend(ids)
        s._high = max(s._high, s.length)
        return out


@torch.inference_mode(False)
def engine(limit=None, draft=0):
    m = Tiny(checkpoint()[1], seed=8)
    cfg = SimpleNamespace(**vars(m.cfg), gram=3, window=m.c.sliding_window, layers=40,
                          head=m.c.head_dim, idx_head=2, vocab=m.c.vocab_size)
    s = State(cfg, 4105)
    s.parts, s.far = s.st_kv, 0
    d = drafter.Drafter(weights(), m, "cpu") if draft else None
    m.moe = None

    def experts():
        assert m.moe is None
        m.moe = SimpleNamespace(synchronize=lambda: None, close=lambda: None, follow=None)
        return m.moe

    def prefill(model, layout, state, ids, progress):
        assert model.moe is not None
        progress({})
        return model.prefill(state, ids)

    e = serve.Engine(m, None, d, experts, s, generate.Policy(draft), 4096, prefill, limit)
    e.warm()
    return e


def turn(e, ids, steps=3, cancel=None, callback=None, **kwargs):
    lines, tokens = [], []
    def send(line):
        verb, fields = parse_kv_line(line)
        if verb == "tok":
            tokens.extend(map(int, fields["t"].split(",")))
        if callback:
            callback(verb, tokens)
        lines.append((verb, fields))

    e.run(1, cancel or threading.Event(), send, ids=ids, steps=steps,
          **dict(dict(stop=[], temp=0., top_p=1., seed=None), **kwargs))
    verb, done = lines[-1]
    assert verb == "done" and int(done["tokens"]) == len(tokens)
    if tokens:
        assert lines[0][0] == "start" and lines[0][1]["reused"] == done["reused"]
        assert e.chat.state.tokens == ids + tokens
    return tokens, int(done["reused"]), done["reason"]


@pytest.mark.parametrize("offset", [0, -1, 114])
def test_divergence(offset):
    e = engine()
    prompt = [2, 6, 4] * 50
    answer, _, _ = turn(e, prompt, 230)
    pos = len(prompt) + offset
    ids = (prompt + answer)[:pos] + [127, 3]
    got, reused, _ = turn(e, ids)
    assert pos - 95 <= reused <= pos
    assert got == turn(engine(), ids)[0]
    assert turn(e, ids + got + [5])[1] == len(ids + got)


@torch.inference_mode()
def test_restore_rings_and_logits():
    e = engine(draft=3)
    chat, s, d = e.chat, e.chat.state, e.chat.d
    turn(e, [3, 1, 9] * 50, 5)
    chat.save(prompt=True)
    snap = chat.kept[-1]
    before = [t.clone() for t in chat.rings()]
    ids = s.tokens.copy()
    guesses = d.draft(s, 4, 3)
    logits = e.step([4]).clone()
    for _ in range(50):
        e.step([2] * 9)
        chat.save()
    chat.restore(len(ids), snap)
    assert d.length == s.length == len(ids) and s.tokens == ids
    assert all(torch.equal(a, b) for a, b in zip(before, chat.rings(), strict=True))
    assert guesses == d.draft(s, 4, 3)
    assert torch.equal(e.step([4]), logits)


def test_anchor_survives_eviction():
    e = engine()
    ids = [4, 3, 1]
    turn(e, ids, 1300)
    assert len(e.chat.kept) == 12
    assert turn(e, ids + [97])[1] == len(ids)


def test_prefill_keeps_experts():
    e = engine(limit=10)
    moe = e.model.moe
    assert turn(e, [4] * 50)[1] == 0
    assert e.model.moe is moe
    assert turn(e, e.chat.state.tokens + [8])[1] == 53
    assert turn(e, [5] * 50)[0] == turn(engine(), [5] * 50)[0]
    assert not serve.use_steps(210000, 209000, None)
    assert serve.use_steps(210000, 209200, None)
    assert not serve.use_steps(210000, 0, None)


@pytest.mark.parametrize("where", ["steps", "prefill", "failure", "decode"])
def test_cancel_and_recover(where):
    e = engine(limit=10 if where in ("prefill", "failure") else None)
    cancel = threading.Event()
    def prefill(m, layout, s, ids, progress):
        assert m.moe is not None
        m.step(s, ids[:5])
        if where == "failure":
            raise RuntimeError("failed prefill")
        cancel.set()
        progress({})
        pytest.fail("missed cancel")
    e.prefill = prefill
    if where == "steps":
        e.model.moe.synchronize = cancel.set
    def watch(verb, tokens):
        if where == "decode" and len(tokens) >= 2:
            cancel.set()
    if where == "failure":
        with pytest.raises(RuntimeError, match="failed prefill"):
            turn(e, [4] * 48)
    else:
        out, _, reason = turn(e, [4] * 48, cancel=cancel, callback=watch)
        assert reason == "cancelled" and len(out) == (2 if where == "decode" else 0)
    assert e.model.moe is not None
    length = {"decode": 50, "steps": generate.SPARE}.get(where, 0)
    assert e.chat.state.length == length
    assert turn(e, e.chat.state.tokens + [3])[1] == length


def test_cancel_ends_the_wait_for_the_disk():
    """A layer that waits for its rows does not ask for a cancel: the reads have to be stopped."""
    e, cancel = engine(limit=10), threading.Event()
    job = SimpleNamespace(stopped=[0])
    e.model.engram = SimpleNamespace(jobs=[job])

    def prefill(m, layout, s, ids, progress):
        cancel.set()
        for _ in range(100):
            if job.stopped[0]:
                raise RuntimeError("the Engram rows could not be read") from RuntimeError("the reads were stopped")
            threading.Event().wait(.05)
        pytest.fail("still waiting")
    e.prefill = prefill
    assert turn(e, [4] * 48, cancel=cancel)[2] == "cancelled"
    assert e.model.moe is not None and e.chat.state.length == 0


def test_sampling():
    logits = torch.tensor([.1, .3, .6]).log() * 2
    for p, want in [(1., [.1, .3, .6]), (.85, [0., 1/3, 2/3])]:
        draw = serve.Sample(2., p, 123)
        tokens = [draw(logits)[0][0] for _ in range(5000)]
        assert [tokens.count(i)/len(tokens) for i in range(3)] == pytest.approx(want, abs=.025)
    options = dict(temp=1.5, seed=1, top_p=.99)
    assert turn(engine(draft=3), [3, 5], 24, **options) == turn(engine(), [3, 5], 24, **options)


def test_protocol(capsys):
    good = "run id=32 chat=0 tokens=4,5 steps=3 stop=1"
    assert serve.parse(good + " save=1,2", 5, 6)[1] == 32
    bad = [good.replace(a, b) for a, b in [
        ("tokens=4", "tokens=-1"), ("tokens=4", "tokens=999999"), ("chat=0", "chat=1"),
        ("4,5", "4,,5"), ("steps=3", "steps=4096"), ("steps=3", "steps=0"), ("stop=1", "stop=")]]
    bad += [good + " " + extra for extra in ("temp=nan", "top_p=0", "seed=-1", "save=3", "steps=5", "foo", "z=0")]
    bad += ["cancel id=32 stray", "broken id=32"]
    e = engine()
    turn(e, [4, 5])
    old = e.chat.state.tokens.copy()
    replies = []
    serve.serve(e, replies.append, bad)
    assert all(line.startswith("err id=32 ") for line in replies[1:]) and len(replies) == len(bad)+1
    assert old == e.chat.state.tokens
    assert json.loads(capsys.readouterr().err)["computed"] == 2


def child():
    send = serve.protocol()
    os.write(1, b"native noise\n")
    serve.serve(engine(), send)


def test_manager():
    async def pair():
        mgr = EngineManager(EngineConfig([sys.executable, "-c", "from blood.colab.hybrid.test_serve import child; child()"]))
        try:
            await mgr.start()
            assert mgr.num_chats == 1 and mgr.max_pos == 4096
            async def run(ids, steps, stop):
                r = await mgr.start_run(ids, steps=steps, stop_ids=stop, temperature=0, seed=17, top_p=.8)
                events = []
                while (event := await r.queue.get()) is not None:
                    events.append(event)
                return r.generated_tokens, events[-1]
            ids = [8, 9, 12]
            tokens, end = await run(ids, 4, [127])
            assert end.kind == "done" and end.total_tokens == len(tokens)
            assert (await run([mgr.vocab_size], 3, [1]))[1].kind == "err"
            assert (await run(ids + tokens + [3], 2, [1]))[1].reused == len(ids + tokens)
            assert (await run(ids, 3, tokens[:1]))[1].reason == "stop"
            r = await mgr.start_run(ids, steps=3000, stop_ids=[127])
            assert (await r.queue.get()).kind == "start"
            await mgr.cancel_run(r)
            while (event := await r.queue.get()) is not None:
                if event.kind == "done":
                    assert event.reason == "cancelled"
                    break
            assert event is not None
        finally:
            await mgr.stop()
    asyncio.run(asyncio.wait_for(pair(), 45))


def test_prefill_rewind_with_drafter():
    e = engine(limit=5, draft=3)
    ids = [9, 6, 5] * 40
    turn(e, ids, 42)
    changed = ids[:-1] + [3]
    out, reused, _ = turn(e, changed)
    assert reused == len(ids) - 1
    assert out == turn(engine(), changed)[0]
    assert turn(e, changed + out)[1] == len(changed + out) - 1


def test_sampling_accepts_only_the_draw():
    logits = torch.tensor([[0., -1000.], [-1000., 0.], [0., -1000.]])
    draw = serve.Sample(1., 1., 1)
    assert [r[0] for r in draw(logits, [0, 0])] == [0, 1]
    assert [r[0] for r in draw(logits, [0, 1])] == [0, 1, 0]


def test_arguments():
    a = generate.arguments(["--holder", "weights", "--draft", "0"], serving=True)
    assert a.context == 210000 and a.step_limit is None and a.draft == "0"
    with pytest.raises(SystemExit):
        generate.arguments(["--step-limit", "-1"], serving=True)


def test_large_followup_after_rewind():
    e = engine(limit=10, draft=3)
    prompt = [9, 6, 5] * 40
    turn(e, prompt, 45)
    prefix, suffix = prompt[:-1], [7, 4, 3] * 40
    called = []
    full = e.prefill
    def prefill(m, layout, s, ids, progress):
        called.append((s.length, ids))
        return full(m, layout, s, ids, progress)
    e.prefill = prefill
    out, reused, _ = turn(e, prefix + suffix)
    assert called == [(len(prefix), suffix)] and reused == len(prefix)
    assert out == turn(engine(), prefix + suffix)[0]
    assert e.chat.d.length == e.chat.state.length
    assert turn(e, e.chat.state.tokens + [1] * 20)[1] == len(prefix + suffix + out)


def test_cancel_continuation():
    e = engine(limit=5)
    turn(e, [3, 1, 9])
    prior = e.chat.state.tokens.copy()
    cancel = threading.Event()
    def prefill(m, layout, s, ids, progress):
        assert s.tokens == prior
        m.step(s, ids[:3])
        cancel.set()
        progress({})
    e.prefill = prefill
    assert turn(e, prior + [3] * 10, cancel=cancel)[2] == "cancelled"
    # Back at the last copy, not at nothing
    assert e.chat.state.tokens == prior[:e.chat.state.length] and e.chat.state.length == e.chat.kept[-1].length > 0
    e.prefill = engine().prefill
    fresh = engine(limit=5)
    assert turn(e, prior + [3] * 10)[0] == turn(fresh, prior + [3] * 10)[0]


@pytest.mark.parametrize("draft", [0, 3])
def test_cancel_between_steps_keeps_the_chat(draft):
    """Cancelled in the prompt of a follow-up: the chat stays, with what was computed of the new tokens."""
    e, cancel = engine(draft=draft), threading.Event()
    turn(e, [3, 1, 9] * 20, 9)
    prior, step, left = e.chat.state.tokens.copy(), e.step, [2]
    def some(ids):
        left[0] -= 1
        if not left[0]:
            cancel.set()
        return step(ids)
    e.step = some
    ids = prior + [5, 7] * 40
    assert turn(e, ids, cancel=cancel)[2] == "cancelled"
    e.step = step
    assert e.chat.state.tokens == ids[:len(prior) + 2*generate.SPARE]
    out, reused, _ = turn(e, ids)
    assert reused == len(prior) + 2*generate.SPARE and out == turn(engine(draft=draft), ids)[0]


def test_an_error_ends_the_engine():
    """The cold worker keeps its error, so no other turn may run: the server starts a new process."""
    e, replies = engine(), []
    def broken(ids):
        raise TimeoutError("cold worker")
    e.step = broken
    over = threading.Event()
    def source():
        yield "run id=1 chat=0 tokens=4,5 steps=3 stop=1"
        over.wait(10)       # the end of the input would cancel the turn
    with pytest.raises(TimeoutError):
        serve.serve(e, replies.append, source())
    over.set()
    assert len(replies) == 1 and replies[0].startswith("ready ")     # an err would bring the next turn before the end


def test_a_failed_read_is_no_cancel():
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RuntimeError, match="did not come back"), serve.interrupted(None, cancel):
        raise RuntimeError("the hot experts of layers [3] did not come back whole")
    with pytest.raises(RuntimeError, match="rows"), serve.interrupted(None, cancel):
        raise RuntimeError("the Engram rows could not be read") from OSError("disk")
