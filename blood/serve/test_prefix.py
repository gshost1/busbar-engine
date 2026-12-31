"""Places that prefix.py names, on token lists and on prompts of the official template; and what the server makes of them.

The engine is the SYNTHETIC one of fake_engine.py or a stub: no real model.
"""

from __future__ import annotations

import asyncio
from array import array
from concurrent.futures import ThreadPoolExecutor
import random
import sys
import textwrap
from pathlib import Path

import pytest

from blood.serve.download_tokenizer import DEFAULT_OUT_DIR
from blood.serve.engine import EngineConfig, EngineManager
import blood.serve.engine as engine_mod
import blood.serve.prefix as prefix_mod
from blood.serve.prefix import BACK, LEAST, MAX_PLACES, RECENT, USER_ID, Boundaries, packed, shared, system_end


def text(seed: int, n: int) -> list[int]:
    r = random.Random(seed)
    return [r.randrange(2, 100000) for _ in range(n)]


def test_shared():
    r = random.Random(1)
    for _ in range(300):
        a = [r.randrange(2) for _ in range(r.randrange(12))]
        b = a[: r.randrange(len(a) + 1)] + [r.randrange(2) for _ in range(r.randrange(6))]
        want = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        assert shared(a, b) == want
        assert shared(packed(a), packed(b)) == want


def test_shared_at_every_piece_boundary():
    a = text(1, 5000)
    for at in [0, 1, 63, 64, 65, 191, 192, 193, 447, 448, 4031, 4032, 4999]:
        b = list(a)
        b[at] += 1
        assert shared(a, b) == shared(packed(a), packed(b)) == at
    assert shared(a, a + [1]) == shared(packed(a), packed(a)) == 5000


def test_slot_choice_does_not_go_token_by_token(monkeypatch):
    """64 idle chats that share a long text: few slice comparisons for each, and the right chat."""
    manager = EngineManager(EngineConfig(command=[]))
    base = text(2, 20000)
    manager._slots = [engine_mod.SlotState(i, tokens=packed(base[:-10] + text(10 + i, 10))) for i in range(64)]
    manager._slots[41].tokens = packed(base[:-1])
    slices = 0

    class Counted(array):
        def __getitem__(self, key):
            nonlocal slices
            slices += 1
            return super().__getitem__(key)

    monkeypatch.setattr(engine_mod, "packed", lambda t: t if isinstance(t, array) else Counted("I", t))
    assert manager._pick_idle_slot(base) == 41
    assert 0 < slices < 64 * 40


def test_places():
    b, system = Boundaries(), text(1, 3000) + [USER_ID]
    first = system + text(2, 500)
    assert b.of(first) == [3001]
    # The next turn: the old prompt's end needs no name, even if the template changed its last tokens.
    assert b.of(first[:-2] + text(3, 900)) == [3001]
    # A system prompt with something new at its end: close to system_end prefers system_end alone;
    # spaced by at least LEAST keeps both the shared prefix and system_end.
    assert b.of(system[:2500] + text(4, 100) + [USER_ID] + text(5, 100)) == [2601]
    assert b.of(system[:2500] + text(9, LEAST) + [USER_ID] + text(10, 100)) == [2500, 2500 + LEAST + 1]
    # Too short to be worth a file, no user message, or nothing behind it.
    assert b.of(text(6, LEAST - 2) + [USER_ID] + text(7, 90)) == []
    assert Boundaries().of(text(8, 5000)) == []
    assert Boundaries().of(system) == []


def test_close_prefixes_spaced():
    base = text(100, 2000)
    # 8 recent prompts sharing 520..527 tokens with the target prompt must not request 8 saves 1 token apart.
    b = Boundaries()
    for i in range(RECENT):
        cut = 520 + i
        b.of(base[:cut] + [100001 + i] + text(200 + i, 300))
    places = b.of(base)
    assert places == [520 + RECENT - 1]

    # When system_end falls inside the close cluster, prefer system_end and drop nearby shared points.
    b2 = Boundaries()
    for i in range(RECENT):
        cut = 520 + i
        b2.of(base[:cut] + [100001 + i] + text(300 + i, 300))
    with_sys = base[:523] + [USER_ID] + base[524:]
    assert b2.of(with_sys) == [524]


def test_max_places_cap_and_system_end_preference():
    base = text(400, 5000)
    cuts = [600, 1200, 1800, 2400, 3000, 3600]

    # Without system_end: bounded to MAX_PLACES (3), preferring the longest well-spaced prefixes.
    b = Boundaries()
    for idx, cut in enumerate(cuts):
        b.of(base[:cut] + [100100 + idx] + text(500 + idx, 300))
    places = b.of(base)
    assert len(places) == MAX_PLACES
    assert places == [2400, 3000, 3600]
    assert all(p2 - p1 >= LEAST for p1, p2 in zip(places, places[1:]))

    # With system_end: system_end is always preferred, and remaining slots obey spacing and MAX_PLACES.
    with_sys = base[:2499] + [USER_ID] + base[2500:]
    b2 = Boundaries()
    for idx, cut in enumerate(cuts):
        b2.of(with_sys[:cut] + [100200 + idx] + text(600 + idx, 300))
    places2 = b2.of(with_sys)
    assert len(places2) == MAX_PLACES
    assert 2500 in places2
    assert places2 == [1800, 2500, 3600]
    assert all(p2 - p1 >= LEAST for p1, p2 in zip(places2, places2[1:]))


def _assert_valid_places(tokens: list[int], places: list[int]) -> None:
    assert len(places) <= MAX_PLACES
    assert places == sorted(set(places))
    assert all(LEAST <= p < len(tokens) for p in places)
    assert all(p2 - p1 >= LEAST for p1, p2 in zip(places, places[1:]))
    sys_end = system_end(tokens)
    if LEAST <= sys_end < len(tokens):
        assert sys_end in places


def test_lock_not_held_during_shared(monkeypatch: pytest.MonkeyPatch):
    b = Boundaries()
    base = text(700, 2000)
    b.of(base[:700] + [100300] + text(701, 200))

    real_shared = prefix_mod.shared
    observed_locked: list[bool] = []

    def spy_shared(a, c):
        observed_locked.append(b._lock.locked())
        return real_shared(a, c)

    monkeypatch.setattr(prefix_mod, "shared", spy_shared)
    places = b.of(base)
    assert observed_locked and not any(observed_locked)
    _assert_valid_places(base, places)


def test_concurrent_access_threads_and_asyncio():
    b = Boundaries()
    base = text(800, 3500)
    prompts: list[list[int]] = []
    for i in range(60):
        cut = 520 + (i % 10) * 200
        if i % 3 == 0:
            p = base[:cut] + [USER_ID] + text(900 + i, 400)
        elif i % 3 == 1:
            p = base[:cut] + [100400 + i] + text(900 + i, 400)
        else:
            # Next-turn style extension to trigger superseded eviction concurrently.
            p = base[: cut + 200] + text(900 + i, 600)
        prompts.append(p)

    # Multi-threaded hammer.
    def worker(seed_offset: int) -> None:
        r = random.Random(seed_offset)
        for _ in range(40):
            toks = r.choice(prompts)
            _assert_valid_places(toks, b.of(toks))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, i) for i in range(8)]
        for f in futs:
            f.result()

    # Mixed event-loop + asyncio.to_thread access (mirrors EngineManager.start_run).
    async def run_mixed() -> None:
        async def call_one(idx: int) -> None:
            toks = prompts[idx % len(prompts)]
            if idx % 2 == 0:
                places = await asyncio.to_thread(b.of, toks)
            else:
                places = b.of(toks)
            _assert_valid_places(toks, places)

        await asyncio.gather(*(call_one(i) for i in range(120)))

    asyncio.run(run_mixed())


@pytest.fixture(scope="module")
def codec():
    if not (DEFAULT_OUT_DIR / "tokenizer.json").exists():
        pytest.skip("tokenizer files not downloaded")
    from blood.serve.encoding_bridge import DeepSeekCodec

    return DeepSeekCodec(DEFAULT_OUT_DIR)


TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"Does thing {i}. " * 8,
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}} for i in range(20)]
SYSTEM = {"role": "system", "content": "You are a careful agent. " + " ".join(f"Rule {i}: check it twice." for i in range(60))}


def test_template(codec):
    """All chats of an agent share the system prompt and tools up to the place that is named."""
    def ask(*messages, effort="high"):
        return codec.encode_chat([SYSTEM, *messages], tools=TOOLS, reasoning_effort=effort)[1]

    one = ask({"role": "user", "content": "Fix the tests."})
    two = ask({"role": "user", "content": "What is in this folder?"})
    end = system_end(one)
    assert LEAST < end == system_end(two) and one[:end] == two[:end] and one[end - 1] == USER_ID
    assert "tool_19" in codec.tokenizer.decode(one[:end], skip_special_tokens=False)
    assert Boundaries().of(one) == [end]
    # Another effort is another text from the start; it gets a place of its own.
    other = ask({"role": "user", "content": "Fix the tests."}, effort="max")
    assert shared(one, other) < end and Boundaries().of(other) == [system_end(other)]


def test_read_ahead(codec):
    """What is left to read behind a text that was read with max_tokens=1."""
    long = " ".join(f"Line {i} of the log says {i * 7919 % 1000}." for i in range(400)) + "\n\n"
    ahead = codec.encode_chat([SYSTEM, {"role": "user", "content": long}])[1]
    asked = codec.encode_chat([SYSTEM, {"role": "user", "content": long + "What went wrong?"}])[1]
    same = shared(ahead, asked)
    assert len(ahead) - same <= BACK and len(asked) - same < 20


STUB = textwrap.dedent('''
    import sys
    print("ready max_pos=100000 chats=2 vocab=200000", flush=True)
    for line in sys.stdin:
        word, *rest = line.split()
        if word == "quit": break
        kv = dict(w.split("=", 1) for w in rest)
        if word == "run":
            n = len(kv["tokens"].split(","))
            saved = kv.get("save", "none").replace(",", "+")
            print(f"start id={kv['id']} chat={kv['chat']} prompt={n} reused={n - 5} source=store", flush=True)
            print(f"tok id={kv['id']} t=1", flush=True)
            print(f"done id={kv['id']} reason=stop prompt={n} reused={n - 5} tokens=1 prompt_us=1 gen_us=1 saved={saved}", flush=True)
            print("save=" + saved, file=sys.stderr, flush=True)
''')


@pytest.mark.parametrize("store", [True, False])
def test_engine_gets_places(tmp_path: Path, store: bool):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    sent = []

    async def go():
        engine = EngineManager(EngineConfig(command=[sys.executable, str(stub), *(["--store", "x"] if store else [])]))
        send = engine._send_line

        async def spy(line):
            sent.append(line)
            await send(line)

        engine._send_line = spy
        await engine.start()
        run = await engine.start_run(text(1, 900) + [USER_ID] + text(2, 30), steps=1, stop_ids=[1])
        await asyncio.wait_for(run.done_event.wait(), 10)
        events = []
        while not run.queue.empty():
            events.append(run.queue.get_nowait())
        await engine.stop()
        return events

    events = asyncio.run(go())
    assert (" save=901" in sent[0]) == store and ("save=" in sent[0]) == store
    assert [e.reused for e in events if e and e.kind in ("start", "done")] == [926, 926]
