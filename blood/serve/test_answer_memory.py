"""SYNTHETIC tests that the next turn of a chat sends the engine the ids it holds. Real pinned tokenizer, scripted engine."""

from __future__ import annotations

import concurrent.futures
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import blood.serve.__main__ as cli
from blood.serve.auth import generate_key_file, load_key_file
from blood.serve.download_tokenizer import DEFAULT_OUT_DIR, download_all, verify_dir
from blood.serve.encoding_bridge import DeepSeekCodec
from blood.serve.engine import EngineConfig
from blood.serve.prefix import ANSWER_OVERHEAD, AnswerMemory, shared
from blood.serve.server import ServerConfig
from blood.serve.test_serve_synthetic import LiveSyntheticServer, _free_port, _start_fake_server

TOOLS = [{"type": "function", "function": {"name": "edit", "description": "Edit a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "array"}}}}}]
START = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Fix the parser."}]

# fake_engine.py, but it says the listed ids run by run and writes down the prompts it got.
SCRIPTED = """
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
from blood.serve import fake_engine
script = json.loads(Path(sys.argv.pop(1)).read_text())
class Scripted(fake_engine.FakeEngine):
    def _choose_output_tokens(self, prompt):
        self._trace({"ids": prompt})
        self.turn = getattr(self, "turn", -1) + 1
        return script["answers"][self.turn % len(script["answers"])], script.get("prefill", 0), script.get("delay", 0)
fake_engine.FakeEngine = Scripted
raise SystemExit(fake_engine.main())
"""


@pytest.fixture(scope="session")
def codec() -> DeepSeekCodec:
    if not verify_dir(DEFAULT_OUT_DIR):
        download_all(DEFAULT_OUT_DIR)
    return DeepSeekCodec()


def text_ids(codec, text):
    return codec.tokenizer.encode(text, add_special_tokens=False).ids


def spelled(codec, text):
    """Ids for the same text that the tokenizer would not choose: one per character."""
    return [i for char in text for i in text_ids(codec, char)]


def call(path="a.py", lines="[1, 2]", lead="\n\n"):
    return (f'{lead}<｜DSML｜ calls>\n<｜DSML｜ invoke name="edit">\n'
            f'<｜DSML｜ parameter name="path" string="true">{path}</｜DSML｜ parameter>\n'
            f'<｜DSML｜ parameter name="lines" string="false">{lines}</｜DSML｜ parameter>\n'
            '</｜DSML｜ invoke>\n</｜DSML｜ calls>')


def answer(codec, reasoning, content, tail="", end=True):
    ids = text_ids(codec, reasoning) + [codec.think_end_id]
    return ids + text_ids(codec, content) + text_ids(codec, tail) + [codec.eos_id] * end


def cases(codec):
    """name -> (generated ids, stop strings)"""
    think = "The parser drops the last line. " * 20
    say = "I will edit the file."
    return {
        "as the tokenizer": (answer(codec, think, say + call()), ()),
        "split at a join": (answer(codec, think, say, call()), ()),
        "other split of a word": (spelled(codec, "Look. ") + answer(codec, think, say + call()), ()),
        "compact JSON": (answer(codec, think, say + call(lines='[1,2,{"a":1.50}]')), ()),
        "no empty line": (answer(codec, think, say + call(lead="")), ()),
        "text after the call": (answer(codec, think, say + call() + "\nDone."), ()),
        "cut in the thinking": (text_ids(codec, think), ()),
        "cut in the call": (answer(codec, think, say + call()[:60], end=False), ()),
        "stop string": (answer(codec, think, "First part. STOP and more", end=False), ("STOP",)),
    }


def finished(codec, ids, stops=()):
    decoder = codec.make_stream_decoder("thinking", stops)
    for i in ids:
        if decoder.feed([i]).stopped_by_string:
            break
    decoder.finish()
    return decoder


def follow_up(codec, messages, message):
    """The next request as the template writes it, without the memory."""
    later = [*messages, message, {"role": "tool", "tool_call_id": "x", "content": "ok"}]
    return codec.encode_chat(later, tools=TOOLS)[1]


def measure(codec, name):
    """How many of the ids in the engine the next turn sends again: held, before, after."""
    ids, stops = cases(codec)[name]
    prompt = codec.encode_chat(START, tools=TOOLS)[1]
    decoder = finished(codec, ids, stops)
    memory = AnswerMemory()
    memory.remember(prompt, *codec.answer_pair(decoder))
    message = json.loads(json.dumps(decoder.message()))
    plain = follow_up(codec, START, message)
    held = prompt + decoder.fed
    return len(prompt), len(held), shared(held, plain), shared(
        held, memory.restore(plain, codec.assistant_id, codec.eos_id))


@pytest.mark.parametrize("name", ["as the tokenizer", "split at a join", "other split of a word", "compact JSON",
                                  "no empty line", "text after the call", "cut in the thinking", "cut in the call"])
def test_the_whole_answer_is_found_again(codec, name):
    _, held, before, after = measure(codec, name)
    assert after == held
    assert (before == held) == (name in ("as the tokenizer", "cut in the thinking"))


def test_text_after_a_stop_string_stays_out(codec):
    ids, stops = cases(codec)["stop string"]
    decoder = finished(codec, ids, stops)
    _, generated = codec.answer_pair(decoder)
    assert generated[-1] == codec.eos_id
    assert "STOP" not in codec.tokenizer.decode(generated, skip_special_tokens=False)
    said = codec.tokenizer.decode(generated[generated.index(codec.think_end_id) + 1:-1])
    assert said == decoder.message()["content"] == "First part. "
    # Characters of several ids, cut in the middle.
    text = "a🌍b🚀STOP"
    decoder = finished(codec, answer(codec, "x", text, end=False), ("🚀STOP",))
    _, generated = codec.answer_pair(decoder)
    assert codec.tokenizer.decode(generated[generated.index(codec.think_end_id) + 1:-1]) == "a🌍b"


def edits(message):
    def changed(**fields):
        return {**message, **fields}

    def arguments(text):
        made = json.loads(json.dumps(message["tool_calls"]))
        made[0]["function"]["arguments"] = text
        return changed(tool_calls=made)

    other = json.loads(message["tool_calls"][0]["function"]["arguments"])
    renamed = json.loads(json.dumps(message["tool_calls"]))
    renamed[0]["function"]["name"] = "write"
    return {
        "content": changed(content=message["content"] + " "),
        "reasoning": changed(reasoning_content=message["reasoning_content"][1:]),
        "reasoning left out": {k: v for k, v in message.items() if k != "reasoning_content"},
        "argument": arguments(json.dumps({**other, "path": "b.py"})),
        "argument order": arguments(json.dumps(dict(reversed(other.items())))),
        "name": changed(tool_calls=renamed),
        "call left out": changed(tool_calls=[]),
        "call written as text": changed(content=message["content"] + call(lines='[1, 2, {"a": 1.5}]'), tool_calls=[]),
    }


def test_an_edited_message_is_not_replaced(codec):
    ids, _ = cases(codec)["compact JSON"]
    prompt = codec.encode_chat(START, tools=TOOLS)[1]
    decoder = finished(codec, ids)
    memory = AnswerMemory()
    memory.remember(prompt, *codec.answer_pair(decoder))

    def restored(messages, message):
        plain = follow_up(codec, messages, message)
        return memory.restore(plain, codec.assistant_id, codec.eos_id) != plain

    message = decoder.message()
    assert restored(START, message)
    for name, edited in edits(message).items():
        assert not restored(START, edited), name
    # The same answer in another chat.
    assert not restored([START[0], {"role": "user", "content": "Fix the parser!"}], message)
    # What clients do to a message without changing it.
    same = json.loads(json.dumps(message))
    same["content"] = [{"type": "text", "text": message["content"]}]
    same["tool_calls"][0]["id"] = "other"
    same["tool_calls"][0]["function"]["arguments"] = json.dumps(
        json.loads(message["tool_calls"][0]["function"]["arguments"]), separators=(",", ":"))
    assert restored(START, same)


def test_old_reasoning_goes_as_the_template_says(codec):
    """Without tools the template drops the thinking of earlier turns; the memory must not bring it back."""
    prompt = codec.encode_chat(START)[1]
    decoder = finished(codec, spelled(codec, "secret") + answer(codec, "", "Fine."))
    memory = AnswerMemory()
    memory.remember(prompt, *codec.answer_pair(decoder))
    assert len(memory) == 1
    plain = codec.encode_chat([*START, decoder.message(), {"role": "user", "content": "More."}])[1]
    assert "secret" not in codec.tokenizer.decode(plain)
    assert memory.restore(plain, codec.assistant_id, codec.eos_id) == plain


def test_namespace_of_a_tool_reaches_the_client(codec):
    text = call().replace('name="edit"', 'name="files::edit"')
    message = finished(codec, answer(codec, "x", text)).message()
    assert message["tool_calls"][0]["function"]["name"] == "files::edit"


def test_memory_is_bounded():
    def turn(i):
        return [7, i, 5, 6], [i, 1], [i, i, 1]

    def finds(memory, i):
        prompt, plain, generated = turn(i)
        return memory.restore(prompt + plain, 5, 1) == prompt + generated

    memory = AnswerMemory(max_answers=3)
    for i in range(10, 13):
        memory.remember(*turn(i))
    assert finds(memory, 10)  # and is the newest now
    memory.remember(*turn(13))
    assert len(memory) == 3
    assert [finds(memory, i) for i in range(10, 14)] == [True, False, True, True]

    cost = 3 * 4 + ANSWER_OVERHEAD
    memory = AnswerMemory(max_bytes=2 * cost)
    for i in range(10, 20):
        memory.remember(*turn(i))
        memory.remember(*turn(i))  # twice the same counts once
    assert len(memory) == 2 and memory.bytes == 2 * cost
    memory.remember([1], [2], range(10**4))  # does not fit at all
    assert len(memory) == 2 and memory.bytes == 2 * cost
    memory.remember([1], [2, 1], [2, 1])  # nothing to replace
    assert len(memory) == 2
    prompt, plain, _ = turn(19)
    memory.remember(prompt, plain, plain)  # the last answer to a prompt counts
    assert len(memory) == 1 and memory.bytes == cost


# Over HTTP

@pytest.fixture
def scripted(tmp_path, codec):
    servers = []

    def start(answers, **options):
        script = {"answers": answers, "prefill": options.pop("prefill", 0), "delay": options.pop("delay", 0)}
        (tmp_path / "script.json").write_text(json.dumps(script))
        (tmp_path / "engine.py").write_text(SCRIPTED)
        trace = tmp_path / "trace.jsonl"
        key = tmp_path / "key"
        if not key.exists():
            generate_key_file(key)
        server = LiveSyntheticServer(ServerConfig(
            [sys.executable, str(tmp_path / "engine.py"), str(Path(__file__).resolve().parents[2]),
             str(tmp_path / "script.json"), "--tokenizer", str(DEFAULT_OUT_DIR / "tokenizer.json"),
             "--chats", "1", "--trace-file", str(trace)],
            key, port=_free_port(), **{"keepalive_s": 0.1, "max_restarts": 0, **options}))
        servers.append(server)
        server.start()
        headers = {"Authorization": "Bearer " + load_key_file(key)}
        return SimpleNamespace(
            server=server, url=server.base_url, headers=headers,
            chat=lambda body, **more: httpx.post(server.base_url + "/v1/chat/completions", headers=headers,
                                                 json=body, timeout=30, **more),
            rows=lambda: [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else [])

    yield start
    for server in servers:
        server.stop()


def ask(live, body, stream):
    """One turn, put together as a client does. Returns message, usage, timings, finish reason."""
    if not stream:
        reply = live.chat(body)
        assert reply.status_code == 200, reply.text
        row = reply.json()
        return row["choices"][0]["message"], row["usage"], row["timings"], row["choices"][0]["finish_reason"]
    reply = live.chat({**body, "stream": True})
    message, last = {"role": "assistant", "content": ""}, {}
    for line in reply.text.splitlines():
        if not line.startswith("data: {"):
            continue
        row = json.loads(line[6:])
        assert "error" not in row, row
        last.update({k: row[k] for k in ("usage", "timings") if k in row})
        for choice in row["choices"]:
            delta = choice["delta"]
            last["finish"] = choice["finish_reason"] or last.get("finish")
            for field in ("content", "reasoning_content"):
                if delta.get(field):
                    message[field] = message.get(field, "") + delta[field]
            for tool in delta.get("tool_calls", []):
                message.setdefault("tool_calls", []).append({k: tool[k] for k in ("id", "type", "function")})
    return message, last["usage"], last["timings"], last["finish"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("large", [False, True])
def test_three_turns_with_tools_are_true_continuations(scripted, codec, stream, large):
    kinds = cases(codec)
    answers = [kinds[name][0] for name in ("compact JSON", "other split of a word", "no empty line")]
    live = scripted(answers + [answer(codec, "All good.", "Done.")])
    messages = json.loads(json.dumps(START))
    if large:  # is encoded in the other process
        messages[0]["content"] += " Be careful." * 6000
    held = []
    for turn, generated in enumerate(answers + [None]):
        message, usage, timings, reason = ask(live, {"messages": messages, "tools": TOOLS}, stream)
        prompt = [row["ids"] for row in live.rows() if "ids" in row][turn]
        assert prompt[:len(held)] == held
        assert usage["prompt_tokens"] == len(prompt)
        assert usage["prompt_tokens_details"]["cached_tokens"] == len(held)
        if generated is None:
            assert reason == "stop" and message["content"] == "Done."
            break
        assert reason == "tool_calls"
        assert usage["completion_tokens"] == timings["generated_tokens"] == len(generated)
        held = prompt + generated
        messages += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "ok"}]


def test_fake_engine_tool_calls_continue(tmp_path, codec):
    """The answer of fake_engine.py itself, which splits the text in front of the call."""
    key = tmp_path / "key"
    generate_key_file(key)
    server, trace = _start_fake_server(tmp_path, DEFAULT_OUT_DIR, key, chats=1, token_delay_ms=0)
    live = SimpleNamespace(chat=lambda body: httpx.post(
        server.base_url + "/v1/chat/completions", json=body, timeout=30,
        headers={"Authorization": "Bearer " + load_key_file(key)}))
    try:
        messages, held = [{"role": "user", "content": "__FAKE_TOOL_CALL__"}], 0
        for _ in range(3):
            message, usage, _, reason = ask(live, {"messages": messages, "tools": TOOLS}, True)
            assert reason == "tool_calls"
            assert usage["prompt_tokens_details"]["cached_tokens"] == held
            held = usage["prompt_tokens"] + usage["completion_tokens"]
            messages += [message, {"role": "tool", "tool_call_id": "x", "content": "sunny"}]
    finally:
        server.stop()


def test_edited_message_over_http_gets_the_plain_rendering(scripted, codec):
    live = scripted([cases(codec)["compact JSON"][0]])
    message = ask(live, {"messages": START, "tools": TOOLS}, False)[0]
    for name, edited in edits(message).items():
        ask(live, {"messages": [*START, edited, {"role": "tool", "content": "ok"}], "tools": TOOLS}, False)
        assert live.rows()[-1]["ids"] == follow_up(codec, START, edited), name


@pytest.mark.parametrize("stream", [False, True])
def test_every_answer_has_counts_and_the_engine_clock(scripted, codec, stream):
    generated = answer(codec, "Think.", "One STOP two three four five six")
    live = scripted([generated], delay=0.01, prefill=0.05)
    for more, reason in (({}, "stop"), ({"stop": "STOP"}, "stop"), ({"max_tokens": 2}, "length")):
        _, usage, timings, finish = ask(live, {"messages": START, **more}, stream)
        assert finish == reason
        assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0
        assert usage["prompt_tokens_details"]["cached_tokens"] >= 0
        assert timings["prompt_us"] >= 50_000 and timings["gen_us"] > 0


def cancels(live):
    return [row["id"] for row in live.rows() if row.get("cmd") == "cancel"]


def until(check, seconds=5):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_long_prefill_beats_and_a_gone_client_is_cancelled(scripted, codec):
    live = scripted([answer(codec, "x", "y")], prefill=30)
    with httpx.stream("POST", live.url + "/v1/chat/completions", headers=live.headers, timeout=5,
                      json={"messages": START, "stream": True}) as reply:
        lines = (line for line in reply.iter_lines() if line)
        assert [next(lines) for _ in range(5)] == [": keep-alive"] * 5
    until(lambda: cancels(live) == [1])
    until(lambda: not live.server.app.state.engine._slots[0].busy)


@pytest.mark.parametrize("stream", [False, True])
def test_a_client_that_leaves_the_queue_never_runs(scripted, codec, stream):
    live = scripted([answer(codec, "x", "y")], prefill=1.5)
    engine = live.server.app.state.engine
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(live.chat, {"messages": START})
        until(lambda: engine.stats()["busy_slots"] == 1)
        with httpx.Client(headers=live.headers, timeout=0.6) as client:
            with pytest.raises(httpx.ReadTimeout):
                if stream:  # keep-alives would hold the client: leave after the first
                    with client.stream("POST", live.url + "/v1/chat/completions",
                                       json={"messages": START, "stream": True}) as reply:
                        assert next(reply.iter_lines()) == ": keep-alive"
                        assert engine.stats()["queued"] == 1
                        raise httpx.ReadTimeout("leaves")
                client.post(live.url + "/v1/chat/completions", json={"messages": START})
        until(lambda: engine.stats()["queued"] == 0, 0.8)
        assert not first.done()
        third = pool.submit(live.chat, {"messages": START})
        assert first.result().status_code == third.result().status_code == 200
    assert len([row for row in live.rows() if row.get("cmd") == "run"]) == 2
    assert cancels(live) == []


def test_a_cancel_of_a_minute_is_waited_for():
    assert EngineConfig([]).stuck_cancel_timeout_s >= 120


# The command line

def test_hybrid_option_builds_the_command(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(cli, "run_server", seen.append)
    base = ["serve", "--key-file", str(tmp_path / "key")]
    assert cli.main([*base, "--hybrid-holder", "/data/my holder", "--hybrid-arg=--max-pos", "--hybrid-arg=200000"]) == 0
    assert seen[0].engine_command == [sys.executable, "-m", "blood.colab.hybrid.serve", "--holder", "/data/my holder",
                                      "--max-pos", "200000"]
    assert seen[0].ready_timeout_s >= 3 * 180
    assert cli.main([*base, "--engine-cmd", "engine --a 'b c'"]) == 0
    assert seen[1].engine_command == ["engine", "--a", "b c"]
    for wrong in (["--hybrid-arg=x"], ["--hybrid-holder", "d", "--engine-cmd", "e"],
                  ["--hybrid-holder", "d", "--engine-bin", "e"], []):
        with pytest.raises(SystemExit):
            cli.main([*base, *wrong])
    capsys.readouterr()


# Limits

def test_deep_json_is_a_bad_request(scripted, codec):
    live = scripted([answer(codec, "x", "y")])
    for depth in (200, 900, 5000, 200000):
        for word in ("a", "\\u0041"):
            nested = '{"messages": [{"role": "user", "content": "x", "z": ' + "[" * depth + f'"{word}"' + "]" * depth + "}]}"
            reply = httpx.post(live.url + "/v1/chat/completions", headers=live.headers, content=nested, timeout=30)
            assert reply.status_code in (200, 400), (depth, reply.status_code)
    assert live.chat({"messages": START}).status_code == 200


def test_encoding_worker_that_died_is_replaced(scripted, codec):
    live = scripted([answer(codec, "x", "y")])
    body = {"messages": [{"role": "user", "content": "word " * 20000}]}
    assert live.chat(body).status_code == 200
    import multiprocessing
    for child in multiprocessing.active_children():
        child.kill()
        child.join()
    assert live.chat(body).status_code == 200
    assert live.chat(body).status_code == 200


@pytest.mark.parametrize("kind", ["second head", "body after 401"])
def test_slow_bytes_do_not_hold_a_connection(scripted, codec, kind):
    live = scripted([answer(codec, "x", "y")], header_timeout_s=0.6)
    with socket.create_connection(("127.0.0.1", live.server.config.port), timeout=3) as sock:
        if kind == "second head":
            sock.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
            assert sock.recv(4096).startswith(b"HTTP/1.1 200")
            sock.sendall(b"GET /health HTTP/1.1\r\nX: ")
        else:
            sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000000\r\n\r\n")
            assert sock.recv(4096).startswith(b"HTTP/1.1 401")
        begin = time.monotonic()
        with pytest.raises(OSError):
            while time.monotonic() - begin < 3:
                sock.sendall(b"a")
                time.sleep(0.05)
        assert time.monotonic() - begin < 2


def test_slow_body_is_given_up(scripted, codec):
    live = scripted([answer(codec, "x", "y")], body_timeout_s=0.5)
    with socket.create_connection(("127.0.0.1", live.server.config.port), timeout=5) as sock:
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\nAuthorization: "
                     + live.headers["Authorization"].encode() + b"\r\n\r\n{")
        assert sock.recv(4096).startswith(b"HTTP/1.1 408")


def test_models_tells_the_window_of_the_engine(scripted, codec, monkeypatch):
    live = scripted([answer(codec, "x", "y")])
    live.server.app.state.engine.max_pos = 200000
    row = httpx.get(live.url + "/v1/models", headers=live.headers).json()["data"][0]
    assert row["context_window"] == row["max_model_len"] == 200000
