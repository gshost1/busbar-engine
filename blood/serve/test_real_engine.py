"""Synthetic weights, real relay. Set BLOOD_TEST_LAYER and BLOOD_TEST_MODEL to enable.

Create the model with ds1214_fixture <published first GGUF part> api.gguf 40 8.
Run blood.serve download first to verify the pinned tokenizer.
"""
import concurrent.futures
import json
import os
import subprocess
import threading

import httpx
import pytest

from blood.serve.__main__ import relay_command
from blood.serve.auth import generate_key_file, load_key_file
from blood.serve.encoding_bridge import DeepSeekCodec
from blood.serve.engine import parse_kv_line
from blood.serve.server import ServerConfig
from blood.serve.test_serve_synthetic import LiveSyntheticServer, _free_port


def direct(binary, model, ids, stop):
    cmd = relay_command(binary, model, ["--max-pos", "512"])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            assert "vocab=129280" in child.stdout.readline()
            print("run id=1 chat=0 tokens=" + ",".join(map(str, ids)),
                  "steps=4", f"stop={stop}", file=child.stdin, flush=True)
            generated = []
            for line in child.stdout:
                verb, fields = parse_kv_line(line)
                assert verb in ("start", "tok", "done"), line
                if verb == "tok":
                    generated.extend(map(int, fields["t"].split(",")))
                if verb == "done":
                    assert len(generated) == int(fields["tokens"])
                    return generated
            pytest.fail("relay exited without done")
        finally:
            child.stdin.close()


@pytest.mark.skipif(not os.getenv("BLOOD_TEST_LAYER"), reason="requires synthetic GGUF and layer model build")
def test_real_relay(tmp_path, monkeypatch):
    binary, model = os.environ["BLOOD_TEST_LAYER"], os.environ["BLOOD_TEST_MODEL"]
    monkeypatch.setenv("BLOOD_THREADS", "2")
    codec = DeepSeekCodec()
    messages = [dict(role="user", content="Describe a star.")]
    _, ids, _ = codec.encode_chat(messages)
    expected = direct(binary, model, ids, codec.eos_id)
    assert len(expected) == 4
    assert direct(binary, model, ids, expected[0]) == expected[:1]
    key = tmp_path / "key"
    generate_key_file(key)
    cmd = relay_command(binary, model, ["--max-pos", "512", "--chats", "8",
                                        "--together", "8", "--chunk", "32", "--prefill", "1152"])
    server = LiveSyntheticServer(ServerConfig(cmd, key, port=_free_port(), max_restarts=0))
    engine = server.app.state.engine
    completed = []
    cancelled = threading.Event()
    complete = engine._complete_run

    def record(run, event):
        completed.append((run, event))
        complete(run, event)
        if event.reason == "cancelled":
            cancelled.set()

    monkeypatch.setattr(engine, "_complete_run", record)
    server.start()
    try:
        with httpx.Client(base_url=server.base_url, timeout=90,
                          headers={"Authorization": "Bearer " + load_key_file(key)}) as client:
            url = "/v1/chat/completions"
            body = dict(messages=messages, max_tokens=4, model=server.config.model_id)
            assert client.post(url, json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
            long = [dict(role="user", content=" star" * 600)]
            assert client.post(url, json=dict(body, messages=long)).status_code == 400
            first = client.post(url, json=body).raise_for_status().json()
            assert completed[-1][0].generated_tokens == expected
            assert first["usage"]["completion_tokens"] == len(expected)
            assert first["usage"]["prompt_tokens"] == len(ids)
            assert first["choices"][0]["finish_reason"] == "length"
            with client.stream("POST", url, json=dict(body, stream=True,
                               stream_options={"include_usage": True})) as response:
                frames = [line[6:] for line in response.raise_for_status().iter_lines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            assert json.loads(frames[-2])["usage"]["completion_tokens"] == len(expected)
            assert completed[-1][0].generated_tokens == expected
            turn = messages + [dict(role="assistant", reasoning_content="discard this hidden thought",
                                    content="A star."), dict(role="user", content="Go on.")]
            second = client.post(url, json=dict(body, messages=turn)).raise_for_status().json()
            assert second["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            assert completed[-1][0].prompt_tokens == codec.encode_chat(turn, drop_thinking=True)[1]
            for temp in (1e-5, 0.8):
                sampled = client.post(url, json=dict(body, temperature=temp, top_p=0.9, seed=2**63-1))
                assert sampled.raise_for_status().json()["usage"]["completion_tokens"] == 4
            with client.stream("POST", url, json=dict(body, stream=True, max_tokens=300)) as response:
                assert next(response.raise_for_status().iter_lines()).startswith("data: ")
            assert cancelled.wait(30)
            assert client.post(url, json=body).raise_for_status().json()["usage"]["completion_tokens"] == 4
            barrier = threading.Barrier(8)

            def chat(i):
                barrier.wait(timeout=10)
                data = dict(body, messages=[dict(role="user", content=f"Chat number {i}")])
                return client.post(url, json=data).raise_for_status().json()["usage"]["completion_tokens"]

            with concurrent.futures.ThreadPoolExecutor(8) as pool:
                assert list(pool.map(chat, range(8))) == [4] * 8
            assert len({run.slot_index for run, _ in completed[-8:]}) == 8
            print("synthetic direct/HTTP tokens", expected, "cached",
                  second["usage"]["prompt_tokens_details"]["cached_tokens"], "8 chats, disconnect cancelled")
    finally:
        server.stop()


def test_fake_rejects_bad_relay_invocations():
    from blood.serve.fake_engine import main
    valid = ["relay", "model", "--layers", "0-40", "--listen", "23456",
             "--next", "23456", "--serve", "1"]
    for args in (valid[:2] + valid[-2:], valid + ["--unknown", "1"],
                 valid + ["--chats", "9", "--check", "1"],
                 valid + ["--spark-file", "a", "--dspine-file", "b"],
                 valid + ["--phases", "3"], valid + ["--prompt", "3"]):
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2


def test_eos_counts_without_visible_text():
    codec = DeepSeekCodec()
    decoder = codec.make_stream_decoder("chat")
    delta = decoder.feed([codec.eos_id])
    assert not delta.content
    assert decoder.completion_tokens == 1
