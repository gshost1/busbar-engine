"""SYNTHETIC end-to-end tests of blood.serve against blood/serve/fake_engine.py.

All tests in this module use the synthetic fake engine (not real model weights).
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import httpx
import openai
import pytest
import uvicorn

from blood.serve.auth import KeyFileError, generate_key_file, load_key_file
from blood.serve.bench import run_bench
from blood.serve.download_tokenizer import DEFAULT_OUT_DIR, download_all, verify_dir
from blood.serve.server import ServerConfig, create_app, make_header_timeout_protocol

FAKE_ENGINE_PATH = Path(__file__).resolve().parent / "fake_engine.py"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LiveSyntheticServer:
    """Runs uvicorn + blood.serve in a background thread against fake_engine.py."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.app = create_app(config)
        protocol_cls = make_header_timeout_protocol(config.header_timeout_s)
        uv_cfg = uvicorn.Config(
            app=self.app,
            host=config.host,
            port=config.port,
            http=protocol_cls,  # type: ignore[arg-type]
            limit_concurrency=config.max_concurrency + config.max_queue_size,
            access_log=False,
            log_level="warning",
        )
        self._server = uvicorn.Server(uv_cfg)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{self.base_url}/health", timeout=1.0)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.05)
        raise RuntimeError("Synthetic server did not become healthy in time")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)


@pytest.fixture(scope="session")
def tokenizer_dir() -> Path:
    if not verify_dir(DEFAULT_OUT_DIR):
        download_all(DEFAULT_OUT_DIR)
    return DEFAULT_OUT_DIR


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    kf = tmp_path / "api.key"
    generate_key_file(kf)
    return kf


def _start_fake_server(
    tmp_path: Path,
    tokenizer_dir: Path,
    key_file: Path,
    *,
    chats: int = 2,
    max_pos: int = 409600,
    max_body_bytes: int = 16 * 1024 * 1024,
    max_queue_size: int = 16,
    header_timeout_s: float = 5.0,
    keepalive_s: float = 0.3,
    token_delay_ms: float = 2.0,
    max_restarts: int = 3,
    restart_backoff_base_s: float = 0.1,
) -> tuple[LiveSyntheticServer, Path]:
    trace_file = tmp_path / "engine_trace.jsonl"
    port = _free_port()
    cmd = [
        sys.executable,
        str(FAKE_ENGINE_PATH),
        "--tokenizer",
        str(tokenizer_dir / "tokenizer.json"),
        "--chats",
        str(chats),
        "--max-pos",
        str(max_pos),
        "--trace-file",
        str(trace_file),
        "--token-delay-ms",
        str(token_delay_ms),
    ]
    cfg = ServerConfig(
        engine_command=cmd,
        key_file=key_file,
        tokenizer_dir=tokenizer_dir,
        port=port,
        max_body_bytes=max_body_bytes,
        max_queue_size=max_queue_size,
        header_timeout_s=header_timeout_s,
        keepalive_s=keepalive_s,
        max_restarts=max_restarts,
        restart_backoff_base_s=restart_backoff_base_s,
    )
    srv = LiveSyntheticServer(cfg)
    srv.start()
    return srv, trace_file


def _read_trace(trace_file: Path) -> List[Dict[str, Any]]:
    if not trace_file.exists():
        return []
    return [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_keygen_and_key_permissions(tmp_path: Path, tokenizer_dir: Path) -> None:
    kf = tmp_path / "sub" / "secret.key"
    proc = subprocess.run(
        [sys.executable, "-m", "blood.serve", "keygen", str(kf)],
        capture_output=True,
        text=True,
        check=True,
    )
    key_val = load_key_file(kf)
    # Key must NEVER be printed by keygen
    assert key_val not in proc.stdout
    assert key_val not in proc.stderr
    assert stat.S_IMODE(os.stat(kf).st_mode) == 0o600

    # A second keygen leaves the key alone
    again = subprocess.run([sys.executable, "-m", "blood.serve", "keygen", str(kf)], capture_output=True, text=True)
    assert again.returncode == 2 and "already exists" in again.stderr and load_key_file(kf) == key_val

    fifo, binary = tmp_path / "fifo", tmp_path / "binary"
    os.mkfifo(fifo, 0o600)
    binary.write_bytes(b"\xff" * 32)
    binary.chmod(0o600)
    for bad, why in ((fifo, "regular"), (tmp_path, "regular"), (binary, "ASCII"), (tmp_path / "none", "exist")):
        with pytest.raises(KeyFileError, match=why):
            load_key_file(bad)

    # Refuse to start when mode is not 0600
    os.chmod(kf, 0o644)
    with pytest.raises(KeyFileError, match="0o600"):
        create_app(
            ServerConfig(
                engine_command=["true"],
                key_file=kf,
                tokenizer_dir=tokenizer_dir,
            )
        )


def test_synthetic_health_models_and_auth(tmp_path: Path, tokenizer_dir: Path, key_file: Path) -> None:
    srv, _ = _start_fake_server(tmp_path, tokenizer_dir, key_file)
    api_key = load_key_file(key_file)
    try:
        # /health requires no auth and contains no secrets
        h = httpx.get(f"{srv.base_url}/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert api_key not in h.text

        # /v1/models requires auth
        assert httpx.get(f"{srv.base_url}/v1/models").status_code == 401
        assert httpx.get(f"{srv.base_url}/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401

        m = httpx.get(f"{srv.base_url}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
        assert m.status_code == 200
        data = m.json()["data"]
        assert len(data) == 1
        assert data[0]["context_window"] == 409600
    finally:
        srv.stop()


def test_synthetic_utf8_stop_tools_keepalive_and_limits(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    srv, trace_file = _start_fake_server(
        tmp_path,
        tokenizer_dir,
        key_file,
        max_pos=512,
        max_body_bytes=4096,
        keepalive_s=0.2,
    )
    api_key = load_key_file(key_file)
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        # 1. UTF-8 split multi-byte emoji + CJK in streaming mode
        with httpx.stream(
            "POST",
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "__FAKE_UTF8_SPLIT__"}],
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp:
            assert resp.status_code == 200
            reason_s, content_s, saw_done = [], [], False
            usage = None
            for line in resp.iter_lines():
                if line == "data: [DONE]":
                    saw_done = True
                    break
                if line.startswith("data: "):
                    obj = json.loads(line[6:])
                    if obj.get("usage"):
                        usage = obj["usage"]
                    if obj.get("choices"):
                        d = obj["choices"][0]["delta"]
                        if d.get("reasoning_content"):
                            assert "\ufffd" not in d["reasoning_content"]
                            reason_s.append(d["reasoning_content"])
                        if d.get("content"):
                            assert "\ufffd" not in d["content"]
                            content_s.append(d["content"])
            assert saw_done
            assert "🌍🚀 世界你好!" in "".join(content_s)
            assert "🌍" in "".join(reason_s)
            assert usage is not None
            assert usage["completion_tokens_details"]["reasoning_tokens"] > 0

        # 2. Stop string split across token boundaries
        r_stop = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "__FAKE_STOP_SPLIT__"}],
                "stop": ["ALPHA_STOP_HERE"],
            },
        )
        assert r_stop.status_code == 200
        j_stop = r_stop.json()
        assert j_stop["choices"][0]["message"]["content"] == "Before "
        assert j_stop["choices"][0]["finish_reason"] == "stop"

        # 3. DSML tool calls (non-stream)
        r_tc = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "__FAKE_TOOL_CALL__"}],
            },
        )
        assert r_tc.status_code == 200
        j_tc = r_tc.json()
        assert j_tc["choices"][0]["finish_reason"] == "tool_calls"
        tcs = j_tc["choices"][0]["message"]["tool_calls"]
        assert len(tcs) == 1
        assert tcs[0]["function"]["name"] == "get_weather"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo", "days": 3}

        # 4. SSE keep-alive comments during slow prefill
        raw_lines: List[str] = []
        with httpx.stream(
            "POST",
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "__FAKE_SLOW_PREFILL__"}],
                "stream": True,
            },
            timeout=10.0,
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                raw_lines.append(line)
        assert any(l == ": keep-alive" for l in raw_lines)
        assert "data: [DONE]" in raw_lines

        # 5. Context length exceeded -> OpenAI error code context_length_exceeded
        long_text = "word " * 700
        r_ctx = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": long_text}],
            },
        )
        assert r_ctx.status_code == 400
        assert r_ctx.json()["error"]["code"] == "context_length_exceeded"

        # 6. Body size limit -> 413
        huge_text = "x" * 5000
        r_big = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": huge_text}],
            },
        )
        assert r_big.status_code == 413
    finally:
        srv.stop()


def test_synthetic_header_timeout_closes_slowloris(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    srv, _ = _start_fake_server(tmp_path, tokenizer_dir, key_file, header_timeout_s=0.4)
    try:
        sock = socket.create_connection(("127.0.0.1", srv.config.port), timeout=2.0)
        sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        # Do not finish headers; server must close the socket after header_timeout_s
        sock.settimeout(2.0)
        t0 = time.monotonic()
        data = sock.recv(1024)
        elapsed = time.monotonic() - t0
        sock.close()
        assert data == b""
        assert elapsed < 1.8
    finally:
        srv.stop()


def test_synthetic_engine_crash_503_and_bounded_restart(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    srv, _ = _start_fake_server(
        tmp_path,
        tokenizer_dir,
        key_file,
        max_restarts=2,
        restart_backoff_base_s=0.1,
    )
    api_key = load_key_file(key_file)
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        # Trigger crash in fake engine
        r_crash = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "__FAKE_CRASH__"}],
            },
            timeout=5.0,
        )
        assert r_crash.status_code == 503

        # Wait for bounded restart to bring engine back healthy
        deadline = time.monotonic() + 5.0
        recovered = False
        while time.monotonic() < deadline:
            h = httpx.get(f"{srv.base_url}/health")
            if h.status_code == 200:
                recovered = True
                break
            time.sleep(0.05)
        assert recovered

        # Subsequent request succeeds cleanly
        r_ok = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "deepseek-v4.1-flash-1214",
                "messages": [{"role": "user", "content": "Hello after restart"}],
            },
            timeout=5.0,
        )
        assert r_ok.status_code == 200
        assert "Synthetic reply" in r_ok.json()["choices"][0]["message"]["content"]
    finally:
        srv.stop()


def test_synthetic_official_openai_client_e2e(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    """Official `openai` Python client test (SYNTHETIC fake engine):
    - non-stream
    - stream (with include_usage)
    - wrong key -> 401
    - disconnect -> cancel seen by engine
    - 2-turn chat reuses its slot
    """
    srv, trace_file = _start_fake_server(
        tmp_path,
        tokenizer_dir,
        key_file,
        chats=2,
        token_delay_ms=2.0,
    )
    api_key = load_key_file(key_file)
    try:
        # 1. Wrong key -> 401 AuthenticationError
        bad_client = openai.OpenAI(base_url=f"{srv.base_url}/v1", api_key="sk-wrong-key")
        with pytest.raises(openai.AuthenticationError) as exc_info:
            bad_client.chat.completions.create(
                model="deepseek-v4.1-flash-1214",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert exc_info.value.status_code == 401

        client = openai.OpenAI(base_url=f"{srv.base_url}/v1", api_key=api_key)

        # 2. Non-stream chat completion
        resp = client.chat.completions.create(
            model="deepseek-v4.1-flash-1214",
            messages=[
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "What is 2+2?"},
            ],
            max_tokens=64,
        )
        assert resp.choices[0].message.content == "Synthetic reply: 4."
        assert getattr(resp.choices[0].message, "reasoning_content", None) == "2 + 2 equals 4."
        assert resp.usage is not None
        assert resp.usage.prompt_tokens > 0
        assert resp.usage.completion_tokens > 0

        # 3. 2-turn chat reuses the same slot with cached_tokens > 0
        turn2 = client.chat.completions.create(
            model="deepseek-v4.1-flash-1214",
            messages=[
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": resp.choices[0].message.content},
                {"role": "user", "content": "Now add 1."},
            ],
            max_tokens=64,
        )
        assert turn2.usage is not None
        assert turn2.usage.prompt_tokens_details is not None
        assert turn2.usage.prompt_tokens_details.cached_tokens > 0

        trace_after_turn2 = _read_trace(trace_file)
        runs = [e for e in trace_after_turn2 if e.get("cmd") == "run"]
        assert len(runs) >= 2
        assert runs[1]["chat"] == runs[0]["chat"]
        assert runs[1]["reused"] > 0

        # 4. Streaming chat completion with include_usage
        stream = client.chat.completions.create(
            model="deepseek-v4.1-flash-1214",
            messages=[{"role": "user", "content": "Stream test"}],
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=64,
        )
        streamed_reason, streamed_content = [], []
        stream_usage = None
        for chunk in stream:
            if chunk.usage is not None:
                stream_usage = chunk.usage
            if chunk.choices:
                delta = chunk.choices[0].delta
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    streamed_reason.append(rc)
                if delta.content:
                    streamed_content.append(delta.content)
        assert "".join(streamed_reason) == "2 + 2 equals 4."
        assert "".join(streamed_content) == "Synthetic reply: 4."
        assert stream_usage is not None
        assert stream_usage.completion_tokens > 0

        # 5. Disconnect mid-stream -> engine sees `cancel id=...`
        slow_stream = client.chat.completions.create(
            model="deepseek-v4.1-flash-1214",
            messages=[{"role": "user", "content": "__FAKE_SLOW_STREAM__ __FAKE_LONG_STREAM__"}],
            stream=True,
            max_tokens=128,
        )
        # Read one chunk then abruptly close the HTTP stream
        for _ in slow_stream:
            break
        slow_stream.close()

        deadline = time.monotonic() + 5.0
        saw_cancel = False
        while time.monotonic() < deadline:
            if any(e.get("cmd") == "cancel" for e in _read_trace(trace_file)):
                saw_cancel = True
                break
            time.sleep(0.05)
        assert saw_cancel, "Expected fake engine to receive `cancel id=...` after client disconnect"

        # 6. bench.py smoke test against synthetic server
        report = asyncio.run(
            run_bench(
                base_url=srv.base_url,
                key_file=key_file,
                model="deepseek-v4.1-flash-1214",
                chats=2,
                max_tokens=64,
                reasoning_effort="max",
                turns=["First bench turn", "Second bench turn"],
            )
        )
        assert report["chats"] == 2
        assert report["turn2_cached_tokens"] > 0
        assert report["total_completion_tokens"] > 0
    finally:
        srv.stop()


def test_synthetic_bounded_queue_overflow_returns_503(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    srv, _ = _start_fake_server(
        tmp_path,
        tokenizer_dir,
        key_file,
        chats=1,
        max_queue_size=1,
        token_delay_ms=2.0,
    )
    api_key = load_key_file(key_file)
    headers = {"Authorization": f"Bearer {api_key}"}

    async def _fire_three() -> List[int]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async def _one(i: int) -> int:
                r = await client.post(
                    f"{srv.base_url}/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "deepseek-v4.1-flash-1214",
                        "messages": [{"role": "user", "content": f"__FAKE_SLOW_PREFILL__ req {i}"}],
                    },
                )
                return r.status_code

            # Stagger slightly so slot 0 is taken, queue slot 1 is taken, and 3rd overflows
            t1 = asyncio.create_task(_one(1))
            await asyncio.sleep(0.1)
            t2 = asyncio.create_task(_one(2))
            await asyncio.sleep(0.1)
            t3 = asyncio.create_task(_one(3))
            return list(await asyncio.gather(t1, t2, t3))

    try:
        codes = asyncio.run(_fire_three())
        assert codes.count(200) == 2
        assert codes.count(503) == 1
    finally:
        srv.stop()


def test_run_sh_syntax_and_key_mode_guard(tmp_path: Path) -> None:
    run_sh = Path(__file__).resolve().parent / "run.sh"
    subprocess.run(["bash", "-n", str(run_sh)], check=True)

    fake_bin = tmp_path / "layer"
    # Stand in for Python too, so a safe key reaches serve without downloading or binding.
    fake_bin.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    os.chmod(fake_bin, 0o755)
    fake_model = tmp_path / "model"
    fake_model.mkdir()
    key = tmp_path / "api.key"
    key.write_text("sk-blood-0123456789abcdef\n", encoding="utf-8")

    def launch(mode: int, *args: str, key_path: Path = key, stdin=None) -> subprocess.CompletedProcess:
        (tmp_path / key_path).chmod(mode)
        return subprocess.run(
            [str(run_sh), str(fake_bin), str(fake_model), str(key_path), *args],
            cwd=tmp_path,
            stdin=stdin,
            env={**os.environ, "PYTHON": str(fake_bin)},
            capture_output=True,
            text=True,
        )

    for mode in (0o644, 0o4600, 0o400):
        proc = launch(mode)
        assert proc.returncode == 2
        assert "mode 600 is required" in proc.stderr

    proc = launch(0o600)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[:3] == ["-m", "blood.serve", "serve"]
    proc = launch(0o600, "--flag", "two words")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-2:] == ["--engine-arg=--flag", "--engine-arg=two words"]

    link = tmp_path / "key.link"
    link.symlink_to(key)
    proc = launch(0o600, key_path=link)
    assert proc.returncode == 2
    assert "key file must not be a symlink" in proc.stderr

    # GNU stat treats a bare "-" as stdin, which would pass even for an unsafe key.
    dash = Path("-")
    (tmp_path / dash).write_bytes(key.read_bytes())
    with key.open("rb") as stdin:
        proc = launch(0o644, key_path=dash, stdin=stdin)
        assert proc.returncode == 2
        assert "mode 600 is required" in proc.stderr
        proc = launch(0o600, key_path=dash, stdin=stdin)
        assert proc.returncode == 0, proc.stderr
        argv = proc.stdout.splitlines()
        assert argv[argv.index("--key-file") + 1] == "./-"


def test_interleaved_shared_header_prefers_free_then_oldest_then_continuation():
    from blood.serve.engine import EngineConfig, EngineManager, SlotState

    manager = EngineManager(EngineConfig(command=[]))
    slots = manager._slots = [SlotState(i) for i in range(3)]
    header = [0] + [7] * 27 + [128803]
    for i in range(3):
        prompt = header + [100 + i, 128804, 128821]
        assert manager._pick_idle_slot(prompt) == i
        slots[i].prompt_length = len(prompt)
        slots[i].tokens = prompt + [5] * 30
        slots[i].last_used = i + 1
    for i in (2, 0, 1):
        assert manager._pick_idle_slot(header + [100 + i, 128804, 128822, 3, 1, 128803]) == i
        slots[i].last_used += 10
    assert manager._pick_idle_slot(header + [999]) == 0
    slots[0].tokens += [9] * 1000
    assert manager._pick_idle_slot(header + [999]) == 1


def test_slow_encoding_sends_heartbeats_and_keeps_health_responsive(tmp_path, tokenizer_dir, key_file):
    srv, _ = _start_fake_server(tmp_path, tokenizer_dir, key_file, keepalive_s=0.05)
    codec = srv.app.state.codec
    encode = codec.encode_chat
    release = threading.Event()

    def delayed(*args, **kwargs):
        assert release.wait(5)
        return encode(*args, **kwargs)

    codec.encode_chat = delayed
    try:
        with httpx.stream("POST", srv.base_url + "/v1/chat/completions",
                          headers={"Authorization": "Bearer " + load_key_file(key_file)},
                          json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
                          timeout=3) as response:
            lines = response.iter_lines()
            assert next(lines) == ": keep-alive"
            assert httpx.get(srv.base_url + "/health", timeout=2).status_code == 200
            release.set()
            assert "data: [DONE]" in list(lines)
    finally:
        release.set()
        srv.stop()


def test_engine_clock_and_concurrent_window():
    from types import SimpleNamespace
    from blood.serve.bench import phase4_metrics

    def turn(end):
        return SimpleNamespace(prefill_s=2, decode_s=4, end_s=end, generated=21, prompt_tokens=120,
                               cached_tokens=20, reasoning_tokens=10, reasoning_s=2, answer_tokens=10,
                               answer_s=2, ttft_s=3)
    row = phase4_metrics([turn(10), turn(11)])
    assert row['prefill_tok_s'] == 50
    assert row['decode_tok_s'] == 5
    assert row['decode_window_s'] == 5
    assert row['overall_tok_s'] == 8
    assert row['all_decode_tok_s'] == 10
    assert row['total_tok_s'] == 10


def test_engine_startup_timeout_is_terminal(tmp_path):
    from blood.serve.engine import EngineConfig, EngineManager, EngineUnavailableError

    async def exercise():
        path = tmp_path / 'starts'
        command = [sys.executable, '-c', f"import time; open({str(path)!r}, 'a').write('x'); time.sleep(30)"]
        engine = EngineManager(EngineConfig(command, ready_timeout_s=.5, restart_backoff_base_s=.01))
        try:
            with pytest.raises(EngineUnavailableError, match="within"):
                await engine.start()
            await asyncio.wait_for(engine._reader_task, timeout=2)
            assert engine.state == 'down'
            assert engine._restart_task is None and path.read_text() == 'x'
        finally:
            await engine.stop()
    asyncio.run(exercise())


def test_large_pipe_dispatch_yields_under_backpressure():
    from blood.serve.engine import EngineConfig, EngineManager
    from types import SimpleNamespace

    async def exercise():
        blocked, release = asyncio.Event(), asyncio.Event()
        chunks = []

        class Pipe:
            def write(self, data):
                chunks.append(data)
            async def drain(self):
                blocked.set()
                await release.wait()

        engine = EngineManager(EngineConfig([]))
        engine._proc = SimpleNamespace(stdin=Pipe(), returncode=None)
        engine._handle_line("ready max_pos=409600 chats=2 vocab=130000")
        tokens = [123456] * 390000
        task = asyncio.create_task(engine.start_run(tokens, steps=1, stop_ids=[1]))
        await asyncio.wait_for(blocked.wait(), timeout=5)
        assert not task.done() and len(chunks) == 1 and len(chunks[0]) <= 65536
        release.set()
        run = await asyncio.wait_for(task, timeout=5)
        assert b''.join(chunks).count(b'123456') == len(tokens)
        assert run.slot_index == 0
    asyncio.run(exercise())


def test_bench_records_finish_reason_and_truncation(tmp_path: Path, tokenizer_dir: Path, key_file: Path) -> None:
    from types import SimpleNamespace
    from blood.serve.bench import phase4_metrics

    t_cut = SimpleNamespace(
        prefill_s=1.0, decode_s=2.0, end_s=10.0, generated=11, prompt_tokens=100,
        cached_tokens=0, reasoning_tokens=10, reasoning_s=2.0, answer_tokens=0,
        answer_s=0.0, ttft_s=1.0, finish_reason="length",
    )
    row = phase4_metrics([t_cut])
    assert row["finish_reason"] == "length"
    assert row["truncated"] is True

    srv, _ = _start_fake_server(tmp_path, tokenizer_dir, key_file, chats=1, token_delay_ms=1.0)
    try:
        report = asyncio.run(
            run_bench(
                base_url=srv.base_url,
                key_file=key_file,
                model="deepseek-v4.1-flash-1214",
                chats=1,
                max_tokens=2,
                reasoning_effort="max",
                turns=[],
                case="needle",
                tokens=256,
            )
        )
        assert report["finish_reason"] == "length"
        assert report["truncated"] is True
        assert report["needle_found"] is None
    finally:
        srv.stop()


def test_batch_metrics_reports_all_decode_rate_and_overall_rate() -> None:
    from types import SimpleNamespace
    from blood.serve.bench import phase4_metrics

    # Chat 0 decodes [1, 11] (100 decode toks); chat 1 decodes [6, 16] (100 decode toks).
    # Union window is 15s (overall = 200/15); overlap window [6, 11] is 5s (all_decode = 20).
    t0 = SimpleNamespace(
        prefill_s=1.0, decode_s=10.0, end_s=11.0, generated=101, prompt_tokens=50,
        cached_tokens=0, reasoning_tokens=50, reasoning_s=5.0, answer_tokens=50,
        answer_s=5.0, ttft_s=1.0, finish_reason="stop",
    )
    t1 = SimpleNamespace(
        prefill_s=6.0, decode_s=10.0, end_s=16.0, generated=101, prompt_tokens=50,
        cached_tokens=0, reasoning_tokens=50, reasoning_s=5.0, answer_tokens=50,
        answer_s=5.0, ttft_s=6.0, finish_reason="stop",
    )
    row = phase4_metrics([t0, t1])
    assert row["overall_tok_s"] == pytest.approx(200.0 / 15.0)
    assert row["all_decode_window_s"] == pytest.approx(5.0)
    assert row["all_decode_tok_s"] == pytest.approx(20.0)
    assert row["total_tok_s"] == pytest.approx(20.0)


def test_malformed_engine_line_handling(tmp_path: Path) -> None:
    from blood.serve.engine import EngineConfig, EngineManager

    # 1) Single attributable malformed line fails only that run; engine stays ready for next run.
    script_attr = tmp_path / "eng_attr.py"
    script_attr.write_text(
        "import sys\n"
        "print('ready max_pos=1024 chats=1 vocab=100', flush=True)\n"
        "for line in sys.stdin:\n"
        "    parts = dict(p.split('=', 1) for p in line.strip().split()[1:] if '=' in p)\n"
        "    rid = parts.get('id', '1')\n"
        "    if rid == '1':\n"
        "        print('tok id=1 t=notanint', flush=True)\n"
        "    else:\n"
        "        print(f'start id={rid} chat=0 prompt=2 reused=0', flush=True)\n"
        "        print(f'tok id={rid} t=42', flush=True)\n"
        "        print(f'done id={rid} reason=stop prompt=2 reused=0 tokens=1 prompt_us=10 gen_us=10', flush=True)\n"
    )

    async def exercise_attr() -> None:
        eng = EngineManager(EngineConfig([sys.executable, str(script_attr)], max_restarts=0))
        await eng.start()
        try:
            r1 = await eng.start_run([1, 2], steps=4, stop_ids=[1])
            ev1 = await asyncio.wait_for(r1.queue.get(), timeout=3)
            assert ev1 is not None and ev1.kind == "err"
            assert eng.is_ready
            r2 = await eng.start_run([1, 2], steps=4, stop_ids=[1])
            kinds = []
            while True:
                ev = await asyncio.wait_for(r2.queue.get(), timeout=3)
                if ev is None:
                    break
                kinds.append(ev.kind)
            assert "done" in kinds
        finally:
            await eng.stop()

    asyncio.run(exercise_attr())

    # 2) Unattributable malformed line kills engine and transitions to down.
    script_unattr = tmp_path / "eng_unattr.py"
    script_unattr.write_text(
        "import sys, time\n"
        "print('ready max_pos=1024 chats=1 vocab=100', flush=True)\n"
        "sys.stdin.readline()\n"
        "print('tok id=bogus t=1', flush=True)\n"
        "time.sleep(30)\n"
    )

    async def exercise_unattr() -> None:
        eng = EngineManager(EngineConfig([sys.executable, str(script_unattr)], max_restarts=0))
        await eng.start()
        try:
            r1 = await eng.start_run([1, 2], steps=4, stop_ids=[1])
            ev1 = await asyncio.wait_for(r1.queue.get(), timeout=3)
            assert ev1 is not None and ev1.kind == "err"
            await asyncio.wait_for(eng._reader_task, timeout=3)
            assert eng.state == "down"
        finally:
            await eng.stop()

    asyncio.run(exercise_unattr())

    # 3) Repeated attributable malformed lines kill engine and transition to down.
    script_repeat = tmp_path / "eng_repeat.py"
    script_repeat.write_text(
        "import sys, time\n"
        "print('ready max_pos=1024 chats=1 vocab=100', flush=True)\n"
        "for line in sys.stdin:\n"
        "    parts = dict(p.split('=', 1) for p in line.strip().split()[1:] if '=' in p)\n"
        "    rid = parts.get('id', '1')\n"
        "    print(f'tok id={rid} t=bad', flush=True)\n"
        "    if int(rid) >= 3:\n"
        "        time.sleep(30)\n"
    )

    async def exercise_repeat() -> None:
        eng = EngineManager(EngineConfig([sys.executable, str(script_repeat)], max_restarts=0))
        await eng.start()
        try:
            for _ in range(3):
                r = await eng.start_run([1, 2], steps=4, stop_ids=[1])
                ev = await asyncio.wait_for(r.queue.get(), timeout=3)
                assert ev is not None and ev.kind == "err"
            await asyncio.wait_for(eng._reader_task, timeout=3)
            assert eng.state == "down"
        finally:
            await eng.stop()

    asyncio.run(exercise_repeat())


def test_cancel_keeps_slot_busy_and_kills_stuck_engine(tmp_path: Path) -> None:
    from blood.serve.engine import EngineConfig, EngineManager

    # 1) Engine acks cancel slowly (> cancel_timeout_s): slot stays busy until done arrives.
    script_slow = tmp_path / "eng_slow_cancel.py"
    script_slow.write_text(
        "import sys, time\n"
        "print('ready max_pos=1024 chats=1 vocab=100', flush=True)\n"
        "for line in sys.stdin:\n"
        "    if line.startswith('cancel '):\n"
        "        time.sleep(0.25)\n"
        "        print('done id=1 reason=cancelled prompt=2 reused=0 tokens=0 prompt_us=1 gen_us=1', flush=True)\n"
    )

    async def exercise_slow() -> None:
        eng = EngineManager(
            EngineConfig([sys.executable, str(script_slow)], cancel_timeout_s=0.05, max_restarts=0)
        )
        await eng.start()
        try:
            r = await eng.start_run([1, 2], steps=4, stop_ids=[1])
            await eng.cancel_run(r)
            # cancel_timeout_s elapsed, but engine has not emitted done yet: slot MUST stay busy!
            assert eng._slots[0].busy is True
            await asyncio.wait_for(r.done_event.wait(), timeout=2)
            assert eng._slots[0].busy is False
        finally:
            await eng.stop()

    asyncio.run(exercise_slow())

    # 2) Engine never acks cancel: after stuck_cancel_timeout_s it is killed and marked down.
    script_stuck = tmp_path / "eng_stuck_cancel.py"
    script_stuck.write_text(
        "import sys, time\n"
        "print('ready max_pos=1024 chats=1 vocab=100', flush=True)\n"
        "time.sleep(30)\n"
    )

    async def exercise_stuck() -> None:
        eng = EngineManager(
            EngineConfig(
                [sys.executable, str(script_stuck)],
                cancel_timeout_s=0.05,
                stuck_cancel_timeout_s=0.2,
                max_restarts=0,
            )
        )
        await eng.start()
        try:
            r = await eng.start_run([1, 2], steps=4, stop_ids=[1])
            await eng.cancel_run(r)
            assert eng._slots[0].busy is True
            await asyncio.wait_for(eng._reader_task, timeout=2)
            assert eng.state == "down"
        finally:
            await eng.stop()

    asyncio.run(exercise_stuck())


def test_cancel_not_lost_under_write_lock_cancellation() -> None:
    from types import SimpleNamespace
    from blood.serve.engine import EngineConfig, EngineManager

    async def exercise() -> None:
        written: List[bytes] = []

        class Pipe:
            def write(self, data: bytes) -> None:
                written.append(data)

            async def drain(self) -> None:
                pass

        eng = EngineManager(EngineConfig([]))
        eng._proc = SimpleNamespace(stdin=Pipe(), returncode=None)
        eng._handle_line("ready max_pos=1024 chats=1 vocab=100")
        run = await eng.start_run([1, 2], steps=4, stop_ids=[1])
        written.clear()

        async with eng._write_lock:
            task = asyncio.create_task(eng.cancel_run(run))
            await asyncio.sleep(0.02)
            # Flag must not be set before the write happens.
            assert run.cancelled is False
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # Shielded cancel task must finish writing once the lock is released.
        await asyncio.sleep(0.05)
        assert b"cancel id=1\n" in written
        assert run.cancelled is True

    asyncio.run(exercise())


def test_validation_bad_inputs_n_tool_choice_and_model_echo(
    tmp_path: Path, tokenizer_dir: Path, key_file: Path
) -> None:
    srv, _ = _start_fake_server(tmp_path, tokenizer_dir, key_file, chats=2, token_delay_ms=1.0)
    api_key = load_key_file(key_file)
    headers = {"Authorization": f"Bearer {api_key}"}
    base_msg = [{"role": "user", "content": "Hello"}]
    try:
        # Parameter validation (temperature, top_p, seed, max_tokens, max_completion_tokens, n)
        bad_payloads: List[Dict[str, Any]] = [
            {"messages": base_msg, "temperature": -0.1},
            {"messages": base_msg, "temperature": 2.1},
            {"messages": base_msg, "temperature": 10**400},
            {"messages": base_msg, "top_p": 10**400},
            {"messages": base_msg, "top_p": 0.0},
            {"messages": base_msg, "top_p": 1.1},
            {"messages": base_msg, "seed": -1},
            {"messages": base_msg, "seed": 1 << 63},
            {"messages": base_msg, "max_tokens": 0},
            {"messages": base_msg, "max_completion_tokens": 0},
            {"messages": base_msg, "max_completion_tokens": 10, "max_tokens": -1},
            {"messages": base_msg, "n": 2},
            {"messages": base_msg, "n": 0},
            {"messages": base_msg, "tool_choice": "required"},
            {"messages": base_msg, "tool_choice": {"type": "function", "function": {"name": "f"}}},
            {"messages": base_msg, "tools": [{"type": "function"}]},
            {"messages": base_msg, "tools": "not-a-list"},
        ]
        for payload in bad_payloads:
            r = httpx.post(f"{srv.base_url}/v1/chat/completions", headers=headers, json=payload, timeout=5)
            assert r.status_code == 400, f"expected 400 for {payload}, got {r.status_code}: {r.text}"
            err = r.json().get("error")
            assert isinstance(err, dict) and err.get("type") == "invalid_request_error"

        # Non-finite JSON constants (NaN / Infinity) and lone surrogates must return 400, not 500
        raw_bad = [
            b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
            b'{"messages":[{"role":"user","content":"hi"}],"temperature":Infinity}',
            b'{"messages":[{"role":"user","content":"hi"}],"top_p":NaN}',
            b'{"messages":[{"role":"user","content":"hi \\ud800"}]}',
        ]
        for raw in raw_bad:
            r = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                headers={**headers, "Content-Type": "application/json"},
                content=raw,
                timeout=5,
            )
            assert r.status_code == 400, f"expected 400 for {raw!r}, got {r.status_code}: {r.text}"
            assert isinstance(r.json().get("error"), dict)

        # Valid boundary params + configured model ID echoed instead of client model
        r_ok = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "client-spoofed-model",
                "messages": base_msg,
                "temperature": 2.0,
                "top_p": 1.0,
                "seed": (1 << 63) - 1,
                "n": 1,
                "max_tokens": 16,
            },
            timeout=10,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["model"] == srv.config.model_id

        # tool_choice="none" omits tools (shorter prompt than tool_choice="auto")
        sample_tool = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }]
        r_none = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={"messages": base_msg, "tools": sample_tool, "tool_choice": "none", "max_tokens": 8},
            timeout=10,
        )
        r_auto = httpx.post(
            f"{srv.base_url}/v1/chat/completions",
            headers=headers,
            json={"messages": base_msg, "tools": sample_tool, "tool_choice": "auto", "max_tokens": 8},
            timeout=10,
        )
        assert r_none.status_code == 200 and r_auto.status_code == 200
        assert r_none.json()["usage"]["prompt_tokens"] < r_auto.json()["usage"]["prompt_tokens"]
    finally:
        srv.stop()


def test_requirements_hash_pinned() -> None:
    req = (Path(__file__).resolve().parent / "requirements.txt").read_text()
    assert "--hash=sha256:" in req
    for pkg in ("starlette==", "uvicorn==", "tokenizers==", "httpx==", "anyio==", "h11==", "httpcore=="):
        assert pkg in req

