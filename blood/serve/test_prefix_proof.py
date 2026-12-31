"""SYNTHETIC tests of the opt-in token prefix digest used to compare cold and replayed needles."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from tokenizers import Tokenizer

from blood.serve.server import ServerConfig, _prefix_proof_requested, _prefix_sha256
from blood.serve.test_serve_synthetic import (  # noqa: F401 (fixtures)
    LiveSyntheticServer,
    _free_port,
    key_file,
    tokenizer_dir,
)

THINK_END_ID = 128822
HEADER = {"X-Blood-Prefix-Proof": "1"}

# Emits the token lines in the script file, stopping at the requested step count.
# Every run after the first reports a replayed prefix.
ENGINE = r"""
import pathlib, sys
print('ready max_pos=4096 chats=1 vocab=130000', flush=True)
runs = 0
for line in sys.stdin:
    if not line.startswith('run '):
        continue
    kv = dict(p.split('=', 1) for p in line.split()[1:])
    n = len(kv['tokens'].split(','))
    reused = n - 1 if runs else 0
    runs += 1
    left = int(kv['steps'])
    sent = 0
    print(f"start id={kv['id']} chat=0 prompt={n} reused={reused}", flush=True)
    for group in pathlib.Path(sys.argv[1]).read_text().split():
        ids = group.split(',')[:left - sent]
        if ids:
            print(f"tok id={kv['id']} t={','.join(ids)}", flush=True)
            sent += len(ids)
    reason = 'length' if sent == left else 'stop'
    print(f"done id={kv['id']} reason={reason} prompt={n} reused={reused} tokens={sent} "
          "prompt_us=1000 gen_us=1000", flush=True)
"""


class Scripted:
    def __init__(self, server, key_path, script, words):
        self.server, self.key_path, self.script, self.words = server, key_path, script, words

    def emit(self, *groups):
        self.script.write_text("\n".join(",".join(map(str, g)) for g in groups))

    def bench(self, max_tokens, *flags):
        proc = subprocess.run(
            [sys.executable, "-m", "blood.serve.bench", "--base-url", self.server.base_url,
             "--key-file", str(self.key_path), "--case", "needle", "--tokens", "256",
             "--max-tokens", str(max_tokens), *flags],
            capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    def stream(self, headers, include_usage=True):
        auth = {"Authorization": f"Bearer {self.key_path.read_text().strip()}"}
        body = {"messages": [{"role": "user", "content": "hi"}], "stream": True,
                "stream_options": {"include_usage": include_usage}}
        return httpx.post(self.server.base_url + "/v1/chat/completions",
                          headers={**auth, **headers}, json=body, timeout=30)


@pytest.fixture
def scripted(tmp_path: Path, tokenizer_dir: Path, key_file: Path):  # noqa: F811
    engine, script = tmp_path / "engine.py", tmp_path / "tokens"
    engine.write_text(ENGINE)
    script.write_text("")
    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    words = tok.encode(" river hill depot station harbor lamp stone bridge road field cloud tree",
                       add_special_tokens=False).ids
    assert len(words) >= 12 and len(set(words)) == len(words)
    server = LiveSyntheticServer(ServerConfig(
        engine_command=[sys.executable, str(engine), str(script)],
        key_file=key_file, tokenizer_dir=tokenizer_dir, port=_free_port()))
    server.start()
    try:
        yield Scripted(server, key_file, script, words)
    finally:
        server.stop()


def test_cold_and_replay_match_across_limits_and_batching(scripted):
    w = scripted.words
    # Reasoning ends inside the prefix. The replay batches tokens differently.
    ids = [*w[:3], THINK_END_ID, *w[3:10], 1]
    scripted.emit(*[[i] for i in ids])
    cold = scripted.bench(4096, "--prefix-proof")
    scripted.emit(ids[:5], ids[5:])
    replay = scripted.bench(8, "--prefix-proof")
    assert cold["cached_tokens"] == 0 and replay["cached_tokens"] == 255
    assert not cold["truncated"] and replay["truncated"]
    assert re.fullmatch(r"[0-9a-f]{64}", cold["prefix_sha256"])
    assert replay["prefix_sha256"] == cold["prefix_sha256"]


def test_reasoning_only_prefix_matches_and_detects_mismatch(scripted):
    w = scripted.words
    scripted.emit(w[:8], [w[8], THINK_END_ID, w[9], 1])
    cold = scripted.bench(4096, "--prefix-proof")
    replay = scripted.bench(8, "--prefix-proof")
    assert replay["reasoning_tok_s"] > 0 and replay["answer_tok_s"] == 0
    assert replay["prefix_sha256"] == cold["prefix_sha256"]
    # Only the first eight count, and the eighth does count.
    scripted.emit([*w[:8], w[11]])
    assert scripted.bench(4096, "--prefix-proof")["prefix_sha256"] == cold["prefix_sha256"]
    scripted.emit([*w[:7], w[11]])
    assert scripted.bench(8, "--prefix-proof")["prefix_sha256"] != cold["prefix_sha256"]


def test_short_run_and_missing_flag_report_no_digest(scripted):
    w = scripted.words
    scripted.emit(w[:7])
    assert "prefix_sha256" not in scripted.bench(4096, "--prefix-proof")
    scripted.emit(w[:8])
    assert "prefix_sha256" not in scripted.bench(8)


def test_header_only_adds_the_digest_to_the_usage_chunk(scripted):
    scripted.emit(scripted.words[:8])

    def chunks(response):
        assert response.status_code == 200
        rows = [json.loads(line[6:]) for line in response.text.splitlines()
                if line.startswith("data: {")]
        for row in rows:
            row.pop("id"), row.pop("created")
            if "timings" in row:
                row["timings"], row["usage"] = sorted(row["timings"]), sorted(row["usage"])
        return rows

    def merged(rows):
        return "".join(r["choices"][0]["delta"].get("reasoning_content", "") for r in rows if r["choices"])

    plain, proved = chunks(scripted.stream({})), chunks(scripted.stream(HEADER))
    digest = proved[-1].pop("prefix_sha256")
    assert digest == _prefix_sha256(scripted.words[:8])
    assert proved == plain and merged(proved)
    assert "prefix_sha256" not in scripted.stream({"X-Blood-Prefix-Proof": "0"}).text
    assert "prefix_sha256" not in scripted.stream(HEADER, include_usage=False).text
    denied = scripted.stream({**HEADER, "Authorization": "Bearer wrong"})
    assert denied.status_code == 401 and "prefix_sha256" not in denied.text


def test_digest_is_unambiguous_and_loopback_only():
    from types import SimpleNamespace

    ids = [1, 23, 4, 5, 6, 7, 8, 9]
    assert _prefix_sha256(ids) == hashlib.sha256(b"1,23,4,5,6,7,8,9").hexdigest()
    assert _prefix_sha256([12, 3, *ids[2:]]) != _prefix_sha256(ids)
    assert _prefix_sha256(ids[:7]) is None

    def request(host):
        return SimpleNamespace(headers={"x-blood-prefix-proof": "1"}, client=SimpleNamespace(host=host))
    assert _prefix_proof_requested(request("127.0.0.1"))
    assert not _prefix_proof_requested(request("10.0.0.2"))


def test_flag_requires_the_needle_case(tmp_path):
    from blood.serve.bench import main

    with pytest.raises(SystemExit):
        main(["--key-file", str(tmp_path / "unused"), "--case", "chat", "--prefix-proof"])
