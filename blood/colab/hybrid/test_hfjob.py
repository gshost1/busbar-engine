"""Linux CPU rehearsal. Never calls the Hub or needs a GPU."""
import hashlib
import inspect
import os
import time

import pytest

from blood.colab.hybrid import hfjob as job


def dry_run(root, cpus):
    import torch
    from blood.colab import stage, test_stage
    from blood.colab.hybrid import drafter, engram, generate, holder, test_drafter, test_generate
    from blood.fleet import fetch

    torch.set_num_threads(1)
    inspect.signature(engram.Engram).bind("cfg", "path", "kv", **job.ENGRAM)
    before = fetch.CHUNK
    try:
        sp, h = job.plan(101_000_000_000, 256*job.GB, 475*job.GB, 23, root)
        assert sp.layers == 40 and sp.experts == 384 and h > sp.H
        assert sp.disk_engram_packed == 202_758_032_464 and sp.disk_weights == 0
        assert sp.network_total_bytes == 698_846_431_494
        assert sp.ram_peak < 256*job.GB
    finally:
        fetch.CHUNK = before

    # The real packers, Range server, SHA checks, concurrent Engram child and
    # shared cold allocation. The synthetic shard fixture has no target model.
    data = test_stage._build_synthetic_fixture(engram_rows=1024)
    work = root/"weights"
    with os.fdopen(os.memfd_create("tiny"), "rb+") as fd, test_stage._FixtureHTTPServer(
            data["blobs"], data["files"]) as server:
        source = test_stage._source_for(data, server.base_url)
        small = test_stage._small_plan(source, H=2, engram_mode="parallel", engram_dir=work,
                                       chunk_bytes=4096)
        layout = stage.load(small, device="cpu", pack_threads=min(cpus, 2),
                            cold_alloc=holder._Cold(fd.fileno(), small.layers, small.experts))
        assert test_stage._packed_ok(data, layout.engram_path)
        assert set(p.name for p in work.iterdir()) == {data["engram_name"], data["engram_name"]+".engram8", "chunks.jsonl"}
        job.log("synthetic_stage", requests=len(server.requests), hot=len(layout.hot[0]),
                cold=len(layout.cold[0]), packed=layout.engram_path.stat().st_size,
                cold_sha=hashlib.sha256(layout.cold[0].numpy()).hexdigest())

    # Time only CPU work. No extrapolation from the tiny HTTP fixture.
    pack = stage.bench_pack3(matrices=64, threads=max(1, cpus//3))
    raw = data["blobs"][data["engram_name"]][data["engram_hdr"]:] * 64
    fetch.select_engram8_backend(len(raw))
    start = time.monotonic()
    packed = fetch.pack_engram8_chunk(raw)
    middle = time.monotonic()
    assert fetch.unpack_engram8_chunk(packed) == raw
    end = time.monotonic()
    job.log("cpu_bench", pack_threads=pack["threads"], r3_gbs=round(pack["gb_s"], 3),
            engram_pack_gbs=round(len(raw)/job.GB/(middle-start), 3),
            engram_unpack_gbs=round(len(raw)/job.GB/(end-middle), 3))

    # Real DSpine2 and greedy verification with the suite's small target.
    weights = test_drafter.weights("r3")
    for i, name in enumerate(job.CASES):
        args = generate.arguments(job.arguments(root, name, cpus))
        assert args.max_tokens == 512
        if i == 0:
            assert args.needle == 200000 and args.ignore_eos
        model = test_drafter.Stand(test_drafter.checkpoint()[1], seed=i+1)
        ids = test_generate.PROMPT[:37-i]
        expected = test_generate.greedy(model, ids, 12)
        d = drafter.Drafter(weights, model, "cpu")
        run = generate.answer(model, layout, model.state(), d, ids, test_generate.prefill,
                              policy=generate.Policy(3), limit=12, reference=expected)
        assert run.ids == expected
        job.log("synthetic_result", case=name, tokens=len(run.ids), greedy_equal=True, sha256=generate.digest(run.ids))


def test_dry_run(tmp_path):
    dry_run(tmp_path, 3)


def test_plan_refuses_small_disk(tmp_path, monkeypatch):
    from blood.colab import stage
    monkeypatch.setattr(stage.fleet_fetch, "CHUNK", stage.fleet_fetch.CHUNK)
    with pytest.raises(stage.BudgetError, match="disk"):
        job.plan(101*job.GB, 256*job.GB, 200*job.GB, 23, tmp_path)


def test_session(tmp_path, capfd):
    import io
    import json
    import tarfile
    jobs = tmp_path/"jobs"
    jobs.mkdir()
    for n, code in [("001", "raise SystemExit(7)"), ("002", """
import os
from pathlib import Path
root = Path(os.environ["HFJOB_ROOT"])
assert Path(os.environ["HFJOB_HOLDER"]) == root/"holder"
assert Path(os.environ["HFJOB_DRAFTER"]) == root/"draft"
assert Path.cwd() == root/"002"
Path(os.environ["HFJOB_REPORT"]).write_text('{"ok": true}')
(root/"jobs/stop").touch()
print("reused session")
""")]:
        with tarfile.open(jobs/f"{n}.tar.gz", "w:gz") as tar:
            for name, payload in [("job.json", json.dumps(dict(module="probe", argv=[], timeout=10))),
                                  ("probe.py", code)]:
                info = tarfile.TarInfo(name)
                info.size = len(payload.encode())
                tar.addfile(info, io.BytesIO(payload.encode()))
    job.session(tmp_path, jobs, 2, time.monotonic()+15, kept=True)
    out = capfd.readouterr().out
    print(out)
    assert "[job 001] exit 7" in out
    assert '[job 002] report {"ok": true}' in out
    assert '"event": "stop"' in out


def test_timeout(tmp_path, capfd):
    (tmp_path/"longjob.py").write_text("import signal; signal.pause()")
    code = job.execute(tmp_path, tmp_path, "003", dict(module="longjob", timeout=0.25),
                       2, time.monotonic()+15)
    out = capfd.readouterr().out
    print(out)
    assert code == 124 and "[job 003] timeout" in out


@pytest.mark.parametrize("text", ["NaN", "Infinity", "0", "-1"])
def test_a_timeout_that_never_ends(tmp_path, text):
    import json
    with pytest.raises(ValueError, match="finite"):
        job.execute(tmp_path, tmp_path, "003", dict(module="this", timeout=json.loads(text)), 2, time.monotonic()+15)


def test_pushed_args(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HFJOB_ROOT", str(tmp_path))
    monkeypatch.setenv("HFJOB_NUMBER", "004")
    monkeypatch.setenv("HFJOB_STATE", "/dev/shm/needle.pt")
    monkeypatch.setenv("HFJOB_CPUS", "23")
    (tmp_path/"job.json").write_text('{"args":["--load-state","@needle"]}')
    calls = []
    monkeypatch.setattr(job, "engine", lambda *a: calls.append(a))
    job.pushed()
    assert calls == [(tmp_path, "004", 23, ["--load-state", "/dev/shm/needle.pt"])]


def test_preflight_reads_every_prompt():
    from blood.serve import download_tokenizer
    if not download_tokenizer.DEFAULT_OUT_DIR.exists():
        pytest.skip("no tokenizer on this machine")
    tokens = job.preflight()
    assert set(tokens) == set(job.CASES) and tokens["needle"] > 190_000 and min(tokens.values()) > 10


def test_a_case_that_hangs_ends():
    import subprocess
    import sys
    deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    start = time.monotonic()
    assert job.within(subprocess.Popen([sys.executable, "-c", deaf]), 0.5) == -9 and time.monotonic() - start < 20
    assert job.within(subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"]), 60) == 3
