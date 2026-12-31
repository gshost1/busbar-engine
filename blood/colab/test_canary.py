"""Synthetic fixtures. No torch, GPU or Colab credentials needed."""
import json
from pathlib import Path
import sys
import time

import pytest

from blood.colab import canary as c


def test_host(tmp_path):
    def write(name, data):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)

    write("proc/cpuinfo", "\n\n".join(
        f"processor : {i}\ncore id : {i//2}\nmodel name : Genoa\nflags : avx512f avx512bw"
        for i in range(6)))
    write("proc/meminfo", "MemTotal: 9000 kB\nMemAvailable: 8000 kB")
    write("sys/fs/cgroup/cpu.max", "150000 100000")
    write("sys/fs/cgroup/memory.max", "5000000")
    write("sys/fs/cgroup/memory.current", "3000000")
    write("sys/devices/system/node/online", "0-1")
    host = c.host(tmp_path, set(range(4)))
    assert (host["cores"], host["threads"], host["quota_cpus"]) == (2, 4, 1.5)
    assert host["usable_ram"] == 2000000
    assert host["flags"]["avx512f"] and not host["flags"]["avx512_vnni"]
    assert host["numa"] == "0-1"
    write("proc/cpuinfo", "processor: 0")
    assert not any(c.host(tmp_path, {0})["flags"].values())


@pytest.mark.parametrize("files", [
    {"memory.max": 180*c.GB, "memory.current": 30*c.GB, "memory.stat": f"anon {5*c.GB}\nactive_file {10*c.GB}\ninactive_file {15*c.GB}"},
    {"memory/memory.limit_in_bytes": 180*c.GB, "memory/memory.usage_in_bytes": 30*c.GB,
     "memory/memory.stat": f"active_file 1\ntotal_active_file {10*c.GB}\ntotal_inactive_file {15*c.GB}"},
])
def test_page_cache_is_usable_ram(tmp_path, files):
    from blood.colab import stage
    (tmp_path/"proc").mkdir()
    (tmp_path/"proc/meminfo").write_text(f"MemTotal: {400*10**6} kB\nMemAvailable: {300*10**6} kB")
    for name, data in files.items():
        path = tmp_path/"sys/fs/cgroup"/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(data))
    assert c.host(tmp_path, set())["usable_ram"] == 175*c.GB
    assert stage.available_ram(tmp_path) == 175*c.GB


def fake_card(tmp_path, monkeypatch, name, mib):
    smi = tmp_path/"nvidia-smi"
    smi.write_text(f'#!/bin/sh\necho "{name}, {mib}, {mib-100}, 580, ${{GEN:-1}}, 5, 16, 16"\n')
    smi.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("GEN", raising=False)
    return c.gpu(time.monotonic()+1)


def synthetic():
    return dict(host=dict(disk_free=235*c.GB, usable_ram=180*c.GB),
                gpu=dict(free=89*c.GB), stream=dict(sweep=[dict(median_GBs=150)]),
                sync=dict(total_40_ms=2))


@pytest.mark.parametrize("name,mib", [("NVIDIA H100", 81000), ("RTX PRO 6000", 96000)])
def test_cards(tmp_path, monkeypatch, name, mib):
    report = synthetic()
    report["gpu"] = card = fake_card(tmp_path, monkeypatch, name, mib)
    assert card["name"] == name and card["free"] == (mib-100)*2**20
    assert card["gen"] == 1 and card["max_gen"] == 5
    monkeypatch.setenv("GEN", "5")
    assert c.gpu(time.monotonic()+1)["gen"] == 5
    assert c.project(report)["verdict"] == "GO"


def test_missing_gpu_and_compiler(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CC", "absent")
    monkeypatch.setattr(c, "host_part", lambda deadline: dict(synthetic()["host"], quota_cpus=None, threads=2, cores=1))
    report = c.probe()
    assert report["host"]["usable_ram"] == 180*c.GB
    assert "FileNotFoundError" in report["stream"]["error"]
    assert "FileNotFoundError" in report["gpu"]["error"]
    assert c.project(report)["verdict"] == "NO-GO"


def test_timeout_preserves_other_parts(monkeypatch):
    def hang(*args):
        c.run([sys.executable, "-c", "import time; time.sleep(30)"], time.monotonic()+.05)

    monkeypatch.setattr(c, "gpu", hang)
    monkeypatch.setattr(c, "stream", lambda *args: synthetic()["stream"])
    before = time.monotonic()
    report = c.probe()
    assert time.monotonic()-before < 3
    assert report["stream"] == synthetic()["stream"]
    assert "TimeoutError" in report["gpu"]["error"]
    decision = c.project(report)
    assert decision["verdict"] == "ERROR"
    assert "timed out" in decision["reasons"][0] and "--seconds 60" in decision["reasons"][0]


@pytest.mark.parametrize("seconds", [15, 60])
def test_seconds_scale_every_deadline(monkeypatch, seconds):
    seen, start = {}, time.monotonic()

    def record(name, value):
        def part(*args):
            seen[name] = next(a for a in args if isinstance(a, float) and a > start)-start
            return value
        return part

    for name, value in [("gpu", {"free": 1}), ("host_part", {}), ("stream", {}), ("cuda_parts", {})]:
        monkeypatch.setattr(c, name, record(name, value))
    assert c.probe(seconds)["seconds"] == seconds
    want = dict(gpu=2, host_part=2, stream=10, cuda_parts=13.5)
    assert seen == {k: pytest.approx(v*seconds/15, abs=.5) for k, v in want.items()}


def test_cuda_timeout_is_no_verdict_on_the_hardware():
    late = {"error": "TimeoutError: CUDA measurement timed out"}
    report = dict(synthetic(), sync=late, small=late, big=late, loaded=late, seconds=15)
    d = c.project(report)
    assert d["verdict"] == "ERROR" and "expected" not in d
    assert "sync, small, big, loaded" in d["reasons"][0] and "--seconds 60" in d["reasons"][0]
    assert "nothing about the hardware" in d["reasons"][0]
    # A short disk is a fact all the same, and the verdict stays open.
    report["host"]["disk_free"] = c.GB
    d = c.project(report)
    assert d["verdict"] == "ERROR" and d["reasons"][0] == "disk for packed Engram" and "timed out" in d["reasons"][1]
    # Only a part the projection does not use: the verdict stands and says what is missing.
    d = c.project(dict(synthetic(), small=late))
    assert d["verdict"] == "GO" and "small" in d["warnings"][0]
    assert c.project(synthetic())["warnings"] == []


@pytest.mark.parametrize("name,vram,ram,h,fits", [
    ("G4 decimal", 96*c.GB, 180*c.GB, 122, True), ("G4 binary", 96*2**30, 180*2**30, 134, True),
    ("G4 free, MiB of nvidia-smi", 97251*2**20, 176*c.GB, 132, True),
    ("H100 decimal", 80*c.GB, 167*c.GB, 94, False), ("H100 binary", 80*2**30, 167*2**30, 104, True)])
def test_one_source_with_stage(name, vram, ram, h, fits):
    from blood.colab import stage
    report = synthetic()
    report["gpu"]["free"], report["host"]["usable_ram"] = vram, ram
    d = c.project(report)
    plan = stage.plan(vram_bytes=vram, ram_bytes=ram, disk_bytes=235*c.GB, strict=False)
    i = d["inputs"]
    assert i["hot_per_layer"] == plan.H == h and plan.fits == fits
    assert i["cold_ram_GB"] == plan.ram_cold_experts/c.GB and i["ram_peak_GB"] == plan.ram_peak/c.GB
    assert ("RAM for cold experts" in d["reasons"]) == (not fits)
    assert (d["verdict"] == "GO") == fits
    # What-if: a 4-bit dense half leaves room for more.
    assert c.project(report, dense=5.5)["inputs"]["hot_per_layer"] > h


def test_calibration_and_route_distribution():
    # At 14.38 GB/s, k experts take k ms. E[max(3,k)] for six fair
    # slots = 3+(15+2*6+3)/64 = 3.46875, greater than max(3,E[k]).
    e = c.estimate(.5, 14.38, 3, .1)
    assert e["overlap_ms_layer"] == 3.46875
    assert e["tok_s"] == pytest.approx(1000/142.75)
    assert c.EFF == pytest.approx(3451.2/7438.2)
    for h, held, train in [(64,.564,.664), (96,.675,.776), (110,.715,.814),
                           (128,.758,.855), (142,.789,.881)]:
        assert c.coverage(h) == pytest.approx((held, train), abs=.0005)


def test_projection():
    report = synthetic()
    p = c.project(report)
    assert p["inputs"]["hot_per_layer"] == 109
    assert p["inputs"]["cold_ram_GB"] == pytest.approx(158.1466)
    assert p["pessimistic"]["tok_s"] < p["expected"]["tok_s"] < p["optimistic"]["tok_s"]
    assert c.project(report, bar=p["expected"]["tok_s"])["verdict"] == "NO-GO"
    report["gpu"]["free"] += 8*c.GB
    assert c.project(report)["expected"]["tok_s"] > p["expected"]["tok_s"]
    report["gpu"]["free"] = c.GB
    report["host"]["disk_free"] = 202*c.GB
    assert len(c.project(report)["reasons"]) >= 3


def test_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "probe", lambda seconds: synthetic())
    result = tmp_path/"out.json"
    bench = tmp_path/"bench.json"
    monkeypatch.setattr(sys, "argv", ["canary", "--json", str(result), "--bench", str(bench)])
    for data, status in [({}, 1), ({"cold_GBs": 120}, 1), (measurement(30), 0), (measurement(60), 2)]:
        bench.write_text(json.dumps(data))
        assert c.main() == status
        assert json.loads(result.read_text())["projection"]["verdict"] == {0:"GO",1:"ERROR",2:"NO-GO"}[status]


def test_partial_cuda_timeout(monkeypatch):
    def worker(cmd, deadline):
        directory, part, _ = cmd[-3:]
        if part == "sync":
            raise TimeoutError("driver hung")
        (Path(directory)/part).write_text('{"duplex_GBs": 12}')

    monkeypatch.setattr(c, "run", worker)
    parts = c.cuda_parts(time.monotonic()+1)
    assert "TimeoutError" in parts["sync"]["error"]
    assert parts["big"] == parts["small"] == {"duplex_GBs": 12}


def test_projection_of_an_earlier_report(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "probe", None)
    first, again, bench = tmp_path/"canary.json", tmp_path/"verdict.json", tmp_path/"bench.json"
    first.write_text(json.dumps(synthetic()))
    bench.write_text(json.dumps(dict(cold_GBs=2, label="synthetic", cuda_measured=False)))
    monkeypatch.setattr(sys, "argv", ["canary", "--report", str(first), "--bench", str(bench), "--json", str(again)])
    assert c.main() == 1
    d = json.loads(again.read_text())["projection"]
    assert d["inputs"]["bench"]["label"] == "synthetic" and "not measured on a GPU" in d["reasons"][0]

def measurement(ms):
    target = dict(H=109, K=1, cover="heldout")
    return dict(label="real weights, sampled routing", provisional=False, cuda_measured=True, device="RTX PRO 6000", n=5120, ff=2304, layers=40, expert_bytes=14376960,
                contract_row=target, measured_step_ms=ms, modelled_step_ms=1000/20.57,
                parity={"one": dict(ok=True, torch_ordered_bits_equal=True, kernel_bits_equal=True)},
                step_parity=[dict(H=109, ok=True, digests=dict.fromkeys(("all_hot", "mixed", "planned"), "abc"))],
                results=[dict(target, provisional=False, step_ms=ms, hot_kernel="kernel", untraced_blocks_ms=[ms+1, ms-1, ms])])


def test_measured_median_overrules_optimistic_model():
    data = measurement(49.88)
    assert c.project(synthetic(), bench=data)["verdict"] == "NO-GO"
    d = c.project(synthetic(), bench=data, omitted_ms=0)
    assert d["basis"] == "measured" and d["verdict"] == "NO-GO"
    assert d["expected"]["tok_s"] == pytest.approx(1000/49.88)
    for bad in (dict(cuda_measured=False), dict(contract_row=dict(data["contract_row"], H=111)),
                dict(contract_row=dict(data["contract_row"], K=2)), dict(contract_row=dict(data["contract_row"], cover="insample")),
                dict(parity={"one": {"ok": False}}), dict(step_parity=[]), dict(same_bits_for_every_H=False),
                dict(layers=2), dict(label=None), dict(provisional=True), dict(results=[]),
                dict(measured_step_ms=10), dict(cuda_measured=None)):
        d = c.project(synthetic(), bench=dict(data, **bad))
        assert d["verdict"] == "ERROR" and d["reasons"]

def test_serial_probe_and_omitted_budget(monkeypatch, capsys):
    report = synthetic()
    d = c.project(report)
    e = d["expected"]
    assert d["basis"] == "probe" and 0 < e["pre_router_ms_layer"] < .4
    assert e["token_ms"] == pytest.approx(40*(e["pre_router_ms_layer"] + e["sync_ms_layer"]
                                             + e["overlap_ms_layer"]) + d["omitted_ms"])
    assert d["omitted_ms"] == sum(r["ms"] for r in d["inputs"]["omitted_work"]) > 0
    assert all(r["source"] for r in d["inputs"]["omitted_work"])
    for name, bw in [("RTX PRO 6000 Server Edition", 1597), ("H100 SXM", 3350), ("H100 PCIe", 2000)]:
        assert c.omitted_work(dict(name=name))[0] == bw
    assert c.project(report, bench=measurement(48), omitted_ms=0)["verdict"] == "GO"
    assert c.project(report, bench=measurement(48))["verdict"] == "NO-GO"
    monkeypatch.setattr(c, "probe", lambda seconds: report)
    monkeypatch.setattr(sys, "argv", ["canary", "--omitted-ms", "1.5"])
    assert c.main() == 0
    shown = capsys.readouterr().out
    assert "GO (probe only)" in shown and "omitted_ms=1.500" in shown
