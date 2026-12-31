"""The parts of the kit together, on a CPU: shards from a local HTTP server -> stage.load -> mode_b_bench.run
-> its JSON -> canary's projection. All weights are synthetic."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from blood.colab import canary, mode_b_bench as mb, stage
from blood.colab.test_stage import _FixtureHTTPServer, _build_synthetic_fixture, _small_plan, _source_for
from blood.fleet import plan as fleet_plan

N, FF, EXPERTS, LAYERS = 128, 64, 384, 3
KIT = Path(__file__).resolve().parents[2]


def real_dense():
    """{name in a layer: (dtype, shape)} of the pinned index, the same for all 40 layers."""
    seen = {}
    for _, name, dtype, shape, *_ in fleet_plan.index()[1]:
        if name.startswith("blk."):
            seen.setdefault(name.split(".", 2)[2], []).append((dtype, tuple(map(int, shape.split(",")))))
    return {name: v[0] for name, v in seen.items() if len(v) == 40 and len(set(v)) == 1}


F32 = ("hc_attn_fn.weight", "hc_ffn_fn.weight", "ffn_gate_inp.weight")


def gguf(rows, cols):
    return (cols,) if rows == 1 else (cols, rows)


def test_the_index_has_what_the_engine_reads():
    have = real_dense()
    for name, (rows, cols) in mb.dense_shapes(5120, 2304, 384).items():
        assert have[name] == ("F32" if rows == 1 or name in F32 else "BF16", gguf(rows, cols)), name


@pytest.fixture(scope="module")
def fix():
    """test_stage's shards with experts of sane sizes and every dense tensor the engine reads."""
    fix = _build_synthetic_fixture(layers=LAYERS, experts=EXPERTS, n=N, ff=FF)
    rng = np.random.default_rng(5)

    def pin(part, data, header):
        f = fix["files"][part]
        fix["blobs"][f["name"]] = data
        f.update(size=len(data), sha=hashlib.sha256(data).hexdigest(), header=header,
                 header_sha=hashlib.sha256(data[:header]).hexdigest())

    for part in (2, 3):
        f = fix["files"][part]
        data = np.frombuffer(fix["blobs"][f["name"]], np.uint8).copy()
        blocks = data[f["header"]:].reshape(-1, 17)
        blocks[:, 0] = rng.integers(118, 124, len(blocks))      # 2^-9 to 2^-4
        pin(part, data.tobytes(), f["header"])
    dtypes, data = real_dense(), bytearray(b"GGUF" + bytes(60))
    fix["tensors"] = [t for t in fix["tensors"] if t[4] != "4"]
    for l in range(LAYERS):
        for name, (rows, cols) in mb.dense_shapes(N, FF, EXPERTS, **mb.TINY).items():
            t = torch.ones(cols) if rows == 1 else torch.from_numpy(rng.standard_normal((rows, cols)).astype(np.float32))/math.sqrt(cols)
            dtype = dtypes[name][0]
            raw = t.numpy().tobytes() if dtype == "F32" else t.bfloat16().view(torch.int16).numpy().tobytes()
            data += bytes(-len(data) % 32)
            fix["tensors"].append(["tensor", f"blk.{l}.{name}", dtype, ",".join(map(str, gguf(rows, cols))),
                                   "4", str(len(data)), str(len(raw)), "rest", str(l), "0"])
            data += raw
    pin(5, bytes(data), 64)
    fix["rank"] = mb.load_rank()[0][:LAYERS]
    return fix


def load(fix, h, **server):
    with _FixtureHTTPServer(fix["blobs"], fix["files"], **server) as srv:
        src = _source_for(fix, srv.base_url)
        return stage.load(_small_plan(src, H=h, chunk_bytes=1 << 20), device="cpu", source=src, backoff_base=.01, pack_threads=1)


def quick(layout, **kw):
    return mb.run(layout, **dict(dict(device="cpu", K=(1, 3), steps=2, serial_steps=1, threads=1, torch_threads=1), **kw))


def machine(**kw):
    return dict(host=dict(disk_free=235*canary.GB, usable_ram=180*canary.GB), gpu=dict(free=96*canary.GB),
                stream=dict(selected_GBs=300), sync=dict(total_40_ms=2), **kw)


def test_from_shards_to_the_projection(fix, tmp_path, monkeypatch):
    digests, cpus = {}, mb.allowed_cpus()
    (tmp_path/"canary.json").write_text(json.dumps(machine()))
    for h in (0, 122, 384):
        layout, path = load(fix, h), tmp_path/f"real{h}.json"
        given = {k: t.data_ptr() for k, (_, _, t) in layout.dense.items()}
        result = quick(layout, json_path=path)
        assert mb.allowed_cpus() == cpus
        assert result["label"] == "real weights, sampled routing" and result["cuda_measured"] is False
        assert result == json.loads(path.read_text())
        assert [(r["H"], r["K"], r["cover"]) for r in result["results"]] == [
            (h, k, cover) for k in (1, 3) for cover in ("heldout", "insample")]
        digests[h] = [r["digest"] for r in result["results"]]
        # Only the F32 matrices got new memory, half their size.
        sizes = mb.dense_shapes(N, FF, EXPERTS, **mb.TINY)
        assert result["converted_dense_bytes"] == LAYERS*2*sum(math.prod(sizes[k]) for k in F32)
        params, _ = mb.Engine.bind_all(layout, "cpu")
        for l in range(LAYERS):
            for name in sizes:
                assert (params[l][name].data_ptr() == given[f"blk.{l}.{name}"]) == (name not in F32), name
        assert len(result["parity"]) == (1 if h in (0, 384) else 2) and all(v["ok"] for v in result["parity"].values())
        check, = result["step_parity"]
        assert check["ok"] and set(check["digests"]) == {"all_hot", "mixed", "planned"}
        first = result["results"][0]
        assert result["contract_row"] == dict(H=h, K=1, cover="heldout")
        assert result["gpu_ms_layer"] > 0 and result["sync_ms_layer"] > 0 and result["modelled_to_measured"] > 0
        assert result["measured_step_ms"] == first["step_ms"]
        assert (result["cold_GBs"] is None) == (h == 384)
        # canary reads the file as it is.
        out = tmp_path/"verdict.json"
        monkeypatch.setattr(sys, "argv", ["canary", "--report", str(tmp_path/"canary.json"), "--bench", str(path), "--json", str(out)])
        assert canary.main() == 1
        got = json.loads(out.read_text())["projection"]
        assert got["inputs"]["effective_gpu_ms_layer"] == result["gpu_ms_layer"]
        assert got["inputs"]["sync_ms_layer"] == result["sync_ms_layer"]
        assert got["inputs"]["effective_cold_GBs"] == (result["cold_GBs"] or 300*canary.EFF)
        assert got["inputs"]["bench"]["label"] == mb.REAL and "not measured on a GPU" in got["reasons"][0]
    assert digests[0] == digests[122] == digests[384] and len(set(digests[0])) == 4


def test_a_stopped_run_keeps_its_rows(fix, tmp_path, monkeypatch):
    layout, path, whole, calls, cpus = load(fix, 122), tmp_path/"real.json", mb.bench, [], mb.allowed_cpus()

    def bench(*args, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return whole(*args, **kw)
    monkeypatch.setattr(mb, "bench", bench)
    with pytest.raises(RuntimeError, match="out of memory"):
        quick(layout, json_path=path)
    kept = json.loads(path.read_text())
    assert len(kept["results"]) == 1 and kept["cold_GBs"] > 0 and mb.allowed_cpus() == cpus
    monkeypatch.setattr(mb, "bench", whole)
    assert len(quick(layout, json_path=path)["results"]) == 4      # and again, in the same process


def test_refuses_other_layouts(fix):
    layout = load(fix, 122)
    good = layout.cold[1]
    for bad in (good.numpy(), good[:-1], torch.empty(good.numel() + 1, dtype=torch.uint8)[1:].reshape(good.shape)):
        layout.cold[1] = bad
        with pytest.raises(ValueError, match="layer 1"):
            quick(layout)


def test_the_contract_is_exact_for_a_steady_machine():
    """Every layer: 0.3 ms dense, then 0.2 GPU beside 0.5 cold with its way up, 0.1 sum and gap. Six cold experts each."""
    meta = dict(layers=40, expert_bytes=14376960)
    step = {"side_gpu": 40*.2, "side_cold": 40*.5, "longer_side": 40*.5}
    row = dict(H=0, K=1, cover="heldout", step=step, hot_share=0.0, step_ms=40*.9, traced_step_ms=40*.9,
               traced_cold_bytes_per_step=40*6*14376960)
    got = mb.contract(row, meta)
    assert got["cold_GBs"] == pytest.approx(6*14376960/.5e6) and got["gpu_ms_layer"] == pytest.approx(.2)
    assert got["sync_ms_layer"] == pytest.approx(.4) and got["modelled_to_measured"] == pytest.approx(1)
    assert mb.contract(dict(row, step_ms=40*1.8), meta)["modelled_to_measured"] == pytest.approx(.5)


# ---- r3 bytes of pack3.c, by the definition of both formats ----

def mxfp4(raw, rows, cols):
    """OCP MX FP4: a scale byte 2^(b-127), then 32 E2M1 values, the low halves of the 16 bytes first."""
    raw = np.frombuffer(raw, np.uint8).reshape(rows, cols//32, 17)
    code = np.concatenate([raw[..., 1:] & 15, raw[..., 1:] >> 4], -1)
    e, m = code >> 1 & 3, code & 1
    size = np.where(e == 0, m*.5, (1 + m*.5)*2.0**(e - 1.0))
    return size, code >> 3 == 1, raw[..., :1].astype(int) - 127


def nearest_r3(size):
    """The closest values of one r3 block of 32 sizes: levels 1, 4, 7, 12 by one of 32 scales, least squares."""
    scales = np.array([(1 + m/8)*2.0**(e - 3) for e in range(4) for m in range(8)])
    grid = scales[:, None]*np.array([1, 4, 7, 12])
    at = np.abs(size[None, :, None] - grid[:, None, :]).argmin(2)       # [scale, value]
    values = np.take_along_axis(grid, at, 1)
    return values[((values - size)**2).sum(1).argmin()]


@pytest.mark.parametrize("h", [0, 384])
def test_packed_experts_decode_to_the_nearest_values(fix, h):
    layout = load(fix, h)
    raw_size, a = stage.mxfp4_size(FF, N), mb.r3_size(FF, N)
    spans = {t[1]: (fix["files"][int(t[4]) + 1]["name"], int(t[5])) for t in fix["tensors"] if t[7] == "routed_experts"}
    for l, expert in ((0, 0), (LAYERS - 1, 383)):
        side, row = layout.slot(l, expert)
        packed = getattr(layout, side)[l][row]
        for i, (kind, rows, cols) in enumerate((("gate", FF, N), ("down", N, FF), ("up", FF, N))):
            name, at = spans[f"blk.{l}.ffn_{kind}_exps.weight"]
            raw = fix["blobs"][name][at + expert*raw_size:at + (expert + 1)*raw_size]
            size, minus, power = mxfp4(raw, rows, cols)
            want = np.array([[nearest_r3(b) for b in r] for r in size])*np.where(minus, -1, 1)*2.0**power
            whole, scale = mb.decode(packed[i*a:(i + 1)*a], rows, cols)
            got = (whole.double()*scale.double()[..., None]).numpy().transpose(1, 0, 2)
            assert np.array_equal(got, want), (l, expert, kind)
            true = size*np.where(minus, -1, 1)*2.0**power
            assert np.abs(got - true).max() > 0 and ((got - true)**2).sum() < .05*(true**2).sum()


def test_pool_reports_three_untraced_blocks(monkeypatch, tmp_path):
    path = tmp_path/"pool.json"
    monkeypatch.setattr(sys, "argv", ["bench", "--tiny", "--device", "cpu", "--threads", "1", "--layers", "2",
                                    "--distinct", "8", "--H", "110", "--K", "1", "--steps", "1",
                                    "--cover", "heldout", "--json", str(path)])
    mb.main()
    info = json.loads(path.read_text())
    row, = info["results"]
    low, middle, high = sorted(row["untraced_blocks_ms"])
    assert row["step_ms"] == info["measured_step_ms"] == middle
    assert row["spread_ms"] == high-low and row["traced_layer_ms_by_cold_count"]
    assert info["provisional"] and row["pool_bytes"] == 8*info["expert_bytes"]
    assert row["real_cold_bytes"] == 2*(384-110)*info["expert_bytes"]
