import hashlib
import io
import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from blood.colab.hybrid import engram as E
from blood.fleet import fetch

PRIMES = (97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151)


def facts(gram=4, heads=2, width=64, words=50, layers=(1, 3), primes=PRIMES, spread=40):
    """A small model's metadata: every size differs from the real one but the way they fit together is the same."""
    rng = np.random.default_rng(5)
    count = len(layers)*(gram - 1)*heads
    primes = primes[:count]
    return {"deepseek41." + k: v for k, v in {
        "ple.layers": list(layers), "ple.ngram_size": gram, "ple.heads_per_ngram": heads, "embedding_length_per_layer_input": width,
        "engram.pad_token_id": 2, "ple.layer_multipliers": [int(v) | 1 for v in rng.integers(2**40, 2**46, len(layers)*gram)],
        "ple.head_offsets": [int(v) for v in np.cumsum((0, *primes[:-1]))], "ple.head_vocab_sizes": list(primes),
        "engram.token_map": [int(v) for v in rng.integers(0, spread, words)]}.items()}


def table_bf16(rows, width, seed=1):
    """Values of the real kind: an E4M3 number times one power of two per 32, with zeros of both signs."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 256, (rows*width//32, 32))
    codes[(codes & 127) == 127] = 128
    shift = rng.integers(-8, 9, (len(codes), 1))
    base = np.array([fetch.e4m3fn_to_bf16(c) for c in range(256)])[codes]
    return np.where((codes & 127) == 0, base, base + (shift << 7)).astype("<u2").reshape(rows, width)


def write(path, kv, seed=1):
    width, rows = kv["deepseek41.embedding_length_per_layer_input"], sum(kv["deepseek41.ple.head_vocab_sizes"])
    values = table_bf16(rows, width, seed)
    path.write_bytes(fetch.engram8_header(width, rows) + fetch.pack_engram8_chunk(values.tobytes()))
    return values


def slow_ids(kv, slot, toks, p):
    """engram_ids of layer.blood, in whole numbers of any size and without code of engram.py."""
    get = lambda k: kv["deepseek41." + k]
    gram, heads, words = get("ple.ngram_size"), get("ple.heads_per_ngram"), get("engram.token_map")
    cols, rolling, out, blocked = (gram - 1)*heads, 0, [], False
    for s in range(gram):
        blocked = blocked or s > p or toks[p - s] >= len(words)
        word = words[get("engram.pad_token_id") if blocked else toks[p - s]]
        rolling ^= word*get("ple.layer_multipliers")[slot*gram + s] % 2**64
        for h in range(heads if s else 0):
            c = slot*cols + (s - 1)*heads + h
            out.append(rolling % get("ple.head_vocab_sizes")[c] + get("ple.head_offsets")[c])
    return out


def bits(t):
    return t.view(torch.int16).numpy().view(np.uint16)


@pytest.fixture
def disk(tmp_path):
    kv = facts()
    return kv, tmp_path/"e.engram8", write(tmp_path/"e.engram8", kv)


def test_every_code_and_scale_is_what_fetch_unpacks():
    table, checked = E._values(), 0
    for scale in range(256):
        for code in range(256):
            raw = bytes([scale, code] + [0]*31)
            try:
                want = np.frombuffer(fetch.unpack_engram8_chunk(raw), "<u2")
            except ValueError:
                with pytest.raises(ValueError):
                    E.unpack(torch.frombuffer(bytearray(raw), dtype=torch.uint8), table)
                continue
            got = bits(E.unpack(torch.frombuffer(bytearray(raw), dtype=torch.uint8), table))
            assert (got == want).all(), (scale, code)
            checked += 1
    assert checked > 60000


@pytest.mark.parametrize("compiled", [True, False])
def test_rows_are_those_of_the_file_and_of_another_hash(disk, compiled):
    kv, path, values = disk
    e = E.Engram(None, path, kv, "cpu", threads=5, compiled=compiled)
    assert bool(e.reader) == compiled
    toks = [int(v) for v in np.random.default_rng(3).integers(0, 53, 400)]      # some beyond the map
    toks[:4] = [7, 7, 52, 7]
    job = e.prefetch(toks)
    raw = path.read_bytes()[64:]
    for slot, layer in enumerate((1, 3)):
        got = bits(job.rows(layer))
        for p in range(len(toks)):
            ids = slow_ids(kv, slot, toks, p)
            assert (got[p] == values[ids].reshape(-1)).all(), p
        ids = slow_ids(kv, slot, toks, 9)
        size = fetch.engram8_row_bytes(64)
        assert got[9].tobytes() == fetch.unpack_engram8_chunk(b"".join(raw[i*size:(i + 1)*size] for i in ids))
        assert (bits(job.rows(layer, 100, 164)) == got[100:164]).all()
    e.close()


def test_steps_with_history_are_the_prompt(disk):
    kv, path, _ = disk
    e = E.Engram(None, path, kv, "cpu", threads=3)
    toks = [int(v) for v in np.random.default_rng(4).integers(0, 53, 40)]
    whole = e.prefetch(toks)
    for history in (lambda a: toks[:a], lambda a: toks[max(a - 3, 0):a], lambda a: np.array(toks[:a], np.int64)):
        a = 0
        for k in (1, 1, 1, 2, 9, 1, 5, 20):
            e.start(toks[a:a + k], history(a))
            for layer in (1, 3):
                assert torch.equal(e.rows(layer).view(torch.int16), whole.rows(layer, a, a + k).view(torch.int16))
            a += k
    e.close()


@pytest.mark.parametrize("ram", [0, 3000, 1 << 20])
def test_the_cache_never_changes_a_row(disk, ram):
    kv, path, _ = disk
    e, plain = E.Engram(None, path, kv, "cpu", ram=ram), E.Engram(None, path, kv, "cpu", ram=0)
    rng = np.random.default_rng(6)
    for _ in range(6):
        toks = rng.integers(0, 12, 90).tolist()
        a, b = e.prefetch(toks), plain.prefetch(toks)
        for layer in (1, 3):
            assert torch.equal(a.rows(layer).view(torch.int16), b.rows(layer).view(torch.int16))
    assert e.stats()["reads"] <= e.stats()["asked"]
    if ram == 1 << 20:
        before = e.reads
        e.prefetch(toks).rows(3)
        assert e.reads == before
    e.close()


def test_what_repeats_is_read_once(disk):
    kv, path, _ = disk
    e = E.Engram(None, path, kv, "cpu", ram=0)
    job = e.prefetch([5, 6, 7, 8]*200)
    job.rows(3)
    # Behind the first three tokens there are four different n-grams of each length.
    assert e.reads <= 2*2*(3*4 + 3*3) and e.asked == 800*12
    e.close()


def test_close_waits_for_every_reader(disk):
    kv, path, _ = disk
    for ram in (0, 1 << 20):
        e = E.Engram(None, path, kv, "cpu", ram=ram)
        e.spans = lambda rows: (None, None, float("inf"))      # no scan
        real, reading = e.read, E.threading.Event()

        def read(rows):
            reading.set()
            E.time.sleep(0.05)
            assert e.fd >= 0 and e.reader.pool
            return real(rows)
        e.read = read
        jobs = [e.prefetch(np.random.default_rng(i).integers(0, 50, 300).tolist()) for i in range(3)]
        assert reading.wait(20)
        e.close()
        assert not any(job.thread.is_alive() for job in jobs)
        assert not any(isinstance(job.failed, AssertionError) for job in jobs)


def test_rows_come_in_the_order_of_the_tokens(disk, monkeypatch):
    kv, path, _ = disk
    monkeypatch.setattr(E, "BATCH", 64)
    e = E.Engram(None, path, kv, "cpu", ram=0)
    e.spans = lambda rows: (None, None, float("inf"))      # no scan
    real, calls, gate = e.read, [], E.threading.Semaphore(3)

    def read(rows):
        gate.acquire()
        calls.append(len(rows))
        return real(rows)
    e.read = read
    toks = np.random.default_rng(8).integers(0, 50, 300).tolist()
    job = e.prefetch(toks)
    got = job.rows(1, 0, 20)        # three calls of 64 rows are enough for them; the rest is held back
    assert job.ready[1] < 300 and job.ready[3] == 0
    gate.release(10**6)
    assert torch.equal(got.view(torch.int16), job.rows(1)[:20].view(torch.int16))
    assert max(calls) <= 64
    e.close()


@pytest.mark.parametrize("compiled", [True, False])
def test_a_file_that_lost_its_end_is_an_error_and_no_hang(disk, compiled):
    kv, path, _ = disk
    e = E.Engram(None, path, kv, "cpu", compiled=compiled)
    with open(path, "r+b") as f:
        f.truncate(3000)
    with pytest.raises(RuntimeError, match="could not be read"):
        e.prefetch(list(range(40))).rows(3)
    e.close()


def test_a_file_of_another_model_or_not_all_of_it(disk, tmp_path):
    kv, path, _ = disk
    raw = path.read_bytes()
    bad = tmp_path/"bad"
    bad.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="not all"):
        E.Engram(None, bad, kv, "cpu")
    bad.write_bytes(raw[:48] + struct.pack("<QQ", 0, 100) + raw[64:])
    with pytest.raises(ValueError, match="verified rows"):
        E.Engram(None, bad, kv, "cpu")
    with pytest.raises(ValueError, match="digest"):
        E.Engram(None, path, {**kv, "deepseek41.engram.token_map": {"length": 9}}, "cpu")


BIG = dict(words=5000, layers=(1, 14), primes=(4999, 5003, 5009, 5011, 5021, 5023, 5039, 5051, 5059, 5077, 5081, 5087), spread=10**6)


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_a_scan_brings_what_single_reads_bring(tmp_path, monkeypatch):
    kv = facts(**BIG)
    write(tmp_path/"table", kv)
    ids = np.random.default_rng(5).integers(0, 5000, 3000).tolist()
    single = E.Engram(None, tmp_path/"table", kv, "cpu", threads=7, ram=0, disk=dict(rate=1e9))      # so fast that a scan never pays
    job = single.prefetch(ids)
    want = [job.rows(l) for l in (1, 14)]
    assert single.stats()["scans"] == 0 and single.stats()["reads"] > 10000
    monkeypatch.setattr(E, "BATCH", 1 << 10)
    for stream in (352e6, 3e4, 1e4):        # everything in long reads, some of it, little of it
        scan = E.Engram(None, tmp_path/"table", kv, "cpu", threads=7, ram=1 << 19, disk=dict(stream=stream, block=1 << 14))
        for again in range(2):          # the second time some come from the store
            job = scan.prefetch(ids)
            assert all(same(job.rows(l), w) for l, w in zip((1, 14), want))
        scan.close()
        if stream == 352e6:
            assert scan.stats()["scans"] > 0 and scan.stats()["reads"] == 0 and scan.stats()["scanned"] > 1e6
    single.close()


def test_the_way_of_a_scan_costs_no_more_than_both_simple_ones(disk):
    kv, path, _ = disk
    e = E.Engram(None, path, kv, "cpu", ram=0)
    for mean in (1, 100, 700, 3000, 10**5):
        rows = np.cumsum(np.random.default_rng(mean).geometric(1/mean, 3000))
        order, span, cost = e.spans(np.random.default_rng(1).permutation(rows))
        assert span[0] == 0 and span[-1] == 3000 and (np.diff(span) > 0).all() and sorted(order) == list(range(3000))
        whole = (rows[-1] - rows[0] + 1)*e.row/e.stream + E.LONG*e.one
        assert cost <= min(whole, 3000*e.one)*1.0001
        assert len(span) > 2900 if mean == 10**5 else len(span) < 10 if mean == 1 else True
    e.close()


def test_a_store_outlives_its_engine_and_is_of_one_table(disk, tmp_path):
    kv, path, _ = disk
    toks = np.random.default_rng(6).integers(0, 50, 60).tolist()
    plain = E.Engram(None, path, kv, "cpu", ram=0)
    want = [plain.prefetch(toks).rows(l) for l in (1, 3)]
    for again in range(3):
        e = E.Engram(None, path, kv, "cpu", ram=1 << 20, shared=str(tmp_path/"store"))
        e.start(toks[:30]); assert same(e.rows(1), want[0][:30]) and same(e.rows(3), want[1][:30])
        e.start(toks[30:], toks[:30]); assert same(e.rows(1), want[0][30:]) and same(e.rows(3), want[1][30:])
        assert (e.reads == 0) == (again > 0)
        assert e.missing(toks)[-1] == 0
        e.close()
    other = {**kv, "deepseek41.ple.layer_multipliers": [v + 2 for v in kv["deepseek41.ple.layer_multipliers"]]}
    with pytest.raises(ValueError, match="not a store of this"):
        E.Engram(None, path, other, "cpu", ram=1 << 20, shared=str(tmp_path/"store"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e.engram8", "store"]
    plain.close()


def test_a_torn_place_of_the_store_is_a_miss(tmp_path):
    rng, n = np.random.default_rng(3), 400
    keys, kinds, rows = rng.integers(0, 2**63, n).astype(np.uint64), rng.integers(0, 6, n), rng.integers(0, 256, (n, 2112), np.uint8)
    s = E.C.Store(4 << 20, 2112, str(tmp_path/"s"))
    s.put(kinds, keys, rows)
    out = np.zeros_like(rows)
    have = s.find(kinds, keys, out)
    assert have.all() and (out == rows).all() and not s.find((kinds + 1) % 6, keys, out).any()
    start = E.C.HEAD + s.sets*E.C.WAYS*E.C.TAG
    raw = np.memmap(tmp_path/"s", np.uint8, "r+")
    used = np.flatnonzero(raw[start:start + s.sets*8*2112].reshape(-1, 2112).any(1))
    assert len(used) == n
    for i in used[:100]:
        raw[start + i*2112 + int(rng.integers(0, 2112))] ^= 1 << int(rng.integers(0, 8))
    have = s.find(kinds, keys, out)
    assert have.sum() == n - 100 and (out[have] == rows[have]).all()


def test_a_store_without_places_is_refused(tmp_path):
    """The C code takes a hash modulo their number."""
    path = tmp_path/"s"
    E.C.Store(1 << 18, 2112, str(path))
    raw = bytearray(path.read_bytes()[:E.C.HEAD])
    raw[40:48] = bytes(8)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="not whole"):
        E.C.Store(1 << 18, 2112, str(path))


def test_many_writers_at_once_never_give_a_wrong_row(tmp_path):
    """Threads (the C code runs without the GIL) with stores of their own over one small file, whose places they fight for."""
    size, wrong, found = 2112, [], []
    E.C.Store(1 << 18, size, str(tmp_path/"s"))

    def row(keys):
        return (keys[:, None]*np.uint64(0x9e3779b97f4a7c15) + np.arange(size//8, dtype=np.uint64)).view(np.uint8).reshape(len(keys), size)

    def run(seed):
        s, rng, out = E.C.Store(0x7000, size, str(tmp_path/"s")), np.random.default_rng(seed), np.empty((64, size), np.uint8)
        for _ in range(400):
            keys = rng.integers(0, 200, 64).astype(np.uint64)
            have = s.find(keys % 6, keys, out)
            found.append(have.sum())
            if (out[have] != row(keys[have])).any():
                wrong.append(seed)
            s.put(keys % 6, keys, row(keys))
    team = [E.threading.Thread(target=run, args=(k,)) for k in range(6)]
    [t.start() for t in team]; [t.join() for t in team]
    assert not wrong and sum(found) > 1000 and len(found) == 2400


def test_a_store_needs_free_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(E.C, "free_ram", lambda: 3 << 30)
    with pytest.raises(MemoryError, match="GB of RAM are free"):
        E.C.Store(2 << 30, 2112, str(tmp_path/"s"))
    assert not list(tmp_path.iterdir())


def test_the_place_unused_for_longest_goes_first(monkeypatch):
    s = E.C.Store(E.C.HEAD + 8*(24 + 64), 64)      # one set
    assert s.sets == 1
    put = lambda k: s.put([0], np.array([k], np.uint64), np.full((1, 64), k, np.uint8))
    get = lambda k: bool(s.find([0], np.array([k], np.uint64), np.empty((1, 64), np.uint8))[0])
    for k in range(8):
        put(k)
    E.time.sleep(1.1)       # the clock of the store counts seconds
    assert all(get(k) for k in range(8) if k != 5)
    put(8)
    assert [k for k in range(9) if not get(k)] == [5]


def test_guesses_change_no_row_and_what_is_right_is_read_once(tmp_path):
    kv = facts(**BIG)
    write(tmp_path/"table", kv)
    rng = np.random.default_rng(11)
    toks = rng.integers(0, 5000, 200).tolist()
    plain, e = (E.Engram(None, tmp_path/"table", kv, "cpu", threads=6, ram=r) for r in (0, 1 << 22))
    whole, a = plain.prefetch(toks), 0
    while a < 190:
        k = int(rng.integers(1, 10))
        guess = [t if rng.random() < .7 else int(rng.integers(0, 5000)) for t in toks[a:a + k]]
        e.ahead(guess[:1], toks[:a])
        e.ahead(guess, toks[:a])
        e.start(toks[a:a + k], toks[:a])
        if rng.random() < .8:           # else the step ends without having asked for its rows
            for l in (1, 14):
                assert same(e.rows(l), whole.rows(l, a, a + k))
        a += k
    s = e.stats()
    assert s["used"] > 0 and s["guessed"] > s["used"]
    e.close()
    e = E.Engram(None, tmp_path/"table", kv, "cpu", threads=6)
    e.ahead(toks[:9]); e.start(toks[:9]); e.rows(1); e.rows(14)
    assert e.reads == e.used == e.guessed > 0
    e.close(); plain.close()


@pytest.mark.parametrize("compiled", [True, False])
def test_missing_is_what_a_step_then_reads(disk, compiled):
    kv, path, _ = disk
    e = E.Engram(None, path, kv, "cpu", threads=4, compiled=compiled)
    rng = np.random.default_rng(12)
    toks = rng.integers(0, 53, 80).tolist()
    a = 0
    for k in (1, 4, 9, 2, 9, 5, 9, 9):
        said, before = e.missing(toks[a:a + k], toks[:a]), e.reads
        e.start(toks[a:a + k], toks[:a]); e.rows(1); e.rows(3)
        assert len(said) == k and said == sorted(said) and said[-1] == e.reads - before
        a += k
    e.close()


def test_warm_fills_the_store_with_what_is_popular(tmp_path):
    kv = facts(**BIG)
    write(tmp_path/"table", kv)
    text = np.random.default_rng(13).zipf(1.5, 4000) % 300
    e = E.Engram(None, tmp_path/"table", kv, "cpu", threads=4, ram=8 << 20)
    kinds, keys = E.C.popular(e.hash, text, 500)
    assert (kinds < 3).sum() == (kinds >= 3).sum() and 0 < (kinds < 3).sum() <= 500 and set(kinds) == set(range(6))
    assert not e.warm(kinds, keys, seconds=-1) and e.missing(text[:50])[-1] > 0
    said = []
    before = e.missing(text[:50].tolist())[-1]
    assert e.warm(kinds, keys, say=lambda **f: said.append(f)) and [f["kind"] for f in said] == [0, 3, 1, 4, 2, 5]
    assert e.store.has(kinds, keys).all() and e.missing(text[:50].tolist())[-1] < before
    assert e.warm(kinds, keys, say=lambda **f: said.append(f)) and len(said) == 6      # nothing to do
    plain = E.Engram(None, tmp_path/"table", kv, "cpu", ram=0)
    a, b = e.prefetch(text.tolist()), plain.prefetch(text.tolist())
    assert all(same(a.rows(l), b.rows(l)) for l in (1, 14))
    e.close(); plain.close()


def test_the_token_map_of_the_published_file(tmp_path, monkeypatch):
    text = lambda b: struct.pack("<Q", len(b)) + b
    name, words = "deepseek41.engram.token_map", [0, 1, 2, 3, 70000, 5]
    raw = b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + text(b"a") + struct.pack("<I", 8) + text(b"xyz") + text(b"b") + struct.pack("<IIQ", 9, 8, 2) \
        + text(b"1") + text(b"") + text(b"c") + struct.pack("<If", 6, 1.5) + text(name.encode()) + struct.pack("<IIQ6i", 9, 5, 6, *words)
    (tmp_path/"manifest.tsv").write_text(f"repo\tr\nrevision\tv\nfile\t0\tp\t{len(raw)}\t{hashlib.sha256(raw).hexdigest()}\tx\t9\n")
    asked = []
    monkeypatch.setattr(E.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or io.BytesIO(raw))
    kv = {name: {"length": 6, "sha256": "", "first": words[:4]}, "other": 1}
    got = E.with_token_map(kv, tmp_path)
    assert list(got[name]) == words and got["other"] == 1 and asked == ["https://huggingface.co/r/resolve/v/p"] and E.with_token_map(got) is got
    raw = raw[:-1] + b"\1"
    with pytest.raises(ValueError, match="not the file"):
        E.with_token_map(kv, tmp_path)


def test_the_hash_of_the_real_model():
    """Real multipliers, primes and offsets, with a made-up token map of the real size and range."""
    root = Path(__file__).resolve().parents[3]
    kv = json.loads((root/"bench/deepseek1214/plan-inputs/index/metadata.json").read_text())
    rng = np.random.default_rng(9)
    kv["deepseek41.engram.token_map"] = rng.integers(0, 99092, 129280).tolist()
    h = E.Hash(kv)
    toks = rng.integers(0, 129280, 50).tolist()
    for slot in (0, 1):
        grams = h.grams(slot, toks)
        got = np.concatenate([h.ids(slot, o, grams[o]) for o in range(3)], 1)
        assert got.tolist() == [slow_ids(kv, slot, toks, p) for p in range(50)]
        assert got.max() < 768022850
    assert h.cols*len(h.layers) == 48 and math.prod((h.cols, h.width)) == 6144


def test_a_disk_is_measured_and_the_engine_takes_what_it_is_given(disk, tmp_path, monkeypatch):
    kv, path, _ = disk
    (tmp_path/"big").write_bytes(np.random.default_rng(1).bytes(80 << 20))
    m = E.measure(tmp_path/"big", True)
    assert m["rate"] > 0 and m["stream"] > 0 and m["threads"] in (4, 8, 16, 32, 64, 128, 256) and m["block"] in (1 << 20, 1 << 23) and len(m["all"]) >= 4
    asked = []
    monkeypatch.setattr(E, "SMALL", 0)
    monkeypatch.setattr(E, "measure", lambda p: asked.append(p) or dict(rate=7.0, threads=3))
    e = E.Engram(None, path, kv, "cpu")
    assert (e.one, e.threads, e.disk["block"]) == (1/7, 3, 1 << 20) and asked == [path]
    e.close()
    e = E.Engram(None, path, kv, "cpu", disk=dict(rate=9e5, stream=27e9, threads=64, scan_threads=16, block=1 << 23))
    assert len(asked) == 1 and e.stream == 27e9
    e.close()


@pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="Linux")
def test_the_readers_are_nice(disk):
    kv, path, _ = disk
    tids = set(E.os.listdir("/proc/self/task"))
    e = E.Engram(None, path, kv, "cpu", threads=3)
    e.start([1, 2, 3]); e.rows(1); e.rows(3)
    mine = set(E.os.listdir("/proc/self/task")) - tids
    assert sum(E.os.getpriority(E.os.PRIO_PROCESS, int(t)) == 10 for t in mine) == 3
    e.close()


@pytest.mark.parametrize("v2", [False, True])
def test_cache_free_ram_obeys_container_and_host(tmp_path, monkeypatch, v2):
    proc = tmp_path/"proc"
    proc.mkdir()
    (proc/"meminfo").write_text("MemAvailable: 4096 kB\n")
    group = tmp_path/"sys/fs/cgroup"
    if not v2:
        group /= "memory"
    group.mkdir(parents=True)
    (group/("memory.max" if v2 else "memory.limit_in_bytes")).write_text(str(8 << 20))
    usage = group/("memory.current" if v2 else "memory.usage_in_bytes")
    available = E.C.canary.available_ram
    monkeypatch.setattr(E.C.canary, "available_ram", lambda: available(tmp_path))
    usage.write_text(str(7 << 20))
    assert E.C.free_ram() == 1 << 20
    usage.write_text("0")
    assert E.C.free_ram() == 4 << 20


# rows() on a stream of its own while the main one waits for the host, as in a step, in a process that has done nothing else.
BUSY = """
import ctypes, sys, threading, types
import numpy as np, torch
from blood.colab.hybrid import engram as E
from blood.colab.hybrid.test_engram import facts
E.fetch.parse_engram8_header = lambda raw: dict(row_elems=64, packed_size=0, valid_row_start=0, valid_row_end=1 << 40)
if sys.argv[1] == "cold":
    E.decode, real = lambda *a: None, E.decode
e = E.Engram(None, "/dev/zero", facts(), "cuda", threads=1, ram=0, compiled=False)
if sys.argv[1] == "cold":
    E.decode = real
flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
side, main = torch.cuda.Stream(), torch.cuda.current_stream()
driver = ctypes.CDLL("libcuda.so.1")
assert not driver.cuStreamWaitValue32_v2(ctypes.c_void_p(main.cuda_stream), ctypes.c_uint64(flag.data_ptr()), 1, 0)
with torch.cuda.stream(side):
    out = E.decode(torch.zeros((9, 33*8), dtype=torch.uint8), e.table)
assert not main.query() and out.shape == (9, 256)
flag[0] = 1
main.synchronize()
print("done", flush=True)
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="kernels that torch loads at their first use")
def test_the_first_rows_do_not_wait_for_a_busy_device():
    import subprocess
    import sys
    got = subprocess.run([sys.executable, "-c", BUSY, "warm"], capture_output=True, text=True, timeout=90)
    assert got.returncode == 0 and got.stdout.endswith("done\n"), got.stderr[-2000:]
