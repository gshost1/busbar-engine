"""Rows of the packed Engram table (ENGRAM8, blood/fleet/fetch.py), by the rolling hash of token IDs.

A token needs 24 rows of 256 values in each Engram layer (1 and 14): for its 2-, 3- and 4-gram, 8 hash heads each. A row
is 264 bytes at a random place of a 203 GB file. The hash is engram_ids of blood/engine/layer/layer.blood.

    engram = Engram(cfg, path, kv, device=...)
    engram.start(ids, history); engram.rows(L)              a step: all rows of its tokens, [K, 24*256] BF16 on the device
    job = engram.prefetch(ids); job.rows(L, a, b)           a prompt: tokens a..b, as soon as they are there

THE DISK. 200,000 tokens name 9.6 million rows. An n-gram that comes again in the prompt, or is still in the store (engram_cache.py), is
not read again. Each of the others is one 4 KiB page for the disk. A prompt's IDs are all known at the start, so the reads go on beside
the GPU: layer 1's first, then layer 14's.

MEASURED on a Colab G4 runtime (its disk is a network disk, nvme_card-pd, no local SSD), page cache cold: 2,350 reads of 264 bytes a
second at any depth, and 352 MB/s in a row with every size from 1 MiB on. So the whole table takes 576 s, and rows one by one 48 rows
a token. Job.fill takes for each part of a long prompt what costs less (Engram.spans). A step of new text waits 20 ms a token, so an
answer without a store ends near 50 tokens a second, however fast the GPU is. What helps there:
    shared=PATH     a store in /dev/shm which keeps what was read, over engines too
    warm()          fills it with the n-grams a text has most often
    ahead(ids)      reads for tokens that are likely, while the GPU or the drafter works
    missing(ids)    says what a draft would cost before it is run
Rows read a token there, over whole answers: 48 without a store; with the chat in it; and with 2, 5 and 9 GB of n-grams popular in the
runtime's own text too (counted; a real store of 9 GB gave 18.0 for code and 28.8 for maths, as some sets overflow):
    code                        36.6    21.5  18.7  16.7        210,000 tokens before it    33.3    30.6  29.6  29.2
    maths                       35.4    30.5  29.0  28.2        German                      45.7    44.7  43.9  43.2
A prompt of 200,000 tokens names 2 to 4.5 million rows that differ and takes 480 to 570 s there, 430 to 520 s with 9 GB (reckoned by
spans(); the proof's 210,000 tokens: 477 s reckoned, 504 s waited). For 60 s the disk must give 35,000 to 75,000 rows a second or 3.4 GB/s.
rows() blocks until its rows are there, nothing fails, and stats() shows the reads and the time waited.
    python3 -m blood.colab.hybrid.engram FILE                                             measures a disk
    python3 -m blood.colab.hybrid.engram FILE --warm STORE --room GB --tokenizer JSON     fills a store from the text on this machine
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import threading
import time
import urllib.request
import weakref

import numpy as np
import torch

from blood.colab.hybrid import engram_cache as C
from blood.fleet import fetch

INDEX = Path(__file__).resolve().parents[3]/"bench/deepseek1214/plan-inputs/index"
THREADS = 8             # readers, unless the disk was measured: more bring nothing where the disk is slow
BATCH = 1 << 16         # rows a call of the reader gets: progress is known in such steps
SMALL = 1 << 28         # a file up to this size is not worth measuring its disk
LONG = 1.75             # what a read of more than a page costs before its bytes count, in reads of one page
STEP = 64               # tokens up to which start() works without a thread
BAD = 0x7fc1            # in the table of values: no such code with this scale


# ---- values ----

def _values():
    """[scale][code] -> BF16 bits, as unpack_engram8_chunk decodes them; BAD where it raises."""
    base = np.array([fetch.e4m3fn_to_bf16(c) for c in range(256)], np.int32)
    exp = (base >> 7 & 255) + np.arange(256)[:, None] - 127
    out = np.where((exp > 0) & (exp < 255), (base & 0x807f) | exp << 7, BAD)
    special = np.isin(np.arange(256) & 127, (0, 127))
    out[:, special] = base[special]
    out[255] = BAD
    return torch.from_numpy(out.astype(np.uint16).view(np.int16).reshape(-1).copy())


def unpack(raw, table):
    """uint8 [..., 33*m] -> BF16 [..., 32*m] on the device of raw, where the table of _values must be."""
    blocks = raw.reshape(-1, 33)
    out = table[(blocks[:, :1].int() << 8) + blocks[:, 1:]]
    if (out == BAD).any():
        raise ValueError("corrupt ENGRAM8 block")
    return out.view(torch.bfloat16).reshape(*raw.shape[:-1], raw.shape[-1]//33*32)


def decode(raw, table):
    """unpack() of rows in host memory."""
    if table.device.type == "cuda":
        raw = raw.pin_memory().to(table.device, non_blocking=True)
    return unpack(raw, table)


# ---- reads ----

def _python_reader(fd, at, out, threads):
    size, view, failed = out.shape[1], memoryview(out).cast("B"), []

    def run(k):
        try:
            for i in range(k, len(at), threads):
                got = 0
                while got < size:
                    r = os.preadv(fd, [view[i*size + got:(i + 1)*size]], int(at[i]) + got)
                    if not r:
                        raise EOFError("the Engram file ends too early")
                    got += r
        except (OSError, EOFError) as e:
            failed.append(e)
    threads = min(threads, len(at))
    team = [threading.Thread(target=run, args=(k,)) for k in range(threads)]
    for t in team:
        t.start()
    for t in team:
        t.join()
    if failed:
        raise failed[0]


# ---- which rows ----

def gguf_value(raw, wanted):
    """One entry of the metadata of a GGUF file, from its first bytes."""
    kinds = {0: "B", 1: "b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "?", 10: "<Q", 11: "<q", 12: "<d"}
    at = 24

    def take(code):
        nonlocal at
        at += struct.calcsize(code)
        return struct.unpack_from(code, raw, at - struct.calcsize(code))[0]

    def text():
        nonlocal at
        size = take("<Q")
        at += size
        return raw[at - size:at]

    def value(kind):
        nonlocal at
        if kind == 8:
            return text()
        if kind != 9:
            return take(kinds[kind])
        kind, count = take("<I"), take("<Q")
        if kind in (8, 9):
            return [value(kind) for _ in range(count)]
        at += count*struct.calcsize(kinds[kind])
        return np.frombuffer(raw, np.dtype(kinds[kind]), count, at - count*struct.calcsize(kinds[kind]))
    if raw[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    for _ in range(struct.unpack_from("<Q", raw, 16)[0]):
        name, kind = text(), take("<I")
        got = value(kind)
        if name == wanted.encode():
            return got
    raise KeyError(wanted)


def with_token_map(kv, index=INDEX):
    """The metadata with the token map itself in place of its digest: from part 1 of the published file (5.8 MB, no weights), whose
    revision and SHA-256 are those of the index."""
    name = "deepseek41.engram.token_map"
    if not isinstance(kv[name], dict):
        return kv
    lines = [line.split("\t") for line in (index/"manifest.tsv").read_text().splitlines()]
    known = {line[0]: line[1] for line in lines if line[0] in ("repo", "revision")}
    file = next(line for line in lines if line[0] == "file" and line[1] == "0")
    with urllib.request.urlopen(f"https://huggingface.co/{known['repo']}/resolve/{known['revision']}/{file[2]}", timeout=60) as r:
        raw = r.read(int(file[3]) + 1)
    if len(raw) != int(file[3]) or hashlib.sha256(raw).hexdigest() not in file[4:]:
        raise ValueError(f"{file[2]} is not the file of the index")
    words = gguf_value(raw, name)
    if len(words) != kv[name]["length"] or list(words[:4]) != kv[name]["first"]:
        raise ValueError("another token map than that of the index")
    return {**kv, name: words}


def token_map(kv, tokenizer):
    """The metadata with the token map made from tokenizer.json, without a download: tokens whose text is the same but for case, accents
    and white space share a number. The digest of the index proves it."""
    from tokenizers import Regex, Tokenizer, normalizers as N
    name, blank = "deepseek41.engram.token_map", "\ue000"
    if not isinstance(kv[name], dict):
        return kv
    t = Tokenizer.from_file(str(tokenizer))
    same = N.Sequence([N.NFKC(), N.NFD(), N.StripAccents(), N.Lowercase(), N.Replace(Regex(r"[ \t\r\n]+"), " "), N.Replace(Regex(r"^ $"), blank),
                       N.Strip(), N.Replace(blank, " ")])
    known, words = {}, []
    for i in range(kv[name]["length"]):
        text = t.decode([i], skip_special_tokens=False)
        key = t.id_to_token(i) if "\ufffd" in text else same.normalize_str(text) or text
        words.append(known.setdefault(key, len(known)))
    if hashlib.sha256(json.dumps(words).encode()).hexdigest() != kv[name]["sha256"]:
        raise ValueError(f"{tokenizer} does not give the token map of the index")
    return {**kv, name: words}


class Hash:
    """What names the rows, from the GGUF metadata (bench/deepseek1214/plan-inputs/index/metadata.json).

    That file has only the length and digest of engram.token_map, so kv must bring the list itself: with_token_map(kv)."""

    def __init__(self, kv):
        get = lambda name: kv["deepseek41." + name]
        self.layers, self.gram, self.heads = list(get("ple.layers")), get("ple.ngram_size"), get("ple.heads_per_ngram")
        self.width, self.pad = get("embedding_length_per_layer_input"), get("engram.pad_token_id")
        self.orders, self.cols = self.gram - 1, (self.gram - 1)*self.heads
        shape = len(self.layers), self.orders, self.heads
        self.mult = np.array(get("ple.layer_multipliers"), np.uint64).reshape(len(self.layers), self.gram)
        self.offsets = np.array(get("ple.head_offsets"), np.uint64).reshape(shape)
        self.primes = np.array(get("ple.head_vocab_sizes"), np.uint64).reshape(shape)
        words = get("engram.token_map")
        if isinstance(words, dict):
            raise ValueError("engram.token_map is only a digest here: Engram(cfg, path, with_token_map(kv))")
        self.map = np.asarray(words).astype(np.uint64)

    def grams(self, slot, ids, history=()):
        """The rolling hash [orders, K] of the 2-gram, 3-gram, ... that ends with each token."""
        before = np.asarray(history[-self.orders:] if len(history) else [], np.int64)
        ids = np.concatenate([before, np.asarray(ids, np.int64)])
        at, blocked = np.arange(len(before), len(ids)), np.zeros(len(ids) - len(before), bool)
        out = np.empty((self.orders, len(at)), np.uint64)
        rolling = np.zeros(len(at), np.uint64)
        for s in range(self.gram):
            words = ids[np.maximum(at - s, 0)]
            blocked |= (at < s) | (words < 0) | (words >= len(self.map))    # from the first missing token on
            rolling = rolling ^ self.map[np.where(blocked, self.pad, words)]*self.mult[slot, s]
            if s:
                out[s - 1] = rolling
        return out

    def ids(self, slot, order, grams):
        """The table rows [len(grams), heads]."""
        return (grams[:, None] % self.primes[slot, order] + self.offsets[slot, order]).astype(np.int64)


class Engram:
    def __init__(self, cfg, path, kv, device=None, threads=None, ram=1 << 30, compiled=True, disk=None, shared=None):
        """disk: what measure(path) returns, or a part of it; without it it is measured here, in 1 to 3 s.
        ram: bytes of the store of n-grams. shared: its file, best in /dev/shm, made if it is not there (ram counts only then)."""
        self.cfg, self.hash = cfg, Hash(kv)
        h, self.direct = self.hash, -1
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.table, self.reader, self.job, self.guesses = _values().to(self.device), None, None, {}
        # The first use of a kernel of torch loads it, and that waits until the device has nothing to do. In the middle of a step the
        # device waits for copies that cannot go out meanwhile: a short prompt in a new process hung in its first step.
        decode(torch.zeros((2, 66), dtype=torch.uint8), self.table)
        self.fd = os.open(path, os.O_RDONLY)
        try:
            first = os.pread(self.fd, 64 + 4096, 0)
            self.head = fetch.parse_engram8_header(first[:64])
            self.row = fetch.engram8_row_bytes(h.width)
            start, end = int(h.offsets.min()), int((h.offsets + h.primes).max())
            if self.head["row_elems"] != h.width or os.fstat(self.fd).st_size < self.head["packed_size"]:
                raise ValueError(f"{path} is not the packed Engram of this model, or not all of it")
            if start < self.head["valid_row_start"] or end > self.head["valid_row_end"]:
                raise ValueError(f"{path} has verified rows {self.head['valid_row_start']} to {self.head['valid_row_end']}, not {start} to {end}")
            if hasattr(os, "posix_fadvise"):        # a row is one page: no readahead
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
            name = hashlib.sha256(first + b"".join(np.ascontiguousarray(a).tobytes() for a in (h.mult, h.offsets, h.primes, h.map)))
            self.store = C.Store(ram if compiled else 0, h.heads*self.row, shared if compiled else None, name.digest())
            whole = compiled and C.library() and disk is None and self.head["packed_size"] > SMALL
            self.disk = {**DISK, **(measure(path) if whole else disk or {})}
            self.one, self.stream, self.threads = 1/self.disk["rate"], self.disk["stream"], threads or self.disk["threads"]
            if compiled and C.library():
                self.reader = C.Pool(self.fd, self.threads)
                self.direct, self.lib = _direct(path), C.library()
                self.map_at, self.mult_at = h.map.ctypes.data, h.mult.ctypes.data
        except BaseException:
            os.close(self.fd)
            if self.direct >= 0:
                os.close(self.direct)
            raise
        self.lock, self.jobs = threading.Lock(), weakref.WeakSet()      # all with a thread that reads
        self.reads, self.read_s, self.asked, self.wait_s = 0, 0.0, 0, 0.0
        self.scans, self.scanned, self.scan_s, self.guessed, self.used = 0, 0, 0.0, 0, 0

    def places(self, rows):
        return np.ascontiguousarray(rows, np.int64)*self.row + self.head["data_offset"]

    def read(self, rows):
        """The packed bytes [len(rows), 264]."""
        at, start = self.places(rows).reshape(-1), time.perf_counter()
        if self.reader:
            reading = self.reader.read(at, self.row)
            reading.end()
            C.check(reading.code)
            out = reading.out
        else:
            out = np.empty((len(at), self.row), np.uint8)
            if len(at):
                _python_reader(self.fd, at, out, self.threads)
        with self.lock:
            self.reads += len(at)
            self.read_s += time.perf_counter() - start
        return out

    def names(self, kinds, keys):
        """The rows [n, heads] of these n-grams."""
        h, rows = self.hash, np.empty((len(keys), self.hash.heads), np.int64)
        for k in np.unique(kinds):
            mine = kinds == k
            rows[mine] = h.ids(k//h.orders, k % h.orders, keys[mine])
        return rows

    def spans(self, rows):
        """How to read these rows in the order of the file: (their order, starts of the reads in it, seconds). Two are read at once with
        what is between them if that costs less than another long read, and all of a stretch one by one if that costs less still."""
        order = np.argsort(rows, kind="stable")
        at = rows[order]*self.row
        if not len(at):
            return order, np.zeros(1, np.int64), 0.0
        first = np.flatnonzero(np.concatenate([[True], np.diff(at) > LONG*self.one*self.stream]))
        last = np.append(first[1:], len(at))
        long, single = LONG*self.one + (at[last - 1] + self.row - at[first])/self.stream, (last - first)*self.one
        apart = np.repeat(single <= long, last - first)
        cut = np.concatenate([[True], np.diff(at//self.disk["block"]) > 0]) | apart
        cut[first] = True
        return order, np.append(np.flatnonzero(cut), len(at)), float(np.minimum(long, single).sum())

    def scan(self, rows, out, order, span, stop, places):
        """The packed bytes of rows[i] into out[places[i]]. Another thread ends it early with stop[0] = 1."""
        at, to = self.places(rows[order]), np.ascontiguousarray(places[order], np.int64)
        span, start = np.ascontiguousarray(span, np.int64), time.perf_counter()
        C.check(C.library().read_spans(self.direct if self.direct >= 0 else self.fd, self.direct >= 0, at.ctypes.data, to.ctypes.data, span.ctypes.data, len(span) - 1, self.row, out.ctypes.data,
                                       self.disk["scan_threads"], stop.ctypes.data))
        with self.lock:
            self.scanned += int((at[span[1:] - 1] - at[span[:-1]]).sum()) + self.row*(len(span) - 1)
            self.scans += len(span) - 1
            self.scan_s += time.perf_counter() - start

    def prefetch(self, ids, history=()):
        return Job(self, ids, history)

    def start(self, ids, history=()):
        """The rows of a step. The one before is over: what it still wanted is not read any more."""
        if isinstance(self.job, Step):
            self.job.stop()
        self.job = (Step if self.reader and len(ids) <= STEP else Job)(self, ids, history)

    def rows(self, layer):
        return self.job.rows(layer)

    def ahead(self, ids, history=()):
        """Starts to read what these likely tokens need, eight rows at a time and after all that is wanted for sure. Call it as soon as
        there is a guess: with the token just chosen before its draft is made, for example. start() takes over what it needs, and the next
        ahead() gives up what nobody took. Changes no result."""
        if not self.reader or not len(ids):
            return
        self._collect(True)
        h, seen = self.hash, set()
        grams = [h.grams(slot, ids, history) for slot in range(len(h.layers))]
        kinds, keys = [], []
        for p in range(len(ids)):
            for slot, g in enumerate(grams):
                for o in range(h.orders):
                    name = slot*h.orders + o, int(g[o, p])
                    if name not in seen and name not in self.guesses:
                        seen.add(name); kinds.append(name[0]); keys.append(name[1])
        kinds, keys = np.array(kinds, np.int64), np.array(keys, np.uint64)
        new = ~self.store.has(kinds, keys)
        kinds, keys = kinds[new], keys[new]
        for kind, key, rows in zip(kinds.tolist(), keys.tolist(), self.places(self.names(kinds, keys))):
            self.guesses[kind, key] = self.reader.read(rows, self.row, C.GUESS)
        self.guessed += len(keys)*h.heads

    def _collect(self, drop):
        """Puts what was guessed and is there into the store. drop: gives up the rest; what the disk already works on comes next time."""
        for name, r in list(self.guesses.items()):
            if drop:
                r.drop()
            if r.done():
                del self.guesses[name]
                if r.end():
                    self.reads += len(r.at)
                    self.store.put([name[0]], np.array([name[1]], np.uint64), r.out)

    def missing(self, ids, history=()):
        """[k] = rows the disk must bring for ids[:k + 1]: what a draft costs, 1/disk["rate"] seconds each. Guesses on their way
        count as missing."""
        h, before = self.hash, history[-self.hash.orders:] if len(history) else []
        n, b, c = len(ids), len(before), len(h.layers)*h.orders
        if not self.reader:
            seen = np.array([len(np.unique(g[:k + 1])) for slot in range(len(h.layers)) for g in h.grams(slot, ids, history) for k in range(n)])
            return (seen.reshape(-1, n).sum(0)*h.heads).tolist()
        # Arrays of ctypes and not of numpy: whose addresses alone would take longer than the work.
        out = (ctypes.c_int64*n)()
        self.lib.store_missing(self.store.tags if self.store.sets else None, self.store.sets, self.map_at, len(h.map), h.pad, self.mult_at, len(h.layers),
                               h.gram, (ctypes.c_int64*(b + n))(*before, *ids), b, b + n, (ctypes.c_uint64*(2*n*c))(), out)
        return [v*h.heads for v in out]

    def warm(self, kinds, keys, seconds=float("inf"), say=lambda **facts: None):
        """Fills the store with these n-grams (engram_cache.popular), kind after kind, the shortest first. It begins none that would end
        after `seconds` and leaves out kinds of which nine in ten are there, so it can be called again. True if all are done."""
        start, h, whole = time.perf_counter(), self.hash, True
        for kind in sorted(np.unique(kinds).tolist(), key=lambda k: (k % h.orders, k)):
            mine = keys[kinds == kind]
            new = mine[~self.store.has(np.full(len(mine), kind), mine)]
            if len(new) <= len(mine)//10:       # sets that are full: a scan for these few would only drive out others
                continue
            mine = new
            rows = self.names(np.full(len(mine), kind), mine).reshape(-1)
            order, span, cost = self.spans(rows)
            if time.perf_counter() - start + 1.1*cost > seconds:
                whole = False
                continue
            t, out = time.perf_counter(), np.empty((len(rows), self.row), np.uint8)
            self.scan(rows, out, order, span, np.zeros(1, np.uint8), np.arange(len(rows)))
            self.store.put(np.full(len(mine), kind), mine, out)
            say(kind=kind, ngrams=len(mine), expected_s=round(cost, 1), seconds=round(time.perf_counter() - t, 1))
        return whole

    def stats(self):
        """asked: rows the tokens named. reads: of the disk, one row each. scans, scanned: reads of many rows, and their bytes.
        guessed: rows ahead() asked for; used: those a step took. waited: seconds rows() stood still."""
        return dict(asked=self.asked, reads=self.reads, read_seconds=self.read_s, reads_a_second=self.reads/max(self.read_s, 1e-9),
                    scans=self.scans, scanned=self.scanned, scan_seconds=self.scan_s, guessed=self.guessed, used=self.used, waited=self.wait_s)

    def close(self):
        if isinstance(self.job, Step):
            self.job.stop()
        jobs = list(self.jobs)
        for job in jobs:
            job.stopped[0] = 1
        for job in jobs:        # also those of prefetch(): the pool and the files must not go while a thread reads
            job.stop()
        if self.fd >= 0:
            for r in self.guesses.values():
                r.drop()
                r.end()
            self.guesses.clear()
            if self.reader:
                self.reader.close()
            for fd in (self.fd, self.direct):
                if fd >= 0:
                    os.close(fd)
            self.fd = self.direct = -1


class Rows:
    """The packed n-grams of some tokens, and which of them each token has: slots[layer] = (packed, [K, orders])."""

    def __init__(self, engram, ids, history):
        self.e, self.ids, self.history, self.count = engram, ids, history, len(ids)
        self.slots = {l: None for l in engram.hash.layers}

    def plan(self, slot, layer):
        """packed, still empty, and for each n-gram in it the first token that has it, its kind and its hash."""
        e, h = self.e, self.e.hash
        grams = h.grams(slot, self.ids, self.history)
        which, first, kinds, keys, base = np.empty((self.count, h.orders), np.int64), [], [], [], 0
        for o in range(h.orders):
            key, at, back = np.unique(grams[o], return_index=True, return_inverse=True)
            which[:, o] = back.reshape(-1) + base
            base += len(key)
            first.append(at); kinds.append(np.full(len(key), slot*h.orders + o)); keys.append(key)
        first, kinds, keys = map(np.concatenate, (first, kinds, keys))
        order = np.argsort(first, kind="stable")
        place = np.empty(len(order), np.int64)
        place[order] = np.arange(len(order))
        packed = np.empty((len(order), h.heads*e.row), np.uint8)
        self.show(layer, (packed, place[which]))
        with e.lock:
            e.asked += self.count*h.cols
        return packed, first[order], kinds[order], keys[order]

    def show(self, layer, slot):
        self.slots[layer] = slot

    def rows(self, layer, a=0, b=None):
        """BF16 [b - a, cols*width] on the device, the rows of layer for tokens a..b."""
        b = self.count if b is None else b
        start = time.perf_counter()
        self.wait(layer, b)
        self.e.wait_s += time.perf_counter() - start
        packed, which = self.slots[layer]
        raw = torch.from_numpy(packed).index_select(0, torch.from_numpy(which[a:b].reshape(-1)))
        return decode(raw.reshape(b - a, -1), self.e.table)

    def drop(self, layer):
        """Frees the memory of a layer that is done: 1 to 1.3 GB for 200,000 tokens."""
        self.slots[layer] = None


class Step(Rows):
    """A few tokens, by the caller's own thread: all layers are asked for at once, the first layer's rows first."""

    def __init__(self, engram, ids, history=()):
        super().__init__(engram, ids, history)
        self.open = {}      # layer -> (packed, kinds, keys, [(place, a guess)], places read now, their reading)
        e = engram
        for slot, layer in enumerate(e.hash.layers):
            level = C.SOON if slot else C.URGENT
            packed, _, kinds, keys = self.plan(slot, layer)
            miss, taken, rest = np.flatnonzero(~e.store.find(kinds, keys, packed)), [], []
            for i in miss.tolist():
                guess = e.guesses.get((int(kinds[i]), int(keys[i])))
                if guess and guess.hurry(level):
                    taken.append((i, e.guesses.pop((int(kinds[i]), int(keys[i])))))
                else:
                    rest.append(i)
            now = e.reader.read(e.places(e.names(kinds[rest], keys[rest])).reshape(-1), e.row, level) if rest else None
            self.open[layer] = packed, kinds, keys, taken, rest, now

    def wait(self, layer, end):
        if layer not in self.open:
            return
        packed, kinds, keys, taken, rest, now = self.open.pop(layer)
        e, start, fine = self.e, time.perf_counter(), True
        for i, r in taken:
            fine &= r.end()
            packed[i] = r.out.reshape(-1)
            e.used += len(r.at)
        if now:
            fine &= now.end()
            packed[rest] = now.out.reshape(len(rest), -1)
        if not fine:
            self.open[layer] = packed, kinds, keys, [], [], None
            try:
                C.check(next(r.code for r in [now, *(r for _, r in taken)] if r and r.code))
            except (OSError, EOFError) as x:
                raise RuntimeError("the Engram rows could not be read") from x
        new = rest + [i for i, _ in taken]
        e.store.put(kinds[new], keys[new], packed[new])
        e.reads += len(new)*e.hash.heads
        e.read_s += time.perf_counter() - start

    def stop(self):
        for *_, taken, _, now in self.open.values():
            for r in [now, *(r for _, r in taken)]:
                if r:
                    r.drop()
                    r.end()
        self.open.clear()


class Job(Rows):
    """The rows of these tokens, read by a thread of its own: layer after layer, in the order the tokens first need them."""

    def __init__(self, engram, ids, history=()):
        super().__init__(engram, ids, history)
        self.failed, self.stopped = None, np.zeros(1, np.uint8)
        self.change = threading.Condition()
        self.ready = {l: 0 for l in engram.hash.layers}         # tokens whose rows are there
        self.thread = threading.Thread(target=self.run, name="engram", daemon=True)
        engram.jobs.add(self)
        self.thread.start()

    def run(self):
        try:
            plans = [self.plan(slot, l) for slot, l in enumerate(self.e.hash.layers)]
            for l, plan in zip(self.e.hash.layers, plans):
                self.fill(l, *plan)
        except BaseException as x:
            with self.change:
                self.failed = x
                self.change.notify_all()

    def show(self, layer, slot):
        with self.change:
            self.slots[layer] = slot

    def reached(self, layer, tokens):
        with self.change:
            self.ready[layer] = tokens
            self.change.notify_all()

    def fill(self, layer, packed, first, kinds, keys):
        """Token after token, or, where so many rows are wanted that a slow disk is faster with large reads, all in the file's order."""
        e, h = self.e, self.e.hash
        step = max(BATCH//h.heads, 1)
        have = np.zeros(len(keys), bool)
        for a in range(0, len(keys), step):
            have[a:a + step] = e.store.find(kinds[a:a + step], keys[a:a + step], packed[a:a + step])
        miss = np.flatnonzero(~have)
        if e.reader and len(miss)*h.heads > STEP*h.cols:
            rows = e.names(kinds[miss], keys[miss]).reshape(-1)
            order, span, cost = e.spans(rows)
            if cost < 0.8*len(rows)*e.one:
                e.scan(rows, packed.reshape(-1, e.row), order, span, self.stopped, (miss[:, None]*h.heads + np.arange(h.heads)).reshape(-1))
                self.check()
                for a in range(0, len(miss), step):
                    some = miss[a:a + step]
                    e.store.put(kinds[some], keys[some], packed[some])
                miss = miss[:0]
        for a in range(0, len(miss), step):     # the n-grams are in the order of the tokens that first have them
            self.reached(layer, int(first[miss[a]]))
            self.check()
            some = miss[a:a + step]
            packed[some] = got = e.read(e.names(kinds[some], keys[some])).reshape(len(some), -1)
            e.store.put(kinds[some], keys[some], got)
        self.reached(layer, self.count)

    def check(self):
        if self.stopped[0]:
            raise RuntimeError("the reads were stopped")

    def wait(self, layer, end):
        with self.change:
            self.change.wait_for(lambda: self.failed or self.ready[layer] >= end and self.slots[layer])
            if self.failed and self.ready[layer] < end:
                raise RuntimeError("the Engram rows could not be read") from self.failed

    def stop(self):
        self.stopped[0] = 1
        self.thread.join()


DISK = dict(rate=2350, threads=THREADS, stream=352e6, scan_threads=16, block=1 << 20)     # the network disk of a Colab G4 runtime


def _direct(path):
    """A second opening past the page cache, for long reads, or -1 where the file system has none."""
    try:
        return os.open(path, os.O_RDONLY | os.O_DIRECT)
    except (OSError, AttributeError):
        return -1


def measure(path, every=False):
    """How this disk serves this file: rate (random rows a second) with the fewest threads that come within 5 % of the best, and stream
    (bytes a second in long reads) with the best of a few sizes and thread counts. every: also a list of all numbers."""
    fd, direct, size, rng = os.open(path, os.O_RDONLY), _direct(path), os.path.getsize(path), np.random.default_rng()
    seen, stop = [], np.zeros(1, np.uint8)
    try:
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)

        def timed(threads, piece, run):
            n = 4*threads
            while True:
                start = time.perf_counter()
                run(n)
                took = time.perf_counter() - start
                if took > 0.15 or n*piece >= size//4:
                    seen.append(dict(threads=threads, bytes=piece, a_second=n/took))
                    return n/took
                n *= 2 if took > 0.04 else 4

        rates = {}
        for threads in (4, 8, 16, 32, 64, 128, 256):
            pool = C.Pool(fd, threads)

            def rows(n):
                r = pool.read(rng.integers(0, (size - 64)//264, n)*264 + 64, 264)
                r.end()
                C.check(r.code)
            rates[threads] = timed(threads, 264, rows)
            pool.close()
            if threads >= 16 and rates[threads] < 1.1*rates[threads//4]:
                break       # four times the threads bring nothing
        threads = min(t for t in rates if rates[t] >= 0.95*max(rates.values()))
        best = 0, 0, 0
        for team, block in ((16, 1 << 20), (16, 1 << 23), (64, 1 << 20)):
            out = np.empty((4096, 1), np.uint8)

            def long(n):        # one byte of each end of a block, so that the copy costs nothing
                n = min(n, size//block - 1)
                at = (int(rng.integers(0, size//block - n)) + np.arange(n))[:, None]*block + [0, block - 1]
                span, to = np.arange(n + 1)*2, np.zeros(2*n, np.int64)
                at = np.ascontiguousarray(at.reshape(-1), np.int64)
                C.check(C.library().read_spans(direct if direct >= 0 else fd, direct >= 0, at.ctypes.data, to.ctypes.data, span.ctypes.data, n, 1,
                                               out.ctypes.data, team, stop.ctypes.data))
            best = max(best, (timed(team, block, long)*block, team, block))
    finally:
        os.close(fd)
        if direct >= 0:
            os.close(direct)
    out = dict(rate=rates[threads], threads=threads, stream=best[0], scan_threads=best[1], block=best[2])
    return {**out, "all": seen} if every else out


def local_tokens(tokenizer, roots, seconds=60, most=150_000_000):
    """The text of this machine as token IDs, half of the time for prose and half for code: a stand-in for what people ask about."""
    from tokenizers import Tokenizer
    t, prose, code, out = Tokenizer.from_file(str(tokenizer)), [], [], []
    for path in (os.path.join(d, f) for root in roots for d, _, files in os.walk(root) for f in files):
        if path.endswith((".py", ".js", ".ts", ".h", ".hpp", ".ipynb")):
            code.append(path)
        elif path.endswith((".txt", ".md", ".rst", ".html", ".tex")) or "/man/" in path or "/share/doc/" in path:
            prose.append(path)
    for files in (prose, code):
        random.Random(1).shuffle(files)
        start, made, seen = time.perf_counter(), 0, set()
        for a in range(0, len(files), 2000):
            texts = []
            for path in files[a:a + 2000]:
                try:
                    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
                        text = f.read(400_000).decode("utf-8", "ignore")
                except (OSError, EOFError, gzip.zlib.error):
                    continue
                text = re.sub(r"<[^>]*>", " ", text) if path.endswith(".html") else text
                if len(text) > 200 and hash(text) not in seen:
                    seen.add(hash(text)); texts.append(text)
            for e in t.encode_batch(texts, add_special_tokens=False):
                out.append(np.array(e.ids, np.int32)); made += len(e.ids)
            if made > most//2 or time.perf_counter() - start > seconds/2:
                break
    return np.concatenate(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Random reads of 264 bytes from a packed Engram: what a long prompt waits for. Or fills a store.")
    a.add_argument("file")
    a.add_argument("--warm", metavar="STORE", help="fill this store, for example /dev/shm/engram")
    a.add_argument("--room", type=float, default=2, help="GB of the store, if it is made now; three quarters are filled")
    a.add_argument("--tokenizer", help="tokenizer.json")
    a.add_argument("--text", nargs="+", default=["/usr", "/opt"], help="folders whose text says what is popular")
    a.add_argument("--seconds", type=float, default=float("inf"), help="begin no scan that would end later; run it again for the rest")
    a = a.parse_args()
    if a.warm:
        began, say = time.perf_counter(), lambda **facts: print(json.dumps(facts), flush=True)
        kv = token_map(json.loads((INDEX/"metadata.json").read_text()), a.tokenizer)
        e = Engram(None, a.file, kv, "cpu", ram=int(a.room*1e9), shared=a.warm)
        known = Path(a.warm + ".popular.npz")       # so that a second call goes on with the same n-grams
        if known.exists():
            found = np.load(known)
            kinds, keys = found["kinds"], found["keys"]
        else:
            tokens = local_tokens(a.tokenizer, a.text)
            kinds, keys = C.popular(e.hash, tokens, e.store.sets*C.WAYS*3//4//len(e.hash.layers))
            np.savez(known, kinds=kinds, keys=keys)
            say(tokens=len(tokens), ngrams=len(keys), seconds=round(time.perf_counter() - began, 1))
        whole = e.warm(kinds, keys, a.seconds - (time.perf_counter() - began), say)
        say(whole=whole, seconds=round(time.perf_counter() - began, 1), scanned=e.scanned)
        if whole:
            known.unlink()
        e.close()
    else:
        print(json.dumps(measure(a.file, True)))
