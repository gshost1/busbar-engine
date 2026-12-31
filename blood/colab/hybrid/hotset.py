"""The hot set follows the chat: experts the chat uses move to VRAM, those it stopped using to RAM.

    moe = Moe(layout, cold, follow=Follower(layout, prior=prior_of(rank, counts)))

and moe.follow.read() once the host has read the tokens of a step. The worker of moe sees the routed ids,
decides (Follow in cold_expert.c) and copies on streams of its own. No step waits for that: until a copy
has ended, its expert is used where it was. An
expert has the same bits on both sides, so all this changes times and never a result.

`spares` experts a layer are in VRAM and in RAM. Only those give up their row of VRAM, so an expert that
comes in needs no copy back, and one that a step sent over PCIe anyway just stays. Copies back to RAM,
which make the next doubles, use the other direction of the bus. At any moment every expert is whole in a
row that the tables name. With path= the tables and the spare rows are files. If the rows of the layout
outlive the engine, the next one calls recover(layout, path) first, after a kill as after a close.

A trace is a .npy of whole numbers [steps, layers, K, 6]: the routed experts of every token of a step.
"""
import argparse
import contextlib
import ctypes as ct
import json
import mmap
import statistics
import time
from pathlib import Path

import numpy as np
import torch

# All at the top: a Moe that is dropped when the interpreter ends still brings its rows home, and nothing can be imported then.
from blood.colab import mode_b_bench as mb
from blood.colab.hybrid.experts import Moe, Over, check
from blood.colab.hybrid.fast import FastKernels

TOP = 6
MAX_MOVES = 32      # of a layer, as in cold_expert.c
STATS = ("uses", "hot_uses", "cold", "sent", "fetched", "written")
# fetch, back: most copies in and out behind each layer; burst: behind the last one, for all layers; late: those wait
# for read(), and without that call there are none; queue: how many may wait behind a layer; margin: least gain in the
# chance of a use by the next step, per token of it.
BEST = dict(half_life=64., margin=.02, fetch=0, back=0, queue=2, burst=8, late=1)
EAGER = dict(margin=0., fetch=4, back=6, queue=1 << 20)     # replan(): no step waits


class Follow(ct.Structure):
    _fields_ = ([(s, ct.c_int) for s in "layers experts colds fetch back queue burst late".split()] +
                [(s, ct.c_float) for s in "half_life margin".split()] +
                [(s, ct.c_void_p) for s in "vram ram rate hot cold spare alias copy stream".split()] +
                [("mapped", ct.c_uint64)] +
                [(s, ct.c_void_p) for s in "done stats moves count slots busy used".split()] +
                [("issued", ct.c_uint32*2), ("free_at", ct.c_int64*2), ("replay", ct.c_int)])


def prior_of(rank, counts=None):
    """Uses per token before the chat has said anything: measured counts, or only the order of the rank."""
    rank = np.asarray(rank)
    if counts is None:
        c = np.empty(rank.shape)
        np.put_along_axis(c, rank, np.broadcast_to(1/(np.arange(rank.shape[1]) + 10.), rank.shape), 1)
    else:
        c = np.asarray(counts, float) + 1
    return np.minimum(TOP*c/c.sum(1, keepdims=True), 1)


def table_of(layout):
    m = layout.meta
    out = np.empty((m["layers"], m["experts"]), np.int32)
    for L in range(m["layers"]):
        for e in range(m["experts"]):
            side, row = layout.slot(L, e)
            out[L, e] = row if side == "hot" else ~row
    return out


def ranks_of(table, H):
    """The rank lists whose first H experts are in the hot rows 0..H and the others in the cold ones."""
    table = np.asarray(table)
    at = np.where(table >= 0, table, H + ~table.astype(np.int64))
    if not (np.sort(at, 1) == np.arange(at.shape[1])).all() or not ((table >= 0).sum(1) == H).all():
        raise ValueError("no whole slot table")
    return np.argsort(at, 1).tolist()


def _set(layout, L, order):
    layout.rank[L] = order
    H = layout.meta["H"]
    if hasattr(layout, "_slot_map"):    # stage.StageLayout
        layout._slot_map[L] = {e: ("hot", i) if i < H else ("cold", i - H) for i, e in enumerate(order)}
    else:                               # mode_b_bench.Synthetic
        layout.place[L] = {e: i for i, e in enumerate(order)}


class Mover:
    """Exchanges rows of VRAM and RAM through spare ones, a few at a time. No row may be in one call twice.
    pinned: the cold rows are page-locked where they are."""

    BATCH = 4

    def __init__(self, size, device, pinned):
        self.cuda = torch.device(device).type == "cuda"
        self.spare = torch.empty((self.BATCH, size), dtype=torch.uint8, device=device)
        self.stage = torch.empty((self.BATCH, size), dtype=torch.uint8, pin_memory=True) if self.cuda and not pinned else None

    def __call__(self, rows):
        for i in range(0, len(rows), self.BATCH):
            with torch.inference_mode():
                self._some(rows[i:i + self.BATCH])

    def _some(self, rows):
        for i, (_, cold) in enumerate(rows):
            self.spare[i].copy_(cold if self.stage is None else self.stage[i].copy_(cold), non_blocking=True)
        if self.cuda:       # the cold rows are overwritten next
            torch.cuda.synchronize()
        for i, (hot, cold) in enumerate(rows):
            (cold if self.stage is None else self.stage[i]).copy_(hot, non_blocking=True)
            hot.copy_(self.spare[i], non_blocking=True)
        if self.cuda:
            torch.cuda.synchronize()
        if self.stage is not None:
            for i, (_, cold) in enumerate(rows):
                cold.copy_(self.stage[i])


class State:
    """The tables and the struct of one hot set, without weights."""

    def __init__(self, vram, ram, colds, rate, path=None, *, shared=None, **knobs):
        unknown = set(knobs) - set(BEST)
        if unknown:
            raise TypeError(f"unknown {sorted(unknown)}")
        layers, experts = vram.shape
        if shared is not None:
            # The holder published a complete table before handing out the lease.
            # Do not overwrite it piecemeal if a previous Moe left unfinished moves.
            if not np.array_equal(shared[0], vram) or not np.array_equal(shared[1], ram):
                raise RuntimeError("unfinished holder moves, release writer and reattach")
            self.table = shared
        elif path is None:
            self.table = np.empty((2, layers, experts), np.int32)
        else:
            part = path.with_suffix(".part")
            self.table = np.lib.format.open_memmap(part, "w+", np.int32, (2, layers, experts))
        if shared is None:
            self.table[0], self.table[1] = vram, ram
        if path is not None:
            part.replace(path)      # never half written
        self.vram, self.ram = self.table
        self.rate = np.array(rate, np.float32, order="C")
        if self.rate.shape != vram.shape:
            raise ValueError("a prior is [layers, experts]")
        self.stats = np.zeros(len(STATS), np.int64)
        self.rest = [np.zeros((layers*MAX_MOVES, 6), np.int32), np.zeros(layers, np.int32),
                     np.zeros(experts, np.int32), np.zeros(experts, np.uint8),
                     np.zeros(experts, np.uint8)]
        moves, count, slots, busy, used = (a.ctypes.data for a in self.rest)
        self.c = Follow(layers=layers, experts=experts, colds=colds, vram=self.vram.ctypes.data, ram=self.ram.ctypes.data,
                        rate=self.rate.ctypes.data, stats=self.stats.ctypes.data, moves=moves, count=count, slots=slots,
                        busy=busy, used=used, **{**BEST, **knobs})

    def double(self, spares):
        """Name the first doubles, the least used hot experts of each layer: [(layer, expert, spare row)]."""
        out = []
        for L in range(len(self.vram)):
            hot = np.flatnonzero(self.vram[L] >= 0)
            for i, e in enumerate(hot[np.argsort(self.rate[L, hot], kind="stable")][:spares]):
                out.append((L, int(e), i))
        return out

    def learn(self, counts, prior_tokens=64):
        """Counts [layers, experts] of a prompt that did not go through the Moe."""
        counts = np.asarray(counts, float)
        if counts.shape != self.rate.shape or not (counts >= 0).all():
            raise ValueError("counts are [layers, experts]")
        tokens = counts.sum(1, keepdims=True)/TOP
        self.rate[:] = (counts + prior_tokens*self.rate)/(tokens + prior_tokens)


class Follower:
    """The hot set of one Moe, which opens and closes it. spares: rows of RAM a layer beyond those of the
    layout, 14.4 MB each. prior: uses per token [layers, experts] before the first one.
    For a holder use attach(path, writer=True), omit path and use its memfd.
    path: a directory for the tables and the spare rows (in /dev/shm), for recover() by the next engine.

    replan(counts) between steps, after a prompt that did not go through the Moe, and still() are the only other calls.
    While it runs, layout.rank and layout.slot are those of the start. close() of the Moe brings every
    expert back to the rows of the layout and sets them to where it then is."""

    def __init__(self, layout, *, spares=None, prior=None, path=None, **knobs):
        m = layout.meta
        self.layout, self.H, self.path = layout, m["H"], path and Path(path)
        if hasattr(layout, "holder_path"):
            if not hasattr(layout, "_follow_table") or path is not None:
                raise ValueError("holder Follower needs attach(path, writer=True) and no path")
            if spares is not None and spares != layout._follow_spare.shape[1]:
                raise ValueError("use the holder's spare count")
            spares = layout._follow_spare.shape[1]
        elif spares is None:
            spares = 6
        if not 0 < self.H < m["experts"] or not 0 < spares <= min(self.H, MAX_MOVES - 2):
            raise ValueError("the hot set needs hot, cold and spare rows")
        self.spares, self.knobs = spares, knobs
        self.prior = prior_of(layout.rank) if prior is None else prior
        self.state = self.moe = None

    def open(self, moe):
        """By the Moe, before its worker starts."""
        m, layout = self.layout.meta, self.layout
        layers, experts, size, colds = m["layers"], m["experts"], m["expert_bytes"], m["experts"] - self.H
        # Synthetic weights in one pool: an expert has one row, the same on both sides, and copies change nothing.
        self.alias = None
        if hasattr(layout, "content") and not layout.full:
            self.alias = np.array([[layout.content(L, e) for e in range(experts)] for L in range(layers)], np.int32)
            at = np.array([[layout.place[L][e] for e in range(experts)] for L in range(layers)])
            table = np.where(at < self.H, at, ~(at - self.H))
        else:
            table = table_of(layout)
        ranks_of(table, self.H)                 # every row has one owner
        if self.path:
            self.path.mkdir(exist_ok=True)
            if (self.path/"slots.npy").exists() and not (_plain(np.load(self.path/"slots.npy")) == table).all():
                raise ValueError("the rows are as an earlier engine left them: recover(layout, path) first")
        if hasattr(layout, "_follow_spare"):
            self.spare = layout._follow_spare
        elif self.alias is None:
            self.spare = _spare(self.path, (layers, self.spares, size), "w+")
        else:
            self.spare = None
        self.moe = moe
        self.state = s = State(np.where(table >= 0, table, -1), np.where(table < 0, ~table, -1), colds, self.prior,
                               self.path and self.path/"slots.npy", shared=getattr(layout, "_follow_table", None), **self.knobs)
        self.words = torch.zeros(32, dtype=torch.int32, pin_memory=moe.cuda)
        at = lambda rows: (ct.c_void_p*layers)(*[a.data_ptr() for a in rows])
        self.bases = [at(layout.hot), at(layout.cold), at(self.spare if self.alias is None else layout.cold)]
        c = s.c
        c.hot, c.cold, c.spare = map(ct.addressof, self.bases)
        c.alias = None if self.alias is None else self.alias.ctypes.data
        c.done = c.mapped = self.words.data_ptr()
        return c

    def start(self, moe):
        """By the Moe, with the cold and the spare rows page-locked."""
        s = self.state
        if moe.cuda:
            self.back = torch.cuda.Stream()
            s.c.copy, s.c.stream = ct.cast(moe.driver.cuMemcpyDtoHAsync_v2, ct.c_void_p), self.back.cuda_stream
            mapped = ct.c_uint64()
            if moe.driver.cuMemHostGetDevicePointer_v2(ct.byref(mapped), ct.c_void_p(self.words.data_ptr()), 0):
                raise RuntimeError("no device address of the tickets")
            s.c.mapped = mapped.value
        first = s.double(self.spares)
        if self.alias is None:
            with torch.inference_mode():
                for L, e, i in first:
                    self.spare[L][i].copy_(self.layout.hot[L][int(s.vram[L, e])], non_blocking=True)
            if moe.cuda:
                torch.cuda.synchronize()
        for L, e, i in first:
            s.ram[L, e] = s.c.colds + i

    def _round(self, k):
        moe = self.moe
        left = moe.lib.follow_round(ct.byref(self.state.c), ct.byref(moe.over_c), k, ct.c_size_t(self.layout.meta["expert_bytes"]))
        check(min(left, 0))
        self._landed()
        return left

    def _landed(self):
        if self.moe.cuda:
            self.moe.side.synchronize()
            self.back.synchronize()

    def read(self):
        """The host has read the tokens of the pass: a late burst goes now, and no read queues behind its copies."""
        self.moe.lib.moe_burst(self.moe.team)

    def _idle(self):
        self.moe.synchronize()
        check(self.moe.lib.moe_rest(self.moe.team))

    def reset(self):
        """Restore prior membership and doubles between chats, without reopening the worker."""
        self._idle()
        s = self.state
        # EAGER swaps only on strict gains. Rank by prior then expert ID so
        # ties at either boundary cannot preserve the preceding chat's choice.
        order = np.argsort(-np.asarray(self.prior), axis=1, kind="stable")
        rank = np.argsort(order, axis=1)
        s.rate[:] = (rank.shape[1] - rank) / rank.shape[1]
        try:
            self.replan()
        finally:
            s.rate[:] = self.prior
        if not np.array_equal(s.vram >= 0, rank < self.H):
            raise RuntimeError("hot experts did not return to the prior")
        s.stats.fill(0)

    def replan(self, counts=None, k=1):
        """Move all that is worth it for steps of k tokens, at once. Takes as long as the copies."""
        self._idle()
        c = self.state.c
        if counts is not None:
            self.state.learn(counts)
        with self._set(EAGER):
            while self._round(k):
                pass
        c.free_at[:] = 0, 0

    @contextlib.contextmanager
    def _set(self, knobs):
        c = self.state.c
        old = {name: getattr(c, name) for name in knobs}
        try:
            for name, value in knobs.items():
                setattr(c, name, value)
            yield
        finally:
            for name, value in old.items():
                setattr(c, name, value)

    @contextlib.contextmanager
    def still(self):
        """Steps in here are not of the chat, as those of a calibration: the hot set learns nothing from them."""
        self._idle()
        with self._set(dict(half_life=1e30)):
            try:
                yield
            finally:
                self._idle()

    def counts(self):
        return dict(zip(STATS, self.state.stats.tolist()))

    def close(self):
        """By the Moe, after its worker has ended without an error."""
        self._landed()          # so that the round publishes every copy
        self._round(0)
        _fold(self.layout, self.state.table, None if self.alias is not None else self.spare)
        if self.path:
            (self.path/"spare.bin").unlink()
        self.state = self.moe = None


def _plain(table):
    """[2, layers, experts] as rows and ~rows; an expert in two places counts as hot."""
    return np.where(table[0] >= 0, table[0], ~table[1])


def _spare(path, shape, mode):
    if path is None:
        return mb.host_bytes(int(np.prod(shape))).reshape(shape)
    with open(path/"spare.bin", "r+b" if mode == "r+" else "w+b") as f:
        if mode != "r+":
            f.truncate(int(np.prod(shape)))
        return torch.frombuffer(mmap.mmap(f.fileno(), int(np.prod(shape))), dtype=torch.uint8).reshape(shape)


def _fold(layout, table, spare):
    with torch.inference_mode():
        _fold_all(layout, table, spare)


def _fold_all(layout, table, spare):
    """Bring every expert to one row of the layout, by copies to rows that no expert owns. Can be repeated
    after a kill. spare None: the rows are only names."""
    H, colds = layout.meta["H"], layout.meta["experts"] - layout.meta["H"]
    vram, ram = table
    for L in range(len(vram)):
        v, r = vram[L], ram[L]
        rows = lambda i: layout.cold[L][i] if i < colds else spare[L][i - colds]
        for row in sorted(set(range(H)) - set(v[v >= 0].tolist())):     # a copy was on its way there
            e = int(np.flatnonzero(v < 0)[np.argmax(r[v < 0])])         # from a spare row, if there is one
            if spare is not None:
                layout.hot[L][row].copy_(rows(int(r[e])))
            v[e] = row
        cold = np.flatnonzero(v < 0)
        free = sorted(set(range(colds)) - set(r[cold].tolist()))
        for e in cold[r[cold] >= colds]:
            row = free.pop()
            r[(v >= 0) & (r == row)] = -1       # a double that needs it no more
            if spare is not None:
                layout.cold[L][row].copy_(rows(int(r[e])))
            r[e] = row
        r[v >= 0] = -1
        _set(layout, L, ranks_of(np.where(v >= 0, v, ~r)[None], H)[0])


def recover(layout, path):
    """A layout in the order in which the last Follower with this path left it, however that ended.
    False if there was none."""
    path = Path(path)
    try:
        table = np.lib.format.open_memmap(path/"slots.npy", "r+")
    except FileNotFoundError:
        return False
    m = layout.meta
    H, colds = m["H"], m["experts"] - m["H"]
    if table.shape != (2, m["layers"], m["experts"]) or table.dtype != np.int32:
        raise ValueError("the tables are of other weights")
    more = path/"spare.bin"
    spares, rest = divmod(more.stat().st_size if more.exists() else 0, m["layers"]*m["expert_bytes"])
    if rest:
        raise ValueError("invalid spare file length")
    recover_shared(layout, table, _spare(path, (m["layers"], spares, m["expert_bytes"]), "r+") if spares else None)
    table.flush()
    more.unlink(missing_ok=True)
    return True


def recover_shared(layout, table, spare):
    """Validate both sides before touching any row. Repeating a partial fold is safe."""
    m = layout.meta
    H, colds = m["H"], m["experts"] - m["H"]
    spares = 0 if spare is None else spare.shape[1]
    owned = lambda a, most: ((a >= -1) & (a < most)).all() and all(len(set(t[t >= 0])) == (t >= 0).sum() for t in a)
    if not owned(table[0], H) or not owned(table[1], colds + spares) or (table.max(0) < 0).any():
        raise ValueError("no whole slot tables: load the weights again")
    _fold(layout, table, spare if spare is not None else [[]]*m["layers"])


# ---- without weights ----

def drifting(p, steps, k, seed=1, chat=1.5, drift=.02, prefill=0):
    """Made-up routing of one chat: the shares p [layers, experts] times a factor for this chat that wanders.
    Returns the trace and the counts of a prefill. It tests the code and says nothing about real chats."""
    rng = np.random.default_rng(seed)
    base = np.log(np.maximum(p, 1e-9))
    mood = rng.normal(size=p.shape)*chat

    def draw(count):
        noise = rng.gumbel(size=(count, *p.shape)) + base + mood
        return np.argpartition(-noise, TOP, 2)[:, :, :TOP]

    counts = np.zeros(p.shape, np.int64)
    for i in range(0, prefill, 32):
        ids = draw(min(32, prefill - i))
        for L in range(len(p)):
            counts[L] += np.bincount(ids[:, L].reshape(-1), minlength=p.shape[1])
    trace = np.empty((steps, len(p), k, TOP), np.int16)
    for s in range(steps):
        trace[s] = draw(k).transpose(1, 0, 2)
        mood = mood*(1 - drift**2)**.5 + rng.normal(size=p.shape)*chat*drift
    return trace, counts


def check_trace(trace, experts):
    if (trace.ndim != 4 or trace.shape[3] != TOP or trace.dtype.kind not in "iu"
            or trace.min(initial=0) < -1 or trace.max(initial=0) >= experts):
        raise ValueError(f"a trace is [steps, layers, K, {TOP}] of expert numbers, not {trace.dtype} {trace.shape}")


def replay(lib, trace, rank, H, prior, counts=None, *, spares=6, follow=True, overflow=5, cold_ms=.103, copy_ms=.255,
           extra_ms=.06, layer_ms=.2, rest_ms=4., **knobs):
    """The decisions of the worker over a trace, by its own code (lib: that of a mode_b_bench.Cold), on a clock
    of the measured times. layer_ms: what a layer takes at least, for the copies on the side; rest_ms: between two steps.
    Returns the hot share of the uses, a step's ms of cold experts and overflow, that part of it which a layer waits for,
    and copies."""
    rank, trace = np.asarray(rank), np.asarray(trace)
    check_trace(trace, rank.shape[1])
    trace = np.ascontiguousarray(trace, np.int16)
    steps, layers, k, _ = trace.shape
    if layers != len(rank) or trace.min(initial=0) < 0 or not 1 <= k <= 9:
        raise ValueError("the trace has other layers, padding or too many tokens a step")
    at = np.argsort(rank, 1)
    if not follow:
        knobs.update(fetch=0, back=0, burst=0)
    s = State(np.where(at < H, at, -1).astype(np.int32), np.where(at < H, -1, at - H).astype(np.int32),
              rank.shape[1] - H, prior, **knobs)
    if counts is not None:
        s.learn(counts)
        if follow:      # as Follower.replan does
            for L in range(layers):
                best = np.argsort(-s.rate[L], kind="stable")
                s.vram[L], s.ram[L] = -1, -1
                s.vram[L, best[:H]], s.ram[L, best[H:]] = np.arange(H), np.arange(len(best) - H)
    if follow:
        for L, e, i in s.double(spares):
            s.ram[L, e] = s.c.colds + i
    ns = lambda ms: int(ms*1e6)
    over, alone, ms = Over(copy_ns=ns(copy_ms), extra_ns=ns(extra_ms)), ct.c_double(), 0.
    lib.follow_replay.restype = ct.c_double
    if follow:
        args = trace.ctypes.data_as(ct.c_void_p), steps, k, overflow if k > 1 else 0
        ns_all = lib.follow_replay(ct.byref(s.c), ct.byref(over), *args, ct.c_double(cold_ms*1e6), ct.c_int64(ns(layer_ms)),
                                   ct.c_int64(ns(rest_ms)), ct.byref(alone))
        if ns_all < 0:
            raise RuntimeError("the replay failed")
        waits = ns_all/1e6 - steps*(layers*layer_ms + rest_ms)
        ms, (uses, hot, cold, sent, fetched, written) = alone.value/1e6, s.stats.tolist()
    else:
        uses, hot, cold, sent, fetched, written = trace.size, 0, 0, 0, 0, 0
        waits = 0.
        for step in trace:
            for L, ids in enumerate(step):
                hot += int((s.vram[L, ids] >= 0).sum())
                one, g = split(int((s.vram[L, np.unique(ids)] < 0).sum()), overflow if k > 1 else 0, cold_ms, copy_ms, extra_ms)
                ms, waits, sent, cold = ms + one, waits + max(one - layer_ms, 0), sent + g, cold + int((s.vram[L, np.unique(ids)] < 0).sum()) - g
    return dict(hot=hot/uses, ms=ms/steps, waits=waits/steps, cold=cold/steps, sent=sent/steps, fetched=fetched/steps, written=written/steps)


def split(n, most, cold_ms=.103, copy_ms=.255, extra_ms=.06):
    """ms of n cold experts, of which the best number goes over PCIe, and that number."""
    return min((max(g*copy_ms + extra_ms if g else 0, (n - g)*cold_ms), g) for g in range(min(n, most) + 1))


def bound(trace, H, overflow=5, **times):
    """The same with all of the future known and copies for nothing: an expert comes when a step needs it, and
    the H of each layer that are needed next stay. A bound for any hot set that only takes what was used."""
    trace = np.asarray(trace, np.int64)
    steps, layers, k, _ = trace.shape
    experts, at = max(int(trace.max(initial=0)) + 1, H), np.arange(layers)[:, None]
    used = np.zeros((steps, layers, experts), bool)
    used[np.arange(steps)[:, None, None], at, trace.reshape(steps, layers, -1)] = True
    after = np.full((steps + 1, layers, experts), 10**6)
    for t in range(steps - 1, -1, -1):
        after[t] = np.where(used[t], t, after[t + 1])
    best = lambda key: np.argsort(key, 1, kind="stable")[:, :H]
    hot = np.zeros((layers, experts), bool)
    np.put_along_axis(hot, best(after[0]), True, 1)
    ms = share = 0
    for t in range(steps):
        ms += sum(split(int(n), overflow if k > 1 else 0, **times)[0] for n in (used[t] & ~hot).sum(1))
        share += hot[at, trace[t].reshape(layers, -1)].mean()
        keep = best(np.where(hot | used[t], after[t + 1], 10**7))
        hot[:] = False
        np.put_along_axis(hot, keep, True, 1)
    return dict(hot=share/steps, ms=ms/steps)


def tokens_of(path):
    """A trace as [tokens, layers, 6]."""
    a = np.load(path)
    return a if a.ndim == 3 else a.transpose(0, 2, 1, 3).reshape(-1, a.shape[1], a.shape[3])


def steps_of(tokens, k):
    n = len(tokens)//k
    return tokens[:n*k].reshape(n, k, *tokens.shape[1:]).transpose(0, 2, 1, 3)


def live(paths, H, ks, spares, most_steps, knobs, distinct=320, full_layers=0):
    """The expert half of whole steps (launches, waits, sums, copies on the side) with the routing of the traces,
    on made-up weights of production size: a pool of `distinct` experts, or full_layers layers of their own bytes."""
    torch.set_num_threads(1)
    rank, counts = mb.load_rank()
    prior, layers = prior_of(rank, counts), full_layers or len(rank)
    cold, fast = mb.Cold(), FastKernels("cuda")
    layout = mb.Synthetic(cold, rank[:layers], H, layers=layers, device="cuda", distinct=distinct, full=bool(full_layers),
                          dense_layers=1)
    try:
        for path in paths:
            for k in ks:
                trace = steps_of(tokens_of(path), k)[:most_steps, :layers]
                ids = torch.from_numpy(trace.astype(np.int64)).cuda()
                g = torch.Generator().manual_seed(k)
                x = torch.randn(layers, k, 5120, generator=g).bfloat16().cuda()
                w = torch.rand(layers, k, TOP, generator=g).cuda()
                row = dict(trace=Path(path).stem, H=H, K=k, steps=len(ids), layers=layers, weights="synthetic")
                sums = []
                for name in ("fixed", "follow"):
                    if not full_layers:     # each starts from the measured rank; own bytes stay where they are
                        for L in range(layers):
                            _set(layout, L, list(rank[L]))
                    f = Follower(layout, spares=spares, prior=prior[:layers], **knobs) if name == "follow" else None
                    with Moe(layout, cold, fast=fast, fast_shared=True, follow=f) as moe:
                        if moe.fallback:
                            raise RuntimeError(moe.fallback)
                        total, took = torch.zeros(layers, k, 5120, dtype=torch.int32, device="cuda"), []
                        for warm in (True, False):
                            for step in ids[:1] if warm else ids:
                                start = time.perf_counter()
                                out = []
                                for L in range(layers):
                                    moe.begin(L, x[L], step[L], w[L])
                                    out.append(moe.end())
                                total = total*31 + torch.stack(out).view(torch.int32)   # every bit of every step
                                moe.synchronize()
                                if f:
                                    f.read()
                                took.append((time.perf_counter() - start)*1000)
                        took = took[1:]
                        row[name] = dict(mean=round(statistics.mean(took), 2), median=round(statistics.median(took), 2),
                                         worst=round(max(took), 2))
                        if f:
                            f._idle()
                            n = f.counts()
                            row[name].update(hot=round(n["hot_uses"]/n["uses"], 3),
                                             **{a: round(n[a]/(len(ids) + 1), 1) for a in ("cold", "sent", "fetched", "written")})
                        torch.cuda.synchronize()
                        sums.append(total.cpu())
                if not torch.equal(*sums):
                    raise RuntimeError(f"following changed a bit: {row}")
                row["equal_bits"] = True
                if full_layers:     # and every row is whole
                    want = mb.host_bytes(layout.meta["expert_bytes"])
                    for L in range(layers):
                        for e in range(layout.meta["experts"]):
                            side, at = layout.slot(L, e)
                            cold.fill(want.data_ptr(), [layout.content(L, e)], 5120, 2304)
                            if not torch.equal(getattr(layout, side)[L][at].cpu(), want):
                                raise RuntimeError(f"broken expert {L, e}")
                    row["whole_rows"] = True
                print(json.dumps(row), flush=True)
    finally:
        cold.release()


def main():
    parser = argparse.ArgumentParser(description="Replay routing traces with a fixed hot set, one that follows, and the bound.")
    parser.add_argument("--trace", type=Path, nargs="+", help="recorded .npy; without it made-up drifting routing")
    parser.add_argument("--prefill", type=Path, help="counts of the prompt, .npy, for a prompt outside of the Moe")
    parser.add_argument("--H", type=int, default=128)
    parser.add_argument("--K", type=lambda t: list(map(int, t.split(","))), default=[1, 2, 4, 6, 9])
    parser.add_argument("--spares", type=int, default=6)
    parser.add_argument("--live", action="store_true", help="measure on the GPU with synthetic weights")
    parser.add_argument("--full-layers", type=int, default=0, help="live: so many layers, every expert with its own bytes")
    parser.add_argument("--steps", type=int, default=120, help="live: most steps")
    for name, value in BEST.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args()
    knobs = {name: getattr(args, name) for name in BEST}
    if args.live:
        return live(args.trace, args.H, args.K, args.spares, args.steps, knobs, full_layers=args.full_layers)
    rank, counts = mb.load_rank()
    prior, lib = prior_of(rank, counts), mb.Cold(1).lib
    seen = np.load(args.prefill) if args.prefill else None
    for path in args.trace or [None]:
        if path is None:
            tokens = drifting(mb.inclusion(rank, counts, "heldout"), 720, 1)[0][:, :, 0]
        else:
            tokens = tokens_of(path)
        for k in args.K:
            trace = steps_of(tokens, k)
            row = dict(trace=path.stem if path else "made up", H=args.H, K=k, steps=len(trace))
            row["fixed"] = replay(lib, trace, rank, args.H, prior, follow=False)
            row["follow"] = replay(lib, trace, rank, args.H, prior, seen, spares=args.spares, **knobs)
            row["bound"] = bound(trace, args.H)
            print(json.dumps(row, default=float), flush=True)


if __name__ == "__main__":
    main()
