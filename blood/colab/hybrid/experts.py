"""Mode B routed + shared experts. One Moe per Cold, used on one compute stream.

On CUDA, begin/end enqueue work. Call synchronize at the step boundary
before a blocking host read: the worker may still need the driver to submit
its copies. This also surfaces native errors (checked on slot reuse and close).

A layer on the compute stream, with the words of host memory it waits for:

    give: x, ids, weights -> host | shared | [planned] hot | [copied] overflow | [cold done] finish

The cold team plans, sends some cold experts over PCIe on a stream of its own
and computes the rest. Which side computes an expert never changes a bit.
"""
import argparse
import copy
import ctypes as ct
import hashlib
import importlib.util
import json
import statistics
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import torch

from blood.colab import mode_b_bench as mb

KMAX = 9
PAIRS = KMAX * mb.TOP
PLAN = 11 * PAIRS + 4                           # see route() in cold_expert.c
INPUT, PLANNED, DONE, COPIED = 0, 16, 32, 48    # words of a slot's flags, each on its own cache line
P = ct.c_void_p
_quarantine = []


class Job(ct.Structure):
    _fields_ = ([(s, P) for s in "ids weights x slots base plan out flags".split()] +
                [(s, ct.c_int) for s in "k experts n ff unique uses error over sent layer".split()] +
                [(s, ct.c_int64) for s in "submitted waiting ready start finish".split()] +
                [("mapped", ct.c_uint64), ("next", P)])


class Over(ct.Structure):
    _fields_ = ([(s, P) for s in "attach copy write context stream".split()] +
                [("slots", ct.c_uint64), ("copy_ns", ct.c_int64), ("extra_ns", ct.c_int64)])


class MoeOp(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int),
        ("gx", ct.c_uint), ("gy", ct.c_uint), ("gz", ct.c_uint),
        ("bx", ct.c_uint), ("by", ct.c_uint), ("bz", ct.c_uint),
        ("fn", P), ("params", P),
        ("addr", ct.c_uint64), ("val", ct.c_uint32), ("flags", ct.c_uint),
    ]


def check(code):
    if code == -7:
        raise TimeoutError("cold expert worker or input copy timed out")
    if code == -8:
        raise IndexError("routed expert id out of range")
    if code == -9:
        raise RuntimeError("CUDA driver error in the cold worker")
    mb.Cold.check(code)


# give: the inputs of a layer to host memory, x to a fixed place, and as float for the hot kernel.
# take: the plan. A copy command would queue behind the overflow's, which use the same engine.
# finish: the sum in route order. Cold vectors are read where the team wrote them.
MORE = r"""
ENTRY give(int count, const u32 *x, const u64 *ids, const u32 *w, int uses, u32 *hx, u64 *hids, u32 *hw, u32 *same,
           float *wide) {
    u64 i = INDEX; if (i >= (u64)count) return;
#ifdef HOST
    for (int j = 0; j < 4; j++) {
        u64 k = 4*i + j;
        u32 v = x[k];
        hx[k] = v;
        same[k] = v;
        if (wide) { wide[2*k] = float_of(v << 16); wide[2*k + 1] = float_of(v & 0xffff0000u); }
    }
#else
    uint4 v = ((const uint4 *)x)[i];
    ((uint4 *)hx)[i] = v;
    ((uint4 *)same)[i] = v;
    if (wide) {
        float4 a = make_float4(float_of(v.x << 16), float_of(v.x & 0xffff0000u),
                               float_of(v.y << 16), float_of(v.y & 0xffff0000u));
        float4 b = make_float4(float_of(v.z << 16), float_of(v.z & 0xffff0000u),
                               float_of(v.w << 16), float_of(v.w & 0xffff0000u));
        ((float4 *)wide)[2*i] = a;
        ((float4 *)wide)[2*i + 1] = b;
    }
#endif
    for (u64 u = i; u < (u64)uses; u += (u64)count) { hids[u] = ids[u]; hw[u] = w[u]; }
}
ENTRY take(int count, int total, const int *from, int *to) {
    u64 i = INDEX; if (i >= (u64)count) return;
    u64 base = 4*i;
#ifndef HOST
    if (base + 3 < (u64)total) { ((uint4 *)to)[i] = ((const uint4 *)from)[i]; return; }
#endif
    for (int j = 0; j < 4 && base + j < (u64)total; j++) to[base + j] = from[base + j];
}
ENTRY finish(int count, const float *z, const float *host, int most, const int *order, int top, const float *shared,
             int n, float *out, int *bad) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int n4 = n >> 2;
    int token = (int)(i / (u64)n4), c4 = (int)(i - (u64)token * (u64)n4);
#ifdef HOST
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int j = 0; j < top; j++) {
        int at = order[token*top + j];
        const float *src = at >= most && at < 2*most ? host + (u64)(at - most)*n : z + (u64)(at < most ? at : at - most)*n;
        t0 += src[4*c4 + 0]; t1 += src[4*c4 + 1]; t2 += src[4*c4 + 2]; t3 += src[4*c4 + 3];
    }
    u64 o = 4*i;
    out[o+0] = t0 + shared[o+0]; out[o+1] = t1 + shared[o+1];
    out[o+2] = t2 + shared[o+2]; out[o+3] = t3 + shared[o+3];
    for (int j = 0; j < 4; j++) if ((bits_of(out[o+j]) & 0x7f800000u) == 0x7f800000u) *bad = 1;
#else
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int j = 0; j < top; j++) {
        int at = order[token*top + j];
        const float4 *src = (const float4 *)(at >= most && at < 2*most
            ? host + (u64)(at - most)*n
            : z + (u64)(at < most ? at : at - most)*n);
        float4 v = src[c4];
        tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
    }
    float4 sh = ((const float4 *)shared)[i];
    float4 o = make_float4(tot.x + sh.x, tot.y + sh.y, tot.z + sh.z, tot.w + sh.w);
    ((float4 *)out)[i] = o;
    u32 nf = ((bits_of(o.x) & 0x7f800000u) == 0x7f800000u) |
             ((bits_of(o.y) & 0x7f800000u) == 0x7f800000u) |
             ((bits_of(o.z) & 0x7f800000u) == 0x7f800000u) |
             ((bits_of(o.w) & 0x7f800000u) == 0x7f800000u);
    if (nf) *bad = 1;
#endif
}
"""


@lru_cache(None)
def kernel():
    # Both compilers read the module global KERNEL. Keep a private copy so
    # concurrent benchmark users always see their original, unmasked source.
    spec = importlib.util.spec_from_file_location("_hybrid_r3", mb.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Launch a fixed upper bound without a device-to-host count round trip.
    # Inactive gate rows quantize to zero. Down never touches an invalid row.
    for marker, guard in [
        ("const u8 *e = hot +", "if (plan[use] < 0) { hid[i] = 0.0f; return; }"),
        ("out[i] = row_dot(hot +", "if (plan[use] < 0) return;"),
    ]:
        if mod.KERNEL.count(marker) != 1:
            raise RuntimeError("unexpected r3 kernel source")
        mod.KERNEL = mod.KERNEL.replace(marker, guard + "\n    " + marker)
    mod.KERNEL += MORE
    mod.ENTRIES += ("give", "take", "finish")
    return mod


class Launches:
    """Kernel launches with their arguments laid out once. The driver reads the
    arguments during the call, so a caller may change their values between calls."""

    def __init__(self, launch):
        self.launch, self.made = launch, None

    def __call__(self, name, count, *args):
        """In place of a launcher: remembers the launch."""
        self.made.append(self.prepare(name, count, *args))

    def record(self, fn, *args):
        self.made = []
        fn(*args)
        made, self.made = self.made, None
        return made

    def prepare(self, name, count, *args):
        if isinstance(self.launch, kernel().HostLaunch):
            return lambda stream: self.launch(name, count, *args)
        return self.grid(self.launch, name, ((count + 255) // 256, 1, 1), (256, 1, 1), ct.c_int(count), *args)

    @staticmethod
    def grid(launch, name, grid, block, *args):
        params = (P * len(args))(*[ct.addressof(a) for a in args])
        sizes = [ct.c_uint(v) for v in (*grid, *block, 0)]
        call, entry = launch.driver.cuLaunchKernel, launch.entry[name]

        def run(stream, keep=args):
            code = call(entry, *sizes, stream, params, None)
            if code:
                raise RuntimeError(f"CUDA driver error {code}")
        run._c_meta = (entry, int(grid[0]), int(grid[1]), int(grid[2]), int(block[0]), int(block[1]), int(block[2]),
                       ct.addressof(params), args, params)
        return run


class FastHot:
    """The r3 kernels of fast.py, with the bits of those here, as prepared launches."""

    def __init__(self, fast, n, ff, device, pair4=False):
        from blood.colab.hybrid.fast import HotKernelFast
        self.real, self.made = fast.launch, None
        self.fk = copy.copy(fast)
        self.fk.launch = self
        self.hidden = torch.empty((KMAX, ff), dtype=torch.bfloat16, device=device)
        self.kernel = HotKernelFast(n, ff, PAIRS, str(device), self.fk)
        if pair4:
            # Shared finishes before routed on this stream. Reuse q/unit and
            # hq/hu. Prepared launches only store addresses, so own the rest here.
            self.qsum = torch.empty((KMAX, n // 32), dtype=torch.int32, device=device)
            self.hsum = torch.empty((KMAX, ff // 32), dtype=torch.int32, device=device)
            self.hid_f32 = torch.empty((KMAX, ff), dtype=torch.float32, device=device)

    def launch(self, name, grid, block, *args, stream=None):
        if hasattr(self.real, "driver"):
            self.made.append(Launches.grid(self.real, name, grid, block, *args))
        else:
            self.made.append(lambda stream: self.real.launch(name, grid, block, *args))

    def shared(self, weights, x, out):
        from blood.colab.hybrid.fast import QuantMatrix
        self.made = []
        k = len(x)
        if isinstance(weights[0], QuantMatrix):
            r = self.kernel
            self.fk.quantize_vec(x, r.q[:k], r.unit[:k], self.qsum[:k])
            self.fk.shared_expert(*weights, x, out, self.hidden[:k],
                                  qx=r.q, qunit=r.unit, qsum=self.qsum,
                                  hq=r.hq, hu=r.hu, hsum=self.hsum, hid_f32=self.hid_f32)
        else:
            bf16 = [QuantMatrix(fmt="bf16", rows=w.shape[0], cols=w.shape[1], bf16=w) for w in weights]
            self.fk.shared_expert(*bf16, x, out, self.hidden[:k])
        made, self.made = self.made, None
        return made

    def record(self, rows, uses, count, plan, x, out, g_start=None, g_cnt=None):
        """x is None if it is the one of the launches before."""
        self.made, kernel = [], self.kernel
        if x is not None:
            self.fk.quantize_vec(x, kernel.q[:len(x)], kernel.unit[:len(x)])
        kernel.run_quantized(rows, uses, count, plan, kernel.q, kernel.unit, out, g_start=g_start, g_cnt=g_cnt)
        made, self.made = self.made, None
        return made


class Slot:
    def __init__(self, pinned, driver, n, ff, experts):
        self.x = pinned((KMAX, n), torch.bfloat16)
        self.ids = pinned((KMAX, mb.TOP), torch.int64)
        self.w = pinned((KMAX, mb.TOP), torch.float32)
        self.plan = pinned((PLAN,), torch.int32)
        self.out = pinned((PAIRS, n), torch.float32)
        self.flags = pinned((80,), torch.int32).zero_()
        self.host = self.flags.data_ptr()
        self.bad = ct.c_int.from_address(self.host + 64 * 4)
        # The aliases under which a kernel reaches them.
        self.at = {}
        for name in ("x", "ids", "w", "plan", "out", "flags"):
            at = ct.c_uint64(getattr(self, name).data_ptr())
            if driver:
                mb.GpuLaunch.check(driver.cuMemHostGetDevicePointer_v2(ct.byref(at), P(at.value), 0))
            self.at[name] = at.value
        self.job = Job(self.ids.data_ptr(), self.w.data_ptr(), self.x.data_ptr(), None, None,
                       self.plan.data_ptr(), self.out.data_ptr(), self.flags.data_ptr(), 0, experts, n, ff)
        self.job.mapped = self.at["flags"]
        self.words = {line: ct.c_uint64(self.at["flags"] + line * 4) for line in (INPUT, PLANNED, DONE, COPIED)}
        self.event = torch.cuda.Event() if driver else None
        self.busy, self.waits = False, []


class Signals:
    """Probe the actual mapped allocation and both operations on a satisfied word.

    cuStreamWriteValue32 with flags=0 fences earlier writes of the stream, those
    of kernels to host memory too. Wait EQ uses the device alias, never a host pointer.
    https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html
    """
    def __init__(self, driver, slot, stream):
        self.wait = getattr(driver, "cuStreamWaitValue32_v2", None) or driver.cuStreamWaitValue32
        self.write = getattr(driver, "cuStreamWriteValue32_v2", None) or driver.cuStreamWriteValue32
        s = P(stream.cuda_stream)
        mb.GpuLaunch.check(self.write(s, slot.words[INPUT], 0, 0))
        mb.GpuLaunch.check(self.wait(s, slot.words[INPUT], 0, 1))
        stream.synchronize()


class Pins:
    """Page-locks host tensors in place, about 25 ms a GB."""

    def __init__(self, driver, tensors):
        self.driver, self.mine = driver, []
        for at, size in sorted({(t.data_ptr(), t.numel()) for t in tensors if t.numel()}):
            code = driver.cuMemHostRegister_v2(P(at), ct.c_size_t(size), 0)
            if code == 712:     # someone in this process did it before
                continue
            if code:
                self.close()
                raise RuntimeError(f"CUDA driver error {code} from cuMemHostRegister")
            self.mine.append(at)

    def close(self):
        for at in self.mine:
            self.driver.cuMemHostUnregister(P(at))
        self.mine = []


class Moe:
    """overflow: the most cold experts of a layer that go to the device over PCIe (0: none), for steps of
    at least overflow_from tokens. It needs stream_ops, and page-locks the cold experts in place.
    copy_ns: the time of one over PCIe, measured if None; 0 sends as many as it may.
    fast: a fast.FastKernels, whose r3 kernels then compute the hot experts and the overflow.
    fast_shared: its kernels for the shared expert too, which round differently from torch.
    ahead: layers launched before the first of them is done. More than 2 won no time. Keep all commands of
    that many layers, the engine's own too, below the about 1024 that a stream takes: in a full stream
    cuStreamWaitValue32 spins with a driver lock that the worker's cuMemcpyHtoDAsync needs, and neither
    goes on until the timeout. Seen with 40 layers of launches, and with 8 of model.py at K=9.
    follow: a hotset.Follower of this layout, whose hot set then follows the routing. An overflowing expert
    goes to a row of the hot set and stays. It needs the overflow's stream: without it, follow is None and fallback says why."""

    def __init__(self, layout, cold, *, timeout=10., stream_ops=True, trace=False, overflow=5, overflow_from=2,
                 copy_ns=None, fast=None, fast_shared=False, ahead=2, follow=None):
        m = layout.meta
        self.layout, self.cold = layout, cold
        self.team = self.pins = None
        self.n, self.ff = n, ff = m["n"], m["ff"]
        self.device = device = layout.hot[0].device
        self.cuda = device.type == "cuda"
        if (n <= 0 or ff <= 0 or n % 32 or ff % 32 or m["format"] != "r3"
                or m["expert_bytes"] != mb.expert_size(n, ff)):
            raise ValueError("invalid r3 dimensions")
        if fast_shared and fast is None:
            raise ValueError("fast_shared needs fast")
        if ahead < 1:
            raise ValueError("ahead is at least 1")
        if not 0 <= overflow <= 16:
            raise ValueError("overflow is 0 to 16 experts a layer")
        self.tables, self.shared = [], []
        pair4 = False
        for layer in range(m["layers"]):
            for side in ("hot", "cold"):
                a = getattr(layout, side)[layer]
                if (a.dtype != torch.uint8 or a.ndim != 2 or a.size(1) != m["expert_bytes"]
                        or not a.is_contiguous() or a.device != (device if side == "hot" else torch.device("cpu"))):
                    raise ValueError("invalid packed expert storage")
            rows = []
            for e in range(m["experts"]):
                side, row = layout.slot(layer, e)
                if side not in ("hot", "cold") or not 0 <= row < len(getattr(layout, side)[layer]):
                    raise ValueError("invalid expert slot")
                rows.append(row if side == "hot" else ~row)
            self.tables.append((ct.c_int * len(rows))(*rows))
            matrices = []
            shared_kind = None
            for name, cols in (("gate", n), ("up", n), ("down", ff)):
                kind, shape, a = layout.dense[f"blk.{layer}.ffn_{name}_shexp.weight"]
                if shared_kind is not None and kind != shared_kind:
                    raise ValueError("mixed shared expert formats in one layer")
                shared_kind = kind
                if kind == "PAIR4":
                    from blood.colab.hybrid.fast import QuantMatrix
                    if fast is None or not fast_shared:
                        raise ValueError("PAIR4 shared experts require fast=FastKernels(...) and fast_shared=True")
                    rows_out = n * ff // cols
                    if (not isinstance(a, QuantMatrix) or a.fmt != "pair4" or a.groups != 1
                            or (a.cols, a.rows) != (cols, rows_out) or tuple(shape) != (cols, rows_out)
                            or any(not isinstance(t, torch.Tensor) or t.device != device or t.dtype != torch.uint8
                                   or not t.is_contiguous() or t.shape != dims
                                   for t, dims in ((a.codes, (rows_out, cols // 32, 16)),
                                                   (a.scales, (rows_out, cols // 32))))):
                        raise ValueError("invalid PAIR4 shared expert")
                    pair4 = True
                    matrices.append(a)
                    continue
                if kind != "BF16" or a.device != device or a.numel() != n * ff:
                    raise ValueError("invalid shared expert")
                matrices.append(a.view(torch.bfloat16).reshape(-1, cols))
            self.shared.append(matrices)

        mod = kernel()
        launch = mod.GpuLaunch() if self.cuda else mod.HostLaunch()
        self.driver = launch.driver if self.cuda else None
        self.launches = Launches(launch)
        new = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=device)
        self.hot = mb.HotKernel(n, ff, PAIRS, device, self.launches)
        self.fast = FastHot(fast, n, ff, device, pair4) if fast is not None else None
        self.fast_shared = fast_shared
        self.plan = new(PLAN, dtype=torch.int32)
        self.z = new(2 * PAIRS, n)      # hot uses, then those of the overflow
        self.wide, self.same = new(KMAX, n), new(KMAX, n, dtype=torch.bfloat16)
        self.share = new(KMAX, n)
        self.main = torch.cuda.current_stream() if self.cuda else None
        self.stream = P(self.main.cuda_stream) if self.cuda else None

        def pinned(shape, kind):
            if self.cuda:
                return torch.empty(shape, dtype=kind, pin_memory=True)
            return torch.empty(shape, dtype=kind)

        self.slots = deque(Slot(pinned, self.driver, n, ff, m["experts"]) for _ in range(ahead if self.cuda else 1))
        self.signals = None
        self.fallback = None
        if self.cuda and stream_ops:
            try:
                self.signals = Signals(self.driver, self.slots[0], self.main)
            except (AttributeError, RuntimeError) as exc:
                self.fallback = str(exc)
        self.trace, self.stats, self.sent = trace, [], []
        self.active = None
        self.ready = {}
        self._c_begin_ops = {}
        self._c_end_ops = {}
        self.over_from, self.pinned = overflow_from, False
        self.over = overflow if any(len(a) for a in layout.cold) else 0
        if self.cuda and not self.signals:
            self.over = 0
        self.copy_ns = copy_ns
        self.follow, following = follow, None
        if follow is not None and not overflow:
            raise ValueError("follow needs overflow")
        if self.over and follow is not None:
            following = follow.open(self)
        self.over_c = over = self._open_overflow() if self.over else None
        if over is None and follow is not None:
            follow.state = self.follow = following = None
        if self.follow:
            follow.start(self)
        i = ct.c_int
        self.give_args = [P() for _ in range(7)]
        x, ids, w, hx, hids, hw, _ = self.give_args
        self.finish_args = [P() for _ in range(4)]
        host, shared, out, bad = self.finish_args
        wide_ptr = P(0) if (self.fast is not None and pair4 and self.fast_shared) else P(self.wide.data_ptr())
        self.give = [self.launches.prepare("give", k * (n // 8), x, ids, w, i(k * mb.TOP), hx, hids, hw,
                                           P(self.same.data_ptr()), wide_ptr) for k in range(1, KMAX + 1)]
        self.take_from = P()
        self.take = self.launches.prepare("take", (PLAN + 3) // 4, i(PLAN), self.take_from, P(self.plan.data_ptr()))
        self.finish = [self.launches.prepare("finish", k * (n // 4), P(self.z.data_ptr()), host, i(PAIRS),
                                             P(self.plan[3 * PAIRS:].data_ptr()), i(mb.TOP), shared, i(n), out, bad)
                       for k in range(1, KMAX + 1)]
        self.lib = cold.lib
        self.lib.moe_open.restype = P
        self.lib.moe_exec_cuda.argtypes = [P, P, P, P, P, P, ct.c_int]
        self.lib.moe_exec_cuda.restype = ct.c_int
        self._c_fns = (
            (ct.cast(self.driver.cuLaunchKernel, P), ct.cast(self.signals.write, P), ct.cast(self.signals.wait, P))
            if (self.cuda and self.signals) else None
        )
        self.team = P(self.lib.moe_open(cold.threads, (ct.c_int * cold.threads)(*cold.cpus), int(timeout * 1000),
                                        ct.byref(over) if over else None, ct.byref(following) if following else None))
        if not self.team:
            if self.pins:
                self.pins.close()
            raise RuntimeError("could not start cold worker")

    def _open_overflow(self):
        size = self.layout.meta["expert_bytes"]
        self.spare = torch.empty((self.over, size), dtype=torch.uint8, device=self.device)
        if not self.cuda:
            return Over(slots=self.spare.data_ptr(), copy_ns=self.copy_ns or 0, extra_ns=0)
        try:
            self.pins = Pins(self.driver, list(self.layout.cold) + ([] if self.follow is None or self.follow.spare is None
                                                                    else [self.follow.spare]))
        except RuntimeError as exc:
            self.fallback, self.over = str(exc), 0
            return None
        self.pinned = True
        self.side = torch.cuda.Stream()
        context, stream = P(), P(self.side.cuda_stream)
        mb.GpuLaunch.check(self.driver.cuCtxGetCurrent(ct.byref(context)))
        copy = self.driver.cuMemcpyHtoDAsync_v2
        if self.copy_ns is None:
            rows = next(a for a in self.layout.cold if len(a))
            torch.cuda.synchronize()
            for count in (1, 16):       # the first warms up
                start = time.perf_counter_ns()
                for c in range(count):
                    mb.GpuLaunch.check(copy(ct.c_uint64(self.spare[c % self.over].data_ptr()),
                                            P(rows[c % len(rows)].data_ptr()), ct.c_size_t(size), stream))
                self.side.synchronize()
            self.copy_ns = (time.perf_counter_ns() - start) // count
        at = lambda f: ct.cast(f, P)
        return Over(at(self.driver.cuCtxSetCurrent), at(copy), at(self.signals.write), context, stream,
                    self.spare.data_ptr(), self.copy_ns, (60000 if self.fast else 200000) if self.copy_ns else 0)

    def _wait(self, slot, line, stall=False):
        """The rest of the compute stream runs after this word is set. stall: worth a clock."""
        stall = stall and self.trace and self.cuda
        if stall:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
        if self.signals:
            mb.GpuLaunch.check(self.signals.wait(self.stream, slot.words[line], 1, 1))
        else:
            check(self.lib.moe_wait(self.team, ct.byref(slot.job), line))
        if stall:
            b.record()
            slot.waits.append((a, b))

    def _collect(self, slot):
        if not slot.busy:
            return
        slot.busy = False
        if self.cuda:
            slot.event.synchronize()
        j = slot.job
        check(self.lib.moe_wait(self.team, ct.byref(j), DONE))
        if slot.bad.value:
            raise RuntimeError("nonfinite expert output")
        if self.trace:
            gpu = sum(a.elapsed_time(b) for a, b in slot.waits)
            self.stats.append((j.unique, j.finish - j.start, j.ready - j.waiting, gpu))
            self.sent.append(j.sent)

    def _launches(self, L, k):
        """The launches of a layer: its shared expert (None: by torch), hot experts and overflow."""
        made = self.ready.get((L, k))
        if made is None:
            uses, n, ff, p, i = k * mb.TOP, self.n, self.ff, self.hot.p, ct.c_int
            shared = self.fast.shared(self.shared[L], self.same[:k], self.share[:k]) if self.fast_shared else None
            most = self.over if k >= self.over_from else 0
            spare = self.layout.hot[L] if self.follow else self.spare if most else None
            if self.fast:
                plan = self.plan[4 * PAIRS:]
                h_groups, o_groups = self.plan[7 * PAIRS + 2:], self.plan[7 * PAIRS + 3:]
                hg_start, hg_cnt = self.plan[7 * PAIRS + 4:], self.plan[8 * PAIRS + 4:]
                og_start, og_cnt = self.plan[9 * PAIRS + 4:], self.plan[10 * PAIRS + 4:]
                # PAIR4 already quantized the same BF16 input into kernel.q/unit.
                x = None if self.layout.dense[f"blk.{L}.ffn_gate_shexp.weight"][0] == "PAIR4" else self.wide[:k]
                hot = self.fast.record(self.layout.hot[L], uses, h_groups, self.plan, x, self.z, hg_start, hg_cnt)
                over = (self.fast.record(spare, min(uses, most), o_groups, plan, None, self.z[PAIRS:], og_start, og_cnt)
                        if most else [])
                self.ready[L, k] = shared, hot, over
                return self.ready[L, k]
            hot = self.launches.record(self.hot.run, self.layout.hot[L], range(uses), self.plan, self.wide[:k], self.z)
            over = []
            if most:
                h = self.hot    # x is quantized already
                size, plan = ct.c_uint64(mb.expert_size(n, ff)), self.plan[4 * PAIRS:]
                down = mb.r3_size(ff, n)
                over = [self.launches.prepare(*a) for a in (
                    ("gate_up", uses * ff, p(spare), size, ct.c_uint64(down + mb.r3_size(n, ff)), p(plan), i(PAIRS),
                     p(h.q), p(h.unit), i(n), i(ff), p(h.hid)),
                    ("quantize", uses * ff // 32, p(h.hid), p(h.hq), p(h.hu)),
                    ("down", uses * n, p(spare), size, ct.c_uint64(down), p(plan), p(h.hq), p(h.hu), i(n), i(ff),
                     p(self.z[PAIRS:])))]
            made = self.ready[L, k] = shared, hot, over
        return made

    def _build_begin_ops(self, L, k, slot, shared, hot, over):
        ops = []
        def add_launch(run):
            entry, gx, gy, gz, bx, by, bz, p_addr, _, _ = run._c_meta
            ops.append(MoeOp(0, gx, gy, gz, bx, by, bz, entry, p_addr, 0, 0, 0))
        add_launch(self.give[k - 1])
        ops.append(MoeOp(1, 0, 0, 0, 0, 0, 0, None, None, slot.words[INPUT].value, 1, 0))
        ops.append(MoeOp(3, 0, 0, 0, 0, 0, 0, ct.addressof(slot.job), None, 0, 0, 0))
        for run in shared:
            add_launch(run)
        ops.append(MoeOp(2, 0, 0, 0, 0, 0, 0, None, None, slot.words[PLANNED].value, 1, 1))
        add_launch(self.take)
        for run in hot:
            add_launch(run)
        if over:
            ops.append(MoeOp(2, 0, 0, 0, 0, 0, 0, None, None, slot.words[COPIED].value, 1, 1))
            for run in over:
                add_launch(run)
        arr = (MoeOp * len(ops))(*ops)
        return arr, len(ops)

    def _build_end_ops(self, k, slot):
        entry, gx, gy, gz, bx, by, bz, p_addr, _, _ = self.finish[k - 1]._c_meta
        arr = (MoeOp * 2)(
            MoeOp(2, 0, 0, 0, 0, 0, 0, None, None, slot.words[DONE].value, 1, 1),
            MoeOp(0, gx, gy, gz, bx, by, bz, entry, p_addr, 0, 0, 0),
        )
        return arr, 2

    @torch.inference_mode()
    def begin(self, L, x, ids, w):
        if not self.team or self.active is not None:
            raise RuntimeError("closed or unfinished Moe")
        k = len(x)
        if not 0 <= L < len(self.tables) or not 1 <= k <= KMAX or x.shape != (k, self.n):
            raise ValueError("bad layer or input shape")
        if (ids.shape != (k, mb.TOP) or w.shape != ids.shape or x.dtype != torch.bfloat16
                or ids.dtype not in (torch.int32, torch.int64) or not w.is_floating_point()
                or any(a.device != self.device for a in (x, ids, w))):
            raise ValueError("expected BF16 x and six integer ids and floating weights on the same device")
        if self.cuda and torch.cuda.current_stream() != self.main:
            raise RuntimeError("Moe must run on its original compute stream")
        slot = self.slots[0]
        self._collect(slot)
        self.slots.rotate(-1)
        j = slot.job
        j.k, j.layer = k, L
        j.slots, j.base = ct.addressof(self.tables[L]), self.layout.cold[L].data_ptr()
        shared, hot, over = self._launches(L, k)
        j.over = self.over if over else 0
        ct.memset(slot.host, 0, 80 * 4)
        slot.waits = []
        x_c = x if x.is_contiguous() else x.contiguous()
        ids_c = ids if (ids.dtype == torch.int64 and ids.is_contiguous()) else ids.long().contiguous()
        w_c = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
        inputs = (x_c, ids_c, w_c)
        at = slot.at
        for a, v in zip(self.give_args, (x_c.data_ptr(), ids_c.data_ptr(), w_c.data_ptr(), at["x"], at["ids"], at["w"])):
            a.value = v
        if self._c_fns is not None and shared and not self.trace:
            slot.shared = self.share
            self.take_from.value = at["plan"]
            ckey = (L, k, id(slot))
            batch = self._c_begin_ops.get(ckey)
            if batch is None:
                batch = self._build_begin_ops(L, k, slot, shared, hot, over)
                self._c_begin_ops[ckey] = batch
            arr, cnt = batch
            check(self.lib.moe_exec_cuda(self.team, self.stream, self._c_fns[0], self._c_fns[1], self._c_fns[2], arr, cnt))
            self.active = slot, L
            return
        self.give[k - 1](self.stream)
        if self.signals:
            mb.GpuLaunch.check(self.signals.write(self.stream, slot.words[INPUT], 1, 0))
        else:
            if self.cuda:
                self.main.synchronize()
            slot.flags[INPUT] = 1
        check(self.lib.moe_submit(self.team, ct.byref(j)))

        if shared:
            slot.shared = self.share
            for run in shared:
                run(self.stream)
        else:
            gate, up, down = self.shared[L]
            product = mb.Engine.product
            g = product(gate, x).clamp(max=10)
            u = product(up, x).clamp(-10, 10)
            slot.shared = product(down, torch.nn.functional.silu(g) * u)
        self._wait(slot, PLANNED)
        self.take_from.value = at["plan"]
        self.take(self.stream)
        for run in hot:
            run(self.stream)
        if over:
            self._wait(slot, COPIED, stall=True)
            for run in over:
                run(self.stream)
        self.active = slot, L

    @torch.inference_mode()
    def end(self, out=None):
        if self.active is None:
            raise RuntimeError("begin required")
        (slot, _), self.active = self.active, None
        k = slot.job.k
        if out is None:
            out = torch.empty((k, self.n), dtype=torch.float32, device=self.device)
        for a, v in zip(self.finish_args, (slot.at["out"], slot.shared.data_ptr(), out.data_ptr(), slot.at["flags"] + 64 * 4)):
            a.value = v
        if self._c_fns is not None and not self.trace:
            ekey = (k, id(slot))
            batch = self._c_end_ops.get(ekey)
            if batch is None:
                batch = self._build_end_ops(k, slot)
                self._c_end_ops[ekey] = batch
            arr, cnt = batch
            check(self.lib.moe_exec_cuda(self.team, self.stream, self._c_fns[0], self._c_fns[1], self._c_fns[2], arr, cnt))
        else:
            self._wait(slot, DONE, stall=True)
            self.finish[k - 1](self.stream)
        slot.busy = True
        if self.cuda:
            slot.event.record(self.main)
        else:
            self._collect(slot)
        return out

    def synchronize(self):
        if self.active is not None:
            raise RuntimeError("end required")
        if self.cuda and self.over and self.team:
            # Let the worker issue its side-stream copies before a blocking
            # driver call can take the lock needed to satisfy the stream waits.
            check(self.lib.moe_idle(self.team))
        for slot in self.slots:
            self._collect(slot)

    def close(self):
        if not self.team:
            return
        try:
            if self.active is not None:
                self.end()
            self.synchronize()
            if self.follow:
                check(self.lib.moe_rest(self.team))     # its rows are not brought home then, and nobody else would say so
        finally:
            kept = False                # then the tables name whole rows, but copies may be on their way
            try:
                rested = not self.lib.moe_rest(self.team)       # first, as the worker still issues copies of the hot set
                if self.cuda:
                    torch.cuda.synchronize()
                kept = rested
            finally:
                code = self.lib.moe_close(self.team)
                self.team = None
                if code:
                    _quarantine.append(self)  # never recycle storage under a stuck native thread
                    check(code)
                try:
                    if self.follow and kept:
                        self.follow.close()
                finally:
                    if self.pins:
                        self.pins.close()

    def __del__(self):
        if getattr(self, "team", None):
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self.close()


@torch.inference_mode()
def bench(path, steps, device="cuda", tiny=False, stream_ops=True, attach=None, H=(133,), overflow=(0, 5),
          overflow_from=2, distinct=320, threads=None, fast=False, fast_shared=False):
    """40 independent layer inputs per step. Timings exclude sampling and hashing."""
    torch.set_num_threads(1)
    order, counts = mb.load_rank()
    p = mb.inclusion(order, counts, "heldout")
    cold = mb.Cold(threads)
    n, ff = (128, 64) if tiny else (5120, 2304)
    results, digests = [], {}
    if fast:
        from blood.colab.hybrid.fast import FastKernels
        fast = FastKernels(device)
    try:
        if attach:
            from blood.colab.hybrid import holder
            layouts = [holder.attach(attach)]
        else:
            pool = mb.Synthetic.make_pool(cold, distinct, n, ff, device)
            layouts = (mb.Synthetic(cold, order, h, n, ff, device=device, pool=pool, distinct=distinct,
                                    shapes=mb.TINY if tiny else None) for h in H)
        for layout in layouts:
            for most in overflow:
                start = time.perf_counter()
                with Moe(layout, cold, stream_ops=stream_ops, overflow=most, overflow_from=overflow_from,
                         fast=fast or None, fast_shared=fast_shared) as moe:
                    opened = time.perf_counter() - start
                    for k in (1, 4, 9):
                        g = torch.Generator().manual_seed(481 + k)
                        ids = torch.from_numpy(mb.sample(p, order, steps + 1, k, 77)).to(device)
                        x = torch.randn(40, k, n, generator=g).bfloat16().to(device)
                        w = torch.rand(40, k, mb.TOP, generator=g).to(device)

                        def run(step):
                            outputs = []
                            for layer in range(40):
                                moe.begin(layer, x[layer], ids[step, layer], w[layer])
                                outputs.append(moe.end())
                            queued = time.perf_counter()
                            moe.synchronize()
                            return outputs, queued

                        if moe.cuda:
                            torch.cuda.synchronize()
                        run(0)
                        took, launch = [], 0.
                        for step in range(1, steps + 1):
                            a = time.perf_counter()
                            outputs, queued = run(step)
                            took.append((time.perf_counter() - a) * 1000)
                            launch += queued - a
                        # The same steps again with clocks, which cost some launch time.
                        moe.trace = True
                        for step in range(1, steps + 1):
                            run(step)
                        unique, ns, cpu_wait, gpu_wait = map(sum, zip(*moe.stats))
                        sent = sum(moe.sent)
                        moe.trace = False
                        moe.stats.clear()
                        moe.sent.clear()
                        digest = hashlib.sha256(torch.stack(outputs).cpu().numpy().tobytes()).hexdigest()
                        if digests.setdefault(k, digest) != digest:
                            raise RuntimeError(f"split changed output at K={k}")
                        row = dict(H=layout.meta["H"], K=k, fast=bool(fast), fast_shared=fast_shared, overflow=moe.over if k >= overflow_from else 0,
                                   step_ms=sum(took) / steps, median_ms=statistics.median(took),
                                   steps_ms=[round(t, 2) for t in took], launch_ms=launch * 1000 / steps,
                                   cold_ms=ns / 1e6 / steps, cold_GB_s=unique * layout.meta["expert_bytes"] / max(ns, 1),
                                   cold_a_layer=unique / steps / 40, sent_a_layer=sent / steps / 40,
                                   gpu_wait_ms=gpu_wait / steps, cpu_wait_ms=cpu_wait / 1e6 / steps, open_s=opened,
                                   digest=digest, stream_ops=bool(moe.signals), fallback=moe.fallback)
                        print(json.dumps({a: round(b, 3) if isinstance(b, float) else b for a, b in row.items()}), flush=True)
                        results.append(row)
                        path.write_text(json.dumps(dict(device=device, threads=cold.threads, steps=steps, tiny=tiny,
                                                        attach=attach, results=results), indent=2) + "\n")
    finally:
        cold.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=bench.__doc__)
    numbers = lambda text: tuple(map(int, text.split(",")))
    parser.add_argument("--bench", required=True, action="store_true")
    parser.add_argument("--json", type=Path, default=Path("experts.json"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cpu", action="store_true", help="tiny CPU smoke run")
    parser.add_argument("--fallback", action="store_true", help="use host waits instead of CUDA stream memory ops")
    parser.add_argument("--attach", help="directory of a running holder, whose weights are used")
    parser.add_argument("--H", type=numbers, default=(133,), help="hot experts a layer of the synthetic weights")
    parser.add_argument("--overflow", type=numbers, default=(0, 5), help="most cold experts a layer over PCIe")
    parser.add_argument("--overflow-from", type=int, default=2, help="least K for that")
    parser.add_argument("--distinct", type=int, default=320, help="synthetic experts in RAM and VRAM, 14.4 MB each")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--fast", action="store_true", help="the r3 kernels of fast.py")
    parser.add_argument("--fast-shared", action="store_true", help="and its shared expert, other bits than torch's")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    bench(args.json, args.steps, "cpu" if args.cpu else "cuda", args.cpu, not args.fallback, args.attach, args.H,
          args.overflow, args.overflow_from, args.distinct, args.threads, args.fast or args.fast_shared,
          args.fast_shared)
