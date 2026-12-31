#!/usr/bin/env python3
"""Mode B: the GPU has dense, attention and the hot experts; the CPU has the cold experts in host RAM.

A layer, one step of K tokens (n = 5120):

    main stream   dense+attention+router -> x | shared expert, hot experts ......... | combine
    copy stream                               | x, ids, weights down |   | cold up   |
    CPU                                                       | cold experts |

The streams (4*n floats a token) never leave the GPU. What crosses is the expert input x (n BF16) with
6 ids and 6 weights down (10,276 bytes a token), and one vector of n floats for each cold (token, expert)
up (20,480 bytes each). The cold vectors stay apart because the sum has one order for every H: ascending
expert number, then the shared expert.
"""
import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import math
import mmap
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from blood.colab import canary

HERE = Path(__file__).resolve().parent
TOP = 6                 # routed experts of a token
HC = 4                  # hyper-connection streams
MIX = HC + HC + HC*HC   # outputs of a hyper-connection matrix
EPS = 1e-20
ISA = {0: "scalar", 1: "avx2", 2: "avx512vnni"}
ERRORS = {-1: "this CPU lacks the instructions asked for", -2: "threads could not be started or pinned",
          -3: "bad shape or index", -4: "an activation is not finite", -5: "out of memory", -6: "cold_init was not called"}


def r3_size(rows, cols):
    return rows//16*(cols//32)*208


def expert_size(n, ff):
    return 2*r3_size(ff, n) + r3_size(n, ff)


# ---- the CPU side ----

def allowed_cpus():
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))


def cpu_quota():
    """CPUs a container may use at once, or None without a limit."""
    try:
        most, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        return None if most == "max" else int(most)/int(period)
    except (OSError, ValueError):
        return None


def cores(cpus):
    """The allowed CPUs grouped by physical core."""
    groups = {}
    for c in cpus:
        try:
            key = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
        except OSError:
            key = str(c)
        groups.setdefault(key, []).append(c)
    return sorted(groups.values())


def build_cold():
    src = HERE/"cold_expert.c"
    flags = ["-O3", "-std=gnu11", "-Wall", "-Wextra", "-fopenmp", "-shared", "-fPIC", "-ffp-contract=off", "-fno-math-errno"]
    tag = hashlib.sha256(src.read_bytes() + " ".join(flags).encode()).hexdigest()[:16]
    home = Path(tempfile.gettempdir())/f"mode_b_{os.getuid()}"
    home.mkdir(mode=0o700, exist_ok=True)
    if home.stat().st_uid != os.getuid():
        raise RuntimeError(f"{home} belongs to someone else")
    lib = home/f"cold_{tag}.so"
    if not lib.exists():
        part = home/f"cold_{tag}.{os.getpid()}"
        subprocess.run([os.environ.get("CC", "gcc"), *flags, str(src), "-o", str(part), "-lm"], check=True)
        part.replace(lib)
    return lib


def libgomp_loaded():
    """Whether the system's libgomp is in this process. torch's own copy has another name."""
    try:
        return any(line.rstrip().endswith("/libgomp.so.1.0.0") or line.rstrip().endswith("/libgomp.so.1")
                   for line in open("/proc/self/maps"))
    except OSError:
        return False


class Cold:
    """cold_expert.c with its threads. One instance at a time, used by the Python thread that made it.

    Worker threads are pinned to physical cores of their own. The caller, and every thread it starts
    later (torch's), is kept off those cores, so make this before torch starts its threads.
    """

    lib = None

    def __init__(self, threads=None, isa=None):
        if Cold.lib is None:
            # The variable is read when libgomp loads. torch has a libgomp of its own, which must not
            # see it. Threads spin a few ms, longer than the gap between two layers, and then sleep.
            # If pack3.c brought the system's libgomp in first, its default holds: a few ms as well.
            Cold.own_spin = not libgomp_loaded()
            old = os.environ.get("GOMP_SPINCOUNT")
            os.environ["GOMP_SPINCOUNT"] = "2000000"
            try:
                Cold.lib = ctypes.CDLL(str(build_cold()))
            finally:
                if old is None:
                    del os.environ["GOMP_SPINCOUNT"]
                else:
                    os.environ["GOMP_SPINCOUNT"] = old
            Cold.home = allowed_cpus()
        groups = cores(Cold.home)
        quota = cpu_quota()
        if threads is None:
            threads = len(groups) if quota is None else max(1, min(len(groups), int(quota)))
        if threads > len(groups):
            raise ValueError(f"{threads} threads, but only {len(groups)} physical cores")
        pins = [g[0] for g in groups[:threads]]
        want = -1 if isa is None else isa
        self.isa = Cold.lib.cold_init(threads, (ctypes.c_int*threads)(*pins), want)
        self.check(self.isa)
        self.threads, self.cpus, self.quota = threads, pins, quota
        taken = {c for g in groups[1:threads] for c in g}
        self.rest = [c for c in Cold.home if c not in taken]
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, self.rest)
        self.span = (ctypes.c_int64*2)()

    @staticmethod
    def check(code):
        if code < 0:
            raise RuntimeError("cold_expert: " + ERRORS.get(code, str(code)))

    @staticmethod
    def release():
        """Gives the calling thread, and those it starts from now on, all CPUs back."""
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, Cold.home)

    def fill(self, address, ids, n, ff):
        self.check(self.lib.cold_fill(ctypes.c_void_p(address), len(ids), (ctypes.c_int64*len(ids))(*ids), n, ff))

    def run(self, experts, x, out, n, ff):
        """experts: [(address, [(token, weight), ...]), ...]. x: BF16 [K,n]; out: float [uses,n], in
        the order of the uses. Returns the start and end in ns of time.perf_counter_ns."""
        nu = len(experts)
        users = [u for _, us in experts for u in us]
        start = [0]
        for _, us in experts:
            start.append(start[-1] + len(us))
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == n
        assert out.dtype == torch.float32 and out.is_contiguous() and out.shape[0] >= len(users) and out.shape[1] == n
        self.check(self.lib.cold_run(
            nu, (ctypes.c_void_p*max(nu, 1))(*[a for a, _ in experts]), (ctypes.c_int*(nu + 1))(*start),
            (ctypes.c_int*max(len(users), 1))(*[t for t, _ in users]),
            (ctypes.c_float*max(len(users), 1))(*[w for _, w in users]),
            x.shape[0], n, ff, ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), self.span))
        return self.span[0], self.span[1]


def host_bytes(size):
    """Zeroed host memory on 2 MB pages where the system has them, 64-byte aligned."""
    huge = 2 << 20
    room = mmap.mmap(-1, max(size, 1) + huge)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            room.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass
    whole = np.frombuffer(room, np.uint8)
    skip = -whole.ctypes.data % huge
    return torch.from_numpy(whole[skip:skip + size])


# ---- the device side: hot experts ----

LEVELS = (1, 4, 7, 12, -1, -4, -7, -12)


def fma32(a, b, c):
    """a*b + c rounded once, for a*b exact in float64: the sum is rounded to odd there, which makes the
    second rounding harmless. Each step is one IEEE operation, on every device."""
    p, c = a.double()*b.double(), c.double()
    s = p + c
    v = s - p
    rest = (p - (s - v)) + (c - v)
    b = s.view(torch.int64)
    step = torch.where((rest > 0) == (s > 0), 1, -1)
    return torch.where((rest != 0) & (b & 1 == 0), b + step, b).view(torch.float64).float()


def quantize(x):
    """float [K,m] -> whole [K,m] in -127..127 as float, and the step of every 32 values [K,m/32]."""
    v = x.reshape(x.shape[0], -1, 32)
    top = v.abs().amax(2)
    # Not 127/top: torch computes scalar/tensor as a reciprocal and a product, which rounds twice.
    up = torch.where(top < 1e-30, 0.0, torch.div(torch.full_like(top, 127.0), top))
    c = (v*up[..., None] + 12582912.0).view(torch.int32) & 255
    return (((c + 128) & 255) - 128).float().reshape(x.shape), top*float(np.float32(1)/np.float32(127))


def activate(g, u, weight):
    a = torch.where(g > 10.0, 10.0, g)
    b = torch.where(u > 10.0, 10.0, torch.where(u < -10.0, -10.0, u))
    x = torch.where(a < -80.0, 80.0, -a)
    t = x*1.4426950408889634 + 12582912.0
    k = t - 12582912.0
    r = (x - k*0.693359375) + k*2.12194440e-4
    p = torch.full_like(r, float(np.float32(1)/np.float32(720)))
    for c in (120, 24, 6, 2, 1, 1):
        p = p*r + float(np.float32(1)/np.float32(c))
    e = (p.view(torch.int32) + (t.view(torch.int32) << 23)).view(torch.float32)
    return a/(e + 1.0)*b*weight


def decode(data, rows, cols):
    """An r3 matrix as whole weights, float [cols/32, rows, 32], and scales [cols/32, rows]."""
    s, nb = rows//16, cols//32
    data = data.reshape(s, 208*nb)
    codes = data[:, :192*nb].reshape(s, nb, 3, 16, 4)
    low = torch.stack([codes[:, :, v//4] >> 2*(v % 4) & 3 for v in range(8)], 3)
    high = torch.stack([codes[:, :, 2] >> v & 1 for v in range(8)], 3)
    table = torch.tensor(LEVELS, dtype=torch.float32, device=data.device)
    whole = table[(low | high << 2).int()].reshape(s, nb, 16, 32).transpose(0, 1).reshape(nb, rows, 32)
    scale = ((data[:, 192*nb:].int() << 20) + (96 << 23)).view(torch.float32)
    return whole, scale.reshape(s, nb, 16).transpose(0, 1).reshape(nb, rows)


def block_sums(whole, q):
    """The integer dot products of every block of 32 columns, [cols/32, rows]. In float32, but whole:
    no partial sum exceeds 32*12*127 < 2^24, so no order of adding and no fused step can round."""
    return torch.bmm(whole, q.reshape(-1, 32, 1)).squeeze(2)


def dot(matrix, q, unit, ordered):
    """ordered: the engine's sum, block after block, each step fused. Otherwise one sum in float64,
    which a GPU does in one kernel; sum_bound says how far it may be from the engine's."""
    whole, scale = matrix
    t = block_sums(whole, q)*unit[:, None]
    if not ordered:
        return (t.double()*scale.double()).sum(0).float()
    acc = torch.zeros_like(t[0])
    for k in range(len(t)):
        acc = fma32(t[k], scale[k], acc)
    return acc


def sum_bound(matrix, q, unit):
    """A bound for |ordered - not ordered| of each output, from the same integers.

    Both start from the same t = fl(a*unit); t*scale is exact in float64 (24+4 bits).
    The ordered sum rounds once a block, by at most u*|partial sum| (u = 2^-24) or half the least
    subnormal. The other one adds B exact terms in any order, at most (B-1)*2^-53*sum|p| in all to first
    order, and then rounds once by u*|sum|. The factor 1+2^-10 covers the second order terms and the
    rounding of this function itself."""
    whole, scale = matrix
    p = (block_sums(whole, q)*unit[:, None]).double()*scale.double()
    partial, acc = torch.zeros_like(p[0]), torch.zeros_like(p[0])
    for k in range(len(p)):
        acc = (p[k] + acc).float().double()
        partial += acc.abs()
    total = p.abs().sum(0)
    return (1 + 2**-10)*(2**-24*(partial + p.sum(0).abs()) + len(p)*(2**-53*total + 2**-149))


class HotTorch:
    """Torch operations only, one (token, expert) at a time. It unpacks the weights to float32, ten times
    the bytes of r3, so on a GPU it is the check and the fallback, not the kernel to time."""

    name = "torch"

    def __init__(self, n, ff, ordered=True):
        self.n, self.ff, self.ordered = n, ff, ordered

    def run(self, hot, uses, plan, x, out):
        q, unit = quantize(x)
        n, ff = self.n, self.ff
        a, b = r3_size(ff, n), r3_size(ff, n) + r3_size(n, ff)
        ready = None
        for i, (row, token, weight) in enumerate(uses):
            if ready != row:        # users of an expert are neighbours
                data = hot[row]
                gate, down, up = decode(data[:a], ff, n), decode(data[a:b], n, ff), decode(data[b:], ff, n)
                ready = row
            g = dot(gate, q[token], unit[token], self.ordered)
            u = dot(up, q[token], unit[token], self.ordered)
            hq, hu = quantize(activate(g, u, weight)[None])
            out[i] = dot(down, hq[0], hu[0], self.ordered)

    def combine(self, z, order, shared):
        total = torch.zeros_like(shared)
        for j in range(order.shape[1]):
            total = total + z[order[:, j]]
        return total + shared


# One GPU thread has one row and goes through its blocks in the engine's order with the engine's operations,
# so the sums are the CPU's bit for bit if fmaf, division and -fmad=false do what they say. A block costs it
# three words of codes and a byte of scale; the 16 rows of a strip read neighbouring words.
KERNEL = r"""
#ifndef HOST
#define ENTRY extern "C" __global__ void
#define FN static __device__ __forceinline__
#define INDEX (blockIdx.x*(unsigned long long)blockDim.x + threadIdx.x)
#endif
typedef unsigned char u8; typedef unsigned int u32; typedef unsigned long long u64;
FN u32 bits_of(float f) { union { float f; u32 u; } c; c.f = f; return c.u; }
FN float float_of(u32 u) { union { float f; u32 u; } c; c.u = u; return c.f; }
#ifdef HOST
FN int dot4(u32 a, u32 b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> 8*i)*(int)(signed char)(b >> 8*i);
    return c;
}
#else
FN int dot4(u32 a, u32 b, int c) { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
#endif
// Four codes to four signed bytes: 1, 4, 7, 12 is 1+3l, and 2 more for l=3. No byte carries.
FN u32 weights(u32 low, u32 high) {
    u32 l = low & 0x03030303u, s = high & 0x01010101u;
    u32 m = 0x01010101u + 3u*l + ((l & (l >> 1) & 0x01010101u) << 1);
    return (m ^ (s*255u)) + s;
}
FN int block(const u8 *strip, int k, int r, const signed char *q) {
    const u32 *b = (const u32 *)(strip + 192*k + 4*r), *x = (const u32 *)(q + 32*k);
    u32 l0 = b[0], l1 = b[16], h = b[32];
    int a = 0;
    for (int v = 0; v < 4; v++) a = dot4(weights(l0 >> 2*v, h >> v), x[v], a);
    for (int v = 0; v < 4; v++) a = dot4(weights(l1 >> 2*v, h >> (v + 4)), x[v + 4], a);
    return a;
}
FN float row_dot(const u8 *m, int row, int blocks, const signed char *q, const float *unit) {
    const u8 *strip = m + (u64)(row/16)*208*blocks;
    int r = row%16;
    float acc = 0.0f;
    for (int k = 0; k < blocks; k++) {
        float s = float_of(((u32)strip[192*blocks + 16*k + r] << 20) + (96u << 23));
        acc = fmaf((float)block(strip, k, r, q)*unit[k], s, acc);
    }
    return acc;
}
FN float activate(float g, float u, float weight) {
    float a = g > 10.0f ? 10.0f : g;
    float b = u > 10.0f ? 10.0f : u < -10.0f ? -10.0f : u;
    float x = a < -80.0f ? 80.0f : -a;
    float t = x*1.4426950408889634f + 12582912.0f;
    float k = t - 12582912.0f;
    float r = (x - k*0.693359375f) + k*2.12194440e-4f;
    float p = 1.0f/720.0f;
    p = p*r + 1.0f/120.0f; p = p*r + 1.0f/24.0f; p = p*r + 1.0f/6.0f; p = p*r + 0.5f; p = p*r + 1.0f; p = p*r + 1.0f;
    float e = float_of(bits_of(p) + (bits_of(t) << 23));
    return a/(1.0f + e)*b*weight;
}
ENTRY quantize(int count, const float *x, signed char *q, float *unit) {
    u64 i = INDEX; if (i >= (u64)count) return;
    const float *v = x + 32*i;
    float top = 0.0f;
    for (int j = 0; j < 32; j++) { float a = fabsf(v[j]); top = a > top ? a : top; }
    float up = top < 1e-30f ? 0.0f : 127.0f/top;
    for (int j = 0; j < 32; j++) q[32*i + j] = (signed char)(bits_of(v[j]*up + 12582912.0f) & 255u);
    unit[i] = top*(1.0f/127.0f);
}
// plan: rows, tokens, weights of the uses, each most long.
ENTRY gate_up(int count, const u8 *hot, u64 bytes, u64 up, const int *plan, int most, const signed char *q,
              const float *unit, int n, int ff, float *hid) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int use = (int)(i/ff), row = (int)(i%ff), token = plan[most + use];
    const u8 *e = hot + bytes*plan[use];
    const signed char *x = q + (u64)token*n; const float *s = unit + (u64)token*(n/32);
    float g = row_dot(e, row, n/32, x, s), u = row_dot(e + up, row, n/32, x, s);
    hid[i] = activate(g, u, float_of((u32)plan[2*most + use]));
}
ENTRY down(int count, const u8 *hot, u64 bytes, u64 at, const int *plan, const signed char *q,
           const float *unit, int n, int ff, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int use = (int)(i/n), row = (int)(i%n);
    out[i] = row_dot(hot + bytes*plan[use] + at, row, ff/32, q + (u64)use*ff, unit + (u64)use*(ff/32));
}
ENTRY combine(int count, const float *z, const int *order, int top, const float *shared, int n, float *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int token = (int)(i/n), c = (int)(i%n);
    float total = 0.0f;
    for (int j = 0; j < top; j++) total += z[(u64)order[token*top + j]*n + c];
    out[i] = total + shared[i];
}
ENTRY sums(int count, const u8 *m, int blocks, const signed char *q, int *out) {
    u64 i = INDEX; if (i >= (u64)count) return;
    int row = (int)(i/blocks), k = (int)(i%blocks);
    out[i] = block(m + (u64)(row/16)*208*blocks, k, row%16, q);
}
"""
ENTRIES = ("quantize", "gate_up", "down", "combine", "sums")


def nvrtc_library():
    roots = [Path(p)/"nvidia" for p in sys.path if p] + [Path("/usr/local/cuda/lib64"), Path("/usr/lib64-nvidia")]
    found = [p for r in roots if r.is_dir() for p in sorted(r.glob("**/libnvrtc.so*"))]
    for name in [*map(str, found), "libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"]:
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("libnvrtc not found")


def compile_ptx():
    """KERNEL as PTX, which the driver compiles for the GPU at hand. Needs no GPU."""
    lib = nvrtc_library()
    program = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(program), KERNEL.encode(), b"mode_b.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    # Contraction is on by default and would change the bits of the activation.
    options = [b"--gpu-architecture=compute_75", b"--fmad=false", b"--prec-div=true", b"--ftz=false"]
    code = lib.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p*len(options))(*options))
    size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(max(size.value, 1))
    lib.nvrtcGetProgramLog(program, log)
    if code:
        raise RuntimeError("nvrtc: " + log.value.decode())
    lib.nvrtcGetPTXSize(program, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(program, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(program))
    return ptx.value


class GpuLaunch:
    """KERNEL on torch's current stream."""

    def __init__(self):
        torch.zeros(1, device="cuda")       # torch's context is now the current one
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        self.check(self.driver.cuModuleLoadData(ctypes.byref(self.module), compile_ptx()))
        self.entry = {}
        for name in ENTRIES:
            f = ctypes.c_void_p()
            self.check(self.driver.cuModuleGetFunction(ctypes.byref(f), self.module, name.encode()))
            self.entry[name] = f

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA driver error {code}")

    def __call__(self, name, count, *args):
        args = [ctypes.c_int(count), *args]
        params = (ctypes.c_void_p*len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.entry[name], (count + 255)//256, 1, 1, 256, 1, 1, 0, stream, params, None))


class HostLaunch:
    """The same source compiled for the CPU, one index after another: a test of the source, not of a GPU."""

    def __init__(self):
        import re
        text = ("#include <math.h>\n#define HOST\n#define FN static inline\n#define INDEX host_index\n"
                "static thread_local unsigned long long host_index;\n#define ENTRY static void\n" + KERNEL + '\nextern "C" {\n')
        for name in ENTRIES:
            args = re.search(rf"ENTRY {name}\((.*?)\) \{{", KERNEL, re.S).group(1)
            names = ", ".join(re.findall(r"(\w+)(?:,|$)", args))
            text += f"void run_{name}({args}) {{ for (host_index = 0; host_index < (unsigned long long)count; host_index++) {name}({names}); }}\n"
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"k.cpp").write_text(text + "}\n")
            subprocess.run(["g++", "-O2", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off", "-fno-strict-aliasing",
                            f"{d}/k.cpp", "-o", f"{d}/k.so"], check=True)
            self.lib = ctypes.CDLL(f"{d}/k.so")

    def __call__(self, name, count, *args):
        getattr(self.lib, "run_" + name)(ctypes.c_int(count), *args)


class HotKernel:
    """The r3 kernel: all (token, expert) pairs of a layer in one launch a stage."""

    def __init__(self, n, ff, most, device, launch):
        self.n, self.ff, self.most, self.launch = n, ff, most, launch
        self.name = "kernel" if isinstance(launch, GpuLaunch) else "kernel on the host"
        new = lambda size, kind: torch.empty(size, dtype=kind, device=device)
        self.q, self.unit = new((most, n), torch.int8), new((most, n//32), torch.float32)
        self.hid, self.hq, self.hu = new((most, ff), torch.float32), new((most, ff), torch.int8), new((most, ff//32), torch.float32)

    @staticmethod
    def p(t):
        return ctypes.c_void_p(t.data_ptr())

    def run(self, hot, uses, plan, x, out):
        n, ff, p, u, i = self.n, self.ff, self.p, ctypes.c_uint64, ctypes.c_int
        size, nu = u(expert_size(n, ff)), len(uses)
        self.launch("quantize", x.numel()//32, p(x), p(self.q), p(self.unit))
        self.launch("gate_up", nu*ff, p(hot), size, u(r3_size(ff, n) + r3_size(n, ff)), p(plan), i(self.most),
                    p(self.q), p(self.unit), i(n), i(ff), p(self.hid))
        self.launch("quantize", nu*ff//32, p(self.hid), p(self.hq), p(self.hu))
        self.launch("down", nu*n, p(hot), size, u(r3_size(ff, n)), p(plan), p(self.hq), p(self.hu), i(n), i(ff), p(out))

    def combine(self, z, order, shared):
        out = torch.empty_like(shared)
        self.launch("combine", shared.numel(), self.p(z), self.p(order), ctypes.c_int(order.shape[1]), self.p(shared),
                    ctypes.c_int(self.n), self.p(out))
        return out


# ---- weights ----

def dense_shapes(n, ff, experts, heads=64, head=512, rank=1280, groups=8, out_rank=1024):
    """The tensors of a layer that dense() reads, as (rows, cols)."""
    return {"hc_attn_fn.weight": (MIX, HC*n), "attn_norm.weight": (1, n), "attn_q_a.weight": (rank, n),
            "attn_q_a_norm.weight": (1, rank), "attn_kv.weight": (head, n), "attn_kv_a_norm.weight": (1, head),
            "attn_q_b.weight": (heads*head, rank), "attn_output_a.weight": (groups*out_rank, heads*head//groups),
            "attn_output_b.weight": (n, groups*out_rank), "hc_ffn_fn.weight": (MIX, HC*n), "ffn_norm.weight": (1, n),
            "ffn_gate_inp.weight": (experts, n), "ffn_gate_shexp.weight": (ff, n), "ffn_up_shexp.weight": (ff, n),
            "ffn_down_shexp.weight": (n, ff)}


TINY = dict(heads=4, head=32, rank=64, groups=2, out_rank=32)


class Synthetic:
    """A layout with the interface of stage.py and made-up weights (label: synthetic).

    Expert (L, e) has content number (L*experts + e)*P mod distinct for a prime P, whatever H is, so runs
    with different H compute the same function. full: every expert has bytes of its own in RAM and VRAM.
    Otherwise both sides index one pool of `distinct` experts. A step reads hundreds of them in a
    scattered order, so a pool several times the last level cache still comes from memory.
    """

    def __init__(self, cold, rank, H, n=5120, ff=2304, layers=40, experts=384, device="cpu", distinct=640, full=False,
                 dense_layers=1, shapes=None, pool=None):
        size = expert_size(n, ff)
        self.meta = dict(layers=layers, experts=experts, n=n, ff=ff, format="r3", expert_bytes=size, H=H)
        self.rank, self.full, self.shapes = rank, full, shapes or {}
        self.distinct = layers*experts if full else distinct
        self.place = [{e: i for i, e in enumerate(rank[l])} for l in range(layers)]
        if full:
            self.hot, self.cold = [], []
            room = host_bytes((experts - H)*layers*size).reshape(layers, experts - H, size)
            stage = host_bytes(8*size).reshape(8, size)
            for l in range(layers):
                ids = [self.content(l, e) for e in rank[l]]
                if H < experts:
                    cold.fill(room[l].data_ptr(), ids[H:], n, ff)
                self.cold.append(room[l])
                hot = torch.empty((H, size), dtype=torch.uint8, device=device)
                for i in range(0, H, 8):
                    part = ids[i:min(i + 8, H)]
                    cold.fill(stage.data_ptr(), part, n, ff)
                    hot[i:i + len(part)] = stage[:len(part)].to(device)
                self.hot.append(hot)
        else:
            self.pool = pool or self.make_pool(cold, distinct, n, ff, device)
            self.hot, self.cold = [self.pool[1]]*layers, [self.pool[0]]*layers
        # Matrices with entries near 1/sqrt(cols), from one block of random numbers a layer.
        self.dense = {}
        parts = dense_shapes(n, ff, experts, **self.shapes)
        made = []
        for l in range(min(dense_layers, layers)):
            g = torch.Generator().manual_seed(1000 + l)
            made.append({})
            for name, (rows, cols) in parts.items():
                if rows == 1:
                    made[-1][name] = ("F32", (cols,), torch.ones(cols, device=device))
                else:
                    # 2^20 random values repeated in place: the dense speed does not depend on them.
                    some = (torch.randn(min(rows*cols, 1 << 20), generator=g)/math.sqrt(cols)).bfloat16().to(device)
                    t = some.repeat(-(-rows*cols//len(some)))[:rows*cols].clone()
                    made[-1][name] = ("BF16", (cols, rows), t.reshape(rows, cols))
        for l in range(layers if made else 0):
            for name in parts:
                self.dense[f"blk.{l}.{name}"] = made[l % len(made)][name]

    @staticmethod
    def make_pool(cold, distinct, n, ff, device):
        size = expert_size(n, ff)
        host = host_bytes(distinct*size).reshape(distinct, size)
        cold.fill(host.data_ptr(), list(range(distinct)), n, ff)
        return host, host if device == "cpu" else host.to(device)

    def content(self, l, e):
        return (l*self.meta["experts"] + e)*7919 % self.distinct

    def slot(self, l, e):
        row, h = self.place[l][e], self.meta["H"]
        side = "hot" if row < h else "cold"
        return side, (row - (0 if row < h else h)) if self.full else self.content(l, e)


# ---- routing ----

COVER = {"heldout": canary.HELD, "insample": None}   # [(H, share of the uses in the H hottest), ...]


def load_rank(path=HERE/"expert_rank.json"):
    d = json.loads(Path(path).read_text())
    return d["order"], d["counts"]


def inclusion(order, counts, cover):
    """How often a token uses each expert, by rank: [layers, experts], every row adding up to TOP. The counts
    of the capture, with the bands between the measured H of `cover` scaled so that all layers together have
    the measured shares. Between two of those the counts decide. One function of the rank for every H."""
    c = np.take_along_axis(np.asarray(counts, float), np.asarray(order), 1)
    if cover != "insample":     # an expert the capture never saw may still be used
        c = c + 1
    c = c/c.sum(1, keepdims=True)
    known = COVER[cover] or [(0, 0), (c.shape[1], 1)]
    bands = [slice(a, b) for (a, _), (b, _) in zip(known, known[1:])]
    want = np.diff([share for _, share in known])
    scale = np.ones(len(bands))
    for _ in range(500):
        p = c.copy()
        for s, band in zip(scale, bands):
            p[:, band] *= s
        p = TOP*p/p.sum(1, keepdims=True)
        for _ in range(50):     # nobody is in a token twice
            over = np.maximum(p - 1, 0).sum(1, keepdims=True)
            if over.max() < 1e-12:
                break
            p = np.minimum(p, 1)
            free = np.where(p < 1, p, 0)
            p = p + over*free/free.sum(1, keepdims=True)
        have = np.array([p[:, band].sum() for band in bands])/p.sum()
        if np.abs(have - want).max() < 1e-9:
            break
        scale *= want/have
    return p


def sample(p, order, steps, k, seed):
    """Experts [steps, layers, k, TOP], each drawn exactly as often as p says (systematic sampling)."""
    rng = np.random.default_rng(seed)
    out = np.empty((steps, len(p), k, TOP), np.int64)
    for l in range(len(p)):
        for s in range(steps):
            for t in range(k):
                mix = rng.permutation(p.shape[1])
                at = np.searchsorted(np.cumsum(p[l][mix]), rng.random() + np.arange(TOP), side="right")
                out[s, l, t] = np.asarray(order[l])[mix[np.minimum(at, p.shape[1] - 1)]]
    return out


# ---- where work runs ----

class CpuDevice:
    """Two threads in place of the GPU's streams. The graph and the waits are those of CudaDevice, so
    its results are a test of the graph; its times say nothing about a GPU."""

    kind = "cpu"

    def __init__(self, threads):
        self.pools = {s: concurrent.futures.ThreadPoolExecutor(1, s) for s in ("main", "copy")}
        for p in self.pools.values():
            p.submit(torch.set_num_threads, threads).result()
        self.spans, self.trace, self.pending = [], False, []

    def run(self, stream, kind, layer, fn, wait=None):
        def job():
            if wait is not None:
                wait.result()
            start = time.perf_counter_ns()
            with torch.inference_mode():
                fn()
            if self.trace:
                self.spans.append((layer, kind, start, time.perf_counter_ns()))
        f = self.pools[stream].submit(job)
        self.pending.append(f)
        return f

    def host_wait(self, mark):
        mark.result()

    def finish(self):
        for f in self.pending:
            f.result()
        self.pending = []

    def take(self):
        out, self.spans = self.spans, []
        return out

    def pinned(self, shape, kind):
        return host_bytes(math.prod(shape)*torch.empty(0, dtype=kind).element_size()).view(kind).reshape(shape)

    def close(self):
        for p in self.pools.values():
            p.shutdown()


class CudaDevice:
    """torch's current stream and a second one for copies. Nothing here waits but host_wait and finish."""

    kind = "cuda"

    def __init__(self, threads):
        torch.set_num_threads(threads)
        self.streams = {"main": torch.cuda.current_stream(), "copy": torch.cuda.Stream()}
        self.events, self.trace = [], False

    def start_clock(self):
        torch.cuda.synchronize()
        self.base = torch.cuda.Event(enable_timing=True)
        self.base.record(self.streams["main"])
        self.base.synchronize()
        self.zero = time.perf_counter_ns()

    def run(self, stream, kind, layer, fn, wait=None):
        s = self.streams[stream]
        if wait is not None:
            s.wait_event(wait)
        if self.trace:
            start = torch.cuda.Event(enable_timing=True)
            start.record(s)
        with torch.inference_mode(), torch.cuda.stream(s):
            fn()
        end = torch.cuda.Event(enable_timing=self.trace)
        end.record(s)
        if self.trace:
            self.events.append((layer, kind, start, end))
        return end

    def host_wait(self, mark):
        mark.synchronize()

    def finish(self):
        torch.cuda.synchronize()

    def take(self):
        at = lambda e: self.zero + int(self.base.elapsed_time(e)*1e6)
        out = [(l, k, at(a), at(b)) for l, k, a, b in self.events]
        self.events = []
        return out

    def pinned(self, shape, kind):
        return torch.empty(shape, dtype=kind, pin_memory=True)

    def close(self):
        pass


# ---- the engine ----

class Engine:
    """All layers of a layout for K tokens a step. The routed experts are given: real routing needs real
    states. Everything else that decides the cost of a layer is computed from the step's own values."""

    WINDOW = 128

    def __init__(self, layout, cold, dev, hot, most_k, params=None):
        self.layout, self.cold, self.dev, self.hot, self.most_k = layout, cold, dev, hot, most_k
        m = layout.meta
        assert m["format"] == "r3" and m["expert_bytes"] == expert_size(m["n"], m["ff"])
        self.n, self.ff, self.layers = m["n"], m["ff"], m["layers"]
        n, k, uses = self.n, most_k, TOP*most_k
        where = dev.kind
        self.params = params or self.bind_all(layout, where)[0]
        self.x_host = dev.pinned((k, n), torch.bfloat16)
        self.w_host = dev.pinned((k, TOP), torch.float32)
        self.ids_host = dev.pinned((k, TOP), torch.int16)
        self.plan_host = dev.pinned((4*uses,), torch.int32)
        self.z_host = dev.pinned((uses, n), torch.float32)
        self.plan = torch.empty(4*uses, dtype=torch.int32, device=where)
        self.z = torch.empty((2*uses, n), device=where)     # hot vectors, then cold ones
        head = self.params[0]["attn_kv.weight"].shape[0]
        g = torch.Generator().manual_seed(7)
        self.keys0 = (torch.randn((self.WINDOW, head), generator=g)/math.sqrt(head)).bfloat16().to(where)
        self.x0 = torch.randn((most_k, HC, n), generator=g).to(where)

    @staticmethod
    def bind_all(layout, where):
        """The dense tensors of every layer as the engine reads them, and the bytes that needed new memory.
        A layout's BF16 matrices and F32 norms are used in place; its F32 matrices become BF16."""
        params, made = [], {}
        for l in range(layout.meta["layers"]):
            p, new = Engine.bind(layout, l, where)
            params.append(p)
            made.update(new)
        return params, sum(made.values())

    @staticmethod
    def bind(layout, l, where):
        m, out, made = layout.meta, {}, {}
        for name in dense_shapes(m["n"], m["ff"], m["experts"]):
            kind, shape, given = layout.dense[f"blk.{l}.{name}"]
            cols, rows = shape if len(shape) == 2 else (shape[0], 1)       # GGUF order
            t = given
            if t.dtype == torch.uint8:
                t = t.view({"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[kind])
            assert t.numel() == rows*cols, (name, kind, tuple(t.shape))
            t = t.reshape(rows, cols).to(where)
            out[name] = t[0].float() if rows == 1 else t.bfloat16()
            if out[name].data_ptr() != given.data_ptr():
                made[out[name].data_ptr()] = out[name].numel()*out[name].element_size()
        if (m["n"], m["ff"]) == (5120, 2304):
            for name, (rows, cols) in dense_shapes(m["n"], m["ff"], m["experts"]).items():
                assert out[name].numel() == rows*cols and out[name].shape[-1] == cols, (l, name, tuple(out[name].shape))
        a = out["attn_output_a.weight"]
        out["attn_output_a.weight"] = a.reshape(out["attn_q_b.weight"].shape[0]//a.shape[1], -1, a.shape[1])
        return out, made

    def reset(self, k):
        self.k = k
        self.streams = self.x0[:k].clone()
        self.pre = torch.zeros((k, HC), device=self.streams.device)
        self.pre[:, 0] = 1
        self.keys = [self.keys0.clone() for _ in range(self.layers)]
        self.pos = 0

    @staticmethod
    def product(w, x):
        return torch.matmul(x.bfloat16(), w.t()).float()

    @staticmethod
    def norm(x, w):
        return x*torch.rsqrt(x.square().mean(1, keepdim=True) + EPS)*w

    def mix(self, w, s):
        raw = self.product(w, self.norm(s.flatten(1), 1.0))
        return raw[:, :HC].sigmoid(), raw[:, HC:2*HC].sigmoid()*2, raw[:, 2*HC:].reshape(-1, HC, HC).softmax(2)

    def spread(self, y, s, post, comb):
        return torch.baddbmm(y[:, None]*post[:, :, None], comb.transpose(1, 2), s)

    def dense(self, l, ids):
        """Attention half, then the expert half up to the router."""
        p, s, k = self.params[l], self.streams, self.k
        pre, post, comb = self.mix(p["hc_attn_fn.weight"], s)
        x = self.norm(torch.bmm(self.pre[:, None], s)[:, 0], p["attn_norm.weight"])
        qa = self.norm(self.product(p["attn_q_a.weight"], x), p["attn_q_a_norm.weight"])
        keys = self.keys[l]
        keys[self.pos:self.pos + k] = self.norm(self.product(p["attn_kv.weight"], x), p["attn_kv_a_norm.weight"]).bfloat16()
        head = keys.shape[1]
        q = self.product(p["attn_q_b.weight"], qa).reshape(-1, head)
        a = (self.product(keys, q)/math.sqrt(head)).softmax(1)
        y = torch.matmul(a.bfloat16(), keys)
        w = p["attn_output_a.weight"]
        y = torch.bmm(y.reshape(k, len(w), -1).transpose(0, 1), w.transpose(1, 2)).transpose(0, 1).reshape(k, -1)
        s = self.streams = self.spread(self.product(p["attn_output_b.weight"], y), s, post, comb)
        self.pre, self.post, self.comb = self.mix(p["hc_ffn_fn.weight"], s)
        self.x = self.norm(torch.bmm(pre[:, None], s)[:, 0], p["ffn_norm.weight"]).bfloat16()
        score = torch.nn.functional.softplus(self.product(p["ffn_gate_inp.weight"], self.x)).sqrt().gather(1, ids)
        self.w = score/(score.sum(1, keepdim=True) + 1e-20)*1.5
        self.ids = ids.to(torch.int16)

    def shared_expert(self, l):
        p = self.params[l]
        g = self.product(p["ffn_gate_shexp.weight"], self.x).clamp(max=10)
        u = self.product(p["ffn_up_shexp.weight"], self.x).clamp(-10, 10)
        self.shared = self.product(p["ffn_down_shexp.weight"], torch.nn.functional.silu(g)*u)

    def down(self):
        k = self.k
        for a, b in ((self.x_host, self.x), (self.w_host, self.w), (self.ids_host, self.ids)):
            a[:k].copy_(b, non_blocking=True)

    def split(self, l):
        """The uses of each side, those of an expert together, and where the six vectors of a token will be."""
        ids, w = self.ids_host[:self.k].tolist(), self.w_host[:self.k].tolist()
        sides = {"hot": {}, "cold": {}}
        for t in range(self.k):
            for e, weight in zip(ids[t], w[t]):
                side, row = self.layout.slot(l, e)
                sides[side].setdefault(e, (row, []))[1].append((t, weight))
        place, uses, i = {}, [], 0
        for e, (row, us) in sides["hot"].items():
            for t, weight in us:
                place[t, e] = len(uses)
                uses.append((row, t, weight))
        most = TOP*self.most_k
        for e, (_, us) in sides["cold"].items():
            for t, _ in us:
                place[t, e] = most + i
                i += 1
        plan = self.plan_host.numpy()
        if uses:
            rows, tokens, weights = zip(*uses)
            plan[:len(uses)], plan[most:most + len(uses)] = rows, tokens
            plan[2*most:2*most + len(uses)] = np.array(weights, np.float32).view(np.int32)
        plan[3*most:3*most + TOP*self.k] = [place[t, e] for t in range(self.k) for e in sorted(ids[t])]
        base = self.layout.cold[l]
        assert not sides["cold"] or base.data_ptr() % 64 == 0
        step = self.layout.meta["expert_bytes"]
        return uses, [(base.data_ptr() + row*step, us) for row, us in sides["cold"].values()], i

    def hot_experts(self, l, uses):
        self.plan.copy_(self.plan_host, non_blocking=True)
        if uses:
            self.hot.run(self.layout.hot[l], uses, self.plan, self.x.float(), self.z)

    def up(self, count):
        most = TOP*self.most_k
        self.z[most:most + count].copy_(self.z_host[:count], non_blocking=True)

    def combine(self):
        most = TOP*self.most_k
        y = self.hot.combine(self.z, self.plan[3*most:3*most + TOP*self.k].reshape(self.k, TOP), self.shared)
        self.streams = self.spread(y.bfloat16().float(), self.streams, self.post, self.comb)

    def step(self, ids, stats=None, serial=False):
        """ids: [layers, K, TOP] on the device. serial: no two parts at the same time, for comparison."""
        run, host = self.dev.run, []
        for l in range(self.layers):
            ready = run("main", "dense", l, lambda l=l: self.dense(l, ids[l]))
            copied = run("copy", "down", l, self.down, ready)
            shared = run("main", "shared", l, lambda l=l: self.shared_expert(l))
            a = time.perf_counter_ns()
            self.dev.host_wait(shared if serial else copied)
            self.dev.host_wait(copied)
            b = time.perf_counter_ns()
            uses, cold, count = self.split(l)
            c = time.perf_counter_ns()
            hot = run("main", "hot", l, lambda l=l, uses=uses: self.hot_experts(l, uses))
            if serial:
                self.dev.host_wait(hot)
            arrived = None
            if count:
                span = self.cold.run(cold, self.x_host[:self.k], self.z_host, self.n, self.ff)
                host.append((l, "cold", *span))
                arrived = run("copy", "up", l, lambda count=count: self.up(count))
            done = run("main", "combine", l, self.combine, arrived)
            if serial:
                self.dev.host_wait(done)
            host += [(l, "wait", a, b), (l, "plan", b, c)]
            if stats is not None:
                k = self.k
                stats["hot"] += len(uses)
                stats["cold"] += count
                stats["cold_bytes"] += len(cold)*self.layout.meta["expert_bytes"]
                stats["down_bytes"] += k*(2*self.n + 4*TOP + 2*TOP)
                stats["up_bytes"] += count*self.n*4 + 4*len(self.plan_host)
        self.pos = (self.pos + self.k) % self.WINDOW
        if self.pos + self.k > self.WINDOW:
            self.pos = 0
        return host

    def digest(self):
        self.dev.finish()
        streams = self.streams.cpu()
        if not torch.isfinite(streams).all():
            raise RuntimeError("nonfinite step output")
        return hashlib.sha256(streams.numpy().tobytes()).hexdigest()[:16]


# ---- checks ----

def verify(expert, n, ff, cold, device, launch):
    """The device kernels against the CPU for one expert (uint8 in host RAM). The whole sums must be equal and
    each float sum within sum_bound of the engine's. Ordered full expert outputs must match bit for bit."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn((1, n), generator=g).bfloat16()
    want = torch.zeros((1, n))
    cold.run([(expert.data_ptr(), [(0, 0.25)])], x, want, n, ff)
    a, b = r3_size(ff, n), r3_size(ff, n) + r3_size(n, ff)
    data, matrix = expert.to(device), decode(expert[a:b], n, ff)
    v = torch.randn((1, ff), generator=g)
    q, unit = quantize(v)
    whole = block_sums(matrix[0], q[0])
    exact, bound = dot(matrix, q[0], unit[0], True), sum_bound(matrix, q[0], unit[0])
    there = decode(data[a:b], n, ff)
    qd, ud = quantize(v.to(device))
    out = {"torch_ints_equal": torch.equal(block_sums(there[0], qd[0]).cpu(), whole)}
    single = dot(there, qd[0], ud[0], False).cpu().double()
    out["torch_miss_over_bound"] = ((single - exact.double()).abs()/bound).max().item()
    use = [(0, 0, 0.25)]
    y = torch.zeros((1, n), device=device)
    HotTorch(n, ff).run(data[None], use, None, x.to(device).float(), y)
    def matches(y):
        return bool(torch.isfinite(want).all()) and torch.equal(y.cpu().view(torch.int32), want.view(torch.int32))

    out["torch_ordered_bits_equal"] = matches(y)
    ok = out["torch_ordered_bits_equal"] and out["torch_ints_equal"] and out["torch_miss_over_bound"] <= 1
    if launch:
        hot = HotKernel(n, ff, 1, device, launch)
        sums = torch.zeros((n, ff//32), dtype=torch.int32, device=device)
        qi = qd.to(torch.int8)
        launch("sums", sums.numel(), hot.p(data[a:b]), ctypes.c_int(ff//32), hot.p(qi), hot.p(sums))
        out["kernel_ints_equal"] = torch.equal(sums.cpu().T.float(), whole)
        plan = torch.tensor([0, 0, int(np.float32(0.25).view(np.int32))], dtype=torch.int32, device=device)
        z = torch.zeros((1, n), device=device)
        launch("down", n, hot.p(data), ctypes.c_uint64(len(expert)), ctypes.c_uint64(a), hot.p(plan), hot.p(qi), hot.p(ud),
               ctypes.c_int(n), ctypes.c_int(ff), hot.p(z))
        out["kernel_miss_over_bound"] = ((z[0].cpu().double() - exact.double()).abs()/bound).max().item()
        y = torch.zeros((1, n), device=device)
        hot.run(data[None], use, plan, x.to(device).float(), y)
        out["kernel_bits_equal"] = matches(y)
        out["kernel_expert_max_difference"] = (y.cpu() - want).abs().max().item()
        ok = ok and out["kernel_bits_equal"] and out["kernel_ints_equal"] and out["kernel_miss_over_bound"] <= 1
    out["ok"] = bool(ok)
    return out


def verify_step(layout, cold, dev, hot, params, ids):
    """Replay the same six uses per layer. Reuse one layer of scratch after the
    previous combine (the next split waits for dense on that same stream)."""
    m = layout.meta
    size = m["expert_bytes"]
    gpu = torch.empty((TOP, size), dtype=torch.uint8, device=dev.kind)
    cpu = host_bytes(TOP*size).reshape(TOP, size)

    class Replay:
        meta = m
        cold = [cpu]*m["layers"]
        hot = [gpu]*m["layers"]

        def slot(self, l, e):
            side, row = layout.slot(l, e)
            i = self.index % TOP
            self.index += 1
            target = "hot" if i < self.limit else "cold"
            getattr(self, target)[l][i].copy_(getattr(layout, side)[l][row])
            return target, i

    replay = Replay()
    engine = Engine(layout, cold, dev, hot, 1, params)
    digests = {}
    for name, limit in (("all_hot", TOP), ("mixed", TOP//2), ("planned", None)):
        replay.limit, replay.index = limit, 0
        engine.layout = layout if limit is None else replay
        engine.reset(1)
        engine.step(ids)
        digests[name] = engine.digest()
    return dict(H=m["H"], digests=digests, ok=len(set(digests.values())) == 1)


# ---- the benchmark ----

def union(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def length(spans):
    return sum(b - a for a, b in spans)


def common(p, q):
    return sum(max(0, min(b, d) - max(a, c)) for a, b in p for c, d in q)


WORK = ("dense", "shared", "hot", "combine", "down", "up", "cold")


def account(spans, layers):
    """Times of one step in ms, for each layer. Device spans begin when their stream reaches them."""
    rows = []
    for l in range(layers):
        mine = {}
        for layer, kind, a, b in spans:
            if layer == l:
                mine.setdefault(kind, []).append((a, b))
        ms = {k: length(mine.get(k, []))/1e6 for k in (*WORK, "wait", "plan")}
        busy = union([s for k in WORK for s in mine.get(k, [])])
        gpu, cold = union(mine["shared"] + mine["hot"]), mine.get("cold", [])
        ms["wall"] = (max(b for _, b in mine["combine"]) - min(a for a, _ in mine["dense"]))/1e6
        ms["gpu"] = sum(ms[k] for k in ("dense", "shared", "hot", "combine"))
        ms["transfer"] = ms["down"] + ms["up"]
        ms["sync"] = max(0.0, ms["wall"] - length(busy)/1e6)
        ms["overlap"] = common(gpu, cold)/1e6
        ms["could_overlap"] = min(length(gpu), length(cold))/1e6
        # The two sides of canary's max(): GPU work that may run beside the CPU, and the cold experts with their way up.
        ms["side_gpu"], ms["side_cold"] = ms["shared"] + ms["hot"], ms["cold"] + ms["up"]
        ms["longer_side"] = max(ms["side_gpu"], ms["side_cold"])
        rows.append(ms)
    return rows


def span_ms(spans):
    """From the first dense half of a step to its last sum, with the gaps between layers."""
    return (max(b for _, k, _, b in spans if k == "combine") - min(a for _, k, a, _ in spans if k == "dense"))/1e6


def contract(r, meta):
    """The numbers canary --bench reads, from a K=1 row. Its model of a step is

        layers * (E[max(gpu_ms_layer, k*expert_bytes/cold_GBs)] + sync_ms_layer),  k ~ binomial(6, 1 - hot share)

    cold_GBs       decimal GB of cold experts read, for each second from the start of the cold call to its
                   vectors being on the GPU (cold + up), over the traced steps. null if nothing was cold.
    gpu_ms_layer   shared expert + hot experts: the GPU time of a layer that may overlap the CPU's.
    sync_ms_layer  all the rest of a layer: traced step span, minus the longer side of every layer, by layers.
                   So it has the dense half, attention, router, the way down, planning, the sum and the gaps.
    modelled_to_measured  the model with these numbers and this row's hot share, by step_ms, which is timed
                   over other steps, without tracing. 1 is a perfect model."""
    s, layers = r["step"], meta["layers"]
    rate = r["traced_cold_bytes_per_step"]/s["side_cold"]/1e6 if s["side_cold"] else None
    gpu, sync = s["side_gpu"]/layers, max(0.0, r["traced_step_ms"] - s["longer_side"])/layers
    e = canary.estimate(r["hot_share"], rate or 1.0, gpu, sync, meta["expert_bytes"]/1e6)
    model = layers*(e["overlap_ms_layer"] + sync)
    return {"cold_GBs": rate, "gpu_ms_layer": gpu, "sync_ms_layer": sync, "modelled_step_ms": model,
            "measured_step_ms": r["step_ms"], "modelled_to_measured": model/r["step_ms"],
            "contract_row": {"H": r["H"], "K": r["K"], "cover": r["cover"]}}


def bench(layout, cold, dev, hot, cover, order, counts, k, steps, serial_steps, seed=1, params=None):
    engine = Engine(layout, cold, dev, hot, k, params)
    m = layout.meta
    p = inclusion(order, counts, cover)[:m["layers"]]
    warm, traced = min(steps, 2), min(steps, 8)
    measured = 3*steps
    total = warm + measured + traced + serial_steps
    ids = sample(p, order, total, k, seed)
    there = torch.from_numpy(ids).to(dev.kind)
    engine.reset(k)
    for i in range(warm):
        engine.step(there[i])
    dev.finish()
    stats, seen = [dict.fromkeys(("hot", "cold", "cold_bytes", "down_bytes", "up_bytes"), 0) for _ in range(2)]
    blocks = []
    for first in range(warm, warm + measured, steps):
        start = time.perf_counter()
        for i in range(first, first + steps):
            engine.step(there[i], stats)
        dev.finish()
        blocks.append((time.perf_counter() - start)*1000/steps)
    wall = statistics.median(blocks)/1000
    by_count = {}
    dev.trace, each, spans = True, [], []
    if dev.kind == "cuda":
        dev.start_clock()
    for i in range(warm + measured, warm + measured + traced):
        host = engine.step(there[i], seen)
        dev.finish()
        host += dev.take()
        each.append(account(host, m["layers"]))
        if k == 1:
            for l, row in enumerate(each[-1]):
                count = int((~np.isin(ids[i, l], order[l][:m["H"]])).sum())
                by_count.setdefault(str(count), []).append(row["wall"])
        spans.append(span_ms(host))
    dev.trace = False
    start = time.perf_counter()
    for i in range(total - serial_steps, total):
        engine.step(there[i], serial=True)
        dev.finish()
    serial = (time.perf_counter() - start)/serial_steps if serial_steps else None
    layer = [{key: sum(s[l][key] for s in each)/len(each) for key in each[0][0]} for l in range(m["layers"])]
    step = {key: sum(r[key] for r in layer) for key in layer[0]}
    out = {"H": m["H"], "K": k, "cover": cover, "steps": steps, "hot_share": stats["hot"]/(stats["hot"] + stats["cold"]),
           "expected_hot_share": p[:, :m["H"]].sum()/p.sum(), "traced_steps": traced, "traced_step_ms": sum(spans)/traced,
           "traced_cold_bytes_per_step": seen["cold_bytes"]/traced,
           "untraced_blocks_ms": blocks, "spread_ms": max(blocks)-min(blocks),
           "traced_layer_ms_by_cold_count": {c: statistics.median(v) for c, v in by_count.items()},
           "step_ms": statistics.median(blocks), "steps_per_s": 1/wall, "positions_per_s": k/wall,
           "serial_step_ms": serial and serial*1e3, "digest": engine.digest(),
           "step": step, "per_token": {key: v/k for key, v in step.items()}, "per_layer": layer,
           "overlap_achieved": step["overlap"]/step["could_overlap"] if step["could_overlap"] else None,
           "cold_GBps": seen["cold_bytes"]/traced/max(step["cold"], 1e-9)/1e6}
    for key in ("cold_bytes", "down_bytes", "up_bytes"):
        out[key + "_per_step"] = stats[key]/measured
    return out


HEAD = (" cover     H  K  hot%  | gpu ms  cold ms  xfer ms  sync ms  | overlap  | step ms  serial  steps/s  pos/s  cold GB/s")


def show(r):
    s, o = r["step"], r["overlap_achieved"]
    serial = f"{r['serial_step_ms']:7.1f}" if r["serial_step_ms"] else "      -"
    print(f" {r['cover']:8s}{r['H']:4d}{r['K']:3d}{100*r['hot_share']:6.1f}  |{s['gpu']:7.1f}{s['cold']:9.1f}{s['transfer']:9.2f}{s['sync']:9.2f}  |"
          f"{'     -' if o is None else f'{100*o:5.0f}%'}   |{r['step_ms']:8.1f} {serial}{r['steps_per_s']:9.2f}{r['positions_per_s']:7.2f}{r['cold_GBps']:9.1f}",
          flush=True)


REPRESENTED = [
    "routed experts: r3 weights, the engine's arithmetic, all bytes read",
    "one shared expert in BF16 (the engine packs it to 4 or 8 bits)",
    "hyper-connection matrices, q_a, q_b, kv, output_a, output_b, router: BF16 products of the real sizes",
    "attention of 64 heads over the 128 keys of the window",
    "streams, mixing and norms; the expert sum in one order for every H"]
MISSING = [
    "compressed (long context) rows, their compressor and the indexer", "Engram layers", "RoPE and the attention sinks",
    "Sinkhorn rounds of the mixing matrix", "output head and sampling", "a draft model: K positions are not K accepted tokens",
    "real routing: experts are drawn by the capture's frequencies, independently for each token and layer"]


def available_bytes():
    """RAM this process may still take."""
    free = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable"):
                free.append(int(line.split()[1])*1024)
    except OSError:
        pass
    try:
        top = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if top != "max":
            free.append(int(top) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except (OSError, ValueError):
        pass
    return min(free) if free else 8 << 30


def cache_bytes(cpus):
    """The last level caches of these CPUs together."""
    seen = {}
    for c in cpus:
        for d in Path(f"/sys/devices/system/cpu/cpu{c}/cache").glob("index*"):
            try:
                level, size, cpus = [(d/f).read_text().strip() for f in ("level", "size", "shared_cpu_list")]
            except OSError:
                continue
            if level == "3" and size[-1] in "KM":
                seen[cpus] = int(size[:-1]) << (10 if size[-1] == "K" else 20)
    return sum(seen.values())


def save(path, info):
    """The whole file or the old one: a stopped run leaves readable JSON."""
    if path is not None:
        part = Path(f"{path}.part")
        part.write_text(json.dumps(info, indent=1))
        part.replace(path)


class Bench:
    """What a synthetic and a real run share: threads, streams, kernel, the check, the table and the JSON."""

    def __init__(self, label, device, json_path=None, threads=None, torch_threads=None, isa=None, hot="kernel"):
        self.begin, self.path, self.device = time.perf_counter(), json_path, device
        self.torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)        # of this thread; the devices set their own
        Cold(threads=1)                 # builds the library and reads the CPUs before anything is pinned
        if threads is None and device == "cpu" and cpu_quota() is None:
            threads = max(1, len(cores(Cold.home))//2)      # the other half stands in for the GPU
        self.cold = cold = Cold(threads, None if isa is None else {v: k for k, v in ISA.items()}[isa])
        self.dev = None
        try:
            room = int(cold.quota or len(cold.rest))
            cuda = device == "cuda"
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            self.vram = torch.cuda.get_device_properties(0).total_memory if cuda else None
            self.dev = (CudaDevice if cuda else CpuDevice)(torch_threads or (1 if cuda else max(1, min(room, len(cold.rest)//2))))
            self.launch = None if hot == "torch" else GpuLaunch() if cuda else HostLaunch()
        except BaseException:
            self.close()
            raise
        self.info = {
            "label": label, "device": torch.cuda.get_device_name(0) if cuda else "cpu threads in place of a GPU",
            "cuda_measured": cuda, "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "") if os.path.exists("/proc/cpuinfo") else "",
            "isa": ISA[cold.isa], "cold_threads": cold.threads, "cpu_quota": cold.quota, "cold_own_spin_count": Cold.own_spin,
            "torch": torch.__version__, "last_level_cache": cache_bytes(cold.cpus),
            "represented": REPRESENTED, "missing": MISSING, "results": []}

    def close(self):
        if self.dev:
            self.dev.close()
        torch.set_num_threads(self.torch_threads)
        Cold.release()

    def headline(self, meta):
        i = self.info
        i.update({k: meta[k] for k in ("n", "ff", "layers", "expert_bytes")})
        print(f"{i['label']} | {i['device']} | {i['cpu']} | {i['isa']} x{i['cold_threads']} | n={meta['n']} ff={meta['ff']} layers={meta['layers']}")
        if self.cold.quota and self.cold.quota < self.cold.threads + 1:
            print(f"WARNING: {self.cold.quota:g} CPUs for {self.cold.threads} cold threads and the rest: overlap below is time slicing, not speed")

    def check(self, experts, n, ff):
        """experts: {name: one expert, uint8 in 64-byte aligned host RAM}."""
        self.info["parity"] = {name: verify(e, n, ff, self.cold, self.device, self.launch) for name, e in experts.items()}
        print("one expert, device against CPU:", json.dumps(self.info["parity"]))
        save(self.path, self.info)
        if not all(v["ok"] for v in self.info["parity"].values()):
            raise RuntimeError("the device kernel is wrong here: no times")

    def measure(self, layout, order, counts, K, covers, steps, serial_steps, params, vram_bytes):
        info, m = self.info, layout.meta
        pooled = hasattr(layout, "pool")
        cold_bytes = (m["experts"] - m["H"])*m["layers"]*m["expert_bytes"]
        if pooled:
            print(f"provisional: synthetic pool {layout.distinct*m['expert_bytes']/1e9:.3f} GB vs real cold {cold_bytes/1e9:.3f} GB")
        info["provisional"] = pooled
        ids = sample(inclusion(order, counts, "heldout")[:m["layers"]], order, 1, 1, 11)
        check_hot = HotKernel(m["n"], m["ff"], TOP, self.device, self.launch) if self.launch else HotTorch(m["n"], m["ff"])
        check = verify_step(layout, self.cold, self.dev, check_hot, params, torch.from_numpy(ids[0]).to(self.device))
        info.setdefault("step_parity", []).append(check)
        save(self.path, info)
        if not check["ok"]:
            raise RuntimeError(f"step parity failed: {check}")
        for k in K:
            hot = HotKernel(m["n"], m["ff"], TOP*k, self.device, self.launch) if self.launch else HotTorch(m["n"], m["ff"])
            for cover in covers:
                r = bench(layout, self.cold, self.dev, hot, cover, order, counts, k, steps, serial_steps, params=params)
                r.update(provisional=pooled, pool_bytes=info["distinct_bytes"] if pooled else None, real_cold_bytes=cold_bytes)
                r["hot_kernel"], r["real_vram_bytes"] = hot.name, vram_bytes
                r["real_weights_fit"] = vram_bytes < 0.95*self.vram if self.vram else None
                r["seconds_since_start"] = time.perf_counter() - self.begin
                if not info["results"]:
                    print(f"first result after {r['seconds_since_start']:.0f} s\n{HEAD}")
                if self.device == "cuda":
                    info.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
                info["results"].append(r)
                show(r)
                print(f"untraced median {r['step_ms']:.3f} ms, range {min(r['untraced_blocks_ms']):.3f}–{max(r['untraced_blocks_ms']):.3f} ms")
                if k == 1 and cover == "heldout" and "contract_row" not in info:
                    info.update(contract(r, m))
                save(self.path, info)

    def finish(self):
        info = self.info
        if "contract_row" in info:
            rate = info["cold_GBs"]
            print(f"informational model only: cold_GBs={'-' if rate is None else f'{rate:.1f}'} gpu_ms_layer={info['gpu_ms_layer']:.4f} "
                  f"sync_ms_layer={info['sync_ms_layer']:.4f}, its model by the measured step: {info['modelled_to_measured']:.3f}")
        print(f"ms are per step of K tokens; {info['label']}; missing: " + "; ".join(MISSING))
        save(self.path, info)
        return info


REAL = "real weights, sampled routing"


def run(layout, device="cuda", K=(1, 2, 4, 8), steps=16, json_path=None, cover=("heldout", "insample"), serial_steps=4,
        threads=None, torch_threads=None, isa=None, hot="kernel", counts=None):
    """Benchmarks a layout of stage.load at its own H and returns what it writes to json_path after every row.

    The experts are used where they are. counts: uses by [layer, expert], the capture's by default.
    Call it from one Python thread, with nothing else running; that thread gets all its CPUs back."""
    m, (n, ff, layers) = layout.meta, (layout.meta[k] for k in ("n", "ff", "layers"))
    if m["format"] != "r3" or m["expert_bytes"] != expert_size(n, ff) or m["expert_bytes"] % 64:
        raise ValueError(f"not a layout of 64-byte r3 experts: {m}")
    for l in range(layers):
        for side, count in ((layout.hot[l], m["H"]), (layout.cold[l], m["experts"] - m["H"])):
            if not torch.is_tensor(side) or side.shape != (count, m["expert_bytes"]) or not side.is_contiguous():
                raise ValueError(f"layer {l}: not a contiguous torch tensor [{count}, {m['expert_bytes']}]")
        if layout.hot[l].device.type != device or layout.cold[l].device.type != "cpu":
            raise ValueError(f"layer {l}: hot experts on {layout.hot[l].device}, cold on {layout.cold[l].device}, want {device} and cpu")
        if layout.cold[l].numel() and layout.cold[l].data_ptr() % 64:
            raise ValueError(f"layer {l}: cold experts are not 64-byte aligned")
    order, counts = layout.rank, load_rank()[1][:layers] if counts is None else counts
    b = Bench(REAL, device, json_path, threads, torch_threads, isa, hot)
    try:
        b.headline(m)
        some = {}
        if m["H"] < m["experts"]:
            some["cold, layer 0"] = layout.cold[0][0]
        if m["H"]:
            some[f"hot, layer {layers - 1}"] = host_bytes(m["expert_bytes"]).copy_(layout.hot[-1][0])
        b.check(some, n, ff)
        params, made = Engine.bind_all(layout, device)
        dense = {t.data_ptr(): t.numel()*t.element_size() for _, _, t in layout.dense.values()}
        b.info.update(H=m["H"], converted_dense_bytes=made, layout_dense_bytes=sum(dense.values()),
                      layout_hot_bytes=m["H"]*layers*m["expert_bytes"], layout_cold_bytes=(m["experts"] - m["H"])*layers*m["expert_bytes"],
                      stage=getattr(layout, "stats", {}))
        print(f"H={m['H']}; F32 matrices made BF16: {made/1e6:.1f} MB, nothing else copied")
        b.measure(layout, order, counts, K, cover, steps, serial_steps, params,
                  b.info["layout_hot_bytes"] + b.info["layout_dense_bytes"] + made)
        return b.finish()
    finally:
        b.close()


def main():
    numbers = lambda s: [int(v) for v in s.split(",")]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0] + " Synthetic weights; run() takes real ones.")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--H", type=numbers, default=[110, 142, 0, 64, 384], help="hot experts of a layer, in this order")
    ap.add_argument("--K", type=numbers, default=[1, 2, 4, 8], help="tokens of a step")
    ap.add_argument("--cover", default="heldout,insample")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--serial-steps", type=int, default=4)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--distinct", type=int, help="experts of the pool; by default 640, or what fits")
    ap.add_argument("--full", action="store_true", help="every expert has its own bytes: up to 221 GB of RAM and VRAM")
    ap.add_argument("--dense-layers", type=int, help="layers with dense weights of their own: all on a GPU, 1 on a CPU")
    ap.add_argument("--threads", type=int, help="threads for the cold experts")
    ap.add_argument("--torch-threads", type=int)
    ap.add_argument("--isa", choices=("scalar", "avx2", "avx512vnni"))
    ap.add_argument("--hot", choices=("kernel", "torch"), default="kernel")
    ap.add_argument("--tiny", action="store_true", help="n=128, ff=64: a test of the program")
    ap.add_argument("--json", default="mode_b.json")
    a = ap.parse_args()
    n, ff = (128, 64) if a.tiny else (5120, 2304)
    size = expert_size(n, ff)
    order, counts = load_rank()
    b = Bench("synthetic", a.device, a.json, a.threads, a.torch_threads, a.isa, a.hot)
    info = b.info
    dense_layers = a.dense_layers or (a.layers if a.device == "cuda" else 1)
    shapes = TINY if a.tiny else {}
    dense_bytes = 2*sum(r*c for r, c in dense_shapes(n, ff, 384, **shapes).values() if r > 1)
    if a.distinct is None and not a.full:
        most = 0.5*(available_bytes() - (0 if b.vram else dense_layers*dense_bytes))/size
        if b.vram:
            most = min(most, (0.9*b.vram - dense_layers*dense_bytes)/size)
        a.distinct = max(8, min(640, int(most)))
    own = a.layers*384 if a.full else a.distinct
    info.update(distinct_experts=own, distinct_bytes=own*size, dense_layers_distinct=dense_layers, dense_bytes_per_layer=dense_bytes)
    b.headline(dict(n=n, ff=ff, layers=a.layers, expert_bytes=size))
    print(f"experts with bytes of their own: {own} ({own*size/1e9:.1f} GB, L3 {info['last_level_cache']/1e9:.2f} GB); "
          f"dense {dense_bytes/1e6:.0f} MB a layer, {dense_layers} distinct")
    if own*size < 4*info["last_level_cache"]:
        print("WARNING: the pool is not much larger than the caches, so cold times are too good")
    pool = None if a.full else Synthetic.make_pool(b.cold, a.distinct, n, ff, a.device)
    if pool:
        one = pool[0][0]
    else:
        one = host_bytes(size)
        b.cold.fill(one.data_ptr(), [0], n, ff)
    b.check({"synthetic": one}, n, ff)
    kept = params = None
    for h in a.H:
        layout = Synthetic(b.cold, order, h, n, ff, a.layers, device=a.device, distinct=a.distinct, full=a.full,
                           dense_layers=dense_layers if kept is None else 0, shapes=shapes, pool=pool)
        if kept is None:
            kept = layout.dense
            params = Engine.bind_all(layout, a.device)[0]
        layout.dense = kept
        b.measure(layout, order, counts, a.K, a.cover.split(","), a.steps, a.serial_steps, params,
                  h*a.layers*size + a.layers*dense_bytes)
        del layout
    same = {}
    for r in info["results"]:
        same.setdefault((r["K"], r["cover"]), set()).add(r["digest"])
    info["same_bits_for_every_H"] = all(len(v) == 1 for v in same.values())
    print(f"same bits for every H: {info['same_bits_for_every_H']}")
    b.finish()
    b.close()


if __name__ == "__main__":
    main()
