"""Zero-disk-weight streamer for DeepSeek-V4.1-Flash-1214 on Google Colab (G4 / H100).

Streams pinned GGUF shards from Hugging Face (or a custom HTTP source) directly
into host RAM and device VRAM pack buffers without writing model weights to disk.
Only the bit-exact 202.76 GB packed Engram (ENGRAM8) is staged on disk via
``blood.fleet.fetch.fill``, in a process of its own (``stage_engram``, or ``load``).

IMPORTANT: Routed experts are repacked on the fly from GGUF MXFP4 (4.25 bits/weight)
to BITS3 (3.25 bits/weight, ``experts.fast_pack3`` in ``blood/engine/experts_fast.blood``).
This BITS3 repacking is LOSSY by design; only the ENGRAM8 table is lossless.

Fixed layout interface returned by ``stage.load(plan, device, source=...)``:
  layout.meta: dict(layers, experts, n, ff, format='r3', expert_bytes, H)
  layout.rank[L]: list of ``experts`` expert ids, hottest first
  layout.hot[L]: uint8 tensor [H, expert_bytes] on ``device``
  layout.cold[L]: uint8 tensor [experts - H, expert_bytes] in host RAM, 64-byte aligned
  layout.slot(L, e) -> ('hot' | 'cold', row)
  layout.dense: dict[name -> (dtype_str, shape_tuple, tensor_on_device)]

``torch`` is imported lazily so ``plan``, ``dry-run``, and numpy-backed tests work
without PyTorch installed.
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
import concurrent.futures
import contextlib
import ctypes
from dataclasses import dataclass, field
import gc
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request

import numpy as np

from blood.colab.canary import available_ram, cgroups, read
from blood.fleet import fetch as fleet_fetch
from blood.fleet import plan as fleet_plan

GB = 1_000_000_000
GIB = 1 << 30
MIB = 1 << 20

BITS3 = 3

# Default reserves from real model / runtime measurements (decimal bytes).
# engine/layer/layer.blood row_layout and Shared.comp: four source layers,
# FP16 compressed keys + index keys, and a separate 128-key window per layer.
CONTEXT_POSITIONS = 210_000
COMPRESSED_ROWS = sum(CONTEXT_POSITIONS//ratio for ratio in (2, 2, 2, 1))
DEFAULT_KV_RESERVE = 2*(COMPRESSED_ROWS*(512 + 128) + 40*128*512)
DEFAULT_DSPINE2_RESERVE = 5_980_000_000  # 5.98 GB DSpine2 fast4_r3 in memory
DEFAULT_VRAM_WORKSPACE = 2_000_000_000   # 2.00 GB GPU workspace / CUDA runtime
GPU_PAGE = 2 << 20                       # a layer's hot experts take whole ones on the GPU
DEFAULT_RAM_WORKSPACE = 4_000_000_000    # 4.00 GB host OS / Python / runtime
DEFAULT_DISK_RESERVE = 10_000_000_000    # 10.00 GB disk headroom beside packed Engram

# Hugging Face allows 3,000 file requests per 5 minutes and address, so ask for few large ranges.
DEFAULT_CHUNK_BYTES = 128 * MIB
DEFAULT_WORKERS = 6
DEFAULT_MAX_INFLIGHT = 6                 # 6 x 128 MiB = 0.81 GB in flight
DEFAULT_ENGRAM_WORKERS = 4
CUDA_RUNTIME = 1_000_000_000             # most of the VRAM workspace the CUDA context may already hold
ENGRAM_RUNTIME = 200_000_000             # Python and numpy of the Engram process
PROGRESS_SECONDS = 8

REPO = Path(__file__).resolve().parents[2]
RANK_PATH = Path(__file__).with_name('expert_rank.json')
PACK3_C_PATH = Path(__file__).with_name('pack3.c')

PRESETS = {
    'g4': {
        'label': 'Colab G4 (96 GB VRAM, 180 GB RAM, 235 GB disk)',
        'vram_bytes': 96 * GB,
        'ram_bytes': 180 * GB,
        'disk_bytes': 235 * GB,
    },
    'h100': {
        'label': 'Colab H100 (80 GB VRAM, 167 GB RAM, 235 GB disk)',
        'vram_bytes': 80 * GB,
        'ram_bytes': 167 * GB,
        'disk_bytes': 235 * GB,
    },
}

_PACK3_LIB = None
_PACK3_LOCK = threading.Lock()

_ROUTED_RE = re.compile(r'^blk\.(\d+)\.ffn_(gate|down|up)_exps\.weight$')
_KIND_ORDER = {'gate': 0, 'down': 1, 'up': 2}
_BASENAME_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9._-]*')
_DENSE_DTYPES = {'F32': np.float32, 'BF16': np.uint16}


class BudgetError(ValueError):
    """Raised when the requested staging configuration does not fit hardware limits."""

    def __init__(self, message: str, shortfalls: dict[str, int] | None = None):
        super().__init__(message)
        self.shortfalls = shortfalls or {}


def fast_size(kind: int, rows: int, cols: int) -> int:
    """Exact port of ``experts.fast_size`` from ``blood/engine/experts_fast.blood``."""
    if kind != BITS3:
        raise ValueError(f'unsupported fast_size kind={kind}; expected BITS3 ({BITS3})')
    if rows <= 0 or cols <= 0 or (rows % 16) != 0 or (cols % 32) != 0:
        raise ValueError(f'invalid matrix shape ({rows}, {cols}) for BITS3')
    return (rows // 16) * (cols // 32) * 208


def mxfp4_size(rows: int, cols: int) -> int:
    """Byte size of a raw GGUF MXFP4 matrix [rows, cols]."""
    if rows <= 0 or cols <= 0 or (cols % 32) != 0:
        raise ValueError(f'invalid MXFP4 matrix shape ({rows}, {cols})')
    return rows * (cols // 32) * 17


# ---- C pack3 runtime compiler (mirrors blood/fleet/fetch.py) ----

def _verify_private_dir(path: str) -> None:
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f'unsafe pack3 build dir (not a directory): {path}')
    if hasattr(os, 'geteuid') and st.st_uid != os.geteuid():
        raise RuntimeError(f'unsafe pack3 build dir ownership: {path}')
    if (st.st_mode & 0o777) != 0o700:
        raise RuntimeError(f'unsafe pack3 build dir mode {oct(st.st_mode & 0o777)}: {path}')


def get_pack3_lib():
    """The compiled ``pack3.c``. The first caller builds it, others wait. Raises if it cannot be built."""
    global _PACK3_LIB
    with _PACK3_LOCK:
        if _PACK3_LIB is None:
            _PACK3_LIB = _build_pack3_lib()
        return _PACK3_LIB


def _build_pack3_lib():
    cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not cc:
        raise RuntimeError('no C compiler (cc/gcc/clang) found to compile pack3.c')
    priv_dir = tempfile.mkdtemp(prefix='pack3_c_')
    try:
        _verify_private_dir(priv_dir)
        so_path = Path(priv_dir) / 'pack3.so'
        # Try OpenMP first; fall back cleanly to single-threaded build if unavailable.
        for extra_flags in (['-fopenmp'], []):
            proc = subprocess.run(
                [cc, '-O3', '-ffp-contract=off', *extra_flags,
                 '-shared', '-fPIC', str(PACK3_C_PATH), '-o', str(so_path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if proc.returncode == 0:
                break
        else:
            raise RuntimeError(f"failed to compile pack3.c: {proc.stderr.decode('utf-8', errors='replace')}")
        _verify_private_dir(priv_dir)
        lib = ctypes.CDLL(str(so_path))
        lib.pack3_init.argtypes = []
        lib.pack3_init.restype = None
        lib.pack3_has_openmp.argtypes = []
        lib.pack3_has_openmp.restype = ctypes.c_int
        for pack in (lib.pack3_from_mxfp4, lib.pack3_from_file4):
            pack.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            pack.restype = ctypes.c_int
        lib.pack3_init()
    except BaseException:
        shutil.rmtree(priv_dir, ignore_errors=True)
        raise
    atexit.register(shutil.rmtree, priv_dir, True)
    return lib


def _usable_cpus(root: Path = Path('/')) -> int:
    """CPUs in the affinity mask, or fewer if a CPU quota gives less: threads beyond it only get throttled."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    for v2, group in cgroups('cpu', root):
        most, period = (read(group / 'cpu.max').split() or ['max', '']) if v2 else (
            read(group / 'cpu.cfs_quota_us'), read(group / 'cpu.cfs_period_us'))
        if most.isdigit():
            cpus = min(cpus, max(1, math.ceil(int(most) / int(period))))
    return cpus


def pack3_from_mxfp4(
    src: np.ndarray | memoryview | bytes | bytearray,
    rows: int,
    cols: int,
    out: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    """Repack raw GGUF MXFP4 [rows, cols] into BITS3 (lossy by design)."""
    want_in = mxfp4_size(rows, cols)
    want_out = fast_size(BITS3, rows, cols)
    src_arr = np.frombuffer(src, dtype=np.uint8)
    if src_arr.size != want_in:
        raise ValueError(f'MXFP4 input size {src_arr.size} != expected {want_in}')
    if not src_arr.flags.c_contiguous:
        src_arr = np.ascontiguousarray(src_arr)
    if out is None:
        out_arr = np.empty(want_out, dtype=np.uint8)
    else:
        out_arr = out
        if out_arr.dtype != np.uint8 or out_arr.size != want_out or not out_arr.flags.c_contiguous:
            raise ValueError(f'out must be contiguous uint8 of size {want_out}')
    lib = get_pack3_lib()
    rc = lib.pack3_from_mxfp4(src_arr.ctypes.data, rows, cols, out_arr.ctypes.data, int(threads or _usable_cpus()))
    if rc != 0:
        raise RuntimeError(f'pack3_from_mxfp4 failed with rc={rc}')
    return out_arr


def pack3_from_file4(
    w: np.ndarray | memoryview | bytes | bytearray,
    rows: int,
    cols: int,
    out: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    """Repack FILE4 (ds.moe.pack4 output) [rows, cols] into BITS3 (lossy by design)."""
    want_in = mxfp4_size(rows, cols)
    want_out = fast_size(BITS3, rows, cols)
    w_arr = np.frombuffer(w, dtype=np.uint8)
    if w_arr.size != want_in:
        raise ValueError(f'FILE4 input size {w_arr.size} != expected {want_in}')
    if not w_arr.flags.c_contiguous:
        w_arr = np.ascontiguousarray(w_arr)
    if out is None:
        out_arr = np.empty(want_out, dtype=np.uint8)
    else:
        out_arr = out
        if out_arr.dtype != np.uint8 or out_arr.size != want_out or not out_arr.flags.c_contiguous:
            raise ValueError(f'out must be contiguous uint8 of size {want_out}')
    lib = get_pack3_lib()
    rc = lib.pack3_from_file4(w_arr.ctypes.data, rows, cols, out_arr.ctypes.data, int(threads or _usable_cpus()))
    if rc != 0:
        raise RuntimeError(f'pack3_from_file4 failed with rc={rc}')
    return out_arr


# ---- Source & Model Metadata ----

def default_source(
    base_url: str | None = None,
    engram_dir: str | Path | None = None,
    rank_path: str | Path | None = None,
) -> dict:
    """Build the default pinned source from ``blood.fleet.plan.index()`` and ``expert_rank.json``."""
    files, tensors = fleet_plan.index()
    rpath = Path(rank_path) if rank_path is not None else RANK_PATH
    rank_doc = json.loads(rpath.read_text())
    return {
        'files': files,
        'tensors': tensors,
        'rank': [list(row) for row in rank_doc['order']],
        'base_url': base_url or fleet_fetch.BASE,
        'check_etag': base_url is None,
        'engram_dir': Path(engram_dir) if engram_dir is not None else None,
    }


def _parse_shape(shape_str: str) -> tuple[int, ...]:
    return tuple(int(x) for x in shape_str.split(','))


def _inspect_source(source: dict) -> dict:
    """Validate and extract model dimensions, routed spans, dense spans, and engram metadata."""
    files = source['files']
    tensors = source['tensors']
    rank = source['rank']

    routed_by_part: dict[int, list[dict]] = {}
    dense_by_part: dict[int, list[dict]] = {}
    engram_tensors: list[dict] = []

    for f in files.values():
        # Names become URLs and paths in the Engram directory.
        if not _BASENAME_RE.fullmatch(f['name']):
            raise ValueError(f"file name is not a plain basename: {f['name']!r}")
    if len({f['name'] for f in files.values()}) != len(files):
        raise ValueError('duplicate file name in source')

    layers_set: set[int] = set()
    seen_lk: set[tuple[int, str]] = set()
    spans: dict[int, list[tuple[int, int, str]]] = {}
    names: set[str] = set()
    experts_val: int | None = None
    n_val: int | None = None
    ff_val: int | None = None

    for row in tensors:
        _, name, dtype, shape_str, num_s, at_s, size_s, group, layer_s, _ = row
        part = int(num_s) + 1
        at = int(at_s)
        size = int(size_s)
        shape = _parse_shape(shape_str)
        if part not in files:
            raise ValueError(f'tensor {name} references unknown part {part}')
        if size <= 0 or at < files[part]['header'] or at + size > files[part]['size']:
            raise ValueError(f'tensor {name} span [{at}, {at + size}) outside part {part}')
        if name in names:
            raise ValueError(f'duplicate tensor {name}')
        names.add(name)
        spans.setdefault(part, []).append((at, at + size, name))

        if group == 'routed_experts':
            m = _ROUTED_RE.match(name)
            if not m:
                raise ValueError(f'unexpected routed expert tensor name: {name}')
            if dtype != 'MXFP4':
                raise ValueError(f'unexpected routed expert dtype {dtype} for {name}')
            layer = int(m.group(1))
            kind = m.group(2)
            cols, rows, exp_count = shape
            if kind in ('gate', 'up'):
                cur_n, cur_ff = cols, rows
            else:
                cur_ff, cur_n = cols, rows
            if experts_val is None:
                experts_val, n_val, ff_val = exp_count, cur_n, cur_ff
            elif (experts_val, n_val, ff_val) != (exp_count, cur_n, cur_ff):
                raise ValueError(f'inconsistent routed expert shape on {name}: {shape}')
            expected_size = exp_count * mxfp4_size(rows, cols)
            if size != expected_size:
                raise ValueError(f'{name} size {size} != expected {expected_size}')
            if (layer, kind) in seen_lk:
                raise ValueError(f'duplicate routed expert tensor {name}: layer {layer} already has its {kind}')
            layers_set.add(layer)
            seen_lk.add((layer, kind))
            routed_by_part.setdefault(part, []).append({
                'name': name,
                'part': part,
                'layer': layer,
                'kind': kind,
                'kind_idx': _KIND_ORDER[kind],
                'rows': rows,
                'cols': cols,
                'experts': exp_count,
                'at': at,
                'end': at + size,
                'size': size,
                'raw_matrix_bytes': mxfp4_size(rows, cols),
                'packed_matrix_bytes': fast_size(BITS3, rows, cols),
            })
        elif group == 'engram':
            engram_tensors.append({
                'name': name,
                'part': part,
                'dtype': dtype,
                'shape': shape,
                'at': at,
                'end': at + size,
                'size': size,
            })
        else:
            if dtype not in _DENSE_DTYPES:
                raise ValueError(f'unsupported dense dtype {dtype} for {name}')
            if size != math.prod(shape) * np.dtype(_DENSE_DTYPES[dtype]).itemsize:
                raise ValueError(f'{name} size {size} does not match {dtype} {shape}')
            dense_by_part.setdefault(part, []).append({
                'name': name,
                'part': part,
                'dtype': dtype,
                'shape': shape,
                'at': at,
                'end': at + size,
                'size': size,
                'group': group,
            })

    if not layers_set or experts_val is None or n_val is None or ff_val is None:
        raise ValueError('source has no routed_experts tensors')
    layers = len(layers_set)
    if layers_set != set(range(layers)):
        raise ValueError(f'routed expert layers must be 0..{layers - 1}')
    if len(rank) != layers:
        raise ValueError(f'rank has {len(rank)} layers, expected {layers}')
    expected_ids = set(range(experts_val))
    for L, order in enumerate(rank):
        if len(order) != experts_val or set(order) != expected_ids:
            raise ValueError(f'rank[{L}] is not a permutation of 0..{experts_val - 1}')

    for part, found in spans.items():
        found.sort()
        for (_, end, a), (at, _, b) in zip(found, found[1:]):
            if at < end:
                raise ValueError(f'tensors {a} and {b} overlap in part {part}')

    for p in routed_by_part:
        routed_by_part[p].sort(key=lambda t: t['at'])
    for p in dense_by_part:
        dense_by_part[p].sort(key=lambda t: t['at'])

    # Exactly one gate, down and up for every layer: a second one was refused above.
    for L in range(layers):
        for k in ('gate', 'down', 'up'):
            if (L, k) not in seen_lk:
                raise ValueError(f'missing routed expert tensor blk.{L}.ffn_{k}_exps.weight')

    engram_part = engram_tensors[0]['part'] if engram_tensors else None
    if len(engram_tensors) > 1:
        raise ValueError('expected at most one engram tensor')

    return {
        'layers': layers,
        'experts': experts_val,
        'n': n_val,
        'ff': ff_val,
        'routed_by_part': routed_by_part,
        'dense_by_part': dense_by_part,
        'engram_tensor': engram_tensors[0] if engram_tensors else None,
        'engram_part': engram_part,
    }


# ---- Planning & Exact Byte Budget ----

@dataclass
class StagePlan:
    label: str
    layers: int
    experts: int
    n: int
    ff: int
    H: int
    expert_bytes: int
    gate_bytes: int
    down_bytes: int
    up_bytes: int
    raw_matrix_bytes: int

    # Hardware limits
    vram_limit: int
    ram_limit: int
    disk_limit: int

    # Reserves
    context_positions: int | None
    vram_bind: int
    kv_reserve: int
    dspine2_reserve: int
    vram_workspace: int
    ram_workspace: int
    disk_reserve: int

    # Computed peaks & breakdowns
    vram_dense: int
    vram_hot_experts: int
    vram_peak: int
    ram_cold_experts: int
    ram_inflight_network: int
    ram_pack_stage: int
    ram_max_dense_tensor: int
    ram_engram_inflight: int
    ram_peak: int
    disk_weights: int
    disk_engram_packed: int
    disk_engram_overhead: int
    disk_peak: int

    # Network traffic
    network_weights_bytes: int
    network_engram_bytes: int
    network_total_bytes: int

    # Streaming config
    chunk_bytes: int
    workers: int
    max_inflight: int
    engram_mode: str
    engram_workers: int
    engram_part: int | None
    engram_dir: Path | None

    # Per-shard schedule & buffers
    shards: list[dict] = field(default_factory=list)
    buffers: list[dict] = field(default_factory=list)
    fits: bool = True
    shortfalls: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    # Bound source (not serialized in JSON summary)
    source: dict = field(default_factory=dict, repr=False)
    inspected: dict = field(default_factory=dict, repr=False)


def plan(
    *,
    preset: str | None = None,
    vram_bytes: int | None = None,
    ram_bytes: int | None = None,
    disk_bytes: int | None = None,
    H: int | None = None,
    source: dict | None = None,
    kv_reserve_bytes: int = DEFAULT_KV_RESERVE,
    dspine2_reserve_bytes: int = DEFAULT_DSPINE2_RESERVE,
    vram_workspace_bytes: int = DEFAULT_VRAM_WORKSPACE,
    ram_workspace_bytes: int = DEFAULT_RAM_WORKSPACE,
    disk_reserve_bytes: int = DEFAULT_DISK_RESERVE,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    workers: int = DEFAULT_WORKERS,
    max_inflight: int = DEFAULT_MAX_INFLIGHT,
    engram_mode: str = 'after',
    engram_workers: int | None = None,
    engram_dir: str | Path | None = None,
    strict: bool = True,
) -> StagePlan:
    """Compute exact byte budgets for zero-disk-weight staging.

    Raises ``BudgetError`` (naming exact shortfalls) when ``strict=True`` and
    VRAM, host RAM, or disk cannot fit the plan.
    """
    if preset is not None:
        key = preset.lower()
        if key not in PRESETS:
            raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
        pdef = PRESETS[key]
        label = pdef['label']
        vram_limit = pdef['vram_bytes'] if vram_bytes is None else int(vram_bytes)
        ram_limit = pdef['ram_bytes'] if ram_bytes is None else int(ram_bytes)
        disk_limit = pdef['disk_bytes'] if disk_bytes is None else int(disk_bytes)
    else:
        if vram_bytes is None or ram_bytes is None or disk_bytes is None:
            raise ValueError('provide either preset or all of vram_bytes, ram_bytes, disk_bytes')
        label = f'Custom ({vram_bytes / GB:.2f} GB VRAM, {ram_bytes / GB:.2f} GB RAM, {disk_bytes / GB:.2f} GB disk)'
        vram_limit = int(vram_bytes)
        ram_limit = int(ram_bytes)
        disk_limit = int(disk_bytes)

    if engram_mode not in ('after', 'parallel', 'skip'):
        raise ValueError(f'invalid engram_mode={engram_mode!r}; expected after|parallel|skip')
    if chunk_bytes <= 0 or workers <= 0 or max_inflight <= 0:
        raise ValueError('chunk_bytes, workers, and max_inflight must be positive')

    src = source if source is not None else default_source(engram_dir=engram_dir)
    inspected = _inspect_source(src)
    files = src['files']

    layers = inspected['layers']
    experts = inspected['experts']
    n = inspected['n']
    ff = inspected['ff']

    gate_bytes = fast_size(BITS3, ff, n)
    down_bytes = fast_size(BITS3, n, ff)
    up_bytes = fast_size(BITS3, ff, n)
    expert_bytes = gate_bytes + down_bytes + up_bytes
    if expert_bytes % 64 != 0:
        raise ValueError(f'expert_bytes={expert_bytes} is not a multiple of 64, so rows would not be 64-byte aligned')
    raw_matrix_bytes = mxfp4_size(ff, n)

    dense_tensors = [t for ts in inspected['dense_by_part'].values() for t in ts]
    vram_dense = sum(t['size'] for t in dense_tensors)
    ram_max_dense_tensor = max((t['size'] for t in dense_tensors), default=0)

    # Engine.bind retains the original F32 tensors alongside BF16 matrices.
    converted = ('hc_attn_fn.weight', 'hc_ffn_fn.weight', 'ffn_gate_inp.weight')
    vram_bind = sum(t['size']//2 for t in dense_tensors
                    if t['dtype'] == 'F32' and t['name'].startswith('blk.') and t['name'].endswith(converted))
    vram_reserves = vram_bind + kv_reserve_bytes + dspine2_reserve_bytes + vram_workspace_bytes
    avail_vram_for_experts = vram_limit - vram_dense - vram_reserves

    if H is None:
        if avail_vram_for_experts <= 0:
            chosen_H = 0
        else:
            chosen_H = min(experts, avail_vram_for_experts // layers // GPU_PAGE * GPU_PAGE // expert_bytes)
    else:
        chosen_H = int(H)
        if not (0 <= chosen_H <= experts):
            raise ValueError(f'H={chosen_H} out of range [0, {experts}]')

    vram_hot_experts = layers * _slab_bytes(chosen_H, expert_bytes)
    vram_peak = vram_dense + vram_hot_experts + vram_reserves

    # Engram accounting
    engram_part = inspected['engram_part']
    engram_tensor = inspected['engram_tensor']
    engram_workers_eff = int(engram_workers) if engram_workers is not None else DEFAULT_ENGRAM_WORKERS
    if engram_tensor is not None and engram_mode != 'skip':
        disk_engram_packed = len(_engram_header(engram_tensor)) + sum(
            _packed_len(b - a) for a, b in _engram_ranges(files[engram_part]))
        # 4 KiB sparse header block + ~2 MiB receipt journal headroom
        disk_engram_overhead = 4096 + 2 * MIB
        disk_peak = disk_engram_packed + disk_engram_overhead + disk_reserve_bytes
        ram_engram_inflight = _engram_ram(files[engram_part], engram_workers_eff)
    else:
        disk_engram_packed = 0
        disk_engram_overhead = 0
        disk_peak = 0
        ram_engram_inflight = 0

    # Host RAM peak across all phases:
    # Phase A (metadata + dense part 9, before cold experts are allocated):
    #   max_dense_tensor + inflight_network + ram_workspace (+ engram_inflight if parallel)
    #   On numpy/cpu the dense and hot tensors are host RAM too: load() adds them.
    # Phase B (routed experts parts 2-7, cold experts allocated):
    #   cold_experts + inflight_network + pack_stage + ram_workspace (+ engram_inflight if parallel)
    # Phase C (engram 'after', cold experts resident in RAM):
    #   cold_experts + engram_inflight + ram_workspace
    ram_cold_experts = layers * (experts - chosen_H) * expert_bytes
    ram_inflight_network = max_inflight * chunk_bytes
    ram_pack_stage = raw_matrix_bytes + max(gate_bytes, down_bytes, up_bytes)

    parallel_engram_ram = ram_engram_inflight if engram_mode == 'parallel' else 0
    after_engram_ram = ram_engram_inflight if engram_mode == 'after' else 0

    ram_phase_dense = ram_max_dense_tensor + ram_inflight_network + ram_workspace_bytes + parallel_engram_ram
    ram_phase_routed = ram_cold_experts + ram_inflight_network + ram_pack_stage + ram_workspace_bytes + parallel_engram_ram
    ram_phase_engram = ram_cold_experts + after_engram_ram + ram_workspace_bytes
    ram_peak = max(ram_phase_dense, ram_phase_routed, ram_phase_engram)

    # Network bytes
    network_weights_bytes = sum(
        f['size'] for p, f in files.items() if p != engram_part
    )
    network_engram_bytes = (
        files[engram_part]['size'] if (engram_part is not None and engram_mode != 'skip') else 0
    )
    network_total_bytes = network_weights_bytes + network_engram_bytes

    # Shard schedule (order: metadata shards -> dense shards -> routed shards -> engram shard)
    routed_parts = sorted(inspected['routed_by_part'].keys())
    dense_parts = sorted(inspected['dense_by_part'].keys())
    meta_parts = sorted(
        p for p in files
        if p != engram_part and p not in routed_parts and p not in dense_parts
    )

    shards = []
    for role, part_list in (
        ('metadata', meta_parts),
        ('dense', dense_parts),
        ('routed', routed_parts),
    ):
        for p in part_list:
            f = files[p]
            nchunks = max(1, math.ceil(f['size'] / chunk_bytes))
            ranges = [
                (a, min(a + chunk_bytes, f['size']))
                for a in range(0, f['size'], chunk_bytes)
            ]
            shards.append({
                'part': p,
                'role': role,
                'name': f['name'],
                'size': f['size'],
                'header': f['header'],
                'sha': f['sha'],
                'chunk_bytes': chunk_bytes,
                'num_chunks': nchunks,
                'ranges': ranges,
                'to_disk': False,
            })

    if engram_part is not None and engram_mode != 'skip':
        f = files[engram_part]
        e_ranges = [(0, f['header']), *_engram_ranges(f)]
        shards.append({
            'part': engram_part,
            'role': 'engram',
            'name': f['name'],
            'size': f['size'],
            'header': f['header'],
            'sha': f['sha'],
            'chunk_bytes': e_ranges[1][1] - e_ranges[1][0],
            'num_chunks': len(e_ranges),
            'ranges': e_ranges,
            'to_disk': True,
            'packed_disk_bytes': disk_engram_packed,
        })

    buffers = [
        {'name': 'hot_experts', 'location': 'vram', 'bytes': vram_hot_experts,
         'shape': f'{layers} x [{chosen_H}, {expert_bytes}] uint8'},
        {'name': 'dense_tensors', 'location': 'vram', 'bytes': vram_dense,
         'shape': f'{len(dense_tensors)} tensors (BF16/F32)'},
        {'name': 'bind_copies', 'location': 'vram', 'bytes': vram_bind, 'shape': 'BF16 copies of F32 matrices'},
        {'name': 'vram_reserves', 'location': 'vram', 'bytes': vram_reserves - vram_bind,
         'shape': f'KV {kv_reserve_bytes/GB:.2f} GB + DSpine2 {dspine2_reserve_bytes/GB:.2f} GB + ws {vram_workspace_bytes/GB:.2f} GB'},
        {'name': 'cold_experts', 'location': 'ram', 'bytes': ram_cold_experts,
         'shape': f'{layers} x [{experts - chosen_H}, {expert_bytes}] uint8 (64B aligned)'},
        {'name': 'inflight_network', 'location': 'ram', 'bytes': ram_inflight_network,
         'shape': f'{max_inflight} x {chunk_bytes // MIB} MiB bounded window'},
        {'name': 'pack3_stage', 'location': 'ram', 'bytes': ram_pack_stage,
         'shape': f'raw {raw_matrix_bytes} B + packed {max(gate_bytes, down_bytes, up_bytes)} B'},
        {'name': 'dense_stage', 'location': 'ram (phase A only)', 'bytes': ram_max_dense_tensor,
         'shape': 'largest single dense tensor staging'},
        {'name': 'engram_inflight', 'location': f'ram ({engram_mode})', 'bytes': ram_engram_inflight,
         'shape': f'{engram_workers_eff} workers x (raw + 4 x packed chunk)'},
        {'name': 'engram_packed', 'location': 'disk', 'bytes': disk_engram_packed,
         'shape': 'ENGRAM8 lossless packed file (.engram8)'},
    ]

    shortfalls: dict[str, int] = {}
    if vram_peak > vram_limit:
        shortfalls['vram'] = vram_peak - vram_limit
    if ram_peak > ram_limit:
        shortfalls['ram'] = ram_peak - ram_limit
    if disk_peak > disk_limit:
        shortfalls['disk'] = disk_peak - disk_limit
    fits = len(shortfalls) == 0

    warnings: list[str] = []
    if layers == 40 and experts == 384:
        dense_cost_h = vram_dense / (layers * expert_bytes)
        if chosen_H < 110:
            warnings.append(
                f'HONEST FLAG: H={chosen_H} is BELOW the 110-142 target range. '
                f'Dense BF16/F32 ({vram_dense/GB:.2f} GB) alone costs {dense_cost_h:.1f} hot experts/layer '
                f'(plus {vram_reserves/GB:.2f} GB for DSpine2+KV+workspace = {vram_reserves/(layers*expert_bytes):.1f} experts/layer).'
            )
        elif chosen_H < 142:
            warnings.append(
                f'HONEST FLAG: H={chosen_H} is inside 110-142 but below 142. '
                f'Dense BF16/F32 ({vram_dense/GB:.2f} GB) costs {dense_cost_h:.1f} hot experts/layer; '
                f'with DSpine2 ({dspine2_reserve_bytes/GB:.2f} GB) + KV ({kv_reserve_bytes/GB:.2f} GB) + '
                f'workspace ({vram_workspace_bytes/GB:.2f} GB), max H is {chosen_H}.'
            )
        if 'ram' in shortfalls:
            min_h_ram = experts - max(0, ram_limit - (ram_peak - ram_cold_experts)) // (layers * expert_bytes)
            warnings.append(
                f'RAM SHORTFALL: cold experts at H={chosen_H} need {ram_cold_experts/GB:.2f} GB '
                f'(peak {ram_peak/GB:.2f} GB vs {ram_limit/GB:.2f} GB limit). '
                f'Would need H>={min_h_ram} (not enough VRAM) or GiB-sized host RAM / quantized dense tensors.'
            )

    resolved_engram_dir = (
        Path(engram_dir) if engram_dir is not None
        else src.get('engram_dir')
    )

    sp = StagePlan(
        label=label,
        layers=layers,
        experts=experts,
        n=n,
        ff=ff,
        H=chosen_H,
        expert_bytes=expert_bytes,
        gate_bytes=gate_bytes,
        down_bytes=down_bytes,
        up_bytes=up_bytes,
        raw_matrix_bytes=raw_matrix_bytes,
        vram_limit=vram_limit,
        ram_limit=ram_limit,
        disk_limit=disk_limit,
        context_positions=CONTEXT_POSITIONS if kv_reserve_bytes == DEFAULT_KV_RESERVE else None,
        vram_bind=vram_bind,
        kv_reserve=kv_reserve_bytes,
        dspine2_reserve=dspine2_reserve_bytes,
        vram_workspace=vram_workspace_bytes,
        ram_workspace=ram_workspace_bytes,
        disk_reserve=disk_reserve_bytes,
        vram_dense=vram_dense,
        vram_hot_experts=vram_hot_experts,
        vram_peak=vram_peak,
        ram_cold_experts=ram_cold_experts,
        ram_inflight_network=ram_inflight_network,
        ram_pack_stage=ram_pack_stage,
        ram_max_dense_tensor=ram_max_dense_tensor,
        ram_engram_inflight=ram_engram_inflight,
        ram_peak=ram_peak,
        disk_weights=0,
        disk_engram_packed=disk_engram_packed,
        disk_engram_overhead=disk_engram_overhead,
        disk_peak=disk_peak,
        network_weights_bytes=network_weights_bytes,
        network_engram_bytes=network_engram_bytes,
        network_total_bytes=network_total_bytes,
        chunk_bytes=chunk_bytes,
        workers=workers,
        max_inflight=max_inflight,
        engram_mode=engram_mode,
        engram_workers=engram_workers_eff,
        engram_part=engram_part,
        engram_dir=resolved_engram_dir,
        shards=shards,
        buffers=buffers,
        fits=fits,
        shortfalls=shortfalls,
        warnings=warnings,
        source=src,
        inspected=inspected,
    )

    if strict and not fits:
        parts = [f'{k}: short by {v:,} B ({v / GB:.2f} GB)' for k, v in shortfalls.items()]
        raise BudgetError(
            f'Plan for {label} (H={chosen_H}) does not fit — ' + '; '.join(parts),
            shortfalls=shortfalls,
        )
    return sp


def _fmt_gb(n: int) -> str:
    return f'{n / GB:7.2f} GB ({n / GIB:6.2f} GiB, {n:,} B)'


def format_plan(sp: StagePlan, verbose: bool = False) -> str:
    """Format a human-readable budget summary (and full ranges/buffers if verbose)."""
    weights = sum(s['num_chunks'] for s in sp.shards if not s['to_disk'])
    engram = sum(s['num_chunks'] for s in sp.shards if s['to_disk'])
    lines = [
        f'=== Stage Plan: {sp.label} ===',
        f'Model: {sp.layers} layers x {sp.experts} experts (n={sp.n}, ff={sp.ff}), format=r3 (BITS3, lossy by design)',
        f'Per expert: {sp.expert_bytes:,} B ({sp.expert_bytes / 1e6:.2f} MB) = gate {sp.gate_bytes:,} + down {sp.down_bytes:,} + up {sp.up_bytes:,}',
        f'Hot/Cold split: H={sp.H} hot in VRAM, {sp.experts - sp.H} cold in host RAM (64B aligned)',
        f'Status: {"FITS" if sp.fits else "REFUSED (DOES NOT FIT)"}',
        '',
        'VRAM budget:',
        f'  dense (BF16/F32): {_fmt_gb(sp.vram_dense)}',
        f'  hot experts ({sp.H}): {_fmt_gb(sp.vram_hot_experts)}',
        f'  bind BF16 copies: {_fmt_gb(sp.vram_bind)}',
        f'  KV reserve:       {_fmt_gb(sp.kv_reserve)} ({sp.context_positions or "custom"} positions)',
        f'  DSpine2 reserve:  {_fmt_gb(sp.dspine2_reserve)}',
        f'  workspace:        {_fmt_gb(sp.vram_workspace)}',
        f'  VRAM peak:        {_fmt_gb(sp.vram_peak)} / {sp.vram_limit / GB:.2f} GB',
        '',
        'Host RAM budget (peak incl. in-flight buffers):',
        f'  cold experts:     {_fmt_gb(sp.ram_cold_experts)}',
        f'  in-flight net:    {_fmt_gb(sp.ram_inflight_network)}',
        f'  pack3 staging:    {_fmt_gb(sp.ram_pack_stage)}',
        f'  dense staging*:   {_fmt_gb(sp.ram_max_dense_tensor)}  (*phase A, before cold alloc)',
        f'  engram in-flight: {_fmt_gb(sp.ram_engram_inflight)}  (mode={sp.engram_mode})',
        f'  RAM workspace:    {_fmt_gb(sp.ram_workspace)}',
        f'  RAM peak:         {_fmt_gb(sp.ram_peak)} / {sp.ram_limit / GB:.2f} GB',
        '',
        'Disk budget (zero model weights on disk):',
        f'  model weights:    {_fmt_gb(sp.disk_weights)}',
        f'  packed Engram:    {_fmt_gb(sp.disk_engram_packed)}',
        f'  Engram overhead:  {_fmt_gb(sp.disk_engram_overhead)}',
        f'  disk reserve:     {_fmt_gb(sp.disk_reserve if sp.disk_engram_packed else 0)}',
        f'  Disk peak:        {_fmt_gb(sp.disk_peak)} / {sp.disk_limit / GB:.2f} GB',
        '',
        'Network transfer:',
        f'  weights (1-7,9):  {_fmt_gb(sp.network_weights_bytes)}',
        f'  Engram (part 8):  {_fmt_gb(sp.network_engram_bytes)}',
        f'  Total network:    {_fmt_gb(sp.network_total_bytes)}',
        f'  Requests:         {weights:,} weights + {engram:,} Engram = {weights + engram:,} '
        '(Hugging Face allows 3,000 per 5 minutes and address)',
        f'  In flight:        {sp.max_inflight} ranges x {sp.chunk_bytes / MIB:g} MiB = '
        f'{sp.ram_inflight_network / GB:.2f} GB of weights',
    ]

    if sp.shortfalls:
        lines.append('')
        lines.append('SHORTFALLS:')
        for k, v in sp.shortfalls.items():
            lines.append(f'  {k.upper()}: short by {_fmt_gb(v)}')

    if sp.warnings:
        lines.append('')
        for w in sp.warnings:
            lines.append(f'WARNING: {w}')

    if verbose:
        lines.append('')
        lines.append('Buffers:')
        for b in sp.buffers:
            lines.append(f"  - {b['name']:18s} [{b['location']:18s}]: {b['bytes']:>15,} B  ({b['shape']})")
        lines.append('')
        lines.append('Shard streaming schedule (no network performed in dry-run):')
        for s in sp.shards:
            first_r = s['ranges'][0]
            last_r = s['ranges'][-1]
            dest = 'disk (.engram8)' if s['to_disk'] else 'RAM/VRAM only (zero disk)'
            lines.append(
                f"  part {s['part']} [{s['role']:8s}] {s['name']}: "
                f"{s['size']:,} B, {s['num_chunks']} ranges "
                f"([{first_r[0]}..{first_r[1]}) .. [{last_r[0]}..{last_r[1]})), "
                f"sha={s['sha'][:12]}..., dest={dest}"
            )
    return '\n'.join(lines)


# ---- Layout & Alignment ----

def _slab_bytes(rows: int, cols: int) -> int:
    return -(-rows * cols // GPU_PAGE) * GPU_PAGE


def _hot_slab(torch_mod, rows: int, cols: int, device):
    """One layer's hot experts, sized to fill whole 2 MiB allocator pages.

    A shorter slab leaves a gap at its end where PyTorch puts a small dense tensor,
    and then the whole slab (1.6 GiB) stays reserved after it is freed.
    """
    flat = torch_mod.empty(_slab_bytes(rows, cols), dtype=torch_mod.uint8, device=device)
    return flat[:rows * cols].view(rows, cols)


def _alloc_aligned_u8(rows: int, cols: int, align: int = 64) -> np.ndarray:
    """Allocate a 2D uint8 numpy array [rows, cols] whose data pointer is ``align``-byte aligned."""
    nbytes = rows * cols
    raw = np.empty(max(nbytes, align) + align, dtype=np.uint8)
    ptr = raw.ctypes.data
    offset = (align - (ptr % align)) % align
    if nbytes == 0:
        view = raw[offset : offset + align][:0].reshape((0, cols))
    else:
        view = raw[offset : offset + nbytes].reshape((rows, cols))
    if view.ctypes.data % align != 0:
        raise RuntimeError('failed to 64-byte align host buffer')
    return view


class StageLayout:
    """Loaded model layout matching the fixed interface for benchmark/engine workers."""

    def __init__(
        self,
        *,
        meta: dict,
        rank: list[list[int]],
        hot: list,
        cold: list,
        dense: dict,
        engram_path: Path | None = None,
        stats: dict | None = None,
    ):
        self.meta = meta
        self.rank = rank
        self.hot = hot
        self.cold = cold
        self.dense = dense
        self.engram_path = engram_path
        self.stats = stats or {}
        H = meta['H']
        self._slot_map: list[dict[int, tuple[str, int]]] = []
        for L, order in enumerate(rank):
            table = {}
            for pos, eid in enumerate(order):
                if pos < H:
                    table[eid] = ('hot', pos)
                else:
                    table[eid] = ('cold', pos - H)
            self._slot_map.append(table)

    def slot(self, layer: int, expert: int) -> tuple[str, int]:
        return self._slot_map[layer][expert]


# ---- Bounded-memory HTTP Range Streamer ----

class _Stopped(Exception):
    """The load was stopped while this range was being fetched."""


class _Transfer:
    """What the downloads of one load share: the stop signal, rate-limit waits, progress, a parallel Engram."""

    def __init__(self, total: int, max_attempts: int, backoff_base: float):
        self.total = total
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self.stop = threading.Event()
        self.engram: _EngramProcess | None = None
        self.resume_at = 0.0
        self.lock = threading.Lock()
        self.done = 0
        self.started = self.printed = time.monotonic()

    def sleep(self, seconds: float) -> None:
        if self.stop.wait(seconds):
            raise _Stopped

    def hold(self, seconds: float) -> None:
        """Nobody asks again until this has passed."""
        with self.lock:
            self.resume_at = max(self.resume_at, time.monotonic() + seconds * self.backoff_base)

    def await_turn(self, jitter: int) -> None:
        while (left := self.resume_at - time.monotonic()) > 0:
            self.sleep(left + (1 + jitter) * self.backoff_base)

    def check(self) -> None:
        """Called by the consumer all the time: raise if the Engram failed, report progress."""
        if self.engram is not None:
            self.engram.check()
        now = time.monotonic()
        if now - self.printed < PROGRESS_SECONDS:
            return
        self.printed = now
        rate = self.done / (now - self.started)
        eta = f'{(self.total - self.done) / rate:.0f} s' if rate else 'unknown'
        held = f', rate limited for {self.resume_at - now:.0f} s' if self.resume_at > now else ''
        engram = f' | Engram: {self.engram.last_line()}' if self.engram is not None else ''
        print(f'weights {self.done / GB:.2f} / {self.total / GB:.2f} GB, {rate / GB:.3f} GB/s, ETA {eta}{held}{engram}',
              flush=True)


def _download_range(
    url: str, file: dict, start: int, out: memoryview, net: _Transfer, check_etag: bool, timeout: float = 60.0,
) -> None:
    """Fill ``out`` with the file's bytes from ``start``, with retries, status 206 & length verification."""
    end = start + len(out)
    want_cr = f"bytes {start}-{end - 1}/{file['size']}"
    attempt = waits = 0
    while True:
        net.await_turn(start % 7)
        # A new one each time: urllib counts the redirects of a request over all its uses.
        req = urllib.request.Request(
            url, headers={'Range': f'bytes={start}-{end - 1}', 'Accept-Encoding': 'identity'})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206 or r.headers.get('Content-Range') != want_cr:
                    raise IOError(
                        f"unexpected range response: status={r.status} "
                        f"Content-Range={r.headers.get('Content-Range')!r} want={want_cr!r}"
                    )
                if check_etag and file.get('etag'):
                    got_etag = r.headers.get('ETag', '').strip('"')
                    if got_etag != file['etag']:
                        raise IOError(f"unexpected ETag {got_etag!r} != {file['etag']!r}")
                got = 0
                while got < len(out):
                    if net.stop.is_set():
                        raise _Stopped
                    n = r.readinto(out[got : got + MIB])
                    if not n:
                        raise IOError(f'short range: got {got} != expected {len(out)}')
                    got += n
                if r.read(1):
                    raise IOError(f'oversized range: more than {len(out)} bytes')
                return
        except urllib.error.HTTPError as e:
            why = f'HTTP {e.code}'
            e.close()
            if e.code in (429, 503) and waits < 6:
                # Being told to wait is not a failed attempt.
                waits += 1
                reset = re.search(r'\bt=(\d+)', e.headers.get('RateLimit') or '')
                after = e.headers.get('Retry-After') or (reset[1] if reset else '')
                net.hold(min(int(after), 300) if after.isdigit() else 60)
                continue
        except (OSError, http.client.HTTPException) as e:
            why = f'{type(e).__name__}: {e}'
        attempt += 1
        if attempt >= net.max_attempts:
            raise IOError(f"download failed after {attempt} attempts: {file['name']} [{start}, {end}): {why}")
        net.sleep(net.backoff_base * (2 ** (attempt - 1)))


def _stream_shard(file: dict, sp: StagePlan, src: dict, net: _Transfer, *, download=None):
    """Yield (offset, bytes) over an entire shard in order, from ``max_inflight`` reused buffers.

    An array is valid until the next one is asked for. Raises unless the header and, at the end,
    the whole shard have their pinned SHA-256.
    """
    size, hdr_end = file['size'], file['header']
    url = src['base_url'] + file['name']
    starts = deque(range(0, size, sp.chunk_bytes))
    free = [np.empty(min(sp.chunk_bytes, size), dtype=np.uint8) for _ in range(min(sp.max_inflight, len(starts)))]
    waiting: deque = deque()  # oldest first
    whole, header = hashlib.sha256(), hashlib.sha256()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=sp.workers)
    try:
        while starts or waiting:
            while starts and free:
                start, buf = starts.popleft(), free.pop()
                out = buf[: size - start]
                waiting.append((start, buf, out, pool.submit(
                    download or _download_range, url, file, start, memoryview(out), net, bool(src.get('check_etag', False)))))
            start, buf, out, future = waiting.popleft()
            while not concurrent.futures.wait([future], timeout=0.5).done:
                net.check()
            future.result()
            whole.update(out)
            if start < hdr_end:
                header.update(out[: hdr_end - start])
                if start + len(out) >= hdr_end and header.hexdigest() != file['header_sha']:
                    raise IOError(f"header SHA256 mismatch for {file['name']}: "
                                  f"got {header.hexdigest()}, expected {file['header_sha']}")
            yield start, out
            net.done += len(out)
            net.check()
            free.append(buf)
        if whole.hexdigest() != file['sha']:
            raise IOError(f"whole-shard SHA256 mismatch for {file['name']}: "
                          f"got {whole.hexdigest()}, expected {file['sha']}")
    finally:
        # Do not wait: a stalled read sees net.stop only when its socket times out.
        pool.shutdown(wait=False, cancel_futures=True)


class _Reader:
    """Copies spans, given in file order, out of the chunks of a shard."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.pos, self.data = 0, np.empty(0, dtype=np.uint8)

    def fill(self, at: int, out: np.ndarray) -> None:
        got = 0
        while True:
            skip = at + got - self.pos
            piece = self.data[skip : skip + len(out) - got]
            out[got : got + len(piece)] = piece
            got += len(piece)
            if got == len(out):
                return
            self.pos, self.data = next(self.chunks)

    def drain(self) -> None:
        for _ in self.chunks:
            pass


# ---- Engram Stage (blood/fleet/fetch.py in a process of its own) ----

def _packed_len(raw: int) -> int:
    return raw // fleet_fetch.ENGRAM8_BLOCK_BF16_BYTES * fleet_fetch.ENGRAM8_BLOCK_BYTES


def _engram_header(tensor: dict) -> bytes:
    return fleet_fetch.engram8_header(tensor['shape'][0], math.prod(tensor['shape'][1:]))


def _engram_ranges(file: dict) -> list[tuple[int, int]]:
    """The ranges fetch.fill asks for after the header."""
    block = fleet_fetch.ENGRAM8_BLOCK_BF16_BYTES
    step = fleet_fetch.chunk_size(file) // block * block
    return [(a, min(a + step, file['size'])) for a in range(file['header'], file['size'], step)]


def _engram_ram(file: dict, workers: int) -> int:
    """fetch.fill holds the raw range, the packed one, and three more copies of that while reading it back."""
    largest = max(b - a for a, b in _engram_ranges(file))
    return workers * (largest + 4 * _packed_len(largest))


def _reusable_engram_bytes(root: Path, file: dict, tensor: dict) -> int:
    """Disk already held by what fetch.fill will go on with: a published file with all its receipts, else a
    sound .part. Any other published file stays beside the new one until that replaces it."""
    header = _engram_header(tensor)
    size = fleet_fetch.parse_engram8_header(header)['packed_size']

    def held(path: Path) -> int:
        try:
            st = path.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size != size:
                return 0
            with path.open('rb') as f:
                return st.st_blocks * 512 if f.read(len(header)) == header else 0
        except FileNotFoundError:
            return 0

    known = {}
    with contextlib.suppress(FileNotFoundError), (root / 'chunks.jsonl').open('rb') as log:
        for line in log:
            with contextlib.suppress(ValueError, TypeError):
                key, value = json.loads(line)
                known[key] = value
    kind = f"{file['sha']}:engram8:"
    final = root / (file['name'] + '.engram8')
    if (known.get(kind + 'file') == (fleet_fetch._identity(final) or '')
            and all(known.get(f'{kind}{a}:{b}') for a, b in _engram_ranges(file))):
        return held(final)
    return held(root / (file['name'] + '.engram8.part'))


def _engram_job(src: dict, engram_dir: str | Path | None, workers: int, reserve: int) -> dict:
    """What the Engram process needs to know. Uses no network and raises BudgetError if the disk is too small."""
    tensor = _inspect_source(src)['engram_tensor']
    if tensor is None:
        raise ValueError('source has no engram tensor')
    engram_dir = engram_dir or src.get('engram_dir')
    if engram_dir is None:
        raise ValueError('engram_dir must be set to stage the Engram')
    file = src['files'][tensor['part']]
    root = Path(engram_dir).absolute()
    root.mkdir(parents=True, exist_ok=True)
    packed = fleet_fetch.parse_engram8_header(_engram_header(tensor))['packed_size']
    needed = packed + reserve
    reusable = _reusable_engram_bytes(root, file, tensor)
    available = shutil.disk_usage(root).free + reusable
    if available < needed:
        short = needed - available
        raise BudgetError(
            f'insufficient disk space in {root}: need {needed:,} B '
            f'({needed / GB:.2f} GB incl. {reserve / GB:.2f} GB reserve), '
            f'available {available:,} B ({available / GB:.2f} GB incl. {reusable / GB:.2f} GB reusable), '
            f'short by {short:,} B ({short / GB:.2f} GB)',
            shortfalls={'disk': short},
        )
    return {'file': file, 'base_url': src['base_url'], 'check_etag': bool(src.get('check_etag', False)),
            'root': str(root), 'packed_bytes': packed, 'workers': workers}


def _run_engram(job: dict) -> dict:
    """Runs in the Engram process: it changes fetch.py's globals."""
    root, workers = Path(job['root']), job['workers']
    file = dict(job['file'], ranges=[[0, job['file']['size']]], pack='engram8')
    fleet_fetch.BASE = job['base_url']
    if not job['check_etag']:
        # download() leaves the ETag alone when it is given a URL. The SHA-256 of the whole still counts.
        download = fleet_fetch.download
        fleet_fetch.download = lambda f, a, b: download(f, a, b, job['base_url'] + f['name'])
    packed = root / (file['name'] + '.engram8')
    t0 = time.monotonic()
    before = fleet_fetch._identity(packed)
    fleet_fetch.fill([file], root=root, workers=workers)
    if before is not None and fleet_fetch._identity(packed) == before:
        # Not written now, so not read back now either: its receipts do not notice a change in place.
        print('progress checking the cached Engram', flush=True)
        try:
            sha, _ = fleet_fetch.verify_engram8_sha256(root / file['name'], packed, file['header'], workers=workers)
        except ValueError as e:
            sha = str(e)
        if sha != file['sha']:
            print(f'progress cached Engram is damaged ({sha}), fetching it again', flush=True)
            packed.unlink()
            fleet_fetch.fill([file], root=root, workers=workers)
    elapsed = max(time.monotonic() - t0, 1e-9)
    return {'path': str(packed), 'bytes': file['size'], 'packed_bytes': job['packed_bytes'],
            'seconds': elapsed, 'gb_s': (file['size'] / GB) / elapsed}


def _exit_with_parent() -> None:
    while os.read(0, 1):
        pass
    os._exit(1)


class _EngramProcess:
    """``python -m blood.colab.stage engram`` on a job. It can be stopped at any time, and also ends if we die."""

    def __init__(self, job: dict):
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            [sys.executable, '-u', '-m', 'blood.colab.stage', 'engram', '--job'],
            cwd=REPO, stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT)
        with contextlib.suppress(BrokenPipeError):  # check() tells why it ended
            self.proc.stdin.write(json.dumps(job).encode() + b'\n')
            self.proc.stdin.flush()

    def tail(self) -> str:
        fd = self.log.fileno()
        return os.pread(fd, 4000, max(0, os.fstat(fd).st_size - 4000)).decode(errors='replace').strip()

    def last_line(self) -> str:
        return self.tail().rpartition('\n')[2]

    def check(self) -> None:
        if self.proc.poll():
            raise IOError(f'Engram stage failed (exit {self.proc.returncode}):\n{self.tail()}')

    def finish(self) -> dict:
        while self.proc.poll() is None:
            try:
                self.proc.wait(PROGRESS_SECONDS)
            except subprocess.TimeoutExpired:
                print(f'Engram: {self.last_line()}', flush=True)
        self.check()
        return json.loads(self.last_line())

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        with contextlib.suppress(BrokenPipeError):
            self.proc.stdin.close()
        self.log.close()


def stage_engram(
    plan_or_source: StagePlan | dict | None = None,
    engram_dir: str | Path | None = None,
    *,
    workers: int | None = None,
    disk_reserve_bytes: int | None = None,
) -> tuple[Path, dict]:
    """Stage only the packed Engram, with the same checks as ``load``: for after a load with engram_mode='skip'.

    Returns the packed file and the statistics ``load`` keeps in ``stats['phases']['engram']``.
    """
    src = plan_or_source
    if isinstance(src, StagePlan):
        engram_dir = engram_dir or src.engram_dir
        workers = src.engram_workers if workers is None else workers
        disk_reserve_bytes = src.disk_reserve if disk_reserve_bytes is None else disk_reserve_bytes
        src = src.source
    job = _engram_job(
        src or default_source(), engram_dir,
        DEFAULT_ENGRAM_WORKERS if workers is None else workers,
        DEFAULT_DISK_RESERVE if disk_reserve_bytes is None else disk_reserve_bytes)
    need, have = ENGRAM_RUNTIME + _engram_ram(job['file'], job['workers']), available_ram()
    if need > have:
        raise BudgetError(f'not enough free RAM to stage the Engram: need {need / GB:.2f} GB, '
                          f'available {have / GB:.2f} GB', {'ram': need - have})
    process = _EngramProcess(job)
    try:
        stats = process.finish()
        return Path(stats['path']), stats
    finally:
        process.stop()


# ---- Main Loader ----

def _check_memory(sp: StagePlan, device, torch_mod, on_host: bool) -> None:
    """Refuse now what would otherwise run out of memory after minutes of loading."""
    short = {}
    # Without a GPU the hot and dense tensors are in host RAM as well.
    need = sp.ram_peak + (sp.vram_hot_experts + sp.vram_dense if on_host else 0)
    have = min(sp.ram_limit, available_ram())
    if need > have:
        short['ram'] = need - have
    if not on_host and torch_mod.device(device).type == 'cuda':
        # mem_get_info has already taken off the CUDA runtime, which the plan counts as workspace.
        need = sp.vram_peak - min(sp.vram_workspace, CUDA_RUNTIME)
        have = torch_mod.cuda.mem_get_info(device)[0]
        if need > have:
            short['vram'] = need - have
    if short:
        raise BudgetError(
            f'not enough free memory for the plan on device={device}: '
            + '; '.join(f'{k}: short by {v:,} B ({v / GB:.2f} GB)' for k, v in short.items()), short)


def _read_dense(reader: _Reader, tensors: list[dict], dense: dict, device, torch_mod) -> None:
    for t in tensors:
        raw = np.empty(t['size'], dtype=np.uint8)
        reader.fill(t['at'], raw)
        # The tensor is a view that owns the buffer: no second copy in host RAM.
        value = raw.view(_DENSE_DTYPES[t['dtype']]).reshape(t['shape'])
        if torch_mod is not None:
            value = torch_mod.from_numpy(value)
            if t['dtype'] == 'BF16':
                value = value.view(torch_mod.bfloat16)
            value = value.to(device)
        dense[t['name']] = (t['dtype'], t['shape'], value)


def _read_routed(reader: _Reader, tensors: list[dict], sp: StagePlan, layout: StageLayout, rows: dict,
                 packed: np.ndarray, raw: np.ndarray, staged: np.ndarray, torch_mod, threads: int) -> float:
    """Pack every expert matrix into its row. Returns the seconds spent packing."""
    offsets = (0, sp.gate_bytes, sp.gate_bytes + sp.down_bytes)
    seconds = 0.0
    for t in tensors:
        size, at = t['packed_matrix_bytes'], offsets[t['kind_idx']]
        for e in range(t['experts']):
            reader.fill(t['at'] + e * t['raw_matrix_bytes'], raw)
            where, row = layout.slot(t['layer'], e)
            t0 = time.monotonic()
            if where in rows:
                pack3_from_mxfp4(raw, t['rows'], t['cols'], rows[where][t['layer']][row, at : at + size], threads)
            else:
                pack3_from_mxfp4(raw, t['rows'], t['cols'], staged[:size], threads)
                layout.hot[t['layer']][row, at : at + size].copy_(torch_mod.from_numpy(staged[:size]))
            seconds += time.monotonic() - t0
            packed[t['layer'], e, t['kind_idx']] = True
    return seconds


def load(
    sp: StagePlan,
    device='numpy',
    source: dict | None = None,
    *,
    pack_threads: int = 0,
    max_attempts: int = 5,
    backoff_base: float = 1.0,
    cold_alloc=None,
) -> StageLayout:
    """Stream model weights into RAM/VRAM according to ``sp`` with zero weights on disk.

    cold_alloc(rows, cols) may supply aligned uint8 numpy storage per cold layer.
    Verifies whole-shard SHA-256 for every shard before returning ``StageLayout``.
    """
    handled = sys.exc_info()[1]  # what the caller is dealing with, if anything: its frames are not ours
    try:
        return _load(sp, device, source, pack_threads, max_attempts, backoff_base, cold_alloc)
    except BaseException as exc:
        # A notebook keeps the exception, its traceback the frames, and those 150 GB of tensors.
        seen, links = {id(None), id(handled)}, [exc]
        while links:
            link = links.pop()
            if id(link) not in seen:
                seen.add(id(link))
                traceback.clear_frames(link.__traceback__)
                links += link.__cause__, link.__context__
        gc.collect()
        torch_mod = sys.modules.get('torch')
        if torch_mod is not None and torch_mod.cuda.is_initialized():
            torch_mod.cuda.empty_cache()
        raise


def _load(sp, device, source, pack_threads, max_attempts, backoff_base, cold_alloc) -> StageLayout:
    if not sp.fits:
        parts = [f'{k}: short by {v:,} B ({v / GB:.2f} GB)' for k, v in sp.shortfalls.items()]
        raise BudgetError('refusing to load non-fitting plan — ' + '; '.join(parts), sp.shortfalls)

    src = source or sp.source or default_source()
    inspected = _inspect_source(src)
    files = src['files']
    if any(inspected[k] != getattr(sp, k) for k in ('layers', 'experts', 'n', 'ff')):
        raise ValueError('source dimensions do not match plan')

    torch_mod = None
    if device != 'numpy':
        try:
            import torch as torch_mod
        except ImportError as exc:
            raise ImportError(
                f'torch is required for device={device!r}; pass device="numpy" for numpy backend'
            ) from exc
    on_host = torch_mod is None or torch_mod.device(device).type == 'cpu'

    # Everything that can be refused is refused before the network is used.
    _check_memory(sp, device, torch_mod, on_host)
    lib = get_pack3_lib()
    pack_threads = int(pack_threads or _usable_cpus())
    job = None
    if sp.engram_part is not None and sp.engram_mode != 'skip':
        job = _engram_job(src, sp.engram_dir, sp.engram_workers, sp.disk_reserve)

    stats: dict = {
        'phases': {},
        'pack3_seconds': 0.0,
        'pack3_openmp': bool(lib.pack3_has_openmp()),
        'pack3_threads': pack_threads,
    }
    net = _Transfer(sum(s['size'] for s in sp.shards if not s['to_disk']), max_attempts, backoff_base)
    try:
        if sp.engram_mode == 'parallel' and job is not None:
            net.engram = _EngramProcess(job)

        dense: dict[str, tuple[str, tuple[int, ...], object]] = {}
        layout = None
        packed = np.zeros((sp.layers, sp.experts, 3), dtype=bool)
        # The dense shards (e.g. part 9) come BEFORE the cold experts are allocated.
        for role in ('metadata', 'dense', 'routed'):
            t0 = time.monotonic()
            if role == 'routed':
                def alloc(count, allocator=_alloc_aligned_u8):
                    return [allocator(count, sp.expert_bytes) for _ in range(sp.layers)]

                def tensors(arrays):
                    return arrays if torch_mod is None else [torch_mod.from_numpy(a) for a in arrays]

                # Rows in host RAM are packed in place, the others through ``staged``.
                rows = {'cold': alloc(sp.experts - sp.H, cold_alloc or _alloc_aligned_u8)}
                if on_host:
                    rows['hot'] = alloc(sp.H)
                    hot = tensors(rows['hot'])
                else:
                    hot = [_hot_slab(torch_mod, sp.H, sp.expert_bytes, device) for _ in range(sp.layers)]
                layout = StageLayout(
                    meta={'layers': sp.layers, 'experts': sp.experts, 'n': sp.n, 'ff': sp.ff, 'format': 'r3',
                          'expert_bytes': sp.expert_bytes, 'H': sp.H},
                    rank=[list(row) for row in src['rank']],
                    hot=hot, cold=tensors(rows['cold']), dense=dense, stats=stats)
                raw = np.empty(sp.raw_matrix_bytes, dtype=np.uint8)
                staged = np.empty(max(sp.gate_bytes, sp.down_bytes, sp.up_bytes), dtype=np.uint8)

            size = 0
            for s in sp.shards:
                if s['role'] != role:
                    continue
                part = s['part']
                with contextlib.closing(_stream_shard(files[part], sp, src, net)) as chunks:
                    reader = _Reader(chunks)
                    if role == 'dense':
                        _read_dense(reader, inspected['dense_by_part'][part], dense, device, torch_mod)
                    elif role == 'routed':
                        stats['pack3_seconds'] += _read_routed(
                            reader, inspected['routed_by_part'][part], sp, layout, rows, packed, raw, staged,
                            torch_mod, pack_threads)
                    reader.drain()
                size += files[part]['size']
            seconds = max(time.monotonic() - t0, 1e-9)
            stats['phases'][role] = {'bytes': size, 'seconds': seconds, 'gb_s': (size / GB) / seconds}

        if not packed.all():
            raise RuntimeError(f'{packed.size - int(packed.sum())} of {packed.size} expert matrices were not packed')
        missing = {t['name'] for ts in inspected['dense_by_part'].values() for t in ts} - dense.keys()
        if missing:
            raise RuntimeError(f'dense tensors were not filled: {sorted(missing)[:5]}')
        stats['pack3_raw_bytes'] = packed.size * sp.raw_matrix_bytes
        stats['pack3_gb_s'] = (stats['pack3_raw_bytes'] / GB) / max(stats['pack3_seconds'], 1e-9)

        if job is not None:
            if net.engram is None:
                net.engram = _EngramProcess(job)
            stats['phases']['engram'] = net.engram.finish()
            layout.engram_path = Path(stats['phases']['engram']['path'])

        stats['total_seconds'] = time.monotonic() - net.started
        return layout
    finally:
        net.stop.set()
        if net.engram is not None:
            net.engram.stop()


# ---- Pack Rate Benchmark & Projections ----

def bench_pack3(matrices: int = 8, rows: int = 2304, cols: int = 5120, threads: int = 0) -> dict:
    """Benchmark pack3.c on synthetic MXFP4 matrices of real expert size and project to 288.8 GB."""
    lib = get_pack3_lib()
    used_threads = int(threads or _usable_cpus())
    raw_sz = mxfp4_size(rows, cols)
    out_sz = fast_size(BITS3, rows, cols)
    rng = np.random.default_rng(1214)
    src = rng.integers(0, 256, size=raw_sz, dtype=np.uint8)
    out = np.empty(out_sz, dtype=np.uint8)
    # Warmup
    pack3_from_mxfp4(src, rows, cols, out=out, threads=used_threads)
    t0 = time.monotonic()
    for _ in range(matrices):
        pack3_from_mxfp4(src, rows, cols, out=out, threads=used_threads)
    elapsed = max(time.monotonic() - t0, 1e-9)
    total_raw = matrices * raw_sz
    gb_s = (total_raw / GB) / elapsed
    per_vcpu_gb_s = gb_s / max(used_threads, 1)
    total_routed_gb = 288.7778304
    projections = {}
    for vcpus in (12, 26, 48):
        proj_gb_s = per_vcpu_gb_s * vcpus
        projections[vcpus] = {
            'gb_s': proj_gb_s,
            'seconds_for_288_8_gb': total_routed_gb / max(proj_gb_s, 1e-9),
        }
    return {
        'matrices': matrices,
        'rows': rows,
        'cols': cols,
        'raw_bytes': total_raw,
        'seconds': elapsed,
        'gb_s': gb_s,
        'threads': used_threads,
        'openmp': bool(lib.pack3_has_openmp()),
        'per_vcpu_gb_s': per_vcpu_gb_s,
        'projections': projections,
    }


def format_pack3_bench(res: dict) -> str:
    lines = [
        f"pack3.c benchmark (synthetic, {res['matrices']} x [{res['rows']}, {res['cols']}], "
        f"openmp={res['openmp']}, threads={res['threads']}):",
        f"  measured: {res['raw_bytes'] / 1e6:.2f} MB in {res['seconds']:.3f} s "
        f"-> {res['gb_s']:.3f} GB/s ({res['per_vcpu_gb_s']:.3f} GB/s/vCPU)",
        '  linear projection for 288.78 GB routed experts:',
    ]
    for vcpus, p in sorted(res['projections'].items()):
        lines.append(f"    {vcpus:2d} vCPUs: ~{p['gb_s']:5.2f} GB/s -> ~{p['seconds_for_288_8_gb']:5.1f} s")
    return '\n'.join(lines)


# ---- CLI ----

def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--preset', choices=sorted(PRESETS), default='g4',
                   help='Hardware preset (default: g4)')
    p.add_argument('--vram-gb', type=float, default=None, help='Override VRAM in decimal GB')
    p.add_argument('--ram-gb', type=float, default=None, help='Override host RAM in decimal GB')
    p.add_argument('--disk-gb', type=float, default=None, help='Override disk in decimal GB')
    p.add_argument('--h', dest='H', type=int, default=None, help='Explicit hot experts per layer H')
    p.add_argument('--kv-gb', type=float, default=DEFAULT_KV_RESERVE / GB)
    p.add_argument('--dspine2-gb', type=float, default=DEFAULT_DSPINE2_RESERVE / GB)
    p.add_argument('--vram-ws-gb', type=float, default=DEFAULT_VRAM_WORKSPACE / GB)
    p.add_argument('--ram-ws-gb', type=float, default=DEFAULT_RAM_WORKSPACE / GB)
    p.add_argument('--disk-reserve-gb', type=float, default=DEFAULT_DISK_RESERVE / GB)
    p.add_argument('--chunk-mib', type=int, default=DEFAULT_CHUNK_BYTES // MIB)
    p.add_argument('--workers', type=int, default=DEFAULT_WORKERS)
    p.add_argument('--max-inflight', type=int, default=DEFAULT_MAX_INFLIGHT)
    p.add_argument('--engram-mode', choices=('after', 'parallel', 'skip'), default='after')
    p.add_argument('--engram-workers', type=int, default=DEFAULT_ENGRAM_WORKERS)
    p.add_argument('--engram-dir', type=str, default=None)


def _plan_from_args(args, *, strict: bool) -> StagePlan:
    return plan(
        preset=args.preset,
        vram_bytes=int(args.vram_gb * GB) if args.vram_gb is not None else None,
        ram_bytes=int(args.ram_gb * GB) if args.ram_gb is not None else None,
        disk_bytes=int(args.disk_gb * GB) if args.disk_gb is not None else None,
        H=args.H,
        kv_reserve_bytes=int(args.kv_gb * GB),
        dspine2_reserve_bytes=int(args.dspine2_gb * GB),
        vram_workspace_bytes=int(args.vram_ws_gb * GB),
        ram_workspace_bytes=int(args.ram_ws_gb * GB),
        disk_reserve_bytes=int(args.disk_reserve_gb * GB),
        chunk_bytes=args.chunk_mib * MIB,
        workers=args.workers,
        max_inflight=args.max_inflight,
        engram_mode=args.engram_mode,
        engram_workers=args.engram_workers,
        engram_dir=args.engram_dir,
        strict=strict,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m blood.colab.stage')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_plan = sub.add_parser('plan', help='Compute and print exact byte budget')
    _add_plan_args(p_plan)

    p_dry = sub.add_parser('dry-run', help='Full plan, every range and buffer, no network')
    _add_plan_args(p_dry)
    p_dry.add_argument('--bench-pack', action='store_true',
                       help='Also run synthetic pack3.c rate benchmark')

    p_load = sub.add_parser('load', help='Stream weights into RAM/VRAM and stage Engram')
    _add_plan_args(p_load)
    p_load.add_argument('--device', default='cuda', help='Target device (cuda, cpu, numpy)')
    p_load.add_argument('--source-url', default=None, help='Override base URL')
    p_load.add_argument('--pack-threads', type=int, default=0)

    p_engram = sub.add_parser('engram', help='Stage only the packed Engram, with the same checks as load')
    p_engram.add_argument('--engram-dir', type=str, default=None)
    p_engram.add_argument('--engram-workers', type=int, default=DEFAULT_ENGRAM_WORKERS)
    p_engram.add_argument('--disk-reserve-gb', type=float, default=DEFAULT_DISK_RESERVE / GB)
    p_engram.add_argument('--source-url', default=None, help='Override base URL')
    p_engram.add_argument('--job', action='store_true', help=argparse.SUPPRESS)  # from _EngramProcess, on stdin

    p_bench = sub.add_parser('bench-pack', help='Benchmark pack3.c on synthetic expert matrices')
    p_bench.add_argument('--matrices', type=int, default=8)
    p_bench.add_argument('--threads', type=int, default=0)

    args = ap.parse_args(argv)

    if args.cmd == 'bench-pack':
        print(format_pack3_bench(bench_pack3(matrices=args.matrices, threads=args.threads)))
        return 0

    if args.cmd == 'engram':
        os.umask(0o077)
        if args.job:
            job = json.loads(sys.stdin.readline())
            threading.Thread(target=_exit_with_parent, daemon=True).start()
        else:
            job = _engram_job(default_source(base_url=args.source_url), args.engram_dir,
                              args.engram_workers, int(args.disk_reserve_gb * GB))
        print(json.dumps(_run_engram(job)), flush=True)
        return 0

    if args.cmd in ('plan', 'dry-run'):
        sp = _plan_from_args(args, strict=False)
        print(format_plan(sp, verbose=(args.cmd == 'dry-run')))
        if args.cmd == 'dry-run' and args.bench_pack:
            print()
            print(format_pack3_bench(bench_pack3()))
        return 0 if sp.fits else 2

    if args.cmd == 'load':
        sp = _plan_from_args(args, strict=True)
        print(format_plan(sp, verbose=False), flush=True)
        src = sp.source
        if args.source_url:
            src = dict(src, base_url=args.source_url, check_etag=False)
        layout = load(sp, device=args.device, source=src, pack_threads=args.pack_threads)
        print('\nLoad complete:', flush=True)
        for phase, info in layout.stats['phases'].items():
            gb_s = info.get('gb_s')
            rate = f", {gb_s:.3f} GB/s" if gb_s is not None else ''
            print(f"  {phase:10s}: {info['bytes']:,} B in {info['seconds']:.2f} s{rate}")
        print(
            f"  pack3     : {layout.stats['pack3_raw_bytes']:,} B in "
            f"{layout.stats['pack3_seconds']:.2f} s, {layout.stats['pack3_gb_s']:.3f} GB/s"
        )
        print(f"  total     : {layout.stats['total_seconds']:.2f} s")
        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
