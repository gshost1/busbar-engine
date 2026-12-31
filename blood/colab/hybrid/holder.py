"""Linux, one CUDA GPU. Keep the holder alive until all engines exit.

For prefill and following, call attach(directory, writer=True). Finish prefill
and return all loans before opening Moe(..., follow=Follower(layout)). Close
Moe before the next prefill. Drop the layout and all views (or exit) to release
the writer. The holder recovers prefill loans then folds the shared slot table
before admitting the next client. Do not call swap(s) during a writer lease.

attach(directory) shares writable weights. Readers can overlap. For changes,
quiesce all readers, synchronize the engine and use swap(layout, L, hot_id,
cold_id) or swaps(layout, [(L, hot_id, cold_id), ...]). The holder itself moves the rows and updates rank before answering,
even if the caller exits. Rebuild Moe's cached tables and reattach other readers
before resuming. Never mutate the weights directly.
"""
import argparse
import concurrent.futures
import hashlib
import struct
import threading
from collections import deque
import contextlib
import ctypes as ct
import json
import mmap
import os
from pathlib import Path
import select
import signal
import socket

import numpy as np
import torch

from blood.colab import stage


class _Mapping(mmap.mmap):
    pass


def _map(fd):
    buf = _Mapping(fd, 0, flags=mmap.MAP_SHARED)
    with contextlib.suppress(AttributeError, OSError):
        buf.madvise(mmap.MADV_HUGEPAGE)
    return buf


class _Cold:
    def __init__(self, fd, layers, experts=None):
        self.experts = experts
        self.fd, self.layers, self.offset = fd, layers, 0

    def __call__(self, rows, cols):
        if not hasattr(self, 'buf'):
            os.ftruncate(self.fd, max(1, self.layers * (self.experts or rows) * cols))
            self.buf = _map(self.fd)
        self.offset += ((self.experts or rows) - rows) * cols
        a = np.ndarray((rows, cols), np.uint8, self.buf, self.offset)
        self.offset += a.nbytes
        return a


# Driver IPC exports the cudaMalloc allocation, not a tensor. Several tensors
# can share it. No per-client producer refcounts/events to leak on SIGKILL.
class _Handle(ct.Structure):
    _fields_ = [('data', ct.c_ubyte * 64)]


def _check(code):
    if code:
        raise RuntimeError(f'CUDA IPC driver error {code}')


def _export(layout):
    driver = ct.CDLL('libcuda.so.1')
    handles = {}

    def describe(t):
        assert t.is_cuda and t.is_contiguous()
        if not t.numel():
            return None, 0, list(t.shape)
        ptr = ct.c_uint64(t.data_ptr())
        base = ct.c_uint64()
        _check(driver.cuMemGetAddressRange_v2(ct.byref(base), None, ptr))
        if base.value not in handles:
            handle = _Handle()
            _check(driver.cuIpcGetMemHandle(ct.byref(handle), base))
            handles[base.value] = bytes(handle).hex()
        return handles[base.value], ptr.value - base.value, list(t.shape)

    def weight(kind, t):
        if kind == 'PAIR4':
            return [t.rows, t.cols, t.groups, describe(t.codes), describe(t.scales)]
        return describe(t)

    torch.cuda.synchronize()
    return dict(meta=layout.meta, rank=layout.rank, stats=layout.stats,
                batch=True,
                hot=[describe(t) for t in layout.hot],
                dense={k: (kind, shape, weight(kind, t)) for k, (kind, shape, t) in layout.dense.items()},
                engram=str(layout.engram_path) if layout.engram_path else None)


class _Allocation:
    def __init__(self, key):
        self.driver = ct.CDLL('libcuda.so.1')
        ptr = ct.c_uint64()
        handle = _Handle.from_buffer_copy(bytes.fromhex(key))
        _check(self.driver.cuIpcOpenMemHandle_v2(ct.byref(ptr), handle, 1))
        self.ptr = ptr

    def __del__(self):
        if hasattr(self, 'ptr'):
            self.driver.cuIpcCloseMemHandle(self.ptr)


class _View:
    # torch.as_tensor retains this owner for the lifetime of the storage.
    def __init__(self, owner, offset, size):
        self.owner = owner
        self.__cuda_array_interface__ = dict(version=2, shape=(size,), typestr='|u1',
                                             data=(owner.ptr.value + offset, False))


def _connect(path):
    stage._verify_private_dir(path)
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(str(Path(path) / 'holder.sock'))
    return sock


def _follow_storage(fd, m, lease=None):
    """One sparse memfd, table followed by page-aligned, pinnable spare rows."""
    layers, experts = m['layers'], m['experts']
    offset = -(-(8 * layers * experts) // mmap.PAGESIZE) * mmap.PAGESIZE
    shape = (layers, m['spares'], m['expert_bytes'])
    if lease is None:
        os.ftruncate(fd, offset + int(np.prod(shape)))
    buf = _map(fd)
    buf.lease = lease
    table = np.ndarray((2, layers, experts), np.int32, buf)
    spare = torch.from_numpy(np.ndarray(shape, np.uint8, buf, offset))
    return table, spare


def attach(path, *, writer=False):
    """Exclusive writer for Follower and prefill, shared readers otherwise."""
    torch.cuda.current_stream()
    with _connect(path) as sock:
        sock.sendall(b'writer\n' if writer else b'get2\n')
        tag, fds, _, _ = socket.recv_fds(sock, 1, 3)
        if tag == b'E':
            with sock.makefile('rb') as stream:
                raise RuntimeError(stream.read().decode())
        if not fds:
            if writer:
                raise RuntimeError('holder does not support writer leases')
            return _legacy_attach(path)
        lease = socket.socket(fileno=fds[1])
        with contextlib.ExitStack() as stack:
            if writer:
                stack.callback(os.close, fds[2])
            layout = _receive(sock, fds[0], lease, path)
            if writer:
                layout._follow_table, layout._follow_spare = _follow_storage(fds[2], layout.meta, lease)
            return layout


def _legacy_attach(path):
    with _connect(path) as sock:
        sock.sendall(b'get\n')
        _, fds, _, _ = socket.recv_fds(sock, 1, 1)
        return _receive(sock, fds[0], None, path)


def _receive(sock, fd, lease, path):
    with os.fdopen(fd, 'rb') as file:
        buf = _map(file.fileno())
    buf.lease = lease
    with sock.makefile('rb') as stream:
        desc = json.load(stream)
    allocations = {}

    def tensor(spec, dtype):
        key, offset, shape = spec
        if key is None:
            return torch.empty(shape, device='cuda', dtype=dtype)
        if key not in allocations:
            allocations[key] = _Allocation(key)
            allocations[key].lease = lease
        view = _View(allocations[key], offset, int(np.prod(shape)) * dtype.itemsize)
        return torch.as_tensor(view, device='cuda').view(dtype).reshape(shape)

    m = desc['meta']
    floor = m.get('cold_floor', 0) if lease else m['H']
    width = m['experts'] - floor
    shape = (m['layers'], width, m['expert_bytes'])
    cold = torch.from_numpy(np.ndarray(shape, np.uint8, buf))[:, m['H'] - floor:]
    types = {'BF16': torch.bfloat16, 'F32': torch.float32}
    def weight(kind, spec):
        if kind != 'PAIR4':
            return tensor(spec, types[kind])
        from blood.colab.hybrid.fast import QuantMatrix
        rows, cols, groups, codes, scales = spec
        return QuantMatrix('pair4', rows, cols, groups, codes=tensor(codes, torch.uint8),
                           scales=tensor(scales, torch.uint8))

    layout = stage.StageLayout(
        meta=m, rank=desc['rank'], cold=list(cold.unbind()),
        hot=[tensor(spec, torch.uint8) for spec in desc['hot']],
        dense={k: (kind, tuple(shape), weight(kind, spec))
               for k, (kind, shape, spec) in desc['dense'].items()},
        stats=desc['stats'], engram_path=Path(desc['engram']) if desc['engram'] else None)
    layout._lease = lease
    layout.holder_path = Path(path).absolute()
    layout.holder_batch = desc.get('batch', False)
    return layout


def _exchange(layout, layer, a, b, move):
    side, i = layout.slot(layer, a)
    other, j = layout.slot(layer, b)
    if layer < 0 or side != 'hot' or other != 'cold':
        raise ValueError('expected hot then cold expert')
    if move:
        hot, cold = layout.hot[layer][i], layout.cold[layer][j]
        temp = hot.cpu()
        hot.copy_(cold)
        cold.copy_(temp)
    _note(layout, layer, a, b, i, j)


def _note(layout, layer, a, b, i, j):
    row = layout.rank[layer]
    row[i], row[layout.meta['H'] + j] = b, a
    table = layout._slot_map[layer]
    table[a], table[b] = table[b], table[a]


def swap(layout, layer, hot_id, cold_id):
    """One writer, between steps. On transport error reattach for current rank."""
    torch.cuda.synchronize()
    args = list(map(int, (layer, hot_id, cold_id)))
    with _connect(layout.holder_path) as sock:
        sock.sendall(json.dumps(args).encode() + b'\n')
        if sock.recv(1) != b'1':
            raise RuntimeError('swap unconfirmed, reattach')
    _exchange(layout, *args, move=False)


def swaps(layout, batch):
    """Many swaps [(layer, hot_id, cold_id)] in one request, each expert in at most one of them.
    A holder of before this function gets them one by one."""
    if not getattr(layout, 'holder_batch', False):
        for one in batch:
            swap(layout, *one)
        return
    torch.cuda.synchronize()
    batch = [list(map(int, one)) for one in batch]
    with _connect(layout.holder_path) as sock:
        sock.sendall(json.dumps(dict(swaps=batch)).encode() + b'\n')
        if sock.recv(1) != b'1':
            raise RuntimeError('swaps unconfirmed, reattach')
    for one in batch:
        _exchange(layout, *one, move=False)


class _Batches:
    """The holder's side of swaps: page-locked cold rows, 3.6 s for all of them, and DMA both ways."""

    def __init__(self, layout):
        from blood.colab.hybrid import experts, hotset
        self.layout = layout
        try:
            self.pins = experts.Pins(ct.CDLL('libcuda.so.1'), layout.cold)
        except RuntimeError as exc:
            print('cold experts not page-locked:', exc, flush=True)
            self.pins = None
        self.mover = hotset.Mover(layout.meta['expert_bytes'], layout.hot[0].device, self.pins is not None)

    def __call__(self, batch):
        layout = self.layout
        rows, at, seen = [], [], set()
        for L, a, b in batch:       # all or nothing: check every one before the first moves
            (side, i), (other, j) = layout.slot(L, a), layout.slot(L, b)
            if L < 0 or side != 'hot' or other != 'cold' or {(L, a), (L, b)} & seen:
                raise ValueError('expected hot then cold experts, each once')
            seen |= {(L, a), (L, b)}
            rows.append((layout.hot[L][i], layout.cold[L][j]))
            at.append((L, a, b, i, j))
        self.mover(rows)
        for one in at:
            _note(layout, *one)


def _synthetic(fd, h, layers, production, adopted=None):
    from blood.colab import mode_b_bench as mb
    n, ff = (5120, 2304) if production else (128, 64)
    rank = mb.load_rank()[0][:layers]
    if not 1 <= layers <= len(rank) or not 0 <= h <= len(rank[0]):
        raise ValueError('invalid layer count or H')
    cold = mb.Cold()
    try:
        src = mb.Synthetic(cold, rank, h, n, ff, layers=layers, device='cuda', distinct=1,
                           dense_layers=layers, shapes=None if production else mb.TINY)
        size = src.meta['expert_bytes']
        hot, host = [], []
        alloc = _Cold(fd, layers, len(rank[0]))
        scratch = torch.empty((8, size), dtype=torch.uint8)
        for l, order in enumerate(rank):
            a = adopted[l] if adopted is not None else torch.from_numpy(alloc(len(order) - h, size))
            if adopted is None and len(a):
                cold.fill(a.data_ptr(), order[h:], n, ff)
            host.append(a)
            t = torch.empty((h, size), dtype=torch.uint8, device='cuda')
            for i in range(0, h, 8):
                ids = order[i:min(i + 8, h)]
                cold.fill(scratch.data_ptr(), ids, n, ff)
                t[i:i + len(ids)].copy_(scratch[:len(ids)])
            hot.append(t)
            print(f'synthetic layer {l+1}/{layers}', flush=True)
        return stage.StageLayout(meta=src.meta, rank=rank, hot=hot, cold=host, dense=src.dense)
    finally:
        cold.release()


def _load(args, fd):
    if args.synthetic:
        return _synthetic(fd, args.H, args.layers, args.synthetic == 'production')
    # The optional drafter is not loaded by this process.
    sp = stage.plan(preset='g4', H=args.H, engram_mode='skip', dspine2_reserve_bytes=0,
                    vram_bytes=torch.cuda.mem_get_info()[1])
    print(stage.format_plan(sp), flush=True)
    # Fail before the first download if the configured allocator cannot export.
    probe = torch.empty(64, device='cuda', dtype=torch.uint8)
    _export(stage.StageLayout(meta={'H': 0}, rank=[], hot=[probe], cold=[], dense={}))
    del probe
    layout = stage.load(sp, device='cuda', cold_alloc=_Cold(fd, sp.layers, sp.experts))
    if args.engram_dir:
        name = sp.source['files'][sp.engram_part]['name']
        layout.engram_path = args.engram_dir.absolute() / (name + '.engram8')
    return layout


def _targets(layout):
    from blood.colab.hybrid.fast import QUANT_TARGETS
    return [f'blk.{l}.{name}' for l in range(layout.meta['layers']) for name in QUANT_TARGETS]


def _status(layout, attached):
    kinds = {layout.dense[k][0].lower() for k in _targets(layout)}
    return dict(H=layout.meta['H'], dense=next(iter(kinds)) if len(kinds) == 1 else 'mixed',
                attached=attached, hot_bytes=sum(t.nbytes for t in layout.hot),
                cold_bytes=sum(t.nbytes for t in layout.cold),
                dense_bytes=sum(t.nbytes for _, _, t in layout.dense.values()),
                backup_bytes=sum(t.nbytes for t in layout.backup.values()))


def _preflight(layout, h, fmt, attached):
    if attached:
        raise ValueError(f'{attached} engine attachment(s) still live')
    m = layout.meta
    if type(h) is not int or not m.get('cold_floor', 0) <= h <= m['experts'] or fmt not in ('pair4', 'bf16'):
        raise ValueError(f"invalid H or dense format (minimum H={m.get('cold_floor', 0)})")
    delta = (h - m['H']) * m['expert_bytes'] * m['layers']
    ram = max(0, -delta)
    dense_delta = largest = 0
    for key in _targets(layout):
        kind, shape, t = layout.dense[key]
        if kind.lower() == fmt:
            continue
        if fmt == 'bf16' and key not in layout.backup:
            raise ValueError('BF16 bytes were not retained')
        if kind not in ('BF16', 'PAIR4') or len(shape) != 2 or shape[0] % 32:
            raise ValueError(f'unsupported {key}: {kind} {shape}')
        # Keep replaced bytes on host until the whole conversion commits.
        ram += t.nbytes
        out = shape[0] * shape[1] * (17 if fmt == 'pair4' else 64) // 32
        dense_delta += out - t.nbytes
        largest = max(largest, out)
    if ram + stage.DEFAULT_RAM_WORKSPACE > stage.available_ram():
        raise ValueError(f'need {ram} free host bytes plus 4 GB reserve')
    # Shrink H first, grow last. During replacement both versions of
    # one layer's hot slab (or one dense matrix) briefly coexist.
    peak = max(0, min(delta, 0) + max(0, dense_delta) + largest)
    if delta:
        peak = max(peak, h * m['expert_bytes'] if delta < 0 else
                   delta + dense_delta + m['H'] * m['expert_bytes'])
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    if peak + (512 << 20) > free:
        raise ValueError(f'need {peak} free VRAM bytes plus 512 MiB reserve, have {free}')


def _convert(layout, fmt, keep):
    from blood.colab.hybrid.fast import FastKernels, QuantMatrix
    keys = [k for k in _targets(layout) if layout.dense[k][0].lower() != fmt]
    if not keys:
        return
    fk = FastKernels() if fmt == 'pair4' else None
    undo = {}
    try:
        for key in keys:
            kind, shape, t = layout.dense[key]
            if fk:
                cols, rows = shape
                group = 1
                if key.endswith('.attn_output_a.weight'):
                    group = layout.dense[key.replace('output_a', 'q_b')][1][1] // cols
                new = fk.pack_dense(t.reshape(group, rows // group, cols), 'pair4')
                old = t.cpu()
            else:
                new = layout.backup[key].cuda()
                old = QuantMatrix('pair4', t.rows, t.cols, t.groups,
                                  codes=t.codes.cpu(), scales=t.scales.cpu())
            torch.cuda.synchronize()
            undo[key] = old
            layout.dense[key] = (fmt.upper(), shape, new)
            del t, new
            torch.cuda.empty_cache()
    except Exception:
        # Reverse in allocation order. A failed H change after this function
        # commits can leave the new dense format, always reported by status.
        t = new = None
        torch.cuda.empty_cache()
        for key in reversed(undo):
            old = undo[key]
            if fk:
                restored = old.cuda()
            else:
                restored = QuantMatrix('pair4', old.rows, old.cols, old.groups,
                                       codes=old.codes.cuda(), scales=old.scales.cuda())
            layout.dense[key] = ('BF16' if fk else 'PAIR4', layout.dense[key][1], restored)
            torch.cuda.empty_cache()
        raise
    layout.backup = undo if fk and keep else {}


def _resize(layout, full, h):
    m = layout.meta
    start = m['H']
    floor = m.get('cold_floor', 0)
    if start == h:
        return
    # Write every demotion before releasing any slab. On allocation failure
    # every slab still has at least min(start,h) valid rows.
    if h < start:
        for l, t in enumerate(layout.hot):
            full[l, h-floor:start-floor].copy_(t[h:])
        del t
    done = min(start, h)
    try:
        for l in range(m['layers']):
            new = stage._hot_slab(torch, h, m['expert_bytes'], 'cuda')
            new[:done].copy_(layout.hot[l][:done])
            if h > start:
                new[start:].copy_(full[l, start-floor:h-floor])
            torch.cuda.synchronize()
            layout.hot[l] = new
            del new
            torch.cuda.empty_cache()
        done = h
    finally:
        m['H'] = done
        layout.hot = [t[:done] for t in layout.hot]
        layout.cold = list(full[:, done-floor:].unbind())
        layout._slot_map = stage.StageLayout(meta=m, rank=layout.rank, hot=layout.hot,
                                             cold=layout.cold, dense=layout.dense)._slot_map


class _Server:
    def __init__(self, layout, fd, args, stack):
        layout.holder_path = args.path.absolute()
        self.writer = None
        self.follow_fd = os.memfd_create('follower')
        stack.callback(os.close, self.follow_fd)
        layout.meta['spares'] = args.spares
        self.table, self.spare = _follow_storage(self.follow_fd, layout.meta)
        self.layout, self.fd = layout, fd
        layout.backup = getattr(layout, 'backup', {})
        m = layout.meta
        self.buf = _map(fd)
        shape = (m['layers'], m['experts'] - m.get('cold_floor', 0), m['expert_bytes'])
        self.full = torch.from_numpy(np.ndarray(shape, np.uint8, self.buf))
        self.leases = []
        self.move = None
        self.desc = _export(layout)
        self.discard_promoted()

    def discard_promoted(self):
        m = self.layout.meta
        floor, width = m.get('cold_floor', 0), m['expert_bytes']
        stride = width * (m['experts'] - floor)
        page = mmap.PAGESIZE
        for l in range(m['layers']):
            lo = (l * stride + page - 1) // page * page
            hi = (l * stride + (m['H'] - floor) * width) // page * page
            if hi > lo:
                with contextlib.suppress(AttributeError, OSError):
                    self.buf.madvise(mmap.MADV_REMOVE, lo, hi - lo)

    def recover(self):
        from blood.colab.hybrid import hotset, prefill
        if self.writer in self.leases:
            raise RuntimeError('holder writer active')
        prefill.recover(self.layout, wait=0)
        if self.writer is not None:
            hotset.recover_shared(self.layout, self.table, self.spare)
            torch.cuda.synchronize()
            self.writer = None
            # Doubles are now redundant, return their pages before BF16 restore.
            with contextlib.suppress(AttributeError, OSError):
                self.table.base.madvise(mmap.MADV_REMOVE, len(self.table.base) - self.spare.nbytes,
                                        self.spare.nbytes)

    def detach_mover(self):
        if self.move and self.move.pins:
            self.move.pins.close()
        self.move = None

    def count(self):
        # The peer fd travels with the memfd. Even queued SCM_RIGHTS and
        # surviving tensor views hold the lease until their last close.
        if self.leases:
            poll = select.poll()
            for sock in self.leases:
                poll.register(sock, select.POLLHUP)
            closed = {fd for fd, mask in poll.poll(0) if mask & select.POLLHUP}
            for sock in self.leases.copy():
                if sock.fileno() in closed:
                    self.leases.remove(sock)
                    sock.close()
        return len(self.leases)

    def handle(self, conn):
        with conn.makefile('rb') as stream:
            request = stream.readline(1 << 20)
        attached = self.count()
        if request in (b'get2\n', b'writer\n'):
            writer = request == b'writer\n'
            try:
                self.recover()
                if writer:
                    if attached:
                        raise RuntimeError('exclusive writer requires all readers to detach')
                    from blood.colab.hybrid import hotset
                    self.detach_mover()
                    slots = hotset.table_of(self.layout)
                    self.table[0] = np.where(slots >= 0, slots, -1)
                    self.table[1] = np.where(slots < 0, ~slots, -1)
            except Exception as exc:
                conn.sendall(b'E' + str(exc).encode())
                return
            server, client = socket.socketpair()
            self.leases.append(server)
            if writer:
                self.writer = server
            with client:
                fds = [self.fd, client.fileno()]
                if writer:
                    fds.append(self.follow_fd)
                socket.send_fds(conn, [b'F'], fds)
            conn.sendall(json.dumps(self.desc).encode())
            return
        if request == b'get\n':
            return  # old clients cannot hold a lease
        layout = self.layout
        try:
            req = json.loads(request)
            if not isinstance(req, dict) or req.get('command') != 'status':
                self.recover()
            if isinstance(req, list):
                if len(req) != 3 or not all(type(x) is int for x in req):
                    return
                _exchange(layout, *req, move=True)
                conn.sendall(b'1')
                return
            if not isinstance(req, dict):
                return
            if 'swaps' in req:
                if self.move is None:
                    self.move = _Batches(layout)
                self.move(req['swaps'])
                conn.sendall(b'1')
                return
            if req.get('command') == 'repack':
                h = req.get('H', layout.meta['H'])
                fmt = req.get('dense', _status(layout, attached)['dense'])
                spares = req.get('spares', layout.meta['spares'])
                if type(spares) is not int or not 0 <= spares <= 30:
                    raise ValueError('spares must be 0..30')
                _preflight(layout, h, fmt, attached)
                self.detach_mover()
                try:
                    if h < layout.meta['H']:
                        _resize(layout, self.full, h)
                    _convert(layout, fmt, req.get('keep_bf16', False))
                    _resize(layout, self.full, h)
                    if spares != layout.meta['spares']:
                        self.table, self.spare = _follow_storage(self.follow_fd, dict(layout.meta, spares=spares))
                        layout.meta['spares'] = spares
                finally:
                    self.discard_promoted()
                    torch.cuda.empty_cache()
                    self.desc = _export(layout)
            result = _status(layout, attached)
            result.update(writer=self.writer in self.leases, spares=layout.meta['spares'],
                          spare_bytes=self.spare.nbytes)
        except Exception as exc:
            result = dict(error=str(exc))
        conn.sendall(json.dumps(result).encode())


def control(path, command, **options):
    with _connect(path) as sock:
        data = dict(command=command, **{k: v for k, v in options.items() if v is not None})
        sock.sendall(json.dumps(data).encode() + b'\n')
        with sock.makefile('rb') as stream:
            result = json.load(stream)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


# A legacy holder has no revision field. Pin its manifest and
# verify all reconstructed r3 matrices against the live, SHA-checked load.
_LEGACY_MANIFEST = 'a00047c5158449eb7c670c7dc522de730fd2358314b51940676f0b0d0bbc7b99'


def _fingerprints(layout):
    hashes = {}
    for l, slab in enumerate(layout.hot):
        for start in range(0, len(slab), 8):
            for i, row in enumerate(slab[start:start+8].cpu().numpy(), start):
                for k, matrix in enumerate(np.split(row, 3)):
                    hashes[l, i, k] = hashlib.sha256(matrix).digest()
    return hashes


def _hot_ranges(sp, rank, h):
    # Consecutive source ids can share one HTTP range, never bridge a cold id.
    for part, tensors in sp.inspected['routed_by_part'].items():
        for t in tensors:
            size = t['raw_matrix_bytes']
            rows = sorted((e, i) for i, e in enumerate(rank[t['layer']][:h]))
            i = 0
            while i < len(rows):
                j = i + 1
                while (j < len(rows) and rows[j][0] == rows[j-1][0] + 1
                       and (j-i+1)*size <= sp.chunk_bytes):
                    j += 1
                yield part, t, t['at'] + rows[i][0]*size, [r for _, r in rows[i:j]]
                i = j


def _persistent_range(url, file, start, out, net, check_etag):
    while True:
        try:
            return stage._download_range(url, file, start, out, net, check_etag)
        except OSError as exc:
            print(f'cold memfd retained, retrying range in 30 s: {exc}', flush=True)
            net.sleep(30)


def _restore_hot(sp, layout, hashes, net):
    src = sp.source
    jobs = iter(_hot_ranges(sp, layout.rank, layout.meta['cold_floor']))

    def fetch(job):
        part, t, start, ids = job
        f = src['files'][part]
        raw = np.empty(len(ids)*t['raw_matrix_bytes'], np.uint8)
        _persistent_range(src['base_url'] + f['name'], f, start, memoryview(raw), net, src['check_etag'])
        return raw

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=sp.workers)
    pending = deque()
    try:
        while True:
            while len(pending) < sp.max_inflight:
                job = next(jobs, None)
                if job is None:
                    break
                pending.append((job, pool.submit(fetch, job)))
            if not pending:
                break
            (_, t, _, ids), future = pending.popleft()
            while not concurrent.futures.wait([future], timeout=1).done:
                net.check()
            raw = future.result()
            l, k = t['layer'], t['kind_idx']
            at = (0, sp.gate_bytes, sp.gate_bytes + sp.down_bytes)[k]
            for i, a in zip(ids, raw.reshape(len(ids), -1)):
                packed = stage.pack3_from_mxfp4(a, t['rows'], t['cols'], threads=min(8, stage._usable_cpus()))
                if hashlib.sha256(packed).digest() != hashes.pop((l, i, k)):
                    raise ValueError(f'hot matrix SHA256 mismatch layer={l} row={i} kind={k}')
                layout.hot[l][i, at:at+len(packed)].copy_(torch.from_numpy(packed))
            net.done += raw.nbytes
            net.check()
        if hashes:
            raise ValueError('missing hot matrices')
    finally:
        net.stop.set()
        pool.shutdown(wait=True, cancel_futures=True)


def _restore_gpu(sp, layout, hashes, args):
    from blood.colab.hybrid.fast import FastKernels
    src, floor = sp.source, layout.meta['cold_floor']
    dense = sp.inspected['dense_by_part']
    total = sum(src['files'][p]['size'] for p in dense) + 3*sp.layers*floor*sp.raw_matrix_bytes
    net = stage._Transfer(total, 5, 1.)
    fk = FastKernels() if args.dense == 'pair4' else None
    targets = set(_targets(layout)) if fk else set()
    shapes = {t['name']: t['shape'] for ts in dense.values() for t in ts}
    layout.backup = {}
    try:
        for part, tensors in dense.items():
            f = src['files'][part]
            with contextlib.closing(stage._stream_shard(f, sp, src, net, download=_persistent_range)) as chunks:
                reader = stage._Reader(chunks)
                for t in tensors:
                    name = t['name']
                    if name not in targets:
                        stage._read_dense(reader, [t], layout.dense, 'cuda', torch)
                        continue
                    stage._read_dense(reader, [t], layout.dense, 'cpu', torch)
                    _, shape, host = layout.dense[name]
                    cols, rows = shape
                    groups = (shapes[name.replace('output_a', 'q_b')][1] // cols
                              if name.endswith('.attn_output_a.weight') else 1)
                    matrix = host.reshape(groups, rows // groups, cols).cuda()
                    layout.dense[name] = ('PAIR4', shape, fk.pack_dense(matrix, 'pair4'))
                    if args.keep_bf16:
                        layout.backup[name] = host
                    del host, matrix
                reader.drain()
        torch.cuda.empty_cache()
        for l in range(sp.layers):
            hot = stage._hot_slab(torch, args.H, sp.expert_bytes, 'cuda')
            hot[floor:].copy_(layout.cold[l][:args.H-floor])
            layout.hot.append(hot)
        _restore_hot(sp, layout, hashes.copy(), net)
    finally:
        net.stop.set()


def _legacy_plan(args, old, fd):
    m, h = old.meta, old.meta['H']
    if args.H is None:
        args.H = h
    if not h <= args.H <= m['experts'] or h == m['experts']:
        raise ValueError(f"compact legacy memfd needs {h} <= H <= {m['experts']} and some cold rows")
    if len(old.rank) != m['layers'] or any(sorted(r) != list(range(m['experts'])) for r in old.rank):
        raise ValueError('invalid legacy rank')
    if len(old.hot) != m['layers'] or any(t.shape != (h, m['expert_bytes']) for t in old.hot):
        raise ValueError('legacy hot storage mismatch')
    if os.fstat(fd).st_size != m['layers']*(m['experts']-h)*m['expert_bytes']:
        raise ValueError('legacy cold memfd length mismatch')
    if args.synthetic:
        from blood.colab import mode_b_bench as mb
        n, ff = (5120, 2304) if args.synthetic == 'production' else (128, 64)
        if (m['n'], m['ff'], m['format'], m['expert_bytes']) != (n, ff, 'r3', mb.expert_size(n, ff)):
            raise ValueError('synthetic dimensions mismatch')
        if old.rank != mb.load_rank()[0][:m['layers']] or old.stats:
            raise ValueError('expected an unmodified synthetic holder')
        return None, 0
    manifest = stage.fleet_plan.INDEX / 'manifest.tsv'
    if (hashlib.sha256(manifest.read_bytes()).hexdigest() != _LEGACY_MANIFEST or
            stage.fleet_fetch.REVISION != 'd84dcdef7b153330554f89c54070152486b12b8f'):
        raise ValueError('pinned source differs from that of the legacy holder')
    sp = stage.plan(preset='g4', H=h, engram_mode='skip', strict=False, chunk_bytes=32 << 20,
                    dspine2_reserve_bytes=0)
    if m['format'] != 'r3' or any(m[k] != getattr(sp, k) for k in ('layers','experts','n','ff','expert_bytes')):
        raise ValueError('legacy r3 plan mismatch')
    tensors = {t['name']: (t['dtype'], t['shape']) for ts in sp.inspected['dense_by_part'].values() for t in ts}
    if tensors != {k: (kind, shape) for k, (kind, shape, _) in old.dense.items()}:
        raise ValueError('legacy dense manifest mismatch')
    for role in ('metadata', 'dense', 'routed'):
        if old.stats['phases'][role]['bytes'] != sum(s['size'] for s in sp.shards if s['role'] == role):
            raise ValueError(f'legacy {role} byte count mismatch')
    # The old load verified whole shards. No raw range hashes are published.
    stage.get_pack3_lib()
    pair = args.dense == 'pair4'
    targets = sum(old.dense[k][2].nbytes for k in _targets(old)) if pair else 0
    vram = sp.layers*stage._slab_bytes(args.H, sp.expert_bytes) + sp.vram_dense - targets*47//64
    ram = (targets if args.keep_bf16 else 0) + sp.ram_max_dense_tensor + sp.ram_inflight_network
    if (vram + 2*stage.GB > 98*stage.GB or sp.ram_cold_experts + ram + 4*stage.GB > 165*stage.GB
            or stage.available_ram() < ram + 4*stage.GB):
        raise ValueError(f'unsafe adoption budget: weights VRAM={vram}, additional RAM={ram}')
    print(f'adopt VRAM={vram} extra RAM={ram} requests hot={sum(1 for _ in _hot_ranges(sp, old.rank, h))}',
          flush=True)
    return sp, vram

def _adopt(args, stack):
    torch.cuda.current_stream()
    with _connect(args.adopt) as sock:
        pid, uid, _ = struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        if uid != os.getuid():
            raise ValueError('legacy socket owner mismatch')
        pidfd = os.pidfd_open(pid)
        stack.callback(os.close, pidfd)
        sock.sendall(b'get\n')
        _, fds, _, _ = socket.recv_fds(sock, 1, 1)
        if not fds:
            raise ValueError('expected a legacy holder')
        fd = fds[0]
        stack.callback(os.close, fd)
        old = _receive(sock, os.dup(fd), None, args.adopt)
    sp, vram = _legacy_plan(args, old, fd)
    hashes = _fingerprints(old)
    old.hot.clear()
    old.dense.clear()
    torch.cuda.empty_cache()
    floor = old.meta['H']
    retry = threading.Event()
    previous = signal.signal(signal.SIGUSR1, lambda *_: retry.set())
    stack.callback(signal.signal, signal.SIGUSR1, previous)
    print(f'takeover ready: legacy_pid={pid} new_pid={os.getpid()} cold_fd={fd} H={floor}; '
          'stop old holder now', flush=True)
    while True:
        try:
            if not select.select([pidfd], [], [], 1200)[0]:
                raise TimeoutError('old holder still running')
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < vram + (1 << 30):
                raise ValueError('waiting for free VRAM')
            if sp is None:
                layout = _synthetic(fd, floor, old.meta['layers'], args.synthetic == 'production', old.cold)
                if hashes != _fingerprints(layout):
                    raise ValueError('synthetic hot mismatch')
                layout.meta['cold_floor'] = floor
                layout.backup = {}
                if args.dense == 'pair4':
                    _convert(layout, 'pair4', args.keep_bf16)
                full = torch.from_numpy(np.ndarray((old.meta['layers'], old.meta['experts']-floor,
                                                     old.meta['expert_bytes']), np.uint8, _map(fd)))
                _resize(layout, full, args.H)
            else:
                layout = stage.StageLayout(meta=dict(old.meta, H=args.H, cold_floor=floor),
                                           rank=old.rank, hot=[], cold=old.cold, dense={},
                                           stats=old.stats, engram_path=old.engram_path)
                _restore_gpu(sp, layout, hashes, args)
                layout.cold = [t[args.H-floor:] for t in old.cold]
                if args.engram_dir:
                    name = sp.source['files'][sp.engram_part]['name']
                    layout.engram_path = args.engram_dir.absolute() / (name + '.engram8')
            _export(layout)  # confirm that every new allocation can be exported
            return layout, fd
        except Exception as exc:
            layout = None
            print(f'adoption paused: {exc}; cold memfd retained. To retry: kill -USR1 {os.getpid()}', flush=True)
        retry.wait()
        retry.clear()


def serve(args, *, loader=None):
    args.path.mkdir(mode=0o700, exist_ok=True)
    stage._verify_private_dir(args.path)
    path = args.path / 'holder.sock'
    with socket.socket(socket.AF_UNIX) as server, contextlib.ExitStack() as stack:
        server.bind(str(path))
        stack.callback(path.unlink, missing_ok=True)
        if args.command == 'load':
            layout, fd = _adopt(args, stack)
        else:
            fd = os.memfd_create('cold')
            stack.callback(os.close, fd)
            layout = (loader or _load)(args, fd)
        torch.cuda.empty_cache()
        state = _Server(layout, fd, args, stack)
        # CUDA/compiler threads can receive SIGTERM instead of the Python
        # thread blocked in accept. Wake that thread for the Python handler.
        wake, notify = socket.socketpair()
        stack.enter_context(wake)
        stack.enter_context(notify)
        notify.setblocking(False)
        stack.callback(signal.set_wakeup_fd, signal.set_wakeup_fd(notify.fileno()))
        server.listen()
        print('ready', flush=True)
        while True:
            readable = select.select([server, wake], [], [])[0]
            if wake in readable:
                wake.recv(1024)
                continue
            conn, _ = server.accept()
            with conn, contextlib.suppress(OSError):
                conn.settimeout(5)
                state.handle(conn)


def _stop(*_):
    raise SystemExit(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['serve', 'load', 'repack', 'status'])
    parser.add_argument('--path', type=Path, default=Path('holder'))
    parser.add_argument('--adopt', type=Path)
    parser.add_argument('--H', type=int)
    parser.add_argument('--dense', choices=['pair4', 'bf16'])
    parser.add_argument('--keep-bf16', action='store_true')
    parser.add_argument('--engram-dir', type=Path)
    parser.add_argument('--synthetic', nargs='?', const='small', choices=['small', 'production'])
    parser.add_argument('--spares', type=int, choices=range(31))
    parser.add_argument('--layers', type=int, default=2)
    os.umask(0o077)
    signal.signal(signal.SIGTERM, _stop)
    args = parser.parse_args()
    if args.command in ('serve', 'load'):
        if args.command == 'load' and not args.adopt:
            parser.error('load requires --adopt')
        if args.command == 'serve' and args.H is None:
            parser.error('serve requires --H')
        if args.spares is None:
            args.spares = 6
        serve(args)
    else:
        try:
            print(json.dumps(control(args.path, args.command, H=args.H, dense=args.dense,
                                     keep_bf16=args.keep_bf16, spares=args.spares)))
        except RuntimeError as exc:
            parser.error(str(exc))
