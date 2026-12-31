"""Run with pytest (small) or python -m blood.colab.hybrid.test_holder (two real-size layers)."""
import contextlib
import hashlib
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import pytest
import torch

from blood.colab import stage
from blood.colab.hybrid import holder


@contextlib.contextmanager
def running(path, size, h=133):
    cmd = [sys.executable, '-m', holder.__name__, 'serve', '--path', str(path),
           '--H', str(h), '--synthetic', size]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                print(line, end='', flush=True)
                if line.strip() == 'ready':
                    break
            else:
                raise RuntimeError(f'holder exited {proc.wait()}')
            yield
        finally:
            proc.terminate()
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            if sys.exc_info()[0] is None:
                assert rc == 0
                assert not (path / 'holder.sock').exists()


@pytest.mark.skipif(not hasattr(os, 'memfd_create'), reason='Linux memfd')
def test_stream_to_memfd():
    from blood.colab.test_stage import _build_synthetic_fixture, _FixtureHTTPServer, _source_for, _small_plan
    fix = _build_synthetic_fixture(layers=2, experts=6, n=64, ff=32)
    with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv, os.fdopen(os.memfd_create('test'), 'rb+') as f:
        src = _source_for(fix, srv.base_url)
        sp = _small_plan(src, H=2, engram_mode='skip', chunk_bytes=1024)
        layout = stage.load(sp, device='cpu', cold_alloc=holder._Cold(f.fileno(), sp.layers))
        assert os.fstat(f.fileno()).st_size == sp.ram_cold_experts
        for t in layout.cold:
            assert t.data_ptr() % 64 == 0 and t.count_nonzero()
            assert f.read(t.numel()) == t.numpy().tobytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='attach() asks for the device first')
def test_private(tmp_path):
    path = tmp_path / 'open'
    path.mkdir()
    path.chmod(0o755)
    with pytest.raises(RuntimeError, match='mode'):
        holder.attach(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA IPC')
def test_swap(tmp_path):
    path = tmp_path / 'private'
    with running(path, 'small'):
        layout = holder.attach(path)
        a, b = layout.rank[0][0], layout.rank[0][133]
        x, y = layout.hot[0][0].cpu(), layout.cold[0][0].clone()
        assert not torch.equal(x, y)
        holder.swap(layout, 0, a, b)
        for view in (layout, holder.attach(path)):
            assert view.slot(0, a) == ('cold', 0) and view.slot(0, b) == ('hot', 0)
            assert view.rank[0][0] == b and view.rank[0][133] == a
            assert torch.equal(view.hot[0][0].cpu(), y)
            assert torch.equal(view.cold[0][0], x)
        # Many at once, and nothing at all if one of them is wrong.
        hot, cold = layout.rank[1][:9], layout.rank[1][140:149]
        x, y = [layout.hot[1][:9].cpu(), layout.cold[1][7:16].clone()]
        with pytest.raises(RuntimeError, match='reattach'):
            holder.swaps(layout, [(1, hot[0], cold[0]), (1, hot[1], hot[2])])
        holder.swaps(layout, [(1, *pair) for pair in zip(hot, cold)])
        for view in (layout, holder.attach(path)):
            assert view.rank[1][:9] == cold and view.rank[1][140:149] == hot
            assert torch.equal(view.hot[1][:9].cpu(), y)
            assert torch.equal(view.cold[1][7:16], x)
        del view, layout


def digest(layout):
    h = hashlib.sha256()
    for t in [*layout.cold, *layout.hot, *(x[2] for x in layout.dense.values())]:
        assert t.data_ptr() % 64 == 0
        for chunk in t.view(torch.uint8).flatten().split(64 << 20):
            h.update(chunk.cpu().numpy())
    return h.hexdigest()


def benchmark(layout):
    from blood.colab.hybrid.experts import Moe, mb
    torch.set_num_threads(1)
    cold = mb.Cold()
    # Ordinary process-local storage, identical bits, shapes and routing.
    local = stage.StageLayout(meta=layout.meta, rank=layout.rank,
                              hot=[t.clone() for t in layout.hot],
                              cold=[t.clone() for t in layout.cold],
                              dense={k: (d, s, t.clone()) for k, (d, s, t) in layout.dense.items()})
    torch.manual_seed(42)
    x = torch.randn(1, layout.meta['n'], device='cuda').bfloat16()
    w = torch.rand(1, mb.TOP, device='cuda')
    ids = torch.tensor([[row[i:i+4] + row[133+i:135+i] for row in layout.rank]
                        for i in range(64)], device='cuda')
    times = {'local': [], 'attached': []}
    hashes = set()
    try:
        for label in ('local', 'attached', 'attached', 'local'):
            with Moe(local if label == 'local' else layout, cold) as moe:
                for step in range(72):
                    start = time.perf_counter()
                    outputs = []
                    for l in range(layout.meta['layers']):
                        moe.begin(l, x, ids[step % len(ids), l:l+1], w)
                        outputs.append(moe.end())
                    moe.synchronize()
                    torch.cuda.synchronize()
                    if step >= 8:
                        times[label].append(1000 * (time.perf_counter() - start))
                out = torch.stack(outputs).cpu()
                assert out.isfinite().all() and out.count_nonzero()
                hashes.add(hashlib.sha256(out.view(torch.uint8).numpy()).hexdigest())
        assert len(hashes) == 1
        print('Moe K=1 two layers 128 steps median ms',
              {k: round(statistics.median(v), 4) for k, v in times.items()}, 'output', hashes.pop())
    finally:
        cold.release()


def engine(path, crash):
    start = time.perf_counter()
    layout = holder.attach(path)
    print('attach seconds', round(time.perf_counter() - start, 4), flush=True)
    print('weights sha256', digest(layout), flush=True)
    if crash:
        os.kill(os.getpid(), signal.SIGKILL)
    benchmark(layout)


def proof():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        # Include the observer's reduction kernel and context in both readings.
        assert torch.ones(14376960, device='cuda', dtype=torch.uint8).count_nonzero()
        torch.cuda.empty_cache()
        before = torch.cuda.mem_get_info()[0]
        with running(path, 'production'):
            held = torch.cuda.mem_get_info()[0]
            resident = holder.attach(path)
            results = []
            for mode in ('crash', 'restart'):
                p = subprocess.run([sys.executable, '-m', 'blood.colab.hybrid.test_holder', mode, tmp],
                                   text=True, stdout=subprocess.PIPE, timeout=100)
                print(mode, p.returncode, p.stdout, flush=True)
                assert p.returncode == (-signal.SIGKILL if mode == 'crash' else 0)
                results.append(p.stdout.split('weights sha256 ')[1].splitlines()[0])
            assert results[0] == results[1]
            assert resident.hot[0][0].count_nonzero()
            del resident
        torch.cuda.empty_cache()
        after = torch.cuda.mem_get_info()[0]
        print('free VRAM bytes before, held, after', before, held, after)
        assert after >= before - (128 << 20)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA IPC')
def test_repack(tmp_path):
    path = tmp_path / 'repack'
    with running(path, 'small'):
        check_roundtrip(path, 133, 143)


def check_roundtrip(path, start, end):
    from blood.colab.hybrid.fast import QuantMatrix
    control = lambda **kw: holder.control(path, 'repack', **kw)
    status = lambda: holder.control(path, 'status')
    initial = status()
    print('initial', initial, flush=True)
    x = holder.attach(path)
    before = digest(x)
    rank = x.rank
    hot = x.hot[0][0]
    cold = x.cold[0][0]
    promoted = cold.clone()
    del x
    with pytest.raises(RuntimeError, match='attachment'):
        control(H=end, dense='pair4')
    del hot
    assert status()['attached'] == 1
    del cold
    assert status() == initial
    with pytest.raises(RuntimeError, match='invalid H'):
        control(H=385)
    packed = control(H=end, dense='pair4', keep_bf16=True)
    print('packed', packed, flush=True)
    x = holder.attach(path)
    assert x.meta['H'] == end and rank == x.rank
    assert torch.equal(x.hot[0][start].cpu(), promoted)
    for name in holder._targets(x):
        kind, shape, q = x.dense[name]
        assert kind == 'PAIR4' and isinstance(q, QuantMatrix)
        assert (q.cols, q.rows) == tuple(shape)
        assert q.groups == (x.dense[name.replace('output_a', 'q_b')][1][1] // q.cols
                            if 'output_a' in name else 1)
        assert q.codes.count_nonzero() and q.scales.count_nonzero()
    del q, x
    assert control(H=start - 1)['H'] == start - 1
    restored = control(H=start, dense='bf16')
    print('restored', restored, flush=True)
    assert restored == initial
    after = digest(holder.attach(path))
    print('BF16 sha256', before, after, flush=True)
    assert before == after


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_refuse_and_recover(monkeypatch):
    from blood.colab.hybrid.fast import FastKernels
    with os.fdopen(os.memfd_create('test'), 'rb+') as file:
        x = holder._synthetic(file.fileno(), 133, 2, False)
        x.backup = {}
        before = digest(x)
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, 'mem_get_info', lambda: (1, 1))
            with pytest.raises(ValueError, match='VRAM'):
                holder._preflight(x, 143, 'pair4', 0)
        pack = FastKernels.pack_dense
        calls = 0

        def fail(self, *args):
            nonlocal calls
            calls += 1
            if calls == 8:
                raise RuntimeError('injected')
            return pack(self, *args)

        monkeypatch.setattr(FastKernels, 'pack_dense', fail)
        with pytest.raises(RuntimeError, match='injected'):
            holder._convert(x, 'pair4', True)
        assert digest(x) == before


if __name__ == '__main__':
    if len(sys.argv) == 1:
        proof()
    elif sys.argv[1] == 'repack':
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            free = torch.cuda.mem_get_info()[0]
            if free < 4 << 30 or stage.available_ram() < 18 << 30:
                raise RuntimeError('insufficient spare capacity for two layers')
            with running(path, 'production', h=2):
                check_roundtrip(path, 2, 3)
            print('observer free VRAM before/after', free, torch.cuda.mem_get_info()[0])
    else:
        engine(sys.argv[2], sys.argv[1] == 'crash')


def _per_tensor(layout):
    def sha(t):
        return hashlib.sha256(t.view(torch.uint8).cpu().numpy()).hexdigest()
    return ({name: sha(t) for name, (_, _, t) in layout.dense.items()},
            {(l, e): sha(getattr(layout, side)[l][i])
             for l, row in enumerate(layout.rank) for e in row for side, i in [layout.slot(l, e)]})


def _line(proc, prefix):
    for line in proc.stdout:
        print(line, end='', flush=True)
        if line.startswith('adoption paused'):
            pytest.fail(line)
        if line.startswith(prefix):
            return line
    pytest.fail(f'{prefix} missing: exit {proc.wait()}')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA IPC')
def test_legacy_adoption():
    # LEGACY_HOLDER_SOURCE is a file with the holder.py from before it had a revision field
    with tempfile.TemporaryDirectory() as root, contextlib.ExitStack() as stack:
        root = Path(root)
        source = root / 'legacy.py'
        if 'LEGACY_HOLDER_SOURCE' not in os.environ:
            pytest.skip('legacy source unavailable')
        source.write_bytes(Path(os.environ['LEGACY_HOLDER_SOURCE']).read_bytes())
        old, new = root / 'old', root / 'new'

        def launch(*args):
            p = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, text=True,
                                 env=dict(os.environ, PYTHONPATH=str(stage.REPO)))
            def cleanup():
                if p.poll() is None:
                    p.kill()
                    p.wait()
            stack.callback(cleanup)
            return p

        legacy = launch(source, 'serve', '--path', old, '--H', '128', '--synthetic')
        _line(legacy, 'ready')
        expected = _per_tensor(holder.attach(old))
        child = launch('-m', holder.__name__, 'load', '--adopt', old, '--path', new,
                       '--H', '143', '--synthetic', '--dense', 'pair4', '--keep-bf16')
        _line(child, 'takeover ready')
        assert legacy.poll() is None
        legacy.kill()
        assert legacy.wait() == -signal.SIGKILL
        _line(child, 'ready')
        status = holder.control(new, 'status')
        print(status)
        assert status['H'] == 143 and status['dense'] == 'pair4'
        x = holder.attach(new)
        assert x.meta['cold_floor'] == 128
        a, b = x.rank[0][0], x.rank[0][143]
        holder.swaps(x, [(0, a, b)])
        holder.swaps(x, [(0, b, a)])
        del x
        _compare_follow(new, pair4=True)
        with pytest.raises(RuntimeError, match='minimum H'):
            holder.control(new, 'repack', H=127)
        holder.control(new, 'repack', H=128, dense='bf16')
        restored = holder.attach(new)
        assert _per_tensor(restored) == expected
        print('matched SHA256', len(expected[0]), 'dense tensors and', len(expected[1]), 'experts')
        del restored
        _compare_follow(new)
        assert _per_tensor(holder.attach(new)) == expected
        child.terminate()
        assert child.wait(timeout=8) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_sparse_restore(monkeypatch):
    from argparse import Namespace
    from blood.colab.test_stage import _build_synthetic_fixture, _FixtureHTTPServer, _source_for, _small_plan
    fix = _build_synthetic_fixture(layers=2, experts=6, n=64, ff=32)
    with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
        src = _source_for(fix, srv.base_url)
        sp = _small_plan(src, H=2, chunk_bytes=4096)
        old = stage.load(sp, device='cuda')
        srv.requests.clear()
        x = stage.StageLayout(meta=dict(old.meta, cold_floor=2, H=3), rank=old.rank,
                              hot=[], cold=old.cold, dense={})
        download = stage._download_range
        failures = []
        def once(*args):
            if not failures:
                failures.append(True)
                raise OSError('injected outage')
            return download(*args)
        monkeypatch.setattr(stage, '_download_range', once)
        monkeypatch.setattr(stage._Transfer, 'sleep', lambda self, n: None)
        holder._restore_gpu(sp, x, holder._fingerprints(old), Namespace(H=3, dense='bf16'))
        x.cold = [t[1:] for t in old.cold]
        assert failures and _per_tensor(x) == _per_tensor(old)
        routed = {src['files'][p]['name'] for p in sp.inspected['routed_by_part']}
        actual = sum(end-start for name, start, end in srv.requests if name in routed)
        print('routed range bytes', actual, 'full', sp.layers*sp.experts*3*sp.raw_matrix_bytes)
        assert actual == sp.layers*2*3*sp.raw_matrix_bytes


@pytest.mark.skipif(not hasattr(os, 'memfd_create'), reason='Linux memfd')
def test_legacy_budget(monkeypatch):
    """Check the actual pinned manifest and compact stride without allocating weights."""
    from argparse import Namespace
    plan = stage.plan(preset='g4', H=128, engram_mode='skip', strict=False)
    dense = {t['name']: (t['dtype'], t['shape'], Namespace(nbytes=t['size']))
             for ts in plan.inspected['dense_by_part'].values() for t in ts}
    phases = {role: dict(bytes=sum(s['size'] for s in plan.shards if s['role'] == role))
              for role in ('metadata', 'dense', 'routed')}
    old = Namespace(meta=dict(layers=40, experts=384, n=5120, ff=2304, H=128,
                              format='r3', expert_bytes=14376960),
                    hot=[Namespace(shape=(128, 14376960))]*40, dense=dense,
                    rank=plan.source['rank'], stats=dict(phases=phases))
    args = Namespace(H=143, synthetic=None, dense='pair4', keep_bf16=True)
    monkeypatch.setattr(stage, 'available_ram', lambda: 25*stage.GB)
    with os.fdopen(os.memfd_create('sparse-size-only'), 'rb+') as f:
        os.ftruncate(f.fileno(), plan.ram_cold_experts)
        sp, vram = holder._legacy_plan(args, old, f.fileno())
        assert vram == 90148536768         # 40 slabs of 981 whole pages
        raw = sum(len(ids)*t['raw_matrix_bytes'] for _, t, _, ids in holder._hot_ranges(sp, old.rank, 128))
        assert raw == 96259276800


def _compare_follow(path, pair4=False):
    from blood.colab.hybrid import hotset, experts
    from blood.colab.hybrid.test_hotset import batch
    x = holder.attach(path, writer=True)
    options = {}
    if pair4:
        from blood.colab.hybrid.fast import FastKernels
        assert x.dense['blk.0.ffn_gate_shexp.weight'][0] == 'PAIR4'
        options = dict(fast=FastKernels(), fast_shared=True)
    cold = experts.mb.Cold(2)
    try:
        def run(follow):
            h = hashlib.sha256()
            with experts.Moe(x, cold, follow=follow, overflow=4, copy_ns=0, **options) as moe:
                assert moe.follow is follow, moe.fallback
                for step in range(48):
                    inputs = [batch(step + l, 4, moe.device) for l in range(x.meta['layers'])]
                    outputs = []
                    for l, args in enumerate(inputs):
                        moe.begin(l, *args)
                        outputs.append(moe.end())
                    moe.synchronize()
                    for out in outputs:
                        h.update(out.cpu().numpy())
                    if follow:
                        follow.read()
                if follow:
                    follow._idle()
                    counts = follow.counts()
                    assert counts['sent'] + counts['fetched'] > 0
            return h.hexdigest()
        fixed = run(None)
        moved = run(hotset.Follower(x, half_life=8))
        print('PAIR4' if pair4 else 'BF16', 'Moe fixed/follow SHA256', fixed, moved, flush=True)
        assert fixed == moved
    finally:
        cold.release()


def _interrupted(path, where):
    """Half of one expert is copied when the parent kills us: to VRAM ('in') or to RAM ('out') by the worker
    once the host has read a step, or by a prefill that has borrowed the row ('loan')."""
    import ctypes as ct
    from blood.colab.hybrid import experts, hotset, prefill
    from blood.colab.hybrid.test_hotset import batch
    x = holder.attach(path, writer=True)
    if where == 'loan':
        lender = prefill.Loan(x, prefill.Mover(x.hot[0].device, size=65536))
        lender.take([0])[0].zero_()
        torch.cuda.synchronize()
        print('interrupted prefill loan', flush=True)
        signal.pause()
    into = where == 'in'
    to, source = (ct.c_uint64, ct.c_void_p) if into else (ct.c_void_p, ct.c_uint64)
    copy_type = ct.CFUNCTYPE(ct.c_int, to, source, ct.c_size_t, ct.c_void_p)
    begun = []

    class Follower(hotset.Follower):
        def start(self, moe):       # the worker starts next, with a copy of these pointers
            super().start(moe)
            struct, stream = (moe.over_c, moe.side) if into else (self.state.c, self.back)
            original = copy_type(ct.cast(struct.copy, ct.c_void_p).value)

            @copy_type
            def copy(to, source, size, on):
                code = original(to, source, size//2, on)
                if code:
                    return code
                stream.synchronize()    # those bytes are there; no ticket is issued, and no other copy comes
                print('interrupted', where, 'after layers', begun, 'at', size//2, 'of', size, 'bytes', flush=True)
                signal.pause()
                return 1
            self.kept = copy
            struct.copy = ct.cast(copy, ct.c_void_p)

    f = Follower(x)
    moe = experts.Moe(x, experts.mb.Cold(2), follow=f, overflow=4, copy_ns=0)
    assert moe.follow is f, moe.fallback
    c, (vram, ram) = f.state.c, f.state.table
    assert not c.fetch and not c.back and c.burst       # so that only the copies behind the last layer are left
    # Every hot expert is worth less than the cold ones, or only the doubles are worth more than the others.
    f.state.rate[:] = vram < 0 if into else (vram >= 0) & (ram >= 0)
    for l in range(x.meta['layers']):
        begun.append(l)
        moe.begin(l, *batch(l, 1, moe.device))          # one token: nothing overflows
        moe.end()
    moe.synchronize()
    f.read()                                            # as the host does behind the tokens of a step
    moe.lib.moe_rest(moe.team)
    raise AssertionError('expected an interrupted copy')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA IPC')
def test_writer_recovery(tmp_path):
    from blood.colab.hybrid.hotset import Follower
    path = tmp_path / 'exclusive'
    with running(path, 'small'):
        reader = holder.attach(path)
        expected, reader_layers = _per_tensor(reader), reader.meta['layers']
        with pytest.raises(RuntimeError, match='readers'):
            holder.attach(path, writer=True)
        with pytest.raises(ValueError, match='writer'):
            Follower(reader)
        del reader
        _compare_follow(path)
        assert _per_tensor(holder.attach(path)) == expected
        for where in ('in', 'out', 'loan'):
            code = ('from blood.colab.hybrid.test_holder import _interrupted; '
                    f'_interrupted({str(path)!r}, {where!r})')
            with subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, text=True) as proc:
                try:
                    line = _line(proc, 'interrupted')
                    assert where == 'loan' or f"{where} after layers {list(range(reader_layers))}" in line, line
                    for writer in (False, True):
                        with pytest.raises(RuntimeError, match='writer active'):
                            holder.attach(path, writer=writer)
                    assert holder.control(path, 'status')['writer']
                finally:
                    proc.kill()
                    assert proc.wait(timeout=10) == -signal.SIGKILL
            assert _per_tensor(holder.attach(path)) == expected
            print('SIGKILL', where, 'recovered all', len(expected[1]), 'experts', flush=True)
        assert holder.control(path, 'repack', spares=3)['spares'] == 3
        assert holder.attach(path, writer=True)._follow_spare.shape[1] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_freed_hot_slab_returns_its_memory():
    """A small dense tensor must not land behind a slab's rows and pin it."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    slab = stage._hot_slab(torch, 9, 14376960, 'cuda')
    assert slab.shape == (9, 14376960)
    small = [torch.empty(n, dtype=torch.uint8, device='cuda') for n in (1327104, 1572864)]
    del slab
    torch.cuda.empty_cache()
    assert torch.cuda.memory_reserved() - before <= 40 << 20
    del small
