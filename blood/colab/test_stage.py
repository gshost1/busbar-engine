"""Offline tests for blood/colab/stage.py and blood/colab/pack3.c.

All tests run completely offline using a synthetic sharded fixture served by a
local HTTP server and an independent Python/numpy reference of Blood's
ds.moe.pack4 + experts.fast_pack3.
"""

from __future__ import annotations

from array import array
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np
import pytest

from blood.colab import stage
from blood.fleet import fetch as fleet_fetch


# ---- Independent plain-Python / numpy reference from Blood source ----
# Translated directly from:
#   blood/engine/layer/moe.blood (pack4)
#   blood/engine/experts_fast.blood (fast_pack3, fast_size)

def _f32(x) -> np.float32:
    return np.float32(x)


def _f32_from_bits(bits: int) -> np.float32:
    return np.frombuffer(struct.pack('<I', bits), dtype=np.float32)[0]


def ref_pack4(d: bytes, rows: int, cols: int) -> bytearray:
    """Verbatim Python port of ds.moe.pack4."""
    blocks = cols // 32
    assert rows % 16 == 0 and cols % 32 == 0
    out = bytearray(rows * blocks * 17)
    for r in range(rows):
        strip = (r // 16) * 272 * blocks
        for k in range(blocks):
            p = (r * blocks + k) * 17
            out[strip + 256 * blocks + k * 16 + (r % 16)] = d[p]
            for v in range(4):
                dst = strip + k * 256 + v * 64 + (r % 16) * 4
                out[dst : dst + 4] = d[p + 1 + 4 * v : p + 1 + 4 * v + 4]
    return out


def ref_fast_pack3(w: bytes | bytearray, rows: int, n: int) -> bytearray:
    """Verbatim Python/float32 port of experts.fast_pack3."""
    blocks = n // 32
    from_strip = 272 * blocks
    to_strip = 208 * blocks
    assert len(w) == (rows // 16) * from_strip
    out = bytearray((rows // 16) * to_strip)

    sizes = [_f32(x) for x in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)]
    levels3 = [1, 4, 7, 12]
    scale_base = 96
    pos_inf = _f32_from_bits(0x7F800000)

    code = [0] * 256
    miss = [_f32(0.0)] * 256
    for j in range(32):
        s = _f32(_f32(_f32(8 + (j % 8)) / _f32(8.0)) * _f32_from_bits(((j // 8) + 125) << 23))
        for i in range(8):
            least = pos_inf
            for c in range(4):
                d = _f32(sizes[i] - _f32(_f32(levels3[c]) * s))
                dd = _f32(d * d)
                if dd < least:
                    least = dd
                    code[8 * j + i] = c
                    miss[8 * j + i] = dd

    for b in range((rows // 16) * blocks):
        a = (b // blocks) * from_strip
        z = (b // blocks) * to_strip
        k = b % blocks
        for r in range(16):
            c_arr = [0] * 32
            count = [_f32(0.0)] * 8
            for j in range(16):
                v = w[a + k * 256 + (j // 4) * 64 + 4 * r + (j % 4)]
                c_arr[j] = v & 15
                c_arr[16 + j] = v >> 4
                count[v & 7] = _f32(count[v & 7] + _f32(1.0))
                count[(v >> 4) & 7] = _f32(count[(v >> 4) & 7] + _f32(1.0))
            best = 0
            least = pos_inf
            for j in range(32):
                s_err = _f32(0.0)
                for i in range(8):
                    s_err = _f32(s_err + _f32(count[i] * miss[8 * j + i]))
                if s_err < least:
                    least = s_err
                    best = j
            e = int(w[a + blocks * 256 + 16 * k + r]) - 1 + (best // 8) - 2 - scale_base
            out[z + blocks * 192 + 16 * k + r] = 0 if e < 0 else min(e * 8 + (best % 8), 255)
            for j in range(32):
                v = c_arr[j]
                q = code[8 * best + (v & 7)] | (4 if v >= 8 else 0)
                v4 = j // 4
                place = z + k * 192 + 4 * r + (j % 4)
                out[place + (v4 // 4) * 64] |= (q & 3) << (2 * (v4 % 4))
                out[place + 128] |= (q >> 2) << v4
    return out


# ---- Synthetic Sharded Fixture & Fault-Injecting HTTP Server ----

def _make_engram_gguf(bf16_vals: list[int], row_elems: int = 256) -> tuple[bytes, int]:
    """Build a valid single-tensor GGUF v3 Engram shard."""
    assert len(bf16_vals) % row_elems == 0
    num_rows = len(bf16_vals) // row_elems
    out = bytearray()
    out += b'GGUF' + struct.pack('<IQQ', 3, 1, 3)
    for k, v in [('split.no', 7), ('split.count', 9), ('split.tensors.count', 1)]:
        kb = k.encode()
        out += struct.pack('<Q', len(kb)) + kb + struct.pack('<IH', 2, v)
    name = fleet_fetch.ENGRAM8_TENSOR_NAME.encode()
    out += struct.pack('<Q', len(name)) + name
    out += struct.pack('<IQQIQ', 2, row_elems, num_rows, fleet_fetch.GGML_TYPE_BF16, 0)
    pad = (32 - len(out) % 32) % 32
    out += bytes(pad)
    header_len = len(out)
    arr = array('H', bf16_vals)
    if sys.byteorder != 'little':
        arr.byteswap()
    out += arr.tobytes()
    return bytes(out), header_len


def _build_synthetic_fixture(
    layers: int = 2,
    experts: int = 6,
    n: int = 64,
    ff: int = 32,
    engram_rows: int = 64,
    seed: int = 42,
) -> dict:
    """Create a complete synthetic 5-part sharded model in memory (never written to disk)."""
    rng = np.random.default_rng(seed)
    blobs: dict[str, bytes] = {}
    files: dict[int, dict] = {}
    tensors: list[list[str]] = []

    def add_file(part: int, name: str, data: bytes, header: int) -> None:
        blobs[name] = data
        sha = hashlib.sha256(data).hexdigest()
        hsha = hashlib.sha256(data[:header]).hexdigest()
        files[part] = {
            'name': name,
            'size': len(data),
            'sha': sha,
            'etag': f'etag-{part}-{sha[:16]}',
            'header': header,
            'header_sha': hsha,
        }

    # Part 1: metadata-only shard
    meta_bytes = b'GGUF' + rng.integers(0, 256, size=252, dtype=np.uint8).tobytes()
    add_file(1, 'synth-00001-of-00005.gguf', meta_bytes, len(meta_bytes))

    # Parts 2 & 3: routed experts (split layers across 2 shards)
    raw_mat_sz = stage.mxfp4_size(ff, n)
    expected_routed: dict[tuple[int, int, str], bytes] = {}
    split_layer = max(1, layers // 2)
    for part, layer_range in ((2, range(0, split_layer)), (3, range(split_layer, layers))):
        buf = bytearray(b'GGUF' + bytes(60))  # 64-byte header
        hdr = len(buf)
        for L in layer_range:
            for kind, (rows, cols) in (('gate', (ff, n)), ('down', (n, ff)), ('up', (ff, n))):
                at = len(buf)
                t_bytes = rng.integers(0, 256, size=experts * raw_mat_sz, dtype=np.uint8).tobytes()
                buf += t_bytes
                for e in range(experts):
                    expected_routed[(L, e, kind)] = t_bytes[e * raw_mat_sz : (e + 1) * raw_mat_sz]
                tensors.append([
                    'tensor',
                    f'blk.{L}.ffn_{kind}_exps.weight',
                    'MXFP4',
                    f'{cols},{rows},{experts}',
                    str(part - 1),
                    str(at),
                    str(len(t_bytes)),
                    'routed_experts',
                    str(L),
                    str(experts),
                ])
        add_file(part, f'synth-0000{part}-of-00005.gguf', bytes(buf), hdr)

    # Part 4: synthetic Engram shard (valid lossless BF16 codes from E4M3FN)
    row_elems = 256
    engram_bf16 = [
        fleet_fetch.e4m3fn_to_bf16((i * 17 + 3) % 256)
        for i in range(engram_rows * row_elems)
    ]
    engram_bytes, engram_hdr = _make_engram_gguf(engram_bf16, row_elems=row_elems)
    add_file(4, 'synth-00004-of-00005.gguf', engram_bytes, engram_hdr)
    tensors.append([
        'tensor',
        fleet_fetch.ENGRAM8_TENSOR_NAME,
        'BF16',
        f'{row_elems},{engram_rows}',
        '3',
        str(engram_hdr),
        str(len(engram_bytes) - engram_hdr),
        'engram',
        '-',
        '0',
    ])

    # Part 5: dense tensors (BF16 & F32 with alignment gaps)
    dbuf = bytearray(b'GGUF' + bytes(124))
    dhdr = len(dbuf)
    expected_dense: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    dense_specs = [
        ('token_embd.weight', 'BF16', (16, 32), 'rest', '-'),
        ('blk.0.attn_norm.weight', 'F32', (32,), 'attention', '0'),
        ('blk.0.ffn_gate_shexp.weight', 'BF16', (32, 16), 'shared_experts', '0'),
        ('output_norm.weight', 'F32', (32,), 'rest', '-'),
    ]
    for idx, (tname, dtype, shape, group, layer_s) in enumerate(dense_specs):
        if idx == 2:
            dbuf += bytes(16)  # gap between tensors (like real part 9)
        at = len(dbuf)
        elem_sz = 4 if dtype == 'F32' else 2
        nbytes = int(np.prod(shape)) * elem_sz
        raw = rng.integers(0, 256, size=nbytes, dtype=np.uint8).tobytes()
        dbuf += raw
        expected_dense[tname] = (dtype, shape, raw)
        tensors.append([
            'tensor', tname, dtype, ','.join(map(str, shape)),
            '4', str(at), str(nbytes), group, layer_s, '0',
        ])
    add_file(5, 'synth-00005-of-00005.gguf', bytes(dbuf), dhdr)

    # Non-trivial rank permutations per layer
    rank = []
    for L in range(layers):
        perm = list(range(experts))
        rng.shuffle(perm)
        rank.append(perm)

    return {
        'blobs': blobs,
        'files': files,
        'tensors': tensors,
        'rank': rank,
        'expected_routed': expected_routed,
        'expected_dense': expected_dense,
        'engram_bf16': engram_bf16,
        'engram_hdr': engram_hdr,
        'engram_name': 'synth-00004-of-00005.gguf',
        'layers': layers,
        'experts': experts,
        'n': n,
        'ff': ff,
    }


class _FixtureHTTPServer:
    """Local ranged HTTP server with injectable faults and request logging."""

    def __init__(self, blobs: dict[str, bytes], files: dict[int, dict], fault_hook=None):
        self.blobs = blobs
        self.etags = {f['name']: f['etag'] for f in files.values()}
        self.fault_hook = fault_hook
        self.requests: list[tuple[str, int, int]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                name = self.path.lstrip('/')
                if name.startswith('moved/'):
                    self.send_response(302)
                    self.send_header('Location', '/' + name.removeprefix('moved/'))
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                if name not in parent.blobs:
                    self.send_response(404)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                data = parent.blobs[name]
                rng_hdr = self.headers.get('Range', '')
                m = re.fullmatch(r'bytes=(\d+)-(\d+)', rng_hdr)
                if not m:
                    self.send_response(416)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                start, end_inc = int(m.group(1)), int(m.group(2))
                end = end_inc + 1
                with parent._lock:
                    parent.requests.append((name, start, end))
                    req_idx = len(parent.requests) - 1

                payload = data[start:end]
                if parent.fault_hook is not None:
                    action = parent.fault_hook(name, start, end, req_idx, payload)
                    if action is not None:
                        kind = action[0]
                        if kind == 'status':
                            self.send_response(action[1])
                            for key, value in action[2].items():
                                self.send_header(key, value)
                            self.send_header('Content-Length', '0')
                            self.end_headers()
                            return
                        if kind == 'drop':
                            # Drop connection mid-response
                            self.send_response(206)
                            self.send_header('Content-Range', f'bytes {start}-{end - 1}/{len(data)}')
                            self.send_header('ETag', f'"{parent.etags[name]}"')
                            self.send_header('Content-Length', str(len(payload)))
                            self.end_headers()
                            self.wfile.write(payload[: max(1, len(payload) // 3)])
                            self.wfile.flush()
                            self.close_connection = True
                            return
                        if kind == 'short':
                            cut = action[1]
                            self.send_response(206)
                            self.send_header('Content-Range', f'bytes {start}-{end - 1}/{len(data)}')
                            self.send_header('ETag', f'"{parent.etags[name]}"')
                            self.send_header('Content-Length', str(len(payload) - cut))
                            self.end_headers()
                            self.wfile.write(payload[:-cut])
                            return
                        if kind == 'corrupt':
                            mut = bytearray(payload)
                            mut[0] ^= 0xFF
                            payload = bytes(mut)
                        if kind == 'delay':
                            time.sleep(action[1])

                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end - 1}/{len(data)}')
                self.send_header('ETag', f'"{parent.etags[name]}"')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f'http://127.0.0.1:{self.port}/'
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5.0)


def _source_for(fix: dict, base_url: str, engram_dir: Path | None = None) -> dict:
    return {
        'files': {p: dict(f) for p, f in fix['files'].items()},
        'tensors': [list(t) for t in fix['tensors']],
        'rank': [list(r) for r in fix['rank']],
        'base_url': base_url,
        'check_etag': True,
        'engram_dir': engram_dir,
    }


def _small_plan(src: dict, H: int | None = None, engram_mode: str = 'skip', chunk_bytes: int = 1024, **kw):
    return stage.plan(
        vram_bytes=512 * stage.MIB,
        ram_bytes=512 * stage.MIB,
        disk_bytes=512 * stage.MIB,
        H=H,
        source=src,
        kv_reserve_bytes=0,
        dspine2_reserve_bytes=0,
        vram_workspace_bytes=0,
        ram_workspace_bytes=0,
        disk_reserve_bytes=0,
        chunk_bytes=chunk_bytes,
        workers=4,
        max_inflight=6,
        engram_mode=engram_mode,
        engram_workers=2,
        **kw,
    )


# ---- 1. pack3.c vs Independent Blood Reference ----

class TestPack3BitExact:
    @pytest.mark.parametrize('rows,cols', [(16, 32), (32, 64), (64, 32), (48, 96)])
    def test_random_matrices_bit_exact_and_openmp(self, rows, cols):
        rng = np.random.default_rng(100 + rows * 7 + cols)
        raw = rng.integers(0, 256, size=stage.mxfp4_size(rows, cols), dtype=np.uint8).tobytes()
        file4 = ref_pack4(raw, rows, cols)
        expected = bytes(ref_fast_pack3(file4, rows, cols))

        got_file4 = stage.pack3_from_file4(file4, rows, cols, threads=1).tobytes()
        got_mxfp4_1t = stage.pack3_from_mxfp4(raw, rows, cols, threads=1).tobytes()
        got_mxfp4_mt = stage.pack3_from_mxfp4(raw, rows, cols, threads=4).tobytes()

        assert got_file4 == expected
        assert got_mxfp4_1t == expected
        assert got_mxfp4_mt == expected

    def test_zero_negative_zero_and_extreme_exponents(self):
        rows, cols = 16, 32
        blocks = cols // 32
        raw = bytearray(rows * blocks * 17)
        # Exercise every boundary exponent including underflow (<99) and overflow (>130)
        exponents = [0, 1, 95, 96, 97, 98, 99, 100, 101, 126, 127, 130, 131, 132, 254, 255]
        for r, exp in enumerate(exponents):
            p = r * 17
            raw[p] = exp
            if r == 0:
                # All positive zeros
                raw[p + 1 : p + 17] = bytes(16)
            elif r == 1:
                # All negative zeros (code 8 in both low and high nibbles -> 0x88)
                raw[p + 1 : p + 17] = bytes([0x88] * 16)
            elif r == 2:
                # Max magnitude +/- 12 (codes 7 and 15 -> 0xF7)
                raw[p + 1 : p + 17] = bytes([0xF7] * 16)
            else:
                # Mixed pattern across all 16 MXFP4 nibble codes
                raw[p + 1 : p + 17] = bytes(((j * 17 + r) & 0xFF) for j in range(16))

        file4 = ref_pack4(bytes(raw), rows, cols)
        expected = bytes(ref_fast_pack3(file4, rows, cols))
        got = stage.pack3_from_mxfp4(bytes(raw), rows, cols, threads=1).tobytes()
        assert got == expected

        # Verify clamping on scale bytes (offset blocks*192 + r):
        scales = got[192:208]
        assert scales[0] == 0    # exp=0 clamps to 0
        assert scales[15] == 255  # exp=255 clamps to 255

    def test_tie_breaking_matches_blood_strict_less_than(self):
        # Construct blocks where multiple scales or levels produce identical MSE:
        # e.g., uniform magnitude 1 (code 1), uniform magnitude 2 (code 2), uniform magnitude 0 (code 0),
        # and exact midpoints between levels.
        rows, cols = 16, 32
        raw = bytearray(rows * 17)
        for r in range(16):
            raw[r * 17] = 110 + r
            nibble = r % 8
            signed = (nibble | 8) if (r >= 8) else nibble
            byte_val = signed | (signed << 4)
            raw[r * 17 + 1 : r * 17 + 17] = bytes([byte_val] * 16)

        file4 = ref_pack4(bytes(raw), rows, cols)
        expected = bytes(ref_fast_pack3(file4, rows, cols))
        got = stage.pack3_from_mxfp4(bytes(raw), rows, cols, threads=2).tobytes()
        assert got == expected


# ---- 2. Budget Planning & Refusal ----

class TestPlanAndBudgets:
    def test_real_pinned_g4_and_h100_presets(self):
        g4 = stage.plan(preset='g4', strict=True)
        assert g4.fits is True
        assert g4.layers == 40
        assert g4.experts == 384
        assert g4.expert_bytes == 14_376_960
        assert g4.H == 122
        assert g4.disk_weights == 0
        assert g4.disk_engram_packed == 202_758_032_464
        assert any('HONEST FLAG' in w for w in g4.warnings)

        # H100 with decimal GB brief sizes must refuse due to RAM shortfall and flag H < 110
        with pytest.raises(stage.BudgetError) as exc_info:
            stage.plan(preset='h100', strict=True)
        assert 'ram' in exc_info.value.shortfalls
        assert exc_info.value.shortfalls['ram'] > 0

        h100 = stage.plan(preset='h100', strict=False)
        assert h100.fits is False
        assert h100.H == 94
        assert any('BELOW the 110-142' in w for w in h100.warnings)

    def test_budget_refuses_vram_ram_disk_shortfalls(self):
        # VRAM shortfall (dense alone is 16.84 GB)
        with pytest.raises(stage.BudgetError) as e_vram:
            stage.plan(vram_bytes=10 * stage.GB, ram_bytes=300 * stage.GB, disk_bytes=300 * stage.GB)
        assert 'vram' in e_vram.value.shortfalls

        # RAM shortfall (tight RAM where cold + inflight doesn't fit)
        with pytest.raises(stage.BudgetError) as e_ram:
            stage.plan(vram_bytes=96 * stage.GB, ram_bytes=100 * stage.GB, disk_bytes=300 * stage.GB)
        assert 'ram' in e_ram.value.shortfalls

        # Disk shortfall (disk < 202.76 GB packed engram + reserve)
        with pytest.raises(stage.BudgetError) as e_disk:
            stage.plan(vram_bytes=96 * stage.GB, ram_bytes=200 * stage.GB, disk_bytes=180 * stage.GB)
        assert 'disk' in e_disk.value.shortfalls

    def test_dry_run_cli_makes_no_network_calls(self, capsys):
        with patch('urllib.request.urlopen', side_effect=AssertionError('network called in dry-run!')):
            rc_g4 = stage.main(['dry-run', '--preset', 'g4'])
            out_g4 = capsys.readouterr().out
            rc_h100 = stage.main(['dry-run', '--preset', 'h100'])
            out_h100 = capsys.readouterr().out

        assert rc_g4 == 0
        assert 'Buffers:' in out_g4
        assert 'Shard streaming schedule' in out_g4
        assert 'zero disk' in out_g4
        assert rc_h100 == 2
        assert 'SHORTFALLS:' in out_h100


# ---- 3. End-to-End Streaming, Layout, Faults & Zero-Disk Assertion ----

class TestStreamingAndFaults:
    @pytest.mark.parametrize('device', ['numpy', 'cpu'])
    @pytest.mark.parametrize('H', [0, 2, 6])
    def test_byte_exact_layout_and_alignment_for_H(self, H, device, tmp_path):
        torch = pytest.importorskip('torch') if device == 'cpu' else None
        fix = _build_synthetic_fixture(layers=2, experts=6, n=64, ff=32)

        # Delay even chunks slightly so odd chunks arrive out of order!
        def out_of_order_delay(name, start, end, req_idx, payload):
            if (start // 1024) % 2 == 0:
                return ('delay', 0.005)
            return None

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=out_of_order_delay) as srv:
            src = _source_for(fix, srv.base_url, engram_dir=tmp_path)
            sp = _small_plan(src, H=H, engram_mode='skip', chunk_bytes=1024)
            layout = stage.load(sp, device=device, source=src, backoff_base=0.01)

        if torch is not None:
            assert all(t.dtype == torch.uint8 for t in layout.hot + layout.cold)
            layout.hot = [t.numpy() for t in layout.hot]
            layout.cold = [t.numpy() for t in layout.cold]
            kinds = {'F32': torch.float32, 'BF16': torch.bfloat16}
            assert all(t.dtype == kinds[kind] for kind, _, t in layout.dense.values())
            layout.dense = {name: (kind, shape, (t.view(torch.uint16) if kind == 'BF16' else t).numpy())
                            for name, (kind, shape, t) in layout.dense.items()}

        # Fixed interface checks
        assert layout.meta == {
            'layers': 2,
            'experts': 6,
            'n': 64,
            'ff': 32,
            'format': 'r3',
            'expert_bytes': sp.expert_bytes,
            'H': H,
        }
        assert layout.rank == fix['rank']
        assert len(layout.hot) == 2
        assert len(layout.cold) == 2

        for L in range(2):
            assert layout.hot[L].shape == (H, sp.expert_bytes)
            assert layout.cold[L].shape == (6 - H, sp.expert_bytes)
            assert layout.hot[L].dtype == np.uint8
            assert layout.cold[L].dtype == np.uint8
            # 64-byte alignment of cold host RAM buffer
            for rows in (layout.cold[L], layout.hot[L]):
                assert all(row.ctypes.data % 64 == 0 for row in rows)

            for pos, eid in enumerate(fix['rank'][L]):
                where, row = layout.slot(L, eid)
                if pos < H:
                    assert (where, row) == ('hot', pos)
                    got_exp = layout.hot[L][row].tobytes()
                else:
                    assert (where, row) == ('cold', pos - H)
                    got_exp = layout.cold[L][row].tobytes()

                exp_gate = ref_fast_pack3(ref_pack4(fix['expected_routed'][(L, eid, 'gate')], 32, 64), 32, 64)
                exp_down = ref_fast_pack3(ref_pack4(fix['expected_routed'][(L, eid, 'down')], 64, 32), 64, 32)
                exp_up = ref_fast_pack3(ref_pack4(fix['expected_routed'][(L, eid, 'up')], 32, 64), 32, 64)
                assert got_exp == bytes(exp_gate + exp_down + exp_up)

        # Dense tensors match exact dtype, shape, and raw bytes
        assert set(layout.dense.keys()) == set(fix['expected_dense'].keys())
        for tname, (dtype, shape, raw) in fix['expected_dense'].items():
            got_dtype, got_shape, got_arr = layout.dense[tname]
            assert got_dtype == dtype
            assert got_shape == shape
            assert got_arr.shape == shape
            assert got_arr.tobytes() == raw

        # Zero weights on disk: tmp_path must be completely empty!
        assert list(tmp_path.iterdir()) == []

    def test_corrupted_chunk_rejected_by_whole_shard_sha(self):
        fix = _build_synthetic_fixture(layers=2, experts=4, n=64, ff=32)

        def corrupt_one(name, start, end, req_idx, payload):
            if name == 'synth-00002-of-00005.gguf' and start == 1024:
                return ('corrupt',)
            return None

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=corrupt_one) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2, engram_mode='skip', chunk_bytes=1024)
            with pytest.raises(IOError, match='SHA256 mismatch'):
                stage.load(sp, device='numpy', source=src, backoff_base=0.01)

    def test_wrong_pinned_shard_hash_rejected(self):
        fix = _build_synthetic_fixture(layers=2, experts=4, n=64, ff=32)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            src['files'][5]['sha'] = '0' * 64  # tamper pinned hash of dense shard
            sp = _small_plan(src, H=2, engram_mode='skip', chunk_bytes=1024)
            with pytest.raises(IOError, match='SHA256 mismatch'):
                stage.load(sp, device='numpy', source=src, backoff_base=0.01)

    def test_transient_short_read_and_dropped_connection_retry_and_succeed(self):
        fix = _build_synthetic_fixture(layers=2, experts=4, n=64, ff=32)
        seen: dict[tuple[str, int], int] = {}
        lock = threading.Lock()

        def flaky(name, start, end, req_idx, payload):
            with lock:
                n = seen.get((name, start), 0)
                seen[(name, start)] = n + 1
            if n == 0 and name == 'synth-00002-of-00005.gguf' and start == 1024:
                return ('short', 7)
            if n == 0 and name == 'synth-00003-of-00005.gguf' and start == 0:
                return ('drop',)
            return None

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=flaky) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2, engram_mode='skip', chunk_bytes=1024)
            layout = stage.load(sp, device='numpy', source=src, max_attempts=3, backoff_base=0.005)
            assert layout.meta['H'] == 2

    def test_persistent_short_read_fails(self):
        fix = _build_synthetic_fixture(layers=2, experts=4, n=64, ff=32)

        def always_short(name, start, end, req_idx, payload):
            if name == 'synth-00002-of-00005.gguf' and start == 1024:
                return ('short', 5)
            return None

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=always_short) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2, engram_mode='skip', chunk_bytes=1024)
            with pytest.raises(IOError, match='download failed'):
                stage.load(sp, device='numpy', source=src, max_attempts=2, backoff_base=0.005)


# ---- 4. Engram Stage, Zero-Weight Disk Check, and Resume ----

def _packed_ok(fix: dict, path: Path) -> bool:
    body = path.read_bytes()[fleet_fetch.ENGRAM8_HEADER_SIZE:]
    return bytes(fleet_fetch.unpack_engram8_chunk(body)) == fix['blobs'][fix['engram_name']][fix['engram_hdr']:]


def _tensor_requests(fix: dict, srv: _FixtureHTTPServer) -> list:
    return [r for r in srv.requests if r[0] == fix['engram_name'] and r[1] >= fix['engram_hdr']]


class TestEngramStageAndResume:
    def test_interrupted_engram_resumes(self, tmp_path, monkeypatch):
        fix = _build_synthetic_fixture(experts=4)
        name = fix['engram_name']
        hits = []

        def interrupt_after_3(n, start, end, req_idx, payload):
            if n == name and start >= fix['engram_hdr']:
                hits.append(start)
                if len(hits) > 3:
                    return ('drop',)

        monkeypatch.setattr(fleet_fetch, 'BASE', fleet_fetch.BASE)      # _run_engram sets it for its process
        monkeypatch.setattr(fleet_fetch, 'chunk_size', lambda f: 4096)  # 8 ranges
        monkeypatch.setattr(fleet_fetch, 'time', SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic))
        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=interrupt_after_3) as srv:
            with pytest.raises(IOError):
                stage._run_engram(stage._engram_job(_source_for(fix, srv.base_url), tmp_path, 2, 0))
        assert {p.name for p in tmp_path.iterdir()} == {name, name + '.engram8.part', 'chunks.jsonl'}

        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            stats = stage._run_engram(stage._engram_job(_source_for(fix, srv.base_url), tmp_path, 2, 0))
            assert 0 < len(_tensor_requests(fix, srv)) < 8
        assert _packed_ok(fix, Path(stats['path']))

    @pytest.mark.parametrize('mode', ['after', 'parallel'])
    def test_load_with_engram_leaves_no_weights_on_disk_and_reuses_it(self, mode, tmp_path):
        fix = _build_synthetic_fixture(experts=4)
        name = fix['engram_name']
        for expected in (1, 0):
            with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
                src = _source_for(fix, srv.base_url)
                sp = _small_plan(src, H=2, engram_mode=mode, engram_dir=tmp_path)
                layout = stage.load(sp, device='numpy', source=src)
                assert len(_tensor_requests(fix, srv)) == expected
            assert layout.engram_path == tmp_path / (name + '.engram8')
            assert _packed_ok(fix, layout.engram_path)
            assert layout.stats['phases']['engram']['bytes'] == fix['files'][4]['size']
            assert {p.name for p in tmp_path.iterdir()} == {name, name + '.engram8', 'chunks.jsonl'}

    def test_cached_engram_changed_in_place_is_fetched_again(self, tmp_path):
        # More than 1 MiB packed: fetch.fill trusts the receipts of ranges that large.
        fix = _build_synthetic_fixture(experts=4, engram_rows=4224)
        for expected in (1, 1, 0):
            with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
                src = _source_for(fix, srv.base_url)
                path = stage.load(_small_plan(src, H=2, engram_mode='after', engram_dir=tmp_path), source=src).engram_path
                assert _packed_ok(fix, path)
                assert len(_tensor_requests(fix, srv)) == expected
            if expected == 1 and len(list(tmp_path.glob('damaged'))) == 0:
                with path.open('r+b') as f:
                    f.seek(700_000)
                    byte = f.read(1)[0]
                    f.seek(700_000)
                    f.write(bytes([byte ^ 1]))
                (tmp_path / 'damaged').touch()

    def test_disk_check_credits_only_what_is_reused(self, tmp_path):
        fix = _build_synthetic_fixture(experts=4, engram_rows=4224)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2, engram_mode='after', engram_dir=tmp_path)
            published = tmp_path / (fix['engram_name'] + '.engram8')
            published.write_bytes(b'x' * sp.disk_engram_packed)  # stays until the new one replaces it
            with patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(free=sp.disk_engram_packed // 2)):
                with pytest.raises(stage.BudgetError) as e:
                    stage.load(sp, source=src)
            assert 'disk' in e.value.shortfalls and srv.requests == []
            stage.load(sp, source=src)
            with patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
                stage.load(sp, source=src)
                (tmp_path / 'chunks.jsonl').unlink()  # without receipts it is fetched into a new file
                with pytest.raises(stage.BudgetError):
                    stage.load(sp, source=src)
                published.rename(str(published) + '.part')  # written over in place
                stage.load(sp, source=src)

    def test_custom_url_ignores_the_etag_for_the_engram_too(self, tmp_path):
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = dict(_source_for(fix, srv.base_url), check_etag=False)
            for f in src['files'].values():
                f['etag'] = 'of-another-host'
            layout = stage.load(_small_plan(src, H=2, engram_mode='after', engram_dir=tmp_path), source=src)
        assert _packed_ok(fix, layout.engram_path)

    @pytest.mark.parametrize('how', ['plan', 'source', 'cli'])
    def test_stage_engram_alone(self, how, tmp_path, monkeypatch, capsys):
        fix = _build_synthetic_fixture(experts=4)
        root = tmp_path / 'engram'
        old = os.umask(0o022)
        try:
            with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
                src = _source_for(fix, srv.base_url)
                if how == 'plan':
                    sp = _small_plan(src, H=2)
                    stage.load(sp, source=src)
                    path, _ = stage.stage_engram(sp, root)
                elif how == 'source':
                    path, _ = stage.stage_engram(src, root, disk_reserve_bytes=0)
                else:
                    monkeypatch.setattr(fleet_fetch, 'BASE', fleet_fetch.BASE)
                    monkeypatch.setattr(stage, 'default_source', lambda base_url=None: src)
                    assert stage.main(['engram', '--engram-dir', str(root), '--disk-reserve-gb', '0']) == 0
                    path = Path(stage.json.loads(capsys.readouterr().out.splitlines()[-1])['path'])
        finally:
            os.umask(old)
        assert _packed_ok(fix, path)
        assert {p.stat().st_mode & 0o777 for p in root.iterdir()} == {0o600}


    def test_stage_engram_checks_the_ram_of_its_process(self, tmp_path):
        src = _source_for(_build_synthetic_fixture(experts=4), 'http://127.0.0.1/')
        with patch.object(stage, 'available_ram', return_value=1000, create=True), \
             patch.object(stage, '_EngramProcess', side_effect=AssertionError('started')):
            with pytest.raises(stage.BudgetError) as e:
                stage.stage_engram(src, tmp_path, disk_reserve_bytes=0)
        assert e.value.shortfalls['ram'] > 0


# ---- 5. A failure must end the load at once and leave nothing behind ----

def _load_in_thread(*args, limit: float, **kw):
    """The exception of stage.load, which must come within the limit. Returns it with the time it took."""
    result = []

    def run():
        try:
            stage.load(*args, **kw)
        except BaseException as e:
            result.append(e)

    t0 = time.monotonic()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(limit)
    assert not thread.is_alive(), f'still loading after {limit} s'
    assert result, 'load did not fail'
    return result[0]


def _dies(refs, seconds: float = 3.0) -> bool:
    """A download thread may hold its buffer for one more read."""
    end = time.monotonic() + seconds
    while any(r() is not None for r in refs) and time.monotonic() < end:
        time.sleep(0.02)
    return all(r() is None for r in refs)


class TestFailures:
    def test_failed_submit_does_not_hang(self):
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            with patch.object(stage.concurrent.futures.ThreadPoolExecutor, 'submit',
                              side_effect=RuntimeError("can't start new thread")):
                error = _load_in_thread(_small_plan(src, H=2), source=src, limit=10)
        assert "can't start new thread" in str(error)

    @pytest.mark.parametrize('device', ['numpy', 'cpu'])
    def test_failed_load_frees_its_memory_while_the_exception_is_held(self, device):
        if device == 'cpu':
            pytest.importorskip('torch')
        fix = _build_synthetic_fixture(experts=4)
        refs = []
        empty = np.empty

        def tracked(*args, **kw):
            array = empty(*args, **kw)
            refs.append(weakref.ref(array))
            return array

        class Layout(stage.StageLayout):
            def __init__(self, **kw):
                super().__init__(**kw)
                refs.append(weakref.ref(self))
                refs.extend(map(weakref.ref, self.hot + self.cold + [t for _, _, t in self.dense.values()]))

        def corrupt(name, start, end, req_idx, payload):
            return ('corrupt',) if name == fix['files'][3]['name'] and start == 2048 else None

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=corrupt) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2)
            with patch.object(np, 'empty', tracked), patch.object(stage, 'StageLayout', Layout):
                with pytest.raises(IOError, match='SHA256 mismatch') as held:
                    stage.load(sp, device=device, source=src)
            assert len(refs) > 20
            gc.collect()
            assert _dies(refs)
            assert held.value.__traceback__ is not None
            srv.fault_hook = None
            assert stage.load(sp, device=device, source=src).meta['H'] == 2

    def test_failed_load_leaves_the_exception_of_the_caller_alone(self):
        def callers():
            kept = 'needed by a debugger'
            raise KeyError('first')

        sp = _small_plan(_source_for(_build_synthetic_fixture(experts=4), 'http://127.0.0.1/'), H=2)
        try:
            callers()
        except KeyError as first:
            with pytest.raises(IOError):
                stage.load(sp, max_attempts=1)
            assert first.__traceback__.tb_next.tb_frame.f_locals == {'kept': 'needed by a debugger'}

    def test_a_loop_of_exceptions_ends(self):
        a, b = ValueError('a'), ValueError('b')
        a.__cause__, b.__cause__ = b, a
        sp = _small_plan(_source_for(_build_synthetic_fixture(experts=4), 'http://127.0.0.1/'), H=2)
        clear, calls = stage.traceback.clear_frames, []

        def counted(tb):
            calls.append(tb)
            assert len(calls) < 10, 'does not end'
            clear(tb)

        with patch.object(stage, '_load', side_effect=a), patch.object(stage.traceback, 'clear_frames', counted):
            with pytest.raises(ValueError, match='^a$'):
                stage.load(sp)

    @pytest.mark.parametrize('weights', [('delay', 1.0), ('status', 429, {'Retry-After': '300'})])
    def test_engram_failure_stops_the_weights(self, weights, tmp_path):
        fix = _build_synthetic_fixture(experts=6)

        def slow(name, start, end, req_idx, payload):
            return None if name == fix['engram_name'] else weights

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=slow) as srv:
            src = _source_for(fix, srv.base_url)
            src['files'][4]['header_sha'] = '0' * 64
            sp = _small_plan(src, H=2, engram_mode='parallel', engram_dir=tmp_path)
            error = _load_in_thread(sp, source=src, limit=7)
            assert 'Engram stage failed' in str(error) and 'SHA256 mismatch' in str(error)
            time.sleep(1.2)
            count = len(srv.requests)
            time.sleep(1.2)
            assert len(srv.requests) == count

    def test_weight_failure_stops_the_engram(self, tmp_path):
        fix = _build_synthetic_fixture(experts=4)
        waiting = threading.Event()

        def hook(name, start, end, req_idx, payload):
            if name == fix['engram_name']:
                waiting.set()
                return ('delay', 20)
            waiting.wait(10)
            return ('corrupt',)

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=hook) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2, engram_mode='parallel', engram_dir=tmp_path)
            with patch.object(subprocess, 'Popen', wraps=subprocess.Popen) as popen:
                children = []
                popen.side_effect = lambda *a, **kw: children.append(_popen(*a, **kw)) or children[-1]
                error = _load_in_thread(sp, source=src, limit=8)
        assert 'SHA256 mismatch' in str(error)
        assert children and all(c.returncode is not None for c in children)

    def test_engram_process_ends_with_its_parent(self, tmp_path):
        fix = _build_synthetic_fixture(experts=4)
        asked = threading.Event()

        def hook(*args):
            asked.set()
            return ('delay', 20)

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=hook) as srv:
            process = stage._EngramProcess(stage._engram_job(_source_for(fix, srv.base_url), tmp_path, 1, 0))
            try:
                assert asked.wait(10)
                process.proc.stdin.close()  # as the kernel does when the parent is killed
                assert process.proc.wait(5) == 1
            finally:
                process.stop()

    def test_unfilled_layout_is_refused(self):
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2)
            with patch.object(stage, '_read_routed', return_value=0.0):
                with pytest.raises(RuntimeError, match='24 of 24 expert matrices were not packed'):
                    stage.load(sp, source=src)
            with patch.object(stage, '_read_dense'):
                with pytest.raises(RuntimeError, match='dense tensors were not filled'):
                    stage.load(sp, source=src)


_popen = subprocess.Popen


# ---- 6. Requests ----

class TestRequests:
    def test_plan_counts_requests_and_bytes_in_flight(self):
        sp = stage.plan(preset='g4', engram_mode='parallel')
        weights = sum(s['num_chunks'] for s in sp.shards if not s['to_disk'])
        assert weights < 3000
        assert sp.max_inflight * sp.chunk_bytes < 0.81 * stage.GB
        assert f'{weights:,} weights' in stage.format_plan(sp)
        # Raw range, packed range, and the three copies made by reading it back.
        assert sp.ram_engram_inflight == 4 * (128 * stage.MIB + 4 * 66 * stage.MIB)

    def test_rate_limit_holds_all_workers_for_the_advertised_time(self):
        fix = _build_synthetic_fixture(experts=6)
        times = []

        def hook(name, start, end, req_idx, payload):
            if name != fix['files'][2]['name']:
                return None
            times.append(time.monotonic())
            return ('status', 429, {'Retry-After': '200'}) if len(times) == 1 else ('delay', 0.15)

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=hook) as srv:
            src = _source_for(fix, srv.base_url)
            stage.load(_small_plan(src, H=2), source=src, max_attempts=1, backoff_base=0.002)
        after = [t - times[0] for t in times[1:]]
        assert len(after) > 10
        assert not [t for t in after if 0.05 < t < 0.4]

    def test_fifth_attempt_behind_a_redirect(self):
        fix = _build_synthetic_fixture(experts=4)
        hits = []

        def hook(name, start, end, req_idx, payload):
            if name == fix['files'][2]['name'] and start == 1024:
                hits.append(start)
                if len(hits) < 5:
                    return ('status', 500, {})

        with _FixtureHTTPServer(fix['blobs'], fix['files'], fault_hook=hook) as srv:
            src = _source_for(fix, srv.base_url + 'moved/')
            stage.load(_small_plan(src, H=2), source=src, backoff_base=0.005)
        assert len(hits) == 5

    def test_progress_line(self, capsys, monkeypatch):
        monkeypatch.setattr(stage, 'PROGRESS_SECONDS', 0, raising=False)
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            stage.load(_small_plan(src, H=2), source=src)
        assert re.search(r'weights \d+\.\d+ / \d+\.\d+ GB, \d+\.\d+ GB/s, ETA \d+ s', capsys.readouterr().out)


# ---- 7. Memory ----

class TestMemory:
    def test_dense_tensor_is_its_staging_buffer(self):
        fix = _build_synthetic_fixture(experts=4)
        made = []
        empty = np.empty
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            with patch.object(np, 'empty', lambda *a, **kw: made.append(empty(*a, **kw)) or made[-1]):
                layout = stage.load(_small_plan(src, H=2), source=src)
        for _, _, t in layout.dense.values():
            assert any(np.shares_memory(t, m) for m in made)

    def test_host_device_counts_hot_and_dense_as_ram(self):
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2)
            sp.ram_limit = sp.ram_peak + sp.vram_dense
            with pytest.raises(stage.BudgetError) as e:
                stage.load(sp, device='numpy', source=src)
            assert e.value.shortfalls == {'ram': sp.vram_hot_experts} and srv.requests == []

    def test_really_available_memory_is_checked_before_the_network(self):
        torch = pytest.importorskip('torch')
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            sp = _small_plan(src, H=2)
            with patch.object(stage, 'available_ram', return_value=1000), \
                 patch.object(torch.cuda, 'mem_get_info', return_value=(2000, 9000)):
                with pytest.raises(stage.BudgetError) as e:
                    stage.load(sp, device='cuda', source=src)
            assert e.value.shortfalls == {'ram': sp.ram_peak - 1000, 'vram': sp.vram_peak - 2000}
            assert srv.requests == []

    @pytest.mark.parametrize('files,expected', [
        ({}, 8 << 30),
        ({'proc/self/cgroup': '0::/a/b\n', 'sys/fs/cgroup/a/memory.max': '5000\n',
          'sys/fs/cgroup/a/memory.current': '3000\n', 'sys/fs/cgroup/a/memory.stat': 'anon 1\ninactive_file 500\n',
          'sys/fs/cgroup/a/b/memory.max': 'max\n', 'sys/fs/cgroup/a/b/memory.current': '10\n'}, 2500),
        ({'proc/self/cgroup': '4:cpu,memory:/\n', 'sys/fs/cgroup/memory/memory.limit_in_bytes': '5000\n',
          'sys/fs/cgroup/memory/memory.usage_in_bytes': '4000\n'}, 1000),
    ])
    def test_available_ram(self, files, expected, tmp_path):
        for name, text in ({'proc/meminfo': 'MemTotal: 99 kB\nMemAvailable:    8388608 kB\n'} | files).items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        assert stage.available_ram(tmp_path) == expected


# ---- 8. Sources and the pack3 library ----

class TestSourceChecks:
    @pytest.mark.parametrize('name', ['../x.gguf', '/etc/x', 'a/b', 'a\\b', '..', '', 'x?y', 'x\n'])
    def test_file_name_must_be_a_basename(self, name):
        src = _source_for(_build_synthetic_fixture(), 'http://127.0.0.1/')
        src['files'][4]['name'] = name
        with pytest.raises(ValueError, match='basename'):
            _small_plan(src)

    def test_overlapping_and_duplicate_tensors(self):
        fix = _build_synthetic_fixture()
        src = _source_for(fix, 'http://127.0.0.1/')
        dense = [t for t in src['tensors'] if t[4] == '4']
        dense[1][5] = str(int(dense[1][5]) - 4)
        with pytest.raises(ValueError, match='overlap'):
            _small_plan(src)

        src = _source_for(fix, 'http://127.0.0.1/')
        src['tensors'].append(list(src['tensors'][0]))  # a second blk.0 gate
        with pytest.raises(ValueError, match='duplicate'):
            _small_plan(src)

    def test_one_tensor_for_a_layer_and_kind_under_two_names(self):
        src = _source_for(_build_synthetic_fixture(), 'http://127.0.0.1/')
        again = list(next(t for t in src['tensors'] if t[1] == 'blk.1.ffn_gate_exps.weight'))
        again[1] = 'blk.01.ffn_gate_exps.weight'
        again[5] = str(src['files'][3]['size'])
        src['files'][3]['size'] += int(again[6])
        src['tensors'].append(again)
        with pytest.raises(ValueError, match='already has its gate'):
            _small_plan(src)

    def test_rows_that_cannot_be_aligned_are_refused(self):
        fix = _build_synthetic_fixture(n=32, ff=32)
        with pytest.raises(ValueError, match='multiple of 64'):
            _small_plan(_source_for(fix, 'http://127.0.0.1/'))


class TestPack3Library:
    @pytest.fixture(autouse=True)
    def unbuilt(self, monkeypatch):
        monkeypatch.setattr(stage, '_PACK3_LIB', None)
        monkeypatch.setattr(stage, '_PACK3_TRIED', False, raising=False)

    def test_concurrent_first_calls(self):
        run = subprocess.run

        def slow(*args, **kw):
            time.sleep(0.3)
            return run(*args, **kw)

        with patch.object(subprocess, 'run', slow), stage.concurrent.futures.ThreadPoolExecutor(4) as pool:
            first = pool.submit(stage.get_pack3_lib)
            time.sleep(0.1)
            libs = [pool.submit(stage.get_pack3_lib) for _ in range(3)]
            assert first.result() is not None
            assert all(lib.result() is first.result() for lib in libs)

    @pytest.mark.parametrize('files,expected', [
        ({}, 24),
        ({'proc/self/cgroup': '0::/a/b\n', 'sys/fs/cgroup/a/cpu.max': '150000 100000\n',
          'sys/fs/cgroup/a/b/cpu.max': 'max 100000\n'}, 2),
        ({'proc/self/cgroup': '0::/\n', 'sys/fs/cgroup/cpu.max': '50000 100000\n'}, 1),
        ({'sys/fs/cgroup/cpu.max': '50000 100000\n'}, 1),
        ({'proc/self/cgroup': '4:cpu,cpuacct:/\n', 'sys/fs/cgroup/cpu/cpu.cfs_quota_us': '300000\n',
          'sys/fs/cgroup/cpu/cpu.cfs_period_us': '100000\n'}, 3),
        ({'proc/self/cgroup': '4:cpu,cpuacct:/\n', 'sys/fs/cgroup/cpu/cpu.cfs_quota_us': '-1\n',
          'sys/fs/cgroup/cpu/cpu.cfs_period_us': '100000\n'}, 24),
    ])
    def test_default_threads_respect_affinity_and_quota(self, files, expected, tmp_path, monkeypatch):
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(24)))
        assert stage._usable_cpus(tmp_path) == expected

        monkeypatch.setattr(stage, '_usable_cpus', lambda: expected)
        lib = stage.get_pack3_lib()
        used = []

        def pack(src, rows, cols, out, threads):
            used.append(threads)
            return lib.pack3_from_mxfp4(src, rows, cols, out, 1)

        monkeypatch.setattr(stage, '_PACK3_LIB', SimpleNamespace(
            pack3_has_openmp=lib.pack3_has_openmp, pack3_from_mxfp4=pack))
        stage.pack3_from_mxfp4(bytes(stage.mxfp4_size(16, 32)), 16, 32)
        fix = _build_synthetic_fixture(experts=4)
        with _FixtureHTTPServer(fix['blobs'], fix['files']) as srv:
            src = _source_for(fix, srv.base_url)
            layout = stage.load(_small_plan(src, H=2), source=src)
        assert layout.stats['pack3_threads'] == expected and set(used) == {expected}

    def test_failed_build_raises_every_time_and_can_be_repeated(self):
        with patch.object(shutil, 'which', return_value=None):
            for _ in range(2):
                with pytest.raises(RuntimeError, match='no C compiler'):
                    stage.get_pack3_lib()
        assert stage.get_pack3_lib() is not None


def test_parallel_packed_engram_at_target_limits():
    p = stage.plan(vram_bytes=int(95.6*2**30), ram_bytes=176*2**30, disk_bytes=236*2**30, engram_mode="parallel")
    assert p.fits and p.H == 133 and p.context_positions == 210_000
    assert p.kv_reserve == 672_000_000 + 5_242_880
    assert p.vram_bind == 235_929_600
    assert p.vram_peak == sum((p.vram_dense, p.vram_bind, p.kv_reserve, p.vram_workspace,
                               p.dspine2_reserve, p.vram_hot_experts))
    assert p.disk_limit - p.disk_peak == 40_642_936_752
