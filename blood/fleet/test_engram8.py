"""Unit tests for the lossless MXFP8-32 Engram codec and streaming packer in fetch.py."""
from array import array
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch


def _make_engram_gguf(bf16_vals, row_elems=256):
    """Build a valid single-tensor GGUF v3 file for per_layer_token_embd.weight (BF16)."""
    assert len(bf16_vals) % row_elems == 0
    num_rows = len(bf16_vals) // row_elems
    out = bytearray()
    # GGUF v3 header: magic, version=3, n_tensors=1, n_kv=3
    out += b'GGUF' + struct.pack('<IQQ', 3, 1, 3)
    for k, v in [('split.no', 7), ('split.count', 9), ('split.tensors.count', 1)]:
        kb = k.encode()
        out += struct.pack('<Q', len(kb)) + kb + struct.pack('<IH', 2, v)
    name = fetch.ENGRAM8_TENSOR_NAME.encode()
    out += struct.pack('<Q', len(name)) + name
    out += struct.pack('<IQQIQ', 2, row_elems, num_rows, fetch.GGML_TYPE_BF16, 0)
    pad = (32 - len(out) % 32) % 32
    out += bytes(pad)
    header_len = len(out)
    arr = array('H', bf16_vals)
    if sys.byteorder != 'little':
        arr.byteswap()
    out += arr.tobytes()
    return bytes(out), header_len


class Engram8CodecTests(unittest.TestCase):
    def test_exhaustive_256_e4m3fn_codes(self):
        seen_bf16 = set()
        for code in range(256):
            bf = fetch.e4m3fn_to_bf16(code)
            self.assertGreaterEqual(bf, 0)
            self.assertLessEqual(bf, 0xFFFF)
            self.assertNotIn(bf, seen_bf16, f'duplicate BF16 0x{bf:04x} for code 0x{code:02x}')
            seen_bf16.add(bf)
            self.assertEqual(fetch.bf16_to_e4m3fn(bf), code)
            # Low 4 mantissa bits are always zero for every E4M3FN code.
            self.assertEqual(bf & 0xF, 0)

        self.assertEqual(len(seen_bf16), 256)
        # Spot-check zeros, subnormals, extremes, NaNs.
        self.assertEqual(fetch.e4m3fn_to_bf16(0x00), 0x0000)  # +0.0
        self.assertEqual(fetch.e4m3fn_to_bf16(0x80), 0x8000)  # -0.0
        self.assertEqual(fetch.e4m3fn_to_bf16(0x01), 118 << 7)  # 2^-9
        self.assertEqual(fetch.e4m3fn_to_bf16(0x07), (120 << 7) | 0x60)  # 7 * 2^-9
        self.assertEqual(fetch.e4m3fn_to_bf16(0x08), 121 << 7)  # 2^-6 (min normal)
        self.assertEqual(fetch.e4m3fn_to_bf16(0x38), 127 << 7)  # 1.0
        self.assertEqual(fetch.e4m3fn_to_bf16(0x7E), (135 << 7) | 0x60)  # 448.0
        self.assertEqual(fetch.e4m3fn_to_bf16(0xFE), 0x8000 | (135 << 7) | 0x60)  # -448.0
        self.assertEqual(fetch.e4m3fn_to_bf16(0x7F), 0x7FC0)  # +qNaN
        self.assertEqual(fetch.e4m3fn_to_bf16(0xFF), 0xFFC0)  # -qNaN

        # Exhaustive rejection of all 65,280 unrepresentable BF16 patterns.
        rejected = 0
        for bf in range(65536):
            if bf in seen_bf16:
                continue
            with self.assertRaises(ValueError):
                fetch.bf16_to_e4m3fn(bf)
            rejected += 1
        self.assertEqual(rejected, 65536 - 256)

    def test_mxfp8_32_all_256_codes_and_shifts(self):
        # Pack all 256 E4M3FN codes (8 blocks of 32) and verify bit-exact round-trip.
        all_bf = [fetch.e4m3fn_to_bf16(c) for c in range(256)]
        raw = struct.pack('<256H', *all_bf)
        packed = fetch.pack_engram8_chunk(raw)
        self.assertEqual(len(packed), 8 * 33)
        self.assertEqual(fetch.unpack_engram8_chunk(packed), raw)
        if fetch._np is not None:
            self.assertEqual(fetch._pack_engram8_numpy(raw), packed)

        # Test blocks with shifts matching Step 1 (-10..-5) plus extremes (-117, +118).
        for shift in (-117, -10, -9, -8, -7, -6, -5, 0, 5, 118):
            blk = []
            for k in range(32):
                if k == 0:
                    blk.append(0x0000)  # +0.0
                elif k == 1:
                    blk.append(0x8000)  # -0.0
                else:
                    # Use codes spanning subnormals and normals (0x01..0x7E, alternating sign).
                    code = ((k * 4) % 0x7D) + 1
                    if k & 1:
                        code |= 0x80
                    base = fetch.e4m3fn_to_bf16(code)
                    exp = ((base >> 7) & 0xFF) + shift
                    if 1 <= exp <= 254:
                        blk.append((base & 0x807F) | (exp << 7))
                    else:
                        blk.append(0x0000)
            raw_blk = struct.pack('<32H', *blk)
            pk = fetch.pack_engram8_chunk(raw_blk)
            self.assertEqual(len(pk), 33)
            self.assertEqual(fetch.unpack_engram8_chunk(pk), raw_blk)

    def test_mxfp8_32_rejects_unrepresentable_values_and_blocks(self):
        bad_singles = [
            0x3F81,  # 1.0 + low bit set
            0x3F88,  # low nibble 0x8
            0xBF8F,  # negative with low nibble 0xF
            0x0001,  # +BF16 subnormal
            0x0070,  # +BF16 subnormal with low4 zero
            0x8001,  # -BF16 subnormal
            0x7F80,  # +Inf
            0xFF80,  # -Inf
            0x7FC1,  # non-canonical +NaN
            0x7F81,  # sNaN
            0xFFFF,  # non-canonical -NaN
        ]
        for bad in bad_singles:
            vals = [0x0000] * 31 + [bad]
            with self.assertRaises(ValueError, msg=f'should reject 0x{bad:04x}'):
                fetch.pack_engram8_chunk(struct.pack('<32H', *vals))

        # Two individually valid BF16 values whose shift intervals do not overlap:
        # exp=110, m3=1 (lo=-25, hi=-11) vs exp=129, m3=7 (lo=-5, hi=8) -> impossible in 1 block.
        wide_block = [0x0000] * 30 + [(110 << 7) | 0x10, (129 << 7) | 0x70]
        with self.assertRaises(ValueError):
            fetch.pack_engram8_chunk(struct.pack('<32H', *wide_block))

        # Bad lengths.
        with self.assertRaises(ValueError):
            fetch.pack_engram8_chunk(bytes(62))
        with self.assertRaises(ValueError):
            fetch.unpack_engram8_chunk(bytes(32))

        # Corrupted packed bytes on unpack: invalid scale 0xFF, or exponent overflow/underflow.
        with self.assertRaises(ValueError):
            fetch.unpack_engram8_chunk(bytes([0xFF]) + bytes(32))
        with self.assertRaises(ValueError):
            # shift = 127 (scale=254), code 0x38 (bf_exp=127) -> exp=254 ok, code 0x40 (bf_exp=128) -> exp=255 invalid
            fetch.unpack_engram8_chunk(bytes([254, 0x40]) + bytes(31))
        with self.assertRaises(ValueError):
            # shift = -127 (scale=0), code 0x01 (bf_exp=118) -> exp=-9 invalid
            fetch.unpack_engram8_chunk(bytes([0, 0x01]) + bytes(31))

    def test_header_validation(self):
        hdr = fetch.engram8_header(256, 768_022_850)
        self.assertEqual(len(hdr), 64)
        parsed = fetch.parse_engram8_header(hdr)
        self.assertEqual(parsed['version'], 2)
        self.assertEqual(parsed['row_elems'], 256)
        self.assertEqual(parsed['num_rows'], 768_022_850)
        self.assertEqual((parsed['valid_row_start'], parsed['valid_row_end']), (0, 768_022_850))
        self.assertEqual(parsed['packed_size'], 64 + 768_022_850 * 264)

        # Valid v2 partial coverage header round-trip.
        hdr_v2 = fetch.engram8_header(256, 100, 10, 60)
        parsed_v2 = fetch.parse_engram8_header(hdr_v2)
        self.assertEqual(parsed_v2['version'], 2)
        self.assertEqual((parsed_v2['valid_row_start'], parsed_v2['valid_row_end']), (10, 60))

        # Retired v1 header must be refused with a message to pack again.
        hdr_v1 = hdr[:8] + struct.pack('<I', 1) + hdr[12:48] + bytes(16)
        with self.assertRaisesRegex(ValueError, 'pack again'):
            fetch.parse_engram8_header(hdr_v1)

        # Corrupt magic, unsupported version 3, invalid v2 range.
        for bad in (
            b'BADMAGIC' + hdr[8:],
            hdr[:8] + struct.pack('<I', 3) + hdr[12:],
            hdr[:8] + struct.pack('<I', 2) + hdr[12:48] + struct.pack('<QQ', 50, 50),
            hdr[:8] + struct.pack('<I', 2) + hdr[12:48] + struct.pack('<QQ', 0, 768_022_851),
        ):
            with self.assertRaises(ValueError):
                fetch.parse_engram8_header(bad)

    def test_streaming_fill_engram8_roundtrip_and_failure(self):
        # 8 rows x 256 elems = 2048 values across shifts -10..-5 with +0.0 and -0.0.
        shifts = [-10, -9, -8, -7, -6, -5, -8, -7]
        bf16_vals = []
        for r, sh in enumerate(shifts):
            for b in range(8):
                for k in range(32):
                    if k == 0:
                        bf16_vals.append(0x0000)
                    elif k == 1:
                        bf16_vals.append(0x8000)
                    else:
                        code = ((r * 31 + b * 7 + k * 3) % 0x7D) + 1
                        if (k + b) & 1:
                            code |= 0x80
                        base = fetch.e4m3fn_to_bf16(code)
                        exp = ((base >> 7) & 0xFF) + sh
                        bf16_vals.append((base & 0x807F) | (exp << 7))

        gguf_bytes, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(gguf_bytes),
                sha=sha(gguf_bytes),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(gguf_bytes[:hdr_len]),
                ranges=[[0, len(gguf_bytes)]],
            )
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: gguf_bytes[a:b]) as get:
                fetch.fill([spec], root=root, workers=2, pack_engram8=True)
                self.assertGreaterEqual(get.call_count, 2)

            sparse_path = root / spec['name']
            packed_path = root / (spec['name'] + '.engram8')
            self.assertEqual(sparse_path.stat().st_size, len(gguf_bytes))
            self.assertEqual(sparse_path.read_bytes()[:hdr_len], gguf_bytes[:hdr_len])
            self.assertEqual(packed_path.stat().st_size, 64 + 8 * 264)

            packed_bytes = packed_path.read_bytes()
            parsed = fetch.parse_engram8_header(packed_bytes[:64])
            self.assertEqual(parsed['num_rows'], 8)
            self.assertEqual(parsed['row_elems'], 256)
            unpacked = fetch.unpack_engram8_chunk(packed_bytes[64:])
            self.assertEqual(unpacked, gguf_bytes[hdr_len:])

            # Second fill resumes from journal without re-downloading tensor chunks.
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: gguf_bytes[a:b]) as get2:
                fetch.fill([spec], root=root, workers=2, pack_engram8=True)
                self.assertEqual(get2.call_count, 0)

        # Unrepresentable value in stream must fail hard (no silent lossy fallback).
        bad_vals = list(bf16_vals)
        bad_vals[500] = 0x3F81
        bad_gguf, bad_hdr_len = _make_engram_gguf(bad_vals, row_elems=256)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(bad_gguf),
                sha=sha(bad_gguf),
                etag='test-etag',
                header=bad_hdr_len,
                header_sha=sha(bad_gguf[:bad_hdr_len]),
                ranges=[[0, len(bad_gguf)]],
            )
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: bad_gguf[a:b]):
                with self.assertRaises(ValueError):
                    fetch.fill([spec], root=root, workers=2, pack_engram8=True)

    def test_point1_corrupt_codec_valid_range_fails_whole_sha_and_invalidates_journal(self):
        # Build a valid MXFP8-32 shard, then corrupt one value to ANOTHER valid MXFP8-32 value.
        bf16_vals = [fetch.e4m3fn_to_bf16(0x38)] * (256 * 4)  # 4 rows of 1.0
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        corrupt_vals = list(bf16_vals)
        corrupt_vals[0] = fetch.e4m3fn_to_bf16(0x40)  # 2.0 (still valid MXFP8-32!)
        corrupt_gguf, _ = _make_engram_gguf(corrupt_vals, row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=sha(good_gguf),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(good_gguf[:hdr_len]),
                ranges=[[0, len(good_gguf)]],
            )
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: corrupt_gguf[a:b]):
                with self.assertRaisesRegex(IOError, 'SHA256 mismatch'):
                    fetch.fill([spec], root=root, workers=2, pack_engram8=True)
            # Journal must have invalidated the bad range so a retry with good data succeeds.
            jlines = [json.loads(l) for l in (root / 'chunks.jsonl').read_text().splitlines() if l.strip()]
            self.assertTrue(any(v is None for _, v in jlines), 'expected journal invalidation entry')
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: good_gguf[a:b]):
                fetch.fill([spec], root=root, workers=2, pack_engram8=True)
            packed_bytes = (root / (spec['name'] + '.engram8')).read_bytes()
            self.assertEqual(fetch.unpack_engram8_chunk(packed_bytes[64:]), good_gguf[hdr_len:])

    def damaged_and_tried_again(self, damage):
        # One chunk above 1 MiB packed, as its receipt is trusted without a new digest.
        good, hdr_len = _make_engram_gguf([fetch.e4m3fn_to_bf16(0x38)] * (256 * 4224), row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        spec = dict(name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf', size=len(good), sha=sha(good),
                    etag='test-etag', header=hdr_len, header_sha=sha(good[:hdr_len]), ranges=[[0, len(good)]])
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)

            def fill(download):
                with patch.object(fetch, 'download', side_effect=download):
                    fetch.fill([spec], root=root, workers=1, pack_engram8=True)

            damage(self, root, spec, good, fill)
            fill(lambda _, a, b: good[a:b])
            packed = (root / (spec['name'] + '.engram8')).read_bytes()
            self.assertEqual(sha(good[:hdr_len] + fetch.unpack_engram8_chunk(packed[64:])), spec['sha'])

    def test_part_that_does_not_decode_is_fetched_again(self):
        def damage(self, root, spec, good, fill):
            with patch.object(fetch, 'verify_engram8_sha256', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    fill(lambda _, a, b: good[a:b])
            with (root / (spec['name'] + '.engram8.part')).open('r+b') as f:
                f.seek(64)
                f.write(b'\xff')    # no such scale
            with self.assertRaisesRegex(IOError, 'SHA256 mismatch'):
                fill(lambda _, a, b: good[a:b])
        self.damaged_and_tried_again(damage)

    def test_bad_header_is_not_kept(self):
        def damage(self, root, spec, good, fill):
            with self.assertRaisesRegex(IOError, 'SHA256 mismatch'):
                fill(lambda _, a, b: b'X' + good[a + 1:b])
        self.damaged_and_tried_again(damage)

    def test_receipt_of_a_bad_header_is_ignored(self):
        def damage(self, root, spec, good, fill):
            bad = b'X' + good[1:spec['header']]
            path = root / spec['name']
            path.write_bytes(bad)
            os.truncate(path, spec['size'])
            key = f"{spec['sha']}:0:{spec['header']}"
            (root / 'chunks.jsonl').write_text(json.dumps([key, hashlib.sha256(bad).hexdigest()]) + '\n')
        self.damaged_and_tried_again(damage)

    def test_point1_partial_range_notes_skipped_whole_sha(self):
        bf16_vals = [fetch.e4m3fn_to_bf16(0x38)] * (256 * 4)
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=sha(good_gguf),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(good_gguf[:hdr_len]),
                ranges=[[0, hdr_len], [hdr_len, hdr_len + 512]],  # partial (1 of 4 rows)
            )
            buf = io.StringIO()
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: good_gguf[a:b]), \
                    contextlib.redirect_stdout(buf):
                fetch.fill([spec], root=root, workers=2, pack_engram8=True)
            self.assertIn('whole-file unpacked SHA-256 check was not possible', buf.getvalue())

    def test_point2_local_engram8_from_atomic_no_network(self):
        bf16_vals = [fetch.e4m3fn_to_bf16(((i % 120) + 1)) for i in range(256 * 4)]
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        want_sha = hashlib.sha256(good_gguf).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            shard = Path(td) / 'shard.gguf'
            shard.write_bytes(good_gguf)
            # Wrong SHA must fail and leave neither final nor temp file behind.
            with patch.object(fetch, 'download', side_effect=AssertionError('network forbidden')):
                with self.assertRaisesRegex(IOError, 'SHA256 mismatch'):
                    fetch.pack_local_engram8(shard, '0' * 64, workers=2)
            self.assertFalse((Path(td) / 'shard.gguf.engram8').exists())
            self.assertEqual(list(Path(td).glob('*.tmp.*')), [])

            # Correct SHA via CLI (--engram8-from) prints one valid JSON line and leaves shard untouched.
            r = subprocess.run(
                [sys.executable, str(Path(fetch.__file__).resolve()),
                 '--engram8-from', str(shard), '--sha256', want_sha, '--workers', '2'],
                capture_output=True, text=True, check=True,
            )
            json_lines = [l for l in r.stdout.splitlines() if l.startswith('{')]
            self.assertEqual(len(json_lines), 1)
            info = json.loads(json_lines[0])
            self.assertEqual(info['sha256'], want_sha)
            self.assertEqual(info['orig_bytes'], len(good_gguf))
            self.assertEqual(info['packed_bytes'], 64 + 4 * 264)
            self.assertEqual(shard.read_bytes(), good_gguf)
            packed = (Path(td) / 'shard.gguf.engram8').read_bytes()
            self.assertEqual(fetch.unpack_engram8_chunk(packed[64:]), good_gguf[hdr_len:])
            self.assertEqual(list(Path(td).glob('*.tmp.*')), [])

    def test_point3_backend_selection_and_python_10gb_refusal(self):
        with patch.object(fetch, '_get_c_packer', return_value=None), patch.object(fetch, '_np', None):
            with self.assertRaisesRegex(RuntimeError, 'refusing pure-Python'):
                fetch.select_engram8_backend(fetch.ENGRAM8_PYTHON_MAX_BYTES + 1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(fetch.select_engram8_backend(1024), 'python')
            self.assertIn('engram8 backend: python', buf.getvalue())

        buf = io.StringIO()
        with patch.object(fetch, '_get_c_packer', return_value=None), \
                patch.object(fetch, '_np', object()), \
                contextlib.redirect_stdout(buf):
            self.assertEqual(fetch.select_engram8_backend(fetch.ENGRAM8_PYTHON_MAX_BYTES + 1), 'numpy')
        self.assertIn('WARNING: engram8 backend: numpy', buf.getvalue())

    def test_point4_planted_tmp_library_ignored_and_dir_checked(self):
        # Plant a bogus .so at the old predictable shared /tmp path.
        old_tag = hashlib.sha256(fetch._C_PACKER_SRC.encode()).hexdigest()[:16]
        planted = Path(tempfile.gettempdir()) / f'engram8_pack_{old_tag}.so'
        planted.write_bytes(b'NOT_AN_ELF_PLANTED_LIBRARY')
        try:
            # Force re-init of C packer and verify it ignores the planted file.
            orig_lib, orig_dir, orig_tried = fetch._C_LIB, fetch._C_LIB_DIR, fetch._C_LIB_TRIED
            try:
                fetch._C_LIB, fetch._C_LIB_DIR, fetch._C_LIB_TRIED = None, None, False
                lib = fetch._get_c_packer()
                if lib is not None:
                    self.assertIsNotNone(fetch._C_LIB_DIR)
                    st = os.lstat(fetch._C_LIB_DIR)
                    self.assertEqual(stat.S_IMODE(st.st_mode), 0o700)
                    self.assertEqual(st.st_uid, os.geteuid())
                    self.assertNotEqual(Path(fetch._C_LIB_DIR) / 'engram8_pack.so', planted)
            finally:
                fetch._C_LIB, fetch._C_LIB_DIR, fetch._C_LIB_TRIED = orig_lib, orig_dir, orig_tried
        finally:
            planted.unlink(missing_ok=True)

        # Verify _verify_private_dir rejects world-writable directories.
        with tempfile.TemporaryDirectory() as td:
            os.chmod(td, 0o777)
            with self.assertRaisesRegex(RuntimeError, 'unsafe engram8 build dir mode'):
                fetch._verify_private_dir(td)

    def test_review1_interrupt_with_hole_never_publishes_and_resumes(self):
        # 4 rows, 1 row (512 B) per chunk; fail on interior chunk (row 2).
        bf16_vals = [fetch.e4m3fn_to_bf16(((i % 100) + 1)) for i in range(256 * 4)]
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=sha(good_gguf),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(good_gguf[:hdr_len]),
                ranges=[[0, len(good_gguf)]],
            )
            hole_a = hdr_len + 2 * 512

            def flaky_dl(_, a, b):
                if a == hole_a:
                    raise IOError('simulated mid-download interrupt')
                return good_gguf[a:b]

            with patch.object(fetch, 'chunk_size', return_value=512), \
                    patch.object(fetch, 'download', side_effect=flaky_dl):
                with self.assertRaisesRegex(IOError, 'simulated mid-download interrupt'):
                    fetch.fill([spec], root=root, workers=1, pack_engram8=True)

            # Final .engram8 must NOT exist while an interior hole remains; only .part exists.
            packed_path = root / (spec['name'] + '.engram8')
            part_path = root / (spec['name'] + '.engram8.part')
            self.assertFalse(packed_path.exists())
            self.assertTrue(part_path.exists())

            # Resume: only the missing chunk (and header check) is fetched, then published atomically.
            fetched = []
            def resume_dl(_, a, b):
                fetched.append((a, b))
                return good_gguf[a:b]

            with patch.object(fetch, 'chunk_size', return_value=512), \
                    patch.object(fetch, 'download', side_effect=resume_dl):
                fetch.fill([spec], root=root, workers=1, pack_engram8=True)

            self.assertEqual(fetched, [(hole_a, hole_a + 512)])
            self.assertTrue(packed_path.exists())
            self.assertFalse(part_path.exists())
            self.assertEqual(fetch.unpack_engram8_chunk(packed_path.read_bytes()[64:]), good_gguf[hdr_len:])

        # Non-contiguous partial ranges (with an interior hole) must be refused.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=sha(good_gguf),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(good_gguf[:hdr_len]),
                ranges=[[0, hdr_len + 512], [hdr_len + 2 * 512, hdr_len + 3 * 512]],
            )
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: good_gguf[a:b]):
                with self.assertRaisesRegex(ValueError, 'must be contiguous'):
                    fetch.fill([spec], root=root, workers=1, pack_engram8=True)

    def test_receipts_of_an_older_file_do_not_count_for_a_new_one(self):
        # Chunks whose packed size is above 1 MiB, as their receipts are trusted without a new digest.
        step, rows = 6144 * 512, 6144
        one = [fetch.e4m3fn_to_bf16((i % 100) + 1) for i in range(256)]
        good_gguf, hdr_len = _make_engram_gguf(one * (rows * 3), row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        spec = dict(name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf', size=len(good_gguf),
                    sha=sha(good_gguf), etag='test-etag', header=hdr_len, header_sha=sha(good_gguf[:hdr_len]))

        def fill(end, download):
            wanted = dict(spec, ranges=[[0, hdr_len + end * step]])
            with patch.object(fetch, 'chunk_size', return_value=step), \
                    patch.object(fetch, 'download', side_effect=download), \
                    contextlib.redirect_stdout(io.StringIO()):
                fetch.fill([wanted], root=root, workers=1, pack_engram8=True)

        def broken(_, a, b):
            raise IOError('simulated crash')

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fill(1, lambda _, a, b: good_gguf[a:b])
            with self.assertRaisesRegex(IOError, 'simulated crash'):
                fill(2, broken)
            fill(2, lambda _, a, b: good_gguf[a:b])
            packed = (root / (spec['name'] + '.engram8')).read_bytes()
            body = packed[64:64 + 2 * rows * 264]
            self.assertEqual(sha(fetch.unpack_engram8_chunk(body)), sha(good_gguf[hdr_len:hdr_len + 2 * step]))

    def test_stale_receipts_voided_when_sparse_gguf_recreated(self):
        # Reproduces the reviewer's bug: sparse GGUF removed before overlapping partial pack,
        # crash before first tensor download, then resume must NOT trust old >=1 MiB receipts.
        rows = 4096  # 2 MiB BF16 per chunk, 1.03 MiB packed (>= 1 MiB receipt trust threshold)
        step = rows * 512
        bf16_vals = [fetch.e4m3fn_to_bf16(((i % 100) + 1)) for i in range(256 * rows * 3)]
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=sha(good_gguf),
                etag='test-etag',
                header=hdr_len,
                header_sha=sha(good_gguf[:hdr_len]),
            )

            def run_fill(chunks_n, dl):
                s = dict(spec, ranges=[[0, hdr_len + chunks_n * step]])
                with patch.object(fetch, 'chunk_size', return_value=step), \
                        patch.object(fetch, 'download', side_effect=dl):
                    fetch.fill([s], root=root, workers=1, pack_engram8=True)

            # 1) Publish partial [0, rows) -> records >=1 MiB receipt in chunks.jsonl.
            run_fill(1, lambda _, a, b: good_gguf[a:b])
            # 2) Remove the sparse GGUF (triggers the outer recreate branch), then crash on first tensor chunk
            #    of an overlapping partial [0, 2*rows).
            (root / spec['name']).unlink()
            def crash_on_tensor(_, a, b):
                if a >= hdr_len:
                    raise IOError('crash before first tensor chunk')
                return good_gguf[a:b]
            with self.assertRaisesRegex(IOError, 'crash before first tensor chunk'):
                run_fill(2, crash_on_tensor)
            # 3) Resume: must re-fetch chunk 0 too (not skip it via stale receipt leaving zeros!).
            run_fill(2, lambda _, a, b: good_gguf[a:b])
            packed = (root / (spec['name'] + '.engram8')).read_bytes()
            body = packed[64:64 + 2 * rows * 264]
            self.assertEqual(sha(fetch.unpack_engram8_chunk(body)), sha(good_gguf[hdr_len:hdr_len + 2 * step]))

    def test_stale_receipts_voided_in_plain_bf16_path(self):
        # Plain BF16 path: >=1 MiB chunk receipt must be voided in journal when file is removed/resized.
        hdr = b'HDR0'
        chunk_sz = 1 << 20
        source = hdr + bytes((i % 251) + 1 for i in range(chunk_sz * 2))
        sha = lambda b: hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = dict(
                name='plain.gguf',
                size=len(source),
                sha=sha(source),
                etag='e',
                header=len(hdr),
                header_sha=sha(hdr),
                ranges=[[0, len(hdr)], [len(hdr), len(hdr) + chunk_sz]],
            )
            with patch.object(fetch, 'chunk_size', return_value=chunk_sz), \
                    patch.object(fetch, 'download', side_effect=lambda _, a, b: source[a:b]):
                fetch.fill([spec], root=root, workers=1, pack_engram8=False)
            # Remove file and crash before first data chunk; resume must re-fetch the 1 MiB chunk.
            (root / 'plain.gguf').unlink()
            def crash_data(_, a, b):
                if a >= len(hdr):
                    raise IOError('crash before data')
                return source[a:b]
            with patch.object(fetch, 'chunk_size', return_value=chunk_sz), \
                    patch.object(fetch, 'download', side_effect=crash_data):
                with self.assertRaisesRegex(IOError, 'crash before data'):
                    fetch.fill([spec], root=root, workers=1, pack_engram8=False)
            with patch.object(fetch, 'chunk_size', return_value=chunk_sz), \
                    patch.object(fetch, 'download', side_effect=lambda _, a, b: source[a:b]):
                fetch.fill([spec], root=root, workers=1, pack_engram8=False)
            self.assertEqual((root / 'plain.gguf').read_bytes()[len(hdr):len(hdr) + chunk_sz], source[len(hdr):len(hdr) + chunk_sz])

    def test_review3_planted_symlink_refused_in_local_and_resumable(self):
        bf16_vals = [fetch.e4m3fn_to_bf16(((i % 100) + 1)) for i in range(256 * 2)]
        good_gguf, hdr_len = _make_engram_gguf(bf16_vals, row_elems=256)
        want_sha = hashlib.sha256(good_gguf).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / 'victim.txt'
            victim.write_bytes(b'DO_NOT_TRUNCATE')

            # 1) Plant symlink at old predictable local temp name (.engram8.tmp.<pid>)
            shard = root / 'shard.gguf'
            shard.write_bytes(good_gguf)
            old_tmp = root / f'shard.gguf.engram8.tmp.{os.getpid()}'
            old_tmp.symlink_to(victim)
            fetch.pack_local_engram8(shard, want_sha, workers=1)
            self.assertEqual(victim.read_bytes(), b'DO_NOT_TRUNCATE')
            self.assertTrue((root / 'shard.gguf.engram8').exists())

            # 2) Plant symlink at resumable .engram8.part path -> must fail with OSError, victim untouched
            part_link = root / 'DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf.engram8.part'
            part_link.symlink_to(victim)
            spec = dict(
                name='DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf',
                size=len(good_gguf),
                sha=want_sha,
                etag='test-etag',
                header=hdr_len,
                header_sha=hashlib.sha256(good_gguf[:hdr_len]).hexdigest(),
                ranges=[[0, len(good_gguf)]],
            )
            with patch.object(fetch, 'download', side_effect=lambda _, a, b: good_gguf[a:b]):
                with self.assertRaises(OSError):
                    fetch.fill([spec], root=root, workers=1, pack_engram8=True)
            self.assertEqual(victim.read_bytes(), b'DO_NOT_TRUNCATE')


class ReceiptIdentityTests(unittest.TestCase):
    """Receipts count only for the file on disk they were recorded for. All chunks are above 1 MiB also when
    packed, as smaller ones are digested again anyway."""
    ROWS = 4096
    STEP = ROWS * 512

    @classmethod
    def setUpClass(cls):
        one = [fetch.e4m3fn_to_bf16((i % 100) + 1) for i in range(256)]
        cls.good, cls.hdr = _make_engram_gguf(one * (cls.ROWS * 4), row_elems=256)

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / 'cache'
        self.root.mkdir()

    def names(self):
        gguf = self.root / 'DeepSeek-V4.1-Flash-1214-BF16-00008-of-00009.gguf'
        return gguf, Path(f'{gguf}.engram8'), Path(f'{gguf}.engram8.part')

    def fill(self, pack=True, chunks=3, fail_from=None, root=None):
        """Fetch the header and the first chunks of 4. Returns which were downloaded; -1 is the header."""
        got = []

        def download(_, a, b):
            n = (a - self.hdr) // self.STEP
            if fail_from is not None and n >= fail_from:
                raise IOError('simulated crash')
            got.append(n)
            return self.good[a:b]

        sha = lambda b: hashlib.sha256(b).hexdigest()
        spec = dict(name=self.names()[0].name, size=len(self.good), sha=sha(self.good), etag='e', header=self.hdr,
                    header_sha=sha(self.good[:self.hdr]),
                    ranges=[[0, self.hdr], [self.hdr, self.hdr + chunks * self.STEP]])
        with patch.object(fetch, 'chunk_size', return_value=self.STEP), \
                patch.object(fetch, 'download', side_effect=download), contextlib.redirect_stdout(io.StringIO()):
            fetch.fill([spec], root=root or self.root, workers=1, pack_engram8=pack)
        return got

    def journal(self):
        return [json.loads(l) for l in (self.root / 'chunks.jsonl').read_text().splitlines() if l]

    def forget_identity(self):
        """Leave the journal as versions before the identity wrote it."""
        old = [e for e in self.journal() if not e[0].endswith(':file')]
        (self.root / 'chunks.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in old))

    def replace(self, path, start, end):
        """Another file of the same name, size and header, with a hole. ext4 may give it the same inode number."""
        data = bytearray(path.read_bytes())
        data[start:end] = bytes(end - start)
        path.unlink()
        path.write_bytes(data)

    def body(self, chunks=3):
        return self.good[self.hdr:self.hdr + chunks * self.STEP]

    def packed_body(self, chunks=3):
        return fetch.unpack_engram8_chunk(self.names()[1].read_bytes()[64:64 + chunks * self.ROWS * 264])

    def replaced_gguf(self, old_journal):
        gguf = self.names()[0]
        a, b = self.hdr + self.STEP, self.hdr + 2 * self.STEP
        self.fill(pack=False)
        if old_journal:
            self.forget_identity()
        self.replace(gguf, a, b)
        with self.assertRaisesRegex(IOError, 'simulated crash'):
            self.fill(pack=False, fail_from=1)
        self.assertIsNone([v for k, v in self.journal() if k.endswith(f':{a}:{b}')][-1])
        self.assertEqual(self.fill(pack=False), [1])
        self.assertTrue(gguf.read_bytes()[self.hdr:self.hdr + 3 * self.STEP] == self.body())
        self.assertEqual(self.fill(pack=False), [])

    def replaced_packed(self, old_journal, chunks):
        packed, size = self.names()[1], self.ROWS * 264
        self.fill(chunks=chunks)
        if old_journal:
            self.forget_identity()
        self.replace(packed, 64 + size, 64 + 2 * size)
        self.assertIn(1, self.fill(chunks=chunks))
        self.assertTrue(self.packed_body(chunks) == self.body(chunks))
        self.assertEqual(self.fill(chunks=chunks), [])

    def replaced_part(self, old_journal):
        part, size = self.names()[2], self.ROWS * 264
        with self.assertRaisesRegex(IOError, 'simulated crash'):
            self.fill(fail_from=2)
        if old_journal:
            self.forget_identity()
        self.replace(part, 64 + size, 64 + 2 * size)
        self.assertEqual(self.fill(), [1, 2])
        self.assertTrue(self.packed_body() == self.body())
        self.assertEqual(self.fill(), [])

    def test_replaced_gguf(self): self.replaced_gguf(False)
    def test_replaced_gguf_old_journal(self): self.replaced_gguf(True)
    def test_replaced_packed(self): self.replaced_packed(False, 3)
    def test_replaced_packed_old_journal(self): self.replaced_packed(True, 3)
    def test_replaced_packed_whole(self): self.replaced_packed(False, 4)
    def test_replaced_part(self): self.replaced_part(False)
    def test_replaced_part_old_journal(self): self.replaced_part(True)

    def test_old_journal_keeps_what_is_on_disk(self):
        self.fill()
        self.forget_identity()
        self.assertEqual(self.fill(), [])
        self.assertEqual(len([k for k, _ in self.journal() if k.endswith(':file')]), 2)

    def test_progress_of_a_part_survives_a_bad_final_file(self): self.part_beside_a_bad_final_file(False)
    def test_progress_of_a_part_survives_with_an_old_journal(self): self.part_beside_a_bad_final_file(True)

    def test_a_stray_part_does_not_hide_a_good_final_file(self):
        self.fill()
        self.names()[2].write_bytes(b'abc')
        self.forget_identity()
        self.assertEqual(self.fill(), [])

    def part_beside_a_bad_final_file(self, old_journal):
        self.fill()
        packed = self.names()[1]
        self.replace(packed, 64, packed.stat().st_size)
        with self.assertRaisesRegex(IOError, 'simulated crash'):
            self.fill(fail_from=2)
        if old_journal:
            self.forget_identity()
        self.assertEqual(self.fill(), [2])
        self.assertTrue(self.packed_body() == self.body())

    def refused(self, path):
        victim = self.root.parent / 'victim'
        for link in (os.symlink, os.link):
            with self.subTest(link=link.__name__):
                victim.write_bytes(b'DO_NOT_TRUNCATE')
                link(victim, path)
                before = victim.stat()
                try:
                    with self.assertRaisesRegex(OSError, 'refusing'):
                        self.fill()
                    after = victim.stat()
                    self.assertEqual(victim.read_bytes(), b'DO_NOT_TRUNCATE')
                    self.assertEqual((after.st_mtime_ns, after.st_nlink), (before.st_mtime_ns, before.st_nlink))
                finally:
                    for p in self.root.iterdir():
                        p.unlink()

    def test_linked_gguf_is_refused(self): self.refused(self.names()[0])
    def test_linked_journal_is_refused(self): self.refused(self.root / 'chunks.jsonl')
    def test_linked_part_is_refused(self): self.refused(self.names()[2])

    def test_cache_directory_may_be_a_link(self):
        alias = self.root.parent / 'alias'
        alias.symlink_to(self.root)
        self.assertEqual(self.fill(root=alias), [-1, 0, 1, 2])
        self.assertEqual(self.fill(), [])

    def test_new_sparse_gguf_keeps_the_packed_receipts(self):
        self.fill()
        self.names()[0].unlink()
        self.assertEqual(self.fill(), [-1])
        self.assertTrue(self.packed_body() == self.body())


if __name__ == '__main__':
    unittest.main()
