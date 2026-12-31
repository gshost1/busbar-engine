"""Guest-side sparse GGUF staging. Offsets are absolute, ends exclusive."""
from array import array
import atexit
import concurrent.futures
import ctypes
import errno
import hashlib
import http.client
import json
import os
import re
from pathlib import Path
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

try:
    import numpy as _np
except ImportError:
    _np = None

ROOT = Path('/mnt/weights')
CHUNK = 32 << 20


def chunk_size(file):
    # The host allows 3000 file requests per 5 minutes and address. Two stages fetch about
    # 200 GB each from one file, so ask for that one in larger pieces.
    return 4*CHUNK if file.get('copy') or file['size'] > 100 << 30 else CHUNK
REPO = 'https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/'
REVISION = 'd84dcdef7b153330554f89c54070152486b12b8f'
BASE = REPO + REVISION + '/BF16/'


SPARK_SIZE = 8_506_281_952
SPARK_SHA = '3087e3ebd6f397495317ce5e948cf0c3da11171d1ad93bbb42d782d8b2dbc85f'
SPARK_URL = REPO + REVISION + '/dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf'
SPARK_PATH = Path('/var/tmp/dspark.gguf')

DSPINE_REPO = 'https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8/resolve/'
DSPINE_REVISION = 'd5ccbc3d21a242c2a2f09daaf7a39c59e5f3fae9'
DSPINE_BASE = DSPINE_REPO + DSPINE_REVISION + '/'
DSPINE_PATH = ROOT / 'dspine2.gguf'
DSPINE_FILES = (
    dict(
        name='config.json',
        size=6_095,
        sha='f01c4a021ed9af3cec88cb2339328e2ab025daf371056ac8ad6283b053f0c20f',
    ),
    dict(
        name='model.safetensors.index.json',
        size=180_698,
        sha='f9eb0cb95e8ddbb39420ea002b5548bd7e5b88d51fd587507d60b9a7e27c9fcc',
    ),
    dict(
        name='model-00001-of-00002.safetensors',
        size=4_499_685_296,
        sha='708d778d27e31aa78285d989672fa6f9d590a1315d1a18adc9326d698ee86bfe',
    ),
    dict(
        name='model-00002-of-00002.safetensors',
        size=3_836_106_396,
        sha='fe7f35b41e1628c378dfa31d20b021293ea37dfb543e22fb3442a2f31845f415',
    ),
)
DSPINE_TOTAL_SIZE = sum(f['size'] for f in DSPINE_FILES)


# ---- Lossless MXFP8-32 Engram table codec (ENGRAM8 v1) ----
# Step 1 kill-test showed per_layer_token_embd.weight has 289 distinct BF16
# bit patterns (exponents 0 and 110..129, low 4 bits always 0), so plain
# 1-byte FP8 E4M3FN is lossy, while per-32-element shifted FP8 E4M3FN
# (1 UE8M0 shift byte + 32 E4M3FN bytes = 33 bytes/block, 264 bytes/256-elem
# row) round-trips 100% bit-exactly.

ENGRAM8_MAGIC = b'ENGRAM8\x00'
ENGRAM8_VERSION = 2
ENGRAM8_BLOCK_ELEMS = 32
ENGRAM8_BLOCK_BYTES = 33
ENGRAM8_BLOCK_BF16_BYTES = ENGRAM8_BLOCK_ELEMS * 2
ENGRAM8_HEADER_SIZE = 64
ENGRAM8_HEADER_FMT = '<8sIIIIQQQ16s'
ENGRAM8_TENSOR_NAME = 'per_layer_token_embd.weight'
GGML_TYPE_BF16 = 30


def _fdatasync(fd):
    fn = getattr(os, 'fdatasync', os.fsync)
    fn(fd)


def e4m3fn_to_bf16(code: int) -> int:
    """Map an 8-bit FP8 E4M3FN code (0..255) to its exact 16-bit BF16 pattern."""
    if not (0 <= code <= 255):
        raise ValueError(f'E4M3FN code out of range: {code}')
    sign = (code & 0x80) << 8
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 0:
        if mant == 0:
            return sign  # +0.0 (0x0000) or -0.0 (0x8000)
        shift = 0
        m = mant
        while (m & 0x8) == 0:
            m <<= 1
            shift += 1
        bf_exp = 127 - 6 - shift  # 118, 119, 120
        bf_mant = (m & 0x7) << 4
        return sign | (bf_exp << 7) | bf_mant
    if exp == 15 and mant == 7:
        return sign | 0x7FC0  # canonical quiet NaN, sign preserved
    bf_exp = exp + 120  # 121..135
    bf_mant = mant << 4
    return sign | (bf_exp << 7) | bf_mant


def _build_engram8_tables():
    decode = [e4m3fn_to_bf16(c) for c in range(256)]
    encode = [-1] * 65536
    for c, bf in enumerate(decode):
        assert encode[bf] == -1
        encode[bf] = c

    shift_lo = [999] * 65536
    shift_hi = [-999] * 65536
    for special in (0x0000, 0x8000, 0x7FC0, 0xFFC0):
        shift_lo[special] = -127
        shift_hi[special] = 127
    for bf in range(65536):
        if (bf & 0xF) != 0:
            continue
        exp = (bf >> 7) & 0xFF
        if exp == 0 or exp == 255:
            continue
        m3 = (bf & 0x70) >> 4
        lo = exp - (134 if m3 == 7 else 135)
        if m3 == 0:
            hi = exp - 118
        elif m3 == 4:
            hi = exp - 119
        elif m3 in (2, 6):
            hi = exp - 120
        else:
            hi = exp - 121
        shift_lo[bf] = max(lo, -127)
        shift_hi[bf] = min(hi, 127)
    return decode, encode, shift_lo, shift_hi


_E4M3_DECODE, _E4M3_ENCODE, _SHIFT_LO, _SHIFT_HI = _build_engram8_tables()
if _np is not None:
    _NP_E4M3_DECODE = _np.array(_E4M3_DECODE, dtype=_np.uint16)
    _NP_E4M3_ENCODE = _np.array(_E4M3_ENCODE, dtype=_np.int16)
    _NP_SHIFT_LO = _np.array(_SHIFT_LO, dtype=_np.int16)
    _NP_SHIFT_HI = _np.array(_SHIFT_HI, dtype=_np.int16)
_PACK_SUBCHUNK_BLOCKS = 65536  # 4 MiB BF16 per sub-chunk to keep per-worker RAM bounded

_C_PACKER_SRC = r"""
#include <stdint.h>
#include <stddef.h>

static uint16_t e4m3_dec[256];
static int16_t  e4m3_enc[65536];
static int16_t  s_lo[65536];
static int16_t  s_hi[65536];
static int      inited = 0;

static uint16_t e4m3_to_bf16_fn(uint8_t c) {
    uint16_t sign = (uint16_t)(c & 0x80u) << 8;
    uint16_t exp  = (c >> 3) & 0x0Fu;
    uint16_t mant = c & 0x07u;
    if (exp == 0) {
        if (mant == 0) return sign;
        uint16_t m = mant, sh = 0;
        while ((m & 0x08u) == 0) { m <<= 1; sh++; }
        return (uint16_t)(sign | ((121u - sh) << 7) | ((m & 0x07u) << 4));
    }
    if (exp == 15 && mant == 7) return (uint16_t)(sign | 0x7FC0u);
    return (uint16_t)(sign | ((exp + 120u) << 7) | (mant << 4));
}

void engram8_init(void) {
    if (inited) return;
    for (int i = 0; i < 65536; i++) { e4m3_enc[i] = -1; s_lo[i] = 999; s_hi[i] = -999; }
    for (int c = 0; c < 256; c++) {
        uint16_t bf = e4m3_to_bf16_fn((uint8_t)c);
        e4m3_dec[c] = bf;
        e4m3_enc[bf] = (int16_t)c;
    }
    uint16_t specs[4] = {0x0000u, 0x8000u, 0x7FC0u, 0xFFC0u};
    for (int i = 0; i < 4; i++) { s_lo[specs[i]] = -127; s_hi[specs[i]] = 127; }
    for (int bf = 0; bf < 65536; bf++) {
        if ((bf & 0x0F) != 0) continue;
        int exp = (bf >> 7) & 0xFF;
        if (exp == 0 || exp == 255) continue;
        int m3 = (bf & 0x70) >> 4;
        int lo = exp - (m3 == 7 ? 134 : 135);
        int hi = (m3 == 0) ? (exp - 118) : (m3 == 4) ? (exp - 119) : ((m3 == 2 || m3 == 6) ? (exp - 120) : (exp - 121));
        if (lo < -127) lo = -127;
        if (hi > 127) hi = 127;
        s_lo[bf] = (int16_t)lo;
        s_hi[bf] = (int16_t)hi;
    }
    inited = 1;
}

/* Returns -1 on success, or failing element index >= 0 on any non-lossless value/block. */
int64_t engram8_pack_blocks(const uint16_t *in, uint8_t *out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        const uint16_t *blk = in + b * 32;
        uint8_t *dst = out + b * 33;
        int lo = -127, hi = 127;
        for (int k = 0; k < 32; k++) {
            uint16_t v = blk[k];
            int vl = s_lo[v], vh = s_hi[v];
            if (vl > lo) lo = vl;
            if (vh < hi) hi = vh;
        }
        if (lo > hi) return (int64_t)(b * 32);
        int shift = (lo <= 0 && 0 <= hi) ? 0 : lo;
        dst[0] = (uint8_t)(shift + 127);
        for (int k = 0; k < 32; k++) {
            uint16_t v = blk[k];
            uint16_t va = v & 0x7FFFu;
            uint8_t code;
            uint16_t rt;
            if (va == 0) {
                code = (uint8_t)((v >> 8) & 0x80u);
                rt = (uint16_t)((code & 0x80u) << 8);
            } else if (va == 0x7FC0u) {
                code = (uint8_t)(((v >> 8) & 0x80u) | 0x7Fu);
                rt = (uint16_t)(((code & 0x80u) << 8) | 0x7FC0u);
            } else {
                int exp = ((v >> 7) & 0xFF) - shift;
                uint16_t unsh = (uint16_t)((v & 0x807Fu) | ((uint16_t)(exp & 0xFF) << 7));
                int16_t c = e4m3_enc[unsh];
                if (c < 0) return (int64_t)(b * 32 + k);
                code = (uint8_t)c;
                uint16_t base = e4m3_dec[code];
                rt = (uint16_t)((base & 0x807Fu) | ((uint16_t)((((base >> 7) & 0xFF) + shift) & 0xFF) << 7));
            }
            if (rt != v) return (int64_t)(b * 32 + k);
            dst[1 + k] = code;
        }
    }
    return -1;
}

/* Returns -1 on success, or failing element index >= 0 on invalid scale/exponent. */
int64_t engram8_unpack_blocks(const uint8_t *in, uint16_t *out, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *src = in + b * 33;
        uint16_t *dst = out + b * 32;
        uint8_t scale_u8 = src[0];
        if (scale_u8 == 255u) return (int64_t)(b * 32);
        int shift = (int)scale_u8 - 127;
        for (int k = 0; k < 32; k++) {
            uint8_t code = src[1 + k];
            uint16_t base = e4m3_dec[code];
            uint8_t low7 = code & 0x7Fu;
            if (low7 == 0u || low7 == 0x7Fu) {
                dst[k] = base;
            } else {
                int exp = ((base >> 7) & 0xFF) + shift;
                if (exp <= 0 || exp >= 255) return (int64_t)(b * 32 + k);
                dst[k] = (uint16_t)((base & 0x807Fu) | ((uint16_t)exp << 7));
            }
        }
    }
    return -1;
}
"""

_C_LIB_LOCK = threading.Lock()
_C_LIB = None
_C_LIB_DIR = None
_C_LIB_TRIED = False
ENGRAM8_PYTHON_MAX_BYTES = 10 * 10**9  # refuse pure-Python packer above 10 GB


def _verify_private_dir(path: str) -> None:
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f'unsafe engram8 build dir (not a directory): {path}')
    if hasattr(os, 'geteuid') and st.st_uid != os.geteuid():
        raise RuntimeError(f'unsafe engram8 build dir ownership: {path}')
    if (st.st_mode & 0o777) != 0o700:
        raise RuntimeError(f'unsafe engram8 build dir mode {oct(st.st_mode & 0o777)}: {path}')


def _get_c_packer():
    global _C_LIB, _C_LIB_DIR, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    with _C_LIB_LOCK:
        if _C_LIB_TRIED:
            return _C_LIB
        _C_LIB_TRIED = True
        if sys.byteorder != 'little' or os.environ.get('ENGRAM8_NO_C') == '1':
            return None
        cc = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
        if not cc:
            return None
        priv_dir = None
        try:
            priv_dir = tempfile.mkdtemp(prefix='engram8_c_')
            _verify_private_dir(priv_dir)
            src_path = Path(priv_dir) / 'engram8_pack.c'
            so_path = Path(priv_dir) / 'engram8_pack.so'
            src_path.write_text(_C_PACKER_SRC)
            subprocess.run(
                [cc, '-O3', '-shared', '-fPIC', str(src_path), '-o', str(so_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            src_path.unlink(missing_ok=True)
            _verify_private_dir(priv_dir)
            lib = ctypes.CDLL(str(so_path))
            lib.engram8_init.argtypes = []
            lib.engram8_init.restype = None
            lib.engram8_pack_blocks.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.engram8_pack_blocks.restype = ctypes.c_int64
            lib.engram8_unpack_blocks.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.engram8_unpack_blocks.restype = ctypes.c_int64
            lib.engram8_init()
            _C_LIB = lib
            _C_LIB_DIR = priv_dir
            atexit.register(shutil.rmtree, priv_dir, True)
        except Exception:
            if priv_dir:
                shutil.rmtree(priv_dir, ignore_errors=True)
            _C_LIB = None
            _C_LIB_DIR = None
        return _C_LIB


def select_engram8_backend(total_bytes: int) -> str:
    """Choose and announce the engram8 packer backend; refuse pure-Python above 10 GB."""
    if _get_c_packer() is not None:
        print('engram8 backend: c (ctypes -O3)', flush=True)
        return 'c'
    if _np is not None:
        print(
            'WARNING: engram8 backend: numpy (no C compiler found; expected ~0.055-0.084 GB/s/core, ~2.0 GB/s on 36 cores)',
            flush=True,
        )
        return 'numpy'
    if total_bytes > ENGRAM8_PYTHON_MAX_BYTES:
        raise RuntimeError(
            f'refusing pure-Python engram8 packer for {total_bytes} bytes (>10 GB); '
            'install a C compiler (cc/gcc/clang) or numpy'
        )
    print('engram8 backend: python (<=10 GB only)', flush=True)
    return 'python'


def _pack_engram8_c(lib, raw_bf16: bytes) -> bytearray:
    n_blocks = len(raw_bf16) // ENGRAM8_BLOCK_BF16_BYTES
    out = bytearray(n_blocks * ENGRAM8_BLOCK_BYTES)
    out_buf = (ctypes.c_char * len(out)).from_buffer(out)
    bad = lib.engram8_pack_blocks(raw_bf16, ctypes.addressof(out_buf), n_blocks)
    del out_buf
    if bad >= 0:
        raise ValueError(f'lossless MXFP8-32 pack failed at element {bad}')
    return out


def _unpack_engram8_c(lib, packed: bytes) -> bytearray:
    n_blocks = len(packed) // ENGRAM8_BLOCK_BYTES
    out = bytearray(n_blocks * ENGRAM8_BLOCK_BF16_BYTES)
    out_buf = (ctypes.c_char * len(out)).from_buffer(out)
    src = bytes(packed) if not isinstance(packed, bytes) else packed
    bad = lib.engram8_unpack_blocks(src, ctypes.addressof(out_buf), n_blocks)
    del out_buf
    if bad >= 0:
        raise ValueError(f'MXFP8-32 unpack failed at element {bad}')
    return out


def bf16_to_e4m3fn(bf16: int) -> int:
    """Map a 16-bit BF16 pattern to its exact FP8 E4M3FN code, or raise ValueError."""
    if not (0 <= bf16 <= 65535):
        raise ValueError(f'BF16 pattern out of range: {bf16}')
    code = _E4M3_ENCODE[bf16]
    if code < 0:
        raise ValueError(f'BF16 pattern 0x{bf16:04x} is not representable in plain FP8 E4M3FN')
    return code


def _pack_engram8_numpy(raw_bf16: bytes) -> bytes:
    n_blocks = len(raw_bf16) // ENGRAM8_BLOCK_BF16_BYTES
    out = bytearray(n_blocks * ENGRAM8_BLOCK_BYTES)
    out_np = _np.frombuffer(out, dtype=_np.uint8).reshape(n_blocks, ENGRAM8_BLOCK_BYTES)
    in_np = _np.frombuffer(raw_bf16, dtype='<u2').reshape(n_blocks, ENGRAM8_BLOCK_ELEMS)
    for b0 in range(0, n_blocks, _PACK_SUBCHUNK_BLOCKS):
        b1 = min(b0 + _PACK_SUBCHUNK_BLOCKS, n_blocks)
        v = in_np[b0:b1]
        lo = _NP_SHIFT_LO[v].max(axis=1)
        hi = _NP_SHIFT_HI[v].min(axis=1)
        bad_mask = lo > hi
        if _np.any(bad_mask):
            bad_local = int(_np.argmax(bad_mask))
            bad_blk = b0 + bad_local
            bad_row = v[bad_local]
            bad_vals = [f'0x{int(x):04x}' for x in bad_row if _SHIFT_LO[int(x)] > _SHIFT_HI[int(x)]]
            raise ValueError(
                f'lossless MXFP8-32 pack failed at element {bad_blk * ENGRAM8_BLOCK_ELEMS} '
                f'(shift interval [{int(lo[bad_local])}, {int(hi[bad_local])}] empty'
                + (f', unrepresentable values: {bad_vals[:4]}' if bad_vals else ', block exponent span too wide')
                + ')'
            )
        shift = _np.where((lo <= 0) & (0 <= hi), 0, lo)
        out_np[b0:b1, 0] = (shift + 127).astype(_np.uint8)
        exp = ((v >> 7) & 0xFF).astype(_np.int16) - shift[:, None]
        unshifted = (v & 0x807F) | ((exp & 0xFF).astype(_np.uint16) << 7)
        codes = _NP_E4M3_ENCODE[unshifted]
        v_abs = v & 0x7FFF
        is_zero = v_abs == 0
        is_qnan = v_abs == 0x7FC0
        is_spec = is_zero | is_qnan
        if _np.any(is_spec):
            spec_code = _np.where(is_zero, (v >> 8) & 0x80, ((v >> 8) & 0x80) | 0x7F).astype(_np.int16)
            codes = _np.where(is_spec, spec_code, codes)
        if _np.any(codes < 0):
            raise ValueError(f'lossless MXFP8-32 encode failed in block range [{b0}, {b1})')
        codes_u8 = codes.astype(_np.uint8)
        base = _NP_E4M3_DECODE[codes_u8]
        rt_exp = (((base >> 7) & 0xFF).astype(_np.int16) + shift[:, None]).astype(_np.uint16)
        rt = _np.where(is_spec, base, (base & 0x807F) | (rt_exp << 7))
        if not _np.array_equal(rt, v):
            raise ValueError(f'lossless MXFP8-32 round-trip mismatch in block range [{b0}, {b1})')
        out_np[b0:b1, 1:] = codes_u8
    return bytes(out)


def pack_engram8_chunk(raw_bf16: bytes) -> bytes:
    """Losslessly pack BF16 bytes (multiple of 64 B = 32 elems) into MXFP8-32 blocks.

    Raises ValueError on any value or 32-element block that does not round-trip
    bit-identically to BF16. Never falls back to lossy packing.
    """
    if len(raw_bf16) % ENGRAM8_BLOCK_BF16_BYTES != 0:
        raise ValueError(f'BF16 chunk length {len(raw_bf16)} is not a multiple of {ENGRAM8_BLOCK_BF16_BYTES}')
    lib = _get_c_packer()
    if lib is not None:
        return _pack_engram8_c(lib, raw_bf16)
    if _np is not None:
        return _pack_engram8_numpy(raw_bf16)
    arr = array('H')
    arr.frombytes(raw_bf16)
    if sys.byteorder != 'little':
        arr.byteswap()
    n_elems = len(arr)
    n_blocks = n_elems // ENGRAM8_BLOCK_ELEMS
    out = bytearray(n_blocks * ENGRAM8_BLOCK_BYTES)
    s_lo = _SHIFT_LO
    s_hi = _SHIFT_HI
    enc = _E4M3_ENCODE
    dec = _E4M3_DECODE
    out_pos = 0
    for i in range(0, n_elems, ENGRAM8_BLOCK_ELEMS):
        lo = -127
        hi = 127
        for j in range(i, i + ENGRAM8_BLOCK_ELEMS):
            v = arr[j]
            vl = s_lo[v]
            vh = s_hi[v]
            if vl > lo:
                lo = vl
            if vh < hi:
                hi = vh
        if lo > hi:
            bad_vals = [f'0x{arr[j]:04x}' for j in range(i, i + ENGRAM8_BLOCK_ELEMS) if s_lo[arr[j]] > s_hi[arr[j]]]
            raise ValueError(
                f'lossless MXFP8-32 pack failed at element {i} (shift interval [{lo}, {hi}] empty'
                + (f', unrepresentable values: {bad_vals[:4]}' if bad_vals else ', block exponent span too wide')
                + ')'
            )
        shift = 0 if lo <= 0 <= hi else lo
        out[out_pos] = shift + 127
        out_pos += 1
        for j in range(i, i + ENGRAM8_BLOCK_ELEMS):
            v = arr[j]
            if v == 0x0000:
                code = 0x00
                rt = 0x0000
            elif v == 0x8000:
                code = 0x80
                rt = 0x8000
            elif v == 0x7FC0:
                code = 0x7F
                rt = 0x7FC0
            elif v == 0xFFC0:
                code = 0xFF
                rt = 0xFFC0
            else:
                unshifted = (v & 0x807F) | ((((v >> 7) & 0xFF) - shift) << 7)
                code = enc[unshifted]
                if code < 0:
                    raise ValueError(f'lossless MXFP8-32 encode failed at element {j}: 0x{v:04x} shift={shift}')
                base_bf = dec[code]
                rt = (base_bf & 0x807F) | ((((base_bf >> 7) & 0xFF) + shift) << 7)
            if rt != v:
                raise ValueError(f'lossless MXFP8-32 round-trip mismatch at element {j}: 0x{v:04x} -> 0x{rt:04x}')
            out[out_pos] = code
            out_pos += 1
    return bytes(out)


def unpack_engram8_chunk(packed: bytes) -> bytes:
    """Decode MXFP8-32 packed bytes (multiple of 33 B) back to little-endian BF16 bytes."""
    if len(packed) % ENGRAM8_BLOCK_BYTES != 0:
        raise ValueError(f'packed chunk length {len(packed)} is not a multiple of {ENGRAM8_BLOCK_BYTES}')
    lib = _get_c_packer()
    if lib is not None:
        return _unpack_engram8_c(lib, packed)
    n_blocks = len(packed) // ENGRAM8_BLOCK_BYTES
    arr = array('H', [0] * (n_blocks * ENGRAM8_BLOCK_ELEMS))
    dec = _E4M3_DECODE
    in_pos = 0
    out_pos = 0
    for _ in range(n_blocks):
        scale_u8 = packed[in_pos]
        if scale_u8 == 255:
            raise ValueError('invalid MXFP8-32 scale byte 0xFF')
        shift = scale_u8 - 127
        in_pos += 1
        for _ in range(ENGRAM8_BLOCK_ELEMS):
            code = packed[in_pos]
            in_pos += 1
            base_bf = dec[code]
            if (code & 0x7F) == 0 or (code & 0x7F) == 0x7F:
                arr[out_pos] = base_bf
            else:
                exp = ((base_bf >> 7) & 0xFF) + shift
                if not (1 <= exp <= 254):
                    raise ValueError(f'MXFP8-32 decoded exponent out of range: code=0x{code:02x} shift={shift} exp={exp}')
                arr[out_pos] = (base_bf & 0x807F) | (exp << 7)
            out_pos += 1
    if sys.byteorder != 'little':
        arr.byteswap()
    return arr.tobytes()


def engram8_row_bytes(row_elems: int) -> int:
    if row_elems <= 0 or row_elems % ENGRAM8_BLOCK_ELEMS != 0:
        raise ValueError(f'row_elems {row_elems} must be a positive multiple of {ENGRAM8_BLOCK_ELEMS}')
    return (row_elems // ENGRAM8_BLOCK_ELEMS) * ENGRAM8_BLOCK_BYTES


def engram8_header(row_elems: int, num_rows: int, valid_row_start: int = 0, valid_row_end: int = None) -> bytes:
    orig_bf16_bytes = row_elems * num_rows * 2
    if valid_row_end is None:
        valid_row_end = num_rows
    if not (0 <= valid_row_start < valid_row_end <= num_rows):
        raise ValueError(f'invalid row coverage [{valid_row_start}, {valid_row_end}) for num_rows={num_rows}')
    extra = struct.pack('<QQ', valid_row_start, valid_row_end)
    return struct.pack(
        ENGRAM8_HEADER_FMT,
        ENGRAM8_MAGIC,
        ENGRAM8_VERSION,
        ENGRAM8_BLOCK_ELEMS,
        ENGRAM8_BLOCK_BYTES,
        row_elems,
        num_rows,
        ENGRAM8_HEADER_SIZE,
        orig_bf16_bytes,
        extra,
    )


def parse_engram8_header(hdr: bytes) -> dict:
    if len(hdr) != ENGRAM8_HEADER_SIZE:
        raise ValueError(f'ENGRAM8 header length {len(hdr)} != {ENGRAM8_HEADER_SIZE}')
    magic, ver, blk_elems, blk_bytes, row_elems, num_rows, data_offset, orig_bf16_bytes, reserved = struct.unpack(
        ENGRAM8_HEADER_FMT, hdr
    )
    if magic != ENGRAM8_MAGIC:
        raise ValueError(f'bad ENGRAM8 magic: {magic!r}')
    if ver == 1:
        raise ValueError('ENGRAM8 v1 format is retired (no verified row coverage); please pack again')
    if ver != ENGRAM8_VERSION:
        raise ValueError(f'unsupported ENGRAM8 version: {ver}')
    if blk_elems != ENGRAM8_BLOCK_ELEMS or blk_bytes != ENGRAM8_BLOCK_BYTES:
        raise ValueError(f'unexpected ENGRAM8 block geometry: {blk_elems} elems / {blk_bytes} B')
    if data_offset != ENGRAM8_HEADER_SIZE:
        raise ValueError(f'unexpected ENGRAM8 data_offset: {data_offset}')
    if row_elems <= 0 or row_elems % ENGRAM8_BLOCK_ELEMS != 0:
        raise ValueError(f'invalid ENGRAM8 row_elems: {row_elems}')
    if orig_bf16_bytes != row_elems * num_rows * 2:
        raise ValueError('ENGRAM8 orig_bf16_bytes mismatch')
    valid_row_start, valid_row_end = struct.unpack('<QQ', reserved)
    if not (0 <= valid_row_start < valid_row_end <= num_rows):
        raise ValueError(f'invalid ENGRAM8 v2 coverage [{valid_row_start}, {valid_row_end}) for num_rows={num_rows}')
    packed_size = data_offset + num_rows * engram8_row_bytes(row_elems)
    return dict(
        version=ver,
        block_elems=blk_elems,
        block_bytes=blk_bytes,
        row_elems=row_elems,
        num_rows=num_rows,
        data_offset=data_offset,
        orig_bf16_bytes=orig_bf16_bytes,
        valid_row_start=valid_row_start,
        valid_row_end=valid_row_end,
        packed_size=packed_size,
    )


def parse_engram_gguf_header(hdr: bytes) -> dict:
    """Parse a single-tensor GGUF shard header for per_layer_token_embd.weight (BF16)."""
    if len(hdr) < 24 or hdr[:4] != b'GGUF':
        raise ValueError('not a GGUF header')
    ver, n_tensors, n_kv = struct.unpack_from('<IQQ', hdr, 4)
    if ver != 3 or n_tensors != 1:
        raise ValueError(f'unexpected GGUF header: ver={ver} n_tensors={n_tensors}')
    off = 24
    fmts = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
    for _ in range(n_kv):
        klen = struct.unpack_from('<Q', hdr, off)[0]
        off += 8 + klen
        vtype = struct.unpack_from('<I', hdr, off)[0]
        off += 4
        if vtype == 8:
            slen = struct.unpack_from('<Q', hdr, off)[0]
            off += 8 + slen
        elif vtype in fmts:
            off += struct.calcsize(fmts[vtype])
        else:
            raise ValueError(f'unsupported GGUF kv type {vtype}')
    nlen = struct.unpack_from('<Q', hdr, off)[0]
    off += 8
    name = hdr[off:off + nlen].decode()
    off += nlen
    ndims = struct.unpack_from('<I', hdr, off)[0]
    off += 4
    dims = struct.unpack_from(f'<{ndims}Q', hdr, off)
    off += 8 * ndims
    ggml_type, tensor_off = struct.unpack_from('<IQ', hdr, off)
    off += 12
    data_start = (off + 31) // 32 * 32
    if name != ENGRAM8_TENSOR_NAME:
        raise ValueError(f'expected tensor {ENGRAM8_TENSOR_NAME}, got {name}')
    if ggml_type != GGML_TYPE_BF16:
        raise ValueError(f'expected BF16 (30) tensor, got ggml_type={ggml_type}')
    if tensor_off != 0 or ndims < 2 or any(d != 1 for d in dims[2:]):
        raise ValueError(f'unexpected tensor layout: ndims={ndims} dims={dims} offset={tensor_off}')
    row_elems, num_rows = dims[0], dims[1]
    if row_elems <= 0 or row_elems % ENGRAM8_BLOCK_ELEMS != 0:
        raise ValueError(f'row_elems {row_elems} not divisible by {ENGRAM8_BLOCK_ELEMS}')
    return dict(
        name=name,
        row_elems=row_elems,
        num_rows=num_rows,
        data_start=data_start,
        orig_bf16_bytes=row_elems * num_rows * 2,
    )


def _merge_ranges(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and merged[-1][1] >= a:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _ranges_cover_whole(ranges, total_size: int) -> bool:
    merged = _merge_ranges(ranges)
    return len(merged) == 1 and merged[0][0] == 0 and merged[0][1] >= total_size


def _pwrite_all(fd: int, data, offset: int) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise IOError('short pwrite')
        written += n


def _pread_all(fd: int, offset: int, length: int) -> bytes:
    out = bytearray()
    while len(out) < length:
        b = os.pread(fd, length - len(out), offset + len(out))
        if not b:
            raise IOError('short pread')
        out.extend(b)
    return bytes(out)


def _open_exclusive_tmp(parent: Path, prefix: str) -> tuple:
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    for _ in range(16):
        candidate = parent / f'{prefix}.{secrets.token_hex(12)}'
        try:
            fd = os.open(str(candidate), flags, 0o600)
            return candidate, fd
        except FileExistsError:
            continue
    raise IOError(f'failed to create exclusive temp file in {parent}')


def _open_regular(path: Path, flags: int) -> int:
    """Open a file of the cache for writing, but never one that is also somewhere else: no symlink, no
    second hard link. Refuses before anything is changed. The directory itself may be a symlink."""
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise OSError(errno.ELOOP, 'refusing symlink in the cache', str(path)) from e
        raise
    try:
        _check_regular(path, os.fstat(fd))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _check_regular(path: Path, st) -> None:
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.ELOOP, 'refusing symlink or non-regular file in the cache', str(path))
    if st.st_nlink != 1:
        raise OSError(errno.EMLINK, 'refusing file with more than one hard link in the cache', str(path))


def _open_resumable_nofollow(path: Path, create: bool) -> int:
    if create:
        try:
            _check_regular(path, os.lstat(path))
            path.unlink()
        except FileNotFoundError:
            pass
        return os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    fd = _open_regular(path, os.O_RDWR)
    if os.fstat(fd).st_uid != os.geteuid():
        os.close(fd)
        raise PermissionError(f'resumable staging path not owned by current user: {path}')
    return fd


def _birth_ns(path: Path) -> int:
    """Creation time of a file, 0 where the system does not tell."""
    st = os.lstat(path)
    if hasattr(st, 'st_birthtime'):
        return int(st.st_birthtime * 1e9)
    statx = getattr(ctypes.CDLL(None), 'statx', None)
    if statx is None:
        return 0
    buf = ctypes.create_string_buffer(256)
    # AT_FDCWD, AT_SYMLINK_NOFOLLOW, STATX_BTIME; stx_mask is at 0, stx_btime at 80.
    if statx(-100, os.fsencode(path), 0x100, 0x800, buf) != 0 or not struct.unpack_from('=I', buf, 0)[0] & 0x800:
        return 0
    sec, ns = struct.unpack_from('=qI', buf, 80)
    return sec * 10**9 + ns


def _identity(path: Path):
    """Which file this is, None if there is none. It survives a rename. The creation time is there as ext4 gives
    the inode number of a deleted file to the next one. A program that edits the file in place goes unnoticed."""
    try:
        st = os.lstat(path)
        return f'{st.st_dev}:{st.st_ino}:{_birth_ns(path)}'
    except FileNotFoundError:
        return None


def verify_engram8_sha256(gguf_path: Path, packed_path: Path, data_start: int, workers: int = 8) -> tuple:
    """Stream GGUF header + parallel-unpacked MXFP8-32 body through SHA-256 with bounded memory.

    Returns (hex_digest, elapsed_seconds).
    """
    t0 = time.monotonic()
    h = hashlib.sha256()
    with gguf_path.open('rb') as gf:
        hdr = gf.read(data_start)
        if len(hdr) != data_start:
            raise IOError(f'short GGUF header read: {len(hdr)} != {data_start}')
        h.update(hdr)

    with packed_path.open('rb') as pf:
        phdr = pf.read(ENGRAM8_HEADER_SIZE)
        meta = parse_engram8_header(phdr)
        total_packed = meta['packed_size'] - ENGRAM8_HEADER_SIZE
        if total_packed % ENGRAM8_BLOCK_BYTES != 0:
            raise ValueError('packed body not block-aligned')
        chunk_blocks = 262144  # ~8.65 MB packed -> 16.78 MB BF16 per in-flight chunk
        chunk_bytes = chunk_blocks * ENGRAM8_BLOCK_BYTES
        max_inflight = max(1, min(workers, 8))

        def read_and_unpack(offset: int, length: int):
            with packed_path.open('rb') as f:
                f.seek(offset)
                raw_pk = f.read(length)
            if len(raw_pk) != length:
                raise IOError(f'short packed read at {offset}: {len(raw_pk)} != {length}')
            return unpack_engram8_chunk(raw_pk)

        offsets = [
            (ENGRAM8_HEADER_SIZE + off, min(chunk_bytes, total_packed - off))
            for off in range(0, total_packed, chunk_bytes)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_inflight) as pool:
            inflight = []
            it = iter(offsets)
            for _ in range(max_inflight):
                nxt = next(it, None)
                if nxt is None:
                    break
                inflight.append(pool.submit(read_and_unpack, nxt[0], nxt[1]))
            while inflight:
                fut = inflight.pop(0)
                nxt = next(it, None)
                if nxt is not None:
                    inflight.append(pool.submit(read_and_unpack, nxt[0], nxt[1]))
                unpacked = fut.result()
                h.update(unpacked)
                del unpacked
    return h.hexdigest(), time.monotonic() - t0


def pack_local_engram8(shard_path: Path, expected_sha: str, workers: int = None) -> dict:
    """Pack a complete local BF16 Engram GGUF shard to SHARD.gguf.engram8 atomically, no network."""
    shard_path = Path(shard_path)
    shard_size = shard_path.stat().st_size
    with shard_path.open('rb') as f:
        probe = f.read(min(shard_size, 4096))
    meta = parse_engram_gguf_header(probe)
    data_start = meta['data_start']
    if data_start + meta['orig_bf16_bytes'] != shard_size:
        raise ValueError(
            f"local shard size mismatch: data_start={data_start} orig={meta['orig_bf16_bytes']} size={shard_size}"
        )
    backend = select_engram8_backend(meta['orig_bf16_bytes'])
    workers = workers or min(os.cpu_count() or 4, 36)
    final_path = shard_path.with_name(shard_path.name + '.engram8')
    expected_hdr = engram8_header(meta['row_elems'], meta['num_rows'])
    packed_size = ENGRAM8_HEADER_SIZE + meta['num_rows'] * engram8_row_bytes(meta['row_elems'])

    t_pack0 = time.monotonic()
    chunk_bf16 = (CHUNK // ENGRAM8_BLOCK_BF16_BYTES) * ENGRAM8_BLOCK_BF16_BYTES  # 32 MiB BF16
    max_inflight = max(1, min(workers, 12))
    tmp_path, tmp_fd = _open_exclusive_tmp(shard_path.parent, f'.{shard_path.name}.engram8.tmp')
    try:
        _pwrite_all(tmp_fd, expected_hdr, 0)
        os.ftruncate(tmp_fd, packed_size)

        def pack_one(a: int, b: int):
            with shard_path.open('rb') as src:
                src.seek(a)
                raw = src.read(b - a)
            if len(raw) != b - a:
                raise IOError(f'short local shard read at {a}')
            packed = pack_engram8_chunk(raw)
            del raw
            out_off = ENGRAM8_HEADER_SIZE + ((a - data_start) // ENGRAM8_BLOCK_BF16_BYTES) * ENGRAM8_BLOCK_BYTES
            _pwrite_all(tmp_fd, packed, out_off)
            del packed

        jobs = [(a, min(a + chunk_bf16, shard_size)) for a in range(data_start, shard_size, chunk_bf16)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            pending = set()
            it = iter(jobs)
            for _ in range(max_inflight):
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(pool.submit(pack_one, nxt[0], nxt[1]))
            while pending:
                done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for fut in done:
                    fut.result()
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.add(pool.submit(pack_one, nxt[0], nxt[1]))

        _fdatasync(tmp_fd)
        if os.fstat(tmp_fd).st_size != packed_size:
            raise IOError(f'wrong packed temp size: {os.fstat(tmp_fd).st_size} != {packed_size}')
        os.close(tmp_fd)
        tmp_fd = -1
        pack_sec = time.monotonic() - t_pack0

        got_sha, verify_sec = verify_engram8_sha256(shard_path, tmp_path, data_start, workers=workers)
        if got_sha != expected_sha.lower():
            raise IOError(f'SHA256 mismatch: unpacked {tmp_path} got {got_sha}, want {expected_sha.lower()}')
        os.replace(tmp_path, final_path)
    except BaseException:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        tmp_path.unlink(missing_ok=True)
        raise

    result = dict(
        source=str(shard_path),
        packed=str(final_path),
        backend=backend,
        orig_bytes=shard_size,
        packed_bytes=packed_size,
        pack_seconds=round(pack_sec, 3),
        verify_seconds=round(verify_sec, 3),
        pack_gb_s=round(shard_size / 1e9 / max(pack_sec, 1e-9), 3),
        verify_gb_s=round(shard_size / 1e9 / max(verify_sec, 1e-9), 3),
        sha256=got_sha,
    )
    print(json.dumps(result), flush=True)
    return result


def digest(path, start, end):
    h = hashlib.sha256()
    with path.open('rb') as f:
        f.seek(start)
        while start < end:
            b = f.read(min(4 << 20, end - start))
            if not b:
                raise IOError('short file')
            h.update(b)
            start += len(b)
    return h.hexdigest()


def download(file, start, end, url=None):
    attempt = waits = 0
    while True:
        # A new one each time: urllib counts the redirects of a request over all its uses.
        request = urllib.request.Request(url or BASE + file['name'], headers={
            'Range': f'bytes={start}-{end-1}', 'Accept-Encoding': 'identity'})
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                want = f"bytes {start}-{end-1}/{file['size']}"
                if r.status != 206 or r.headers.get('Content-Range') != want:
                    raise IOError('unexpected range response')
                if url is None and r.headers.get('ETag', '').strip('"') != file['etag']:
                    raise IOError('unexpected object ETag')
                data = r.read(end-start+1)
                if len(data) != end-start:
                    raise IOError('short or oversized range')
                return data
        except urllib.error.HTTPError as e:
            why = f'HTTP {e.code}'
            if e.code in (429, 503) and waits < 6:
                # Being told to wait is not a failed attempt.
                waits += 1
                reset = re.search(r'\bt=(\d+)', e.headers.get('RateLimit') or '')
                after = e.headers.get('Retry-After') or (reset[1] if reset else '')
                delay = min(int(after), 300) if after.isdigit() else 60
                print(f'progress waiting {delay} s, {why}', flush=True)
                time.sleep(delay + 1 + start % 7)
                continue
        except (OSError, http.client.HTTPException) as e:
            why = type(e).__name__
        attempt += 1
        if attempt == 5:
            raise IOError(f"download failed: {file['name']} {start}-{end}, {why}")
        time.sleep(2**attempt)


def fill(files, root=ROOT, workers=None, pack_engram8=False):
    journal = root / 'chunks.jsonl'
    known = {}
    if os.path.lexists(journal):
        with os.fdopen(_open_regular(journal, os.O_RDONLY), 'rb') as log:
            lines = log.read().splitlines()
        for line in lines:
            try:
                key, value = json.loads(line)
                known[key] = value
            except (ValueError, TypeError):
                continue  # interrupted append
    lock = threading.Lock()

    workers = workers or (12 if sum(b-a for f in files for a,b in f['ranges']) > 100 << 30 else 4)
    started = last = time.monotonic()
    transferred = 0

    def record(entries):
        if not entries:
            return
        with lock, os.fdopen(_open_regular(journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT), 'a') as log:
            for key, value in entries:
                known[key] = value
                log.write('\n' + json.dumps([key, value]) + '\n')
            log.flush()
            os.fsync(log.fileno())

    def chunk(job):
        nonlocal last, transferred
        file, start, end = job
        path = root / file['name']
        key = f"{file['sha']}:{start}:{end}"
        pin = file['header_sha'] if (start, end) == (0, file['header']) else None
        # Only entries appended after fdatasync and successful readback qualify.
        # Recheck tiny chunks and pinned headers, trust durable receipts for large chunks.
        if known.get(key) and (pin or known[key]) == known[key] and (
                end-start >= 1<<20 or digest(path, start, end) == known[key]):
            return
        data = download(file, start, end)
        sha = hashlib.sha256(data).hexdigest()
        if pin and sha != pin:
            raise IOError(f"SHA256 mismatch: header of {file['name']}")
        with os.fdopen(_open_regular(path, os.O_RDWR), 'r+b') as out:
            out.seek(start)
            out.write(data)
            out.flush()
            _fdatasync(out.fileno())
        if digest(path, start, end) != sha:
            raise IOError('failed range readback')
        record([(key, sha)])
        with lock:
            transferred += len(data)
            now = time.monotonic()
            if now-last >= 10:
                print(f'progress {transferred/1e6:.1f} MB {transferred/1e6/(now-started):.2f} MB/s', flush=True)
                last = now

    # Receipts are of two kinds, by the start of their keys: SHA: for the sparse GGUF, SHA:engram8: for the packed
    # file. The entry KIND + 'file' names the file on disk that the receipts of a kind are about.
    def receipts(kind):
        return [k for k in known if known[k] and re.fullmatch(re.escape(kind) + r'\d+:\d+', k)]

    def void_receipts(kind):
        # Durably, before the file changes, so that a crash cannot leave them active.
        record([(k, None) for k in receipts(kind)])

    def adopt(kind, path, span=lambda a, b: (a, b)):
        """Bind the receipts of a kind to this file. If they were about another one, or an older journal
        does not say, only those stay whose bytes are here."""
        found = _identity(path)
        if known.get(kind + 'file') == found:
            return

        def holds(key):
            try:
                return digest(path, *span(*map(int, key[len(kind):].split(':')))) == known[key]
            except (OSError, ValueError):
                return False

        keys = receipts(kind)
        if keys:
            print(f'progress checking {len(keys)} receipts against {path.name}', flush=True)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            good = list(pool.map(holds, keys))
        record([(k, None) for k, ok in zip(keys, good) if not ok])
        record([(kind + 'file', found)])    # last: a crash before it means checking again

    def open_sparse(file):
        path = root / file['name']
        fd = _open_regular(path, os.O_RDWR | os.O_CREAT)
        try:
            if os.fstat(fd).st_size != file['size']:
                void_receipts(file['sha'] + ':')
                os.ftruncate(fd, file['size'])
        finally:
            os.close(fd)
        adopt(file['sha'] + ':', path)

    def fill_engram8(file):
        nonlocal last, transferred
        path = root / file['name']
        packed_path = path.with_name(path.name + '.engram8')
        part_path = path.with_name(path.name + '.engram8.part')
        hdr_end = file['header']
        open_sparse(file)
        # Always fetch and verify the GGUF header into the sparse GGUF file first.
        chunk((file, 0, hdr_end))
        if digest(path, 0, hdr_end) != file['header_sha']:
            raise IOError(f"SHA256 mismatch: {path} through {hdr_end}")
        with path.open('rb') as f:
            hdr_bytes = f.read(hdr_end)
        meta = parse_engram_gguf_header(hdr_bytes)
        data_start = meta['data_start']
        if data_start != hdr_end or data_start + meta['orig_bf16_bytes'] != file['size']:
            raise ValueError(
                f"Engram GGUF size mismatch: data_start={data_start} hdr={hdr_end} "
                f"orig={meta['orig_bf16_bytes']} file_size={file['size']}"
            )
        tensor_ranges = _merge_ranges([[max(s, data_start), e] for s, e in file['ranges'] if max(s, data_start) < e])
        tensor_bytes = sum(e - s for s, e in tensor_ranges)
        select_engram8_backend(tensor_bytes)

        is_whole = _ranges_cover_whole(file['ranges'], file['size'])
        bf_row_bytes = meta['row_elems'] * 2
        if is_whole:
            final_hdr = engram8_header(meta['row_elems'], meta['num_rows'])
        else:
            if len(tensor_ranges) != 1:
                raise ValueError(f'partial engram8 ranges must be contiguous (got {tensor_ranges})')
            t_start, t_end = tensor_ranges[0]
            if (t_start - data_start) % bf_row_bytes != 0 or (t_end - data_start) % bf_row_bytes != 0:
                raise ValueError(
                    f'partial engram8 range [{t_start}, {t_end}) must be aligned to {bf_row_bytes}-byte rows from {data_start}'
                )
            valid_row_start = (t_start - data_start) // bf_row_bytes
            valid_row_end = (t_end - data_start) // bf_row_bytes
            final_hdr = engram8_header(meta['row_elems'], meta['num_rows'], valid_row_start, valid_row_end)

        packed_size = ENGRAM8_HEADER_SIZE + meta['num_rows'] * engram8_row_bytes(meta['row_elems'])
        step = (chunk_size(file) // ENGRAM8_BLOCK_BF16_BYTES) * ENGRAM8_BLOCK_BF16_BYTES
        jobs = []
        for start, end in tensor_ranges:
            if (start - data_start) % ENGRAM8_BLOCK_BF16_BYTES != 0 or (end - data_start) % ENGRAM8_BLOCK_BF16_BYTES != 0:
                raise ValueError(
                    f'Engram range [{start}, {end}) not aligned to {ENGRAM8_BLOCK_BF16_BYTES}-byte block boundary from {data_start}'
                )
            for a in range(start, end, step):
                jobs.append((a, min(a + step, end)))

        kind = f"{file['sha']}:engram8:"

        def span(a, b):
            out_start = ENGRAM8_HEADER_SIZE + ((a - data_start) // ENGRAM8_BLOCK_BF16_BYTES) * ENGRAM8_BLOCK_BYTES
            return out_start, out_start + ((b - a) // ENGRAM8_BLOCK_BF16_BYTES) * ENGRAM8_BLOCK_BYTES

        def is_staged(path):
            try:
                with os.fdopen(_open_regular(path, os.O_RDONLY), 'rb') as f:
                    return os.fstat(f.fileno()).st_size == packed_size and f.read(ENGRAM8_HEADER_SIZE) == final_hdr
            except FileNotFoundError:
                return False

        # Fast-path: if the final published .engram8 already exists with matching header, size,
        # and durable receipts for every requested chunk, nothing needs to be re-fetched.
        # Not while the receipts are about an unfinished .part: checking them here would void its progress.
        # Publishing renames the .part, so if an older journal does not say, a sound one that is there is the newer file.
        owner = known.get(kind + 'file')
        staging = owner == _identity(part_path) if owner else is_staged(part_path)
        if not staging and packed_path.exists() and not packed_path.is_symlink() and packed_path.stat().st_size == packed_size:
            with packed_path.open('rb') as f:
                existing_hdr = f.read(ENGRAM8_HEADER_SIZE)
            if existing_hdr == final_hdr:
                adopt(kind, packed_path, span)
                all_cached = True
                for a, b in jobs:
                    key = f'{kind}{a}:{b}'
                    out_start, out_end = span(a, b)
                    if not (known.get(key) and (out_end - out_start >= 1 << 20 or digest(packed_path, out_start, out_end) == known[key])):
                        all_cached = False
                        break
                if all_cached:
                    return

        # Stage into resumable .engram8.part (never publish final .engram8 until complete and verified).
        try:
            part_fd = _open_resumable_nofollow(part_path, create=False)
        except FileNotFoundError:
            part_fd = -1
        try:
            if part_fd >= 0 and (os.fstat(part_fd).st_size != packed_size
                                 or _pread_all(part_fd, 0, ENGRAM8_HEADER_SIZE) != final_hdr):
                os.close(part_fd)
                part_fd = -1
            if part_fd < 0:
                void_receipts(kind)
                part_fd = _open_resumable_nofollow(part_path, create=True)
                _pwrite_all(part_fd, final_hdr, 0)
                os.ftruncate(part_fd, packed_size)
                _fdatasync(part_fd)
            adopt(kind, part_path, span)
        except BaseException:
            if part_fd >= 0:
                os.close(part_fd)
            raise

        def pack_job(job):
            nonlocal last, transferred
            a, b = job
            key = f'{kind}{a}:{b}'
            out_start, out_end = span(a, b)
            out_len = out_end - out_start
            if known.get(key) and (
                out_len >= 1 << 20
                or hashlib.sha256(_pread_all(part_fd, out_start, out_len)).hexdigest() == known[key]
            ):
                return
            raw = download(file, a, b)
            packed = pack_engram8_chunk(raw)
            if len(packed) != out_len:
                raise ValueError(f'packed length {len(packed)} != expected {out_len}')
            sha = hashlib.sha256(packed).hexdigest()
            _pwrite_all(part_fd, packed, out_start)
            _fdatasync(part_fd)
            if hashlib.sha256(_pread_all(part_fd, out_start, out_len)).hexdigest() != sha:
                raise IOError('failed packed range readback')
            record([(key, sha)])
            with lock:
                transferred += len(raw)
                now = time.monotonic()
                if now - last >= 10:
                    print(f'progress {transferred/1e6:.1f} MB {transferred/1e6/(now-started):.2f} MB/s', flush=True)
                    last = now

        try:
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                list(pool.map(pack_job, jobs))
            _fdatasync(part_fd)
            if os.fstat(part_fd).st_size != packed_size:
                raise IOError('wrong packed engram8 size')
            parsed = parse_engram8_header(_pread_all(part_fd, 0, ENGRAM8_HEADER_SIZE))
            if parsed['packed_size'] != packed_size:
                raise IOError('packed engram8 header size mismatch')
        finally:
            os.close(part_fd)

        if path.stat().st_size != file['size']:
            raise IOError('wrong sparse GGUF size')
        if is_whole:
            try:
                got_sha, _ = verify_engram8_sha256(path, part_path, data_start, workers=workers)
            except ValueError as e:     # damaged so that it does not even decode
                print(f'progress {e}', flush=True)
                got_sha = None
            if got_sha != file['sha']:
                record([(f'{kind}{a}:{b}', None) for a, b in jobs])
                part_path.unlink(missing_ok=True)
                raise IOError(f"SHA256 mismatch: {part_path} unpacked through {file['size']}")
        else:
            print(
                f"note: partial range for {file['name']}; whole-file unpacked SHA-256 check was not possible",
                flush=True,
            )
        os.replace(part_path, packed_path)

    for file in files:
        want_pack = file.get('pack') == 'engram8' or (
            pack_engram8 and '00008-of-00009.gguf' in file['name']
        )
        if want_pack:
            fill_engram8(file)
            continue
        path = root / file['name']
        open_sparse(file)
        jobs = ((file, a, min(a+chunk_size(file), end)) for start, end in file['ranges']
                for a in range(start, end, chunk_size(file)))
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(chunk, jobs))
        if path.stat().st_size != file['size']:
            raise IOError('wrong size')
        for end, expected in [(file['header'], file['header_sha']), (file['size'], file['sha'])]:
            if file['ranges'][0][1] >= end and digest(path, 0, end) != expected:
                # A bad upstream range must not become a permanent resume hit.
                record([(f"{file['sha']}:{a}:{min(a+chunk_size(file), file['ranges'][0][1])}", None)
                        for a in range(0, end, chunk_size(file))])
                raise IOError(f"SHA256 mismatch: {path} through {end}")
    print('verified', sum(b-a for f in files for a, b in f['ranges']))


def spark(url=None, path=SPARK_PATH):
    # Use the same range checks as staging. Mirrors can have different ETags,
    # so authenticate the entire local file against the pinned LFS object ID.
    if url:
        file = dict(name=path.name, size=SPARK_SIZE)
        def chunk(start):
            data = download(file, start, min(start+CHUNK, SPARK_SIZE), url)
            with path.open('r+b') as out:
                out.seek(start)
                out.write(data)
        with path.open('xb') as out:
            out.truncate(SPARK_SIZE)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(chunk, range(0, SPARK_SIZE, CHUNK)))
    if path.stat().st_size != SPARK_SIZE or digest(path, 0, SPARK_SIZE) != SPARK_SHA:
        raise IOError('DSpark size or SHA256 mismatch')
    print('verified', SPARK_SHA)


def dspine(dest_dir, base_url=DSPINE_BASE, workers=8, files=DSPINE_FILES):
    """Download pinned DSpine2-b8 HF checkpoint files in parallel and verify sizes & SHA-256s."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for spec in files:
        name = spec['name']
        size = int(spec['size'])
        want_sha = spec['sha']
        path = dest_dir / name
        if path.exists() and path.stat().st_size == size and digest(path, 0, size) == want_sha:
            continue
        path.unlink(missing_ok=True)
        url = base_url.rstrip('/') + '/' + name
        file_meta = dict(name=name, size=size)
        try:
            if size <= CHUNK:
                data = download(file_meta, 0, size, url)
                path.write_bytes(data)
            else:
                def chunk(start, _file=file_meta, _size=size, _url=url, _path=path):
                    data = download(_file, start, min(start + CHUNK, _size), _url)
                    with _path.open('r+b') as out:
                        out.seek(start)
                        out.write(data)
                with path.open('xb') as out:
                    out.truncate(size)
                with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                    list(pool.map(chunk, range(0, size, CHUNK)))
            if path.stat().st_size != size or digest(path, 0, size) != want_sha:
                raise IOError(f'DSpine2 size or SHA256 mismatch: {name}')
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    print('verified dspine2', len(files), sum(int(f['size']) for f in files))
    return dest_dir


MODEL_DIR = Path('/var/tmp/spark-model')


def check_output(path, start, end):
    with path.open('rb') as f:
        for i in range(9):
            offset = start + (end-start-4096)*i//8
            f.seek(offset)
            block = f.read(4096)
            if len(block) != 4096 or not any(block):
                raise IOError(f'empty output.weight block at {offset}')


def overlay(spec, root=ROOT, dest=MODEL_DIR):
    part = spec['part']
    start, end = spec['output']
    dest.mkdir()
    for name in spec['links']:
        (dest/name).symlink_to((root/name).resolve(strict=True))
    path = dest/part['name']
    with (root/part['name']).open('rb') as src, path.open('xb') as out:
        out.truncate(part['size'])
        for a,b in part['ranges']:
            src.seek(a)
            out.seek(a)
            while a < b:
                data = src.read(min(4<<20,b-a))
                if not data:
                    raise IOError('short stage 0 part 9')
                out.write(data)
                a += len(data)

    def chunk(a):
        b = min(end,a+CHUNK)
        data = download(part,a,b)
        with path.open('r+b') as out:
            out.seek(a)
            out.write(data)
            out.flush()
            os.fdatasync(out.fileno())
        if digest(path,a,b) != hashlib.sha256(data).hexdigest():
            raise IOError('output.weight readback mismatch')

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(chunk,range(start,end,CHUNK)))
    if path.stat().st_size != part['size']:
        raise IOError('wrong part 9 size')
    check_output(path,start,end)


def prepare(spec, url=None, root=ROOT):
    mem = int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0])*1024
    needed = spec['peak'] + spec['output'][1]-spec['output'][0] + SPARK_SIZE
    print(f'memory {needed} of {mem} bytes',flush=True)
    if needed + (4<<30) > mem:
        raise RuntimeError('DSpark needs 4 GiB of spare memory')
    started = time.monotonic()
    def timed(name, fn, *args):
        fn(*args)
        print(f'{name} verified in {time.monotonic()-started:.2f}s',flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        model = pool.submit(timed,'output.weight',overlay,spec,root)
        draft = pool.submit(timed,'DSpark',spark,url)
        model.result()
        draft.result()
    print('ready',SPARK_SHA)


if __name__ == '__main__':
    if sys.argv[1] == '--spark':
        prepare(json.loads(Path('/tmp/overlay.json').read_text()), *sys.argv[2:])
    elif sys.argv[1] == '--engram8-from':
        # --engram8-from SHARD.gguf --sha256 HEX [--workers N]
        args = sys.argv[2:]
        shard = Path(args[0])
        sha_hex = None
        w = None
        i = 1
        while i < len(args):
            if args[i] == '--sha256' and i + 1 < len(args):
                sha_hex = args[i + 1]
                i += 2
            elif args[i] == '--workers' and i + 1 < len(args):
                w = int(args[i + 1])
                i += 2
            else:
                raise SystemExit(f'unknown argument: {args[i]}')
        if not sha_hex:
            raise SystemExit('usage: fetch.py --engram8-from SHARD.gguf --sha256 HEX [--workers N]')
        pack_local_engram8(shard, sha_hex, workers=w)
    elif sys.argv[1] == '--pack-engram8':
        # --pack-engram8 RANGES [DIRECTORY WORKERS]
        args = sys.argv[2:]
        fill(
            json.loads(Path(args[0]).read_text()),
            *([Path(args[1]), int(args[2])] if args[1:] else []),
            pack_engram8=True,
        )
    else:
        # RANGES [DIRECTORY WORKERS]
        fill(json.loads(Path(sys.argv[1]).read_text()), *([Path(sys.argv[2]), int(sys.argv[3])] if sys.argv[2:] else []))
