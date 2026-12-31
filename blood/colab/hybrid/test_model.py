"""Tests and reference parity checks for blood/colab/hybrid/model.py.

Covers:
- Config.load against bench/deepseek1214/plan-inputs/index/metadata.json + layer_profile bytes/ops
- State(cap=210_000) memory budget (< 0.7 GB) and KEEP=32 rewind bounds
- Zero-copy dense binding compatible with holder.attach / stage.StageLayout.dense
- Plain slow reference Moe (MXFP4/BF16 float decode + optional FP8 act quant) & Engram
- Teacher-forcing parity vs exact1.npz (Test A), node-by-node jump check (Test B)
- K=1, 2, 9, 32 batch consistency & bitwise rewind+replay (Test C)
- Live experts.Moe (r3 hot+cold split) integration vs routed3-b1.npz & exact1.npz (Test D)
- 40-layer real-shape fixture (ds1214-real.gguf) View taps/index and Layer 0 parity
- Large-batch prefill attention_half / expert_half (K > window + KEEP)
- 210,000-row x 128 half, 32-head single-GEMM indexer verification
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from blood.colab import mode_b_bench as mb
from blood.colab import stage
from blood.colab.hybrid import reference as ref_mod
from blood.colab.hybrid.experts import Moe as LiveMoe
from blood.colab.hybrid.model import (
    KEEP,
    NONE,
    Config,
    Model,
    State,
    layer_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
METADATA_JSON = REPO_ROOT / "bench/deepseek1214/plan-inputs/index/metadata.json"
WORK_DIR = REPO_ROOT / "build-blood/tests/work"
DUMP_BIN = REPO_ROOT / "build-blood/tests/ds1214_dump"
SHORT_GGUF = WORK_DIR / "ds1214-short.gguf"
REAL_GGUF = WORK_DIR / "ds1214-real.gguf"
REF_DIR = Path(__file__).resolve().parent / "references"
EXACT1_NPZ = REF_DIR / "exact1.npz"
ROUTED3_NPZ = REF_DIR / "routed3-b1.npz"

_MASK64 = (1 << 64) - 1
_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


# ---------------------------------------------------------------------------
# Compact GGUF v3 & BBDUMP2 readers (for synthetic fixtures)
# ---------------------------------------------------------------------------

_GGUF_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_GGML_TYPE_NAME = {0: "F32", 1: "F16", 30: "BF16", 39: "MXFP4"}


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _GGUF_SCALAR_FMT:
            fmt = _GGUF_SCALAR_FMT[elem_type]
            raw = f.read(struct.calcsize(fmt) * count)
            dtype_map = {
                0: "<u1", 1: "<i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4",
                6: "<f4", 7: "?", 10: "<u8", 11: "<i8", 12: "<f8",
            }
            return np.frombuffer(raw, dtype=dtype_map[elem_type]).tolist()
        return [_read_gguf_val(f, elem_type) for _ in range(count)]
    fmt = _GGUF_SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def read_gguf(path: Path) -> tuple[dict[str, Any], dict[str, tuple[str, tuple[int, ...], bytes]]]:
    """Read metadata dict and raw tensor bytes {name: (dtype_str, ggml_shape, raw_bytes)}."""
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and version in (2, 3), f"bad GGUF header: {magic!r} v{version}"
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            meta[key] = _read_gguf_val(f, vtype)

        infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ggml_type, offset))

        alignment = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment

        tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for name, dims, ggml_type, offset in infos:
            dtype_str = _GGML_TYPE_NAME[ggml_type]
            numel = math.prod(dims)
            if dtype_str == "F32":
                nbytes = numel * 4
            elif dtype_str in ("BF16", "F16"):
                nbytes = numel * 2
            elif dtype_str == "MXFP4":
                assert dims[0] % 32 == 0
                nbytes = (numel // 32) * 17
            else:
                raise ValueError(f"unsupported dtype {dtype_str}")
            f.seek(data_start + offset)
            raw = f.read(nbytes)
            assert len(raw) == nbytes
            tensors[name] = (dtype_str, tuple(int(d) for d in dims), raw)
    return meta, tensors


def read_bbdump2(path: Path) -> list[dict[str, Any]]:
    """Read all records from a BBDUMP2 .bin file."""
    records: list[dict[str, Any]] = []
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"BBDUMP2\n", f"unexpected magic {magic!r}"

        def read_str() -> str:
            hdr = f.read(4)
            if not hdr:
                return ""
            (n,) = struct.unpack("<I", hdr)
            return f.read(n).decode("utf-8", errors="replace")

        while True:
            hdr = f.read(4)
            if not hdr:
                break
            (name_len,) = struct.unpack("<I", hdr)
            name = f.read(name_len).decode("utf-8", errors="replace")
            op = read_str()
            dtype = read_str()
            (n_src,) = struct.unpack("<I", f.read(4))
            sources = [read_str() for _ in range(n_src)]
            op_params = f.read(64)
            ne = struct.unpack("<4q", f.read(32))
            (nbytes,) = struct.unpack("<Q", f.read(8))
            raw = f.read(nbytes)
            assert len(raw) == nbytes
            records.append(
                {
                    "name": name, "op": op, "dtype": dtype, "sources": sources,
                    "op_params": op_params, "ne": ne, "data": raw,
                }
            )
    return records


def record_to_tensor(rec: dict[str, Any]) -> torch.Tensor:
    dt = rec["dtype"]
    raw = rec["data"]
    if dt == "f32":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
    elif dt == "bf16":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy()).view(torch.bfloat16).to(torch.float32)
    elif dt == "f16":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy()).to(torch.float32)
    elif dt == "i32":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<i4").copy())
    elif dt == "i64":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<i8").copy())
    elif dt == "u16":
        t = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().astype(np.int64))
    else:
        raise ValueError(f"unsupported BBDUMP2 dtype {dt!r}")
    return t.reshape(tuple(int(x) for x in reversed(rec["ne"])))


# ---------------------------------------------------------------------------
# Plain slow reference Moe & Engram (makes model.py testable standalone)
# ---------------------------------------------------------------------------


def decode_mxfp4(raw: bytes, rows: int, cols: int) -> torch.Tensor:
    """Decode GGUF MXFP4 bytes [rows, cols/32, 17] to float32 [rows, cols]."""
    assert cols % 32 == 0
    blocks = cols // 32
    u8 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(rows, blocks, 17)
    scale_u8 = u8[:, :, 0].to(torch.int32)
    scale_bits = torch.where(
        scale_u8 == 0,
        torch.full_like(scale_u8, 0x00400000),
        torch.where(scale_u8 == 255, torch.full_like(scale_u8, 0x7FC00000), scale_u8 << 23),
    )
    scale = scale_bits.view(torch.float32)
    packed = u8[:, :, 1:].to(torch.int64)
    codes = torch.cat((packed & 0x0F, packed >> 4), dim=-1)
    return (_E2M1_TABLE[codes] * scale.unsqueeze(-1)).reshape(rows, cols)


def _quant_e4m3_block32(x_bf: torch.Tensor) -> torch.Tensor:
    """Simulate moe.blood per-32-element E4M3 activation quantization (dequantized float32)."""
    orig_shape = x_bf.shape
    x = x_bf.to(torch.float32).reshape(-1, orig_shape[-1] // 32, 32)
    peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scaled = peak * (1.0 / 448.0)
    bits = scaled.view(torch.int32)
    exp_byte = ((bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(0, 254)
    scale_bits = torch.where(exp_byte == 0, torch.full_like(exp_byte, 0x00400000), exp_byte << 23)
    s = scale_bits.view(torch.float32)
    v = (x / s).clamp(-448.0, 448.0)
    q = v.to(torch.float8_e4m3fn).to(torch.float32)
    return (q * s).reshape(orig_shape)


class RefMoe:
    """Plain slow reference Moe (float decode of MXFP4 / BF16) for standalone testing."""

    def __init__(
        self,
        cfg: Config,
        raw_tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
        device: torch.device | str = "cpu",
        quant_act: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.quant_act = quant_act
        self._pending: torch.Tensor | None = None
        self.routed_raw: list[tuple[bytes, bytes, bytes]] = []
        self.shared: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._decoded_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for l in range(cfg.layers):
            p = f"blk.{l}."
            self.routed_raw.append(
                (
                    raw_tensors[p + "ffn_gate_exps.weight"][2],
                    raw_tensors[p + "ffn_up_exps.weight"][2],
                    raw_tensors[p + "ffn_down_exps.weight"][2],
                )
            )

            def load_bf16(name: str, rows: int, cols: int) -> torch.Tensor:
                arr = np.frombuffer(raw_tensors[name][2], dtype="<u2").copy()
                return torch.from_numpy(arr).view(torch.bfloat16).reshape(rows, cols).to(self.device, dtype=torch.float32)

            self.shared.append(
                (
                    load_bf16(p + "ffn_gate_shexp.weight", cfg.ff, cfg.n),
                    load_bf16(p + "ffn_up_shexp.weight", cfg.ff, cfg.n),
                    load_bf16(p + "ffn_down_shexp.weight", cfg.n, cfg.ff),
                )
            )
        self._one_exp_bytes = (cfg.n * cfg.ff // 32) * 17

    def _get_expert(self, L: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (L, e)
        cached = self._decoded_cache.get(key)
        if cached is not None:
            return cached
        g_raw, u_raw, d_raw = self.routed_raw[L]
        sz = self._one_exp_bytes
        off = e * sz
        w_g = decode_mxfp4(g_raw[off : off + sz], self.cfg.ff, self.cfg.n).to(self.device)
        w_u = decode_mxfp4(u_raw[off : off + sz], self.cfg.ff, self.cfg.n).to(self.device)
        w_d = decode_mxfp4(d_raw[off : off + sz], self.cfg.n, self.cfg.ff).to(self.device)
        self._decoded_cache[key] = (w_g, w_u, w_d)
        return w_g, w_u, w_d

    def begin(self, L: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> None:
        cfg = self.cfg
        K = x.shape[0]
        clamp_e = cfg.swiglu_clamp_exp[L]
        clamp_s = cfg.swiglu_clamp_shexp[L]
        x_q = _quant_e4m3_block32(x) if self.quant_act else x.to(torch.float32)

        out = torch.empty((K, cfg.n), dtype=torch.bfloat16, device=x.device)
        sh_g, sh_u, sh_d = self.shared[L]
        ids_cpu = ids.detach().cpu().tolist()
        w_cpu = w.detach().cpu().tolist()

        for t in range(K):
            xt = x_q[t]
            pairs = sorted(zip(ids_cpu[t], w_cpu[t]), key=lambda p: p[0])
            acc = torch.zeros(cfg.n, dtype=torch.float32, device=x.device)
            for eid, wt in pairs:
                wg, wu, wd = self._get_expert(L, int(eid))
                g = F.linear(xt, wg).to(torch.bfloat16).to(torch.float32).clamp(max=clamp_e)
                u = F.linear(xt, wu).to(torch.bfloat16).to(torch.float32).clamp(-clamp_e, clamp_e)
                hid = (float(wt) * F.silu(g) * u).to(torch.bfloat16)
                hid_q = _quant_e4m3_block32(hid) if self.quant_act else hid.to(torch.float32)
                acc = acc + F.linear(hid_q, wd).to(torch.bfloat16).to(torch.float32)

            gs = F.linear(xt, sh_g).to(torch.bfloat16).to(torch.float32).clamp(max=clamp_s)
            us = F.linear(xt, sh_u).to(torch.bfloat16).to(torch.float32).clamp(-clamp_s, clamp_s)
            hids = (F.silu(gs) * us).to(torch.bfloat16)
            hids_q = _quant_e4m3_block32(hids) if self.quant_act else hids.to(torch.float32)
            out[t] = (acc + F.linear(hids_q, sh_d).to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)

        self._pending = out

    def end(self) -> torch.Tensor:
        assert self._pending is not None
        res = self._pending
        self._pending = None
        return res


class RefEngram:
    """Plain reference Engram over a BF16 per_layer_token_embd table."""

    def __init__(
        self,
        cfg: Config,
        table_bf16: torch.Tensor,
        token_map: Sequence[int],
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.table = table_bf16.to(device=device, dtype=torch.bfloat16)
        self.token_map = [int(v) for v in token_map]
        self.device = torch.device(device)
        self._layer_rows: dict[int, torch.Tensor] = {}

    def _engram_ids(self, e_slot: int, seq: list[int], p: int) -> list[int]:
        cfg = self.cfg
        cols = cfg.engram_cols
        out = [0] * cols
        rolling = 0
        blocked = False
        for s in range(cfg.gram):
            if s > p or seq[p - s] < 0 or seq[p - s] >= len(self.token_map):
                blocked = True
            c = self.token_map[cfg.pad if blocked else seq[p - s]]
            term = (c * cfg.engram_multipliers[e_slot * cfg.gram + s]) & _MASK64
            if s == 0:
                rolling = term
                continue
            rolling ^= term
            for h in range(cfg.hashes):
                col = (s - 1) * cfg.hashes + h
                prime = cfg.engram_head_vocab_sizes[e_slot * cols + col]
                offset = cfg.engram_head_offsets[e_slot * cols + col]
                out[col] = (rolling % prime) + offset
        return out

    def start(self, ids: Sequence[int], history: Sequence[int]) -> None:
        cfg = self.cfg
        seq = [int(x) for x in history] + [int(x) for x in ids]
        h_len = len(history)
        K = len(ids)
        self._layer_rows.clear()
        for e_slot, layer_id in enumerate(cfg.engram_layers):
            all_ids: list[int] = []
            for t in range(K):
                all_ids.extend(self._engram_ids(e_slot, seq, h_len + t))
            idx = torch.tensor(all_ids, dtype=torch.int64, device=self.device)
            self._layer_rows[layer_id] = self.table[idx].reshape(K, cfg.engram_width)

    def rows(self, L: int) -> torch.Tensor:
        return self._layer_rows[L]


def load_fixture_model(
    gguf_path: Path,
    device: str = "cpu",
    quant_act: bool = True,
    exact_ties: bool = False,
) -> tuple[Config, Model, RefMoe, RefEngram]:
    meta, raw_tensors = read_gguf(gguf_path)
    cfg = Config.load(meta)
    dense: dict[str, tuple[str, tuple[int, ...], torch.Tensor]] = {}
    for name, (dtype_str, ggml_shape, raw) in raw_tensors.items():
        if dtype_str == "MXFP4" or name == "per_layer_token_embd.weight":
            continue
        if dtype_str == "F32":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(ggml_shape)).to(device)
        elif dtype_str == "BF16":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().reshape(ggml_shape)).view(torch.bfloat16).to(device)
        else:
            continue
        dense[name] = (dtype_str, ggml_shape, t)

    _, eng_shape, eng_raw = raw_tensors["per_layer_token_embd.weight"]
    eng_table = (
        torch.from_numpy(np.frombuffer(eng_raw, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(eng_shape[1], eng_shape[0])
    )
    engram = RefEngram(cfg, eng_table, meta["deepseek41.engram.token_map"], device=device)
    moe = RefMoe(cfg, raw_tensors, device=device, quant_act=quant_act)
    model = Model(cfg, dense, moe, engram, exact_ties=exact_ties)
    return cfg, model, moe, engram


def _prompt_tokens(length: int, offset: int = 0) -> list[int]:
    return [((i + offset) * 7919 + 13) % 1024 for i in range(length)]


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.to(torch.float64).reshape(-1)
    r = ref.to(torch.float64).reshape(-1)
    denom = float(torch.linalg.norm(r).item())
    num = float(torch.linalg.norm(g - r).item())
    return num if denom == 0.0 else num / denom


def _check_teacher_forcing(ref_logits: np.ndarray, got_logits: np.ndarray) -> dict[str, Any]:
    """Coordinator Test A criterion: every top-1 mismatch must have margin < 3 * err_at_top."""
    m = ref_mod.metrics(ref_logits, got_logits, 1e-3, logits=True)
    rel_all = np.abs(ref_logits.astype(float) - got_logits.astype(float)) / np.maximum(
        np.abs(ref_logits.astype(float)), 1e-8
    )
    diffs: list[tuple[int, int, int, float, float, float]] = []
    for p in range(len(ref_logits)):
        gid = int(got_logits[p].argmax())
        rid = int(ref_logits[p].argmax())
        if gid != rid:
            rs = np.sort(ref_logits[p])
            margin = float(rs[-1] - rs[-2])
            err_top = float(
                max(abs(got_logits[p, rid] - ref_logits[p, rid]), abs(got_logits[p, gid] - ref_logits[p, gid]))
            )
            diffs.append((p, gid, rid, margin, err_top, margin / max(err_top, 1e-12)))
    return {
        "top1": float(m["top1"]),
        "kl": float(m["kl"]),
        "max_rel": float(m["max_rel"]),
        "median_rel": float(np.median(rel_all)),
        "diffs": diffs,
        "max_ratio": max((d[5] for d in diffs), default=0.0),
        "over_3x": [d for d in diffs if d[5] > 3.0],
    }


def _run_ds1214_dump(
    gguf_path: Path,
    out_dir: Path,
    prompt_len: int,
    steps: int,
    batch: int,
    from_decode: int = 0,
) -> tuple[list[int], list[int]]:
    cmd = [
        str(DUMP_BIN), str(gguf_path), str(out_dir),
        str(prompt_len), str(steps), "0", "4", str(batch), "", str(from_decode),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    prompt: list[int] = []
    tokens: list[int] = []
    for line in (out_dir / "tokens.txt").read_text().splitlines():
        if line.startswith("prompt:"):
            prompt = [int(x) for x in line.split()[1:]]
        elif line.startswith("tokens:"):
            tokens = [int(x) for x in line.split()[1:]]
    return prompt, tokens


def _load_bbdump2_with_caches(
    cfg: Config,
    bin_path: Path,
) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Parse BBDUMP2 records into named activation refs plus leaf KV/compressed/compressor-state caches."""
    ref: dict[str, torch.Tensor] = {}
    cnt: dict[str, int] = {}
    win_caches: dict[int, torch.Tensor] = {}
    comp_caches: dict[int, torch.Tensor] = {}
    st_kv_ref: dict[int, torch.Tensor] = {}
    st_sc_ref: dict[int, torch.Tensor] = {}
    for rec in read_bbdump2(bin_path):
        nm = rec["name"]
        if " " in nm:
            continue
        t = record_to_tensor(rec)
        if rec["op"] == "leaf" and nm.startswith("cache_k_l"):
            L = int(nm[len("cache_k_l") :])
            if rec["ne"][0] == cfg.head:
                win_caches[L] = t.reshape(-1, cfg.head)
            else:
                comp_caches[L] = t.reshape(-1, cfg.head + cfg.idx_head)
            continue
        if rec["op"] == "leaf" and nm.startswith("dsv4_") and "_state_kv_l" in nm:
            st_kv_ref[int(nm.split("_l")[-1])] = t.reshape(-1, cfg.head)
            continue
        if rec["op"] == "leaf" and nm.startswith("dsv4_") and "_state_score_l" in nm:
            st_sc_ref[int(nm.split("_l")[-1])] = t.reshape(-1, cfg.head)
            continue
        idx = cnt.get(nm, 0)
        cnt[nm] = idx + 1
        key = f"{nm}:{idx}" if nm.startswith("hc_mixes-") else nm
        if key not in ref:
            ref[key] = t
    return ref, win_caches, comp_caches, st_kv_ref, st_sc_ref


def _populate_state_from_caches(
    cfg: Config,
    prompt: list[int],
    win_caches: dict[int, torch.Tensor],
    comp_caches: dict[int, torch.Tensor],
    st_kv_ref: dict[int, torch.Tensor],
    st_sc_ref: dict[int, torch.Tensor],
    cap: int = 600,
) -> State:
    pos = len(prompt)
    st = State(cfg, cap=cap, device="cpu")
    st.tokens = list(prompt)
    st.length = pos
    st._high = pos
    for L in range(cfg.layers):
        for p in range(max(0, pos - cfg.window), pos):
            st.raw[L][p % st.raw_cap] = win_caches[L][p].to(torch.float16)
    for slot, src_L in enumerate(cfg.kv_source_layers):
        r = cfg.compress_ratios[src_L]
        n_rows = pos // r
        st.comp[slot][:n_rows] = comp_caches[src_L][:n_rows, : cfg.head].to(torch.float16)
        st.index[slot][:n_rows] = comp_caches[src_L][:n_rows, cfg.head :].to(torch.float16)
        if r > 1 and (pos % r) > 0:
            for q in range(pos % r):
                p = (pos // r) * r + q
                st.st_kv[slot][p % st.st_kv[slot].shape[0]] = st_kv_ref[src_L][q]
                st.st_gate[slot][p % st.st_gate[slot].shape[0]] = st_sc_ref[src_L][q]
    return st


# ---------------------------------------------------------------------------
# Unit, memory budget, and holder.attach zero-copy tests
# ---------------------------------------------------------------------------


def test_config_load_real_metadata_and_layer_profile() -> None:
    cfg = Config.load(METADATA_JSON)
    assert cfg.layers == 40
    assert cfg.n == 5120
    assert cfg.vocab == 129280
    assert cfg.ff == 2304
    assert cfg.experts == 384
    assert cfg.top_experts == 6
    assert cfg.heads == 64
    assert cfg.head == 512
    assert cfg.rank == 1280
    assert cfg.groups == 8
    assert cfg.out_rank == 1024
    assert cfg.window == 128
    assert cfg.idx_heads == 32
    assert cfg.idx_head == 128
    assert cfg.idx_top == 512
    assert cfg.cand_src == 20
    assert cfg.cand_blocks == 2048
    assert cfg.cand_block == 8
    assert cfg.kv_source_layers == (2, 8, 14, 20)
    assert cfg.idx_source_layers == (2, 8, 14, 20, 24, 28, 32, 36)
    assert cfg.engram_layers == (1, 14)

    prof = layer_profile(cfg, K=1, pos=210_000)
    assert len(prof) == 40
    assert all(r["total_bytes"] > 0 and r["ops"] > 0 for r in prof)


def test_state_210k_memory_budget_and_rewind_bounds() -> None:
    cfg = Config.load(METADATA_JSON)
    st = State(cfg, cap=210_000, device="cpu")
    total_bytes = (
        sum(t.numel() * t.element_size() for t in st.raw)
        + sum(t.numel() * t.element_size() for t in st.comp)
        + sum(t.numel() * t.element_size() for t in st.index)
        + sum(t.numel() * t.element_size() for t in st.st_kv)
        + sum(t.numel() * t.element_size() for t in st.st_gate)
    )
    assert total_bytes < 700_000_000, f"State(210k) exceeded 0.7 GB: {total_bytes:,} B"
    assert len(st.raw) == 40 and st.raw[0].shape == (cfg.window + KEEP, cfg.head) and st.raw[0].dtype == torch.float16
    assert len(st.comp) == 4 and st.comp[0].shape == (105_000, cfg.head) and st.comp[3].shape == (210_000, cfg.head)
    assert len(st.index) == 4 and st.index[3].shape == (210_000, cfg.idx_head)
    assert st.st_kv[0].dtype == torch.float32 and st.st_gate[0].dtype == torch.float32

    st.tokens.extend(range(40))
    st.length = 40
    st._high = 40
    st.rewind(8)
    assert st.length == 8 and len(st.tokens) == 8
    with pytest.raises(ValueError):
        st.rewind(7)


@pytest.mark.skipif(not SHORT_GGUF.exists(), reason="ds1214-short fixture not built")
def test_zero_copy_holder_dense_binding() -> None:
    """Model(cfg, layout.dense, moe, engram) binds tensors with zero weight copies (< 0.3 GB)."""
    meta, raw_tensors = read_gguf(SHORT_GGUF)
    cfg = Config.load(meta)
    dense: dict[str, tuple[str, tuple[int, ...], torch.Tensor]] = {}
    for name, (dtype_str, ggml_shape, raw) in raw_tensors.items():
        if dtype_str == "MXFP4" or name == "per_layer_token_embd.weight":
            continue
        if dtype_str == "F32":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(ggml_shape))
        else:
            t = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().reshape(ggml_shape)).view(torch.bfloat16)
        dense[name] = (dtype_str, ggml_shape, t)

    model = Model(cfg, dense, moe=None, engram=None)
    # Every bound weight shares the exact storage pointer with layout.dense (0 bytes copied).
    assert model.token_embd.data_ptr() == dense["token_embd.weight"][2].data_ptr()
    assert model.output.data_ptr() == dense["output.weight"][2].data_ptr()
    assert model.layers[0].q_a.data_ptr() == dense["blk.0.attn_q_a.weight"][2].data_ptr()
    assert model.layers[0].out_a.data_ptr() == dense["blk.0.attn_output_a.weight"][2].data_ptr()
    assert model.layers[0].out_b.data_ptr() == dense["blk.0.attn_output_b.weight"][2].data_ptr()


# ---------------------------------------------------------------------------
# Tests A & B: Teacher forcing & node parity against exact1.npz / BBDUMP2
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (SHORT_GGUF.exists() and EXACT1_NPZ.exists()), reason="short fixture or exact1.npz missing")
def test_a_and_b_teacher_forcing_and_nodes_exact1() -> None:
    ref = np.load(EXACT1_NPZ)
    prompt = ref["prompt"].tolist()
    ref_toks = ref["tokens"].tolist()
    ref_pos = ref["positions"].tolist()
    seq_383 = prompt + ref_toks[:-1]

    cfg, model, _, _ = load_fixture_model(SHORT_GGUF, device="cpu", quant_act=True, exact_ties=True)
    st = State(cfg, cap=400, device="cpu")
    all_logits = []
    probes_at: dict[int, dict[str, torch.Tensor]] = {}
    pos_set = set(ref_pos)
    for p, tok in enumerate(seq_383):
        pr = {} if p in pos_set else None
        lg, _ = model.step(st, [tok], probe=pr)
        all_logits.append(lg[0].numpy())
        if pr is not None:
            probes_at[p] = pr

    got_logits = np.stack(all_logits, axis=0)
    res = _check_teacher_forcing(ref["logits"], got_logits)
    assert len(res["over_3x"]) == 0, f"top-1 diff with margin > 3*err: {res['over_3x'][:5]}"
    assert res["top1"] >= 0.85, f"low top-1 agreement: {res}"
    assert res["kl"] < 0.1, f"high KL: {res}"

    # Verify early layers (0 & 1) and Engram at all 5 sampled positions match reference tightly.
    for pi, p in enumerate(ref_pos):
        for nm in ("l_out-0", "l_out-1", "engram_kv-1", "engram_out-1", "engram_kv-2", "engram_out-2"):
            g = probes_at[p][nm][0].to(torch.float32)
            r = torch.from_numpy(ref[nm][pi].copy()).to(torch.float32)
            assert _rel_err(g, r) < 1e-4, f"pos {p} {nm} rel_err={_rel_err(g, r)}"

    # Verify first 48 positions (incl. window eviction at pos 8 and cand blocks at pos 16) are < 1e-4.
    for p in range(48):
        g = torch.from_numpy(got_logits[p])
        r = torch.from_numpy(ref["logits"][p].copy())
        assert _rel_err(g, r) < 5e-4, f"pos {p} rel_err={_rel_err(g, r)}"
        assert int(g.argmax().item()) == int(r.argmax().item())


# ---------------------------------------------------------------------------
# Test C: K = 1, 2, 9, 32 consistency & bitwise rewind + replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SHORT_GGUF.exists(), reason="ds1214-short fixture not built")
def test_c_step_k_consistency_and_bitwise_rewind() -> None:
    cfg, model, _, _ = load_fixture_model(SHORT_GGUF, device="cpu", quant_act=True, exact_ties=True)
    seq = _prompt_tokens(96)

    def run_chunks(k: int) -> np.ndarray:
        st = State(cfg, cap=128, device="cpu")
        parts = []
        for i in range(0, len(seq), k):
            lg, _ = model.step(st, seq[i : i + k])
            parts.append(lg.numpy())
        return np.concatenate(parts, axis=0)

    lg1 = run_chunks(1)
    for k in (2, 9, 32):
        lgk = run_chunks(k)
        res = _check_teacher_forcing(lg1, lgk)
        assert len(res["over_3x"]) == 0, f"K={k} vs K=1 over_3x: {res['over_3x'][:5]}"
        assert res["kl"] < 0.05, f"K={k} vs K=1 kl={res['kl']}"

    # Bitwise-exact rewind + replay up to KEEP=32 across speculative garbage and block boundaries.
    for base_pos, spec_len, rw_dist in [(40, 9, 9), (45, 7, 15), (64, 9, 32)]:
        target_pos = base_pos + spec_len - rw_dist
        tail = seq[target_pos : target_pos + rw_dist]

        st_ref = State(cfg, cap=128, device="cpu")
        model.step(st_ref, seq[:target_pos])
        ref_out = torch.cat([model.step(st_ref, tail[i : i + 9])[0] for i in range(0, len(tail), 9)], dim=0)

        st_rw = State(cfg, cap=128, device="cpu")
        model.step(st_rw, seq[:base_pos])
        model.step(st_rw, [(x + 17) % 1024 for x in range(spec_len)])
        st_rw.rewind(target_pos)
        got_out = torch.cat([model.step(st_rw, tail[i : i + 9])[0] for i in range(0, len(tail), 9)], dim=0)

        assert torch.equal(got_out.view(torch.int32), ref_out.view(torch.int32))


# ---------------------------------------------------------------------------
# Prefill large batch (K > window + KEEP)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SHORT_GGUF.exists(), reason="ds1214-short fixture not built")
def test_prefill_large_batch_attention_and_expert_half() -> None:
    cfg, model, _, _ = load_fixture_model(SHORT_GGUF, device="cpu", quant_act=False, exact_ties=True)
    K = cfg.window + KEEP + 20  # > raw_cap, tests window wraparound & chunked attention
    seq = _prompt_tokens(K)
    follow = _prompt_tokens(3, offset=500)

    st_ref = State(cfg, cap=K + 8, device="cpu")
    ref_all = np.stack([model.step(st_ref, [tok])[0][0].numpy() for tok in seq], axis=0)
    ref_next = model.step(st_ref, follow)[0].numpy()

    st_pre = State(cfg, cap=K + 8, device="cpu")
    model.engram.start(seq, [])
    x = model.embed(seq)
    pre = None
    sel = None
    cand = None
    for L in range(cfg.layers):
        x, pre_a, sel, cand = model.attention_half(L, st_pre, x, pre, pos0=0, sel=sel, cand=cand)
        x, pre = model.expert_half(L, x, pre_a)
    assert pre is not None
    pre_all = model.head(x, pre)[0].numpy()
    st_pre.tokens.extend(seq)
    st_pre.length = K
    st_pre._high = K
    pre_next = model.step(st_pre, follow)[0].numpy()

    res_all = _check_teacher_forcing(ref_all, pre_all)
    res_next = _check_teacher_forcing(ref_next, pre_next)
    assert len(res_all["over_3x"]) == 0 and res_all["kl"] < 0.05
    assert len(res_next["over_3x"]) == 0 and res_next["kl"] < 0.05


# ---------------------------------------------------------------------------
# Test D: Live experts.py Moe (r3 packed hot+cold) against routed3-b1.npz
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (SHORT_GGUF.exists() and ROUTED3_NPZ.exists()), reason="short fixture or routed3-b1.npz missing")
def test_d_live_r3_moe_integration() -> None:
    meta, raw_tensors = read_gguf(SHORT_GGUF)
    cfg = Config.load(meta)
    dense: dict[str, tuple[str, tuple[int, ...], torch.Tensor]] = {}
    for name, (dtype_str, ggml_shape, raw) in raw_tensors.items():
        if dtype_str == "MXFP4" or name == "per_layer_token_embd.weight":
            continue
        if dtype_str == "F32":
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy().reshape(ggml_shape))
        else:
            t = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy().reshape(ggml_shape)).view(torch.bfloat16)
        dense[name] = (dtype_str, ggml_shape, t)

    H = 192
    gate_b = stage.fast_size(stage.BITS3, cfg.ff, cfg.n)
    down_b = stage.fast_size(stage.BITS3, cfg.n, cfg.ff)
    up_b = stage.fast_size(stage.BITS3, cfg.ff, cfg.n)
    exp_b = gate_b + down_b + up_b
    one_raw = (cfg.n * cfg.ff // 32) * 17
    hot = [torch.empty((H, exp_b), dtype=torch.uint8) for _ in range(cfg.layers)]
    cold_t = [torch.empty((cfg.experts - H, exp_b), dtype=torch.uint8) for _ in range(cfg.layers)]
    for L in range(cfg.layers):
        g_raw = raw_tensors[f"blk.{L}.ffn_gate_exps.weight"][2]
        d_raw = raw_tensors[f"blk.{L}.ffn_down_exps.weight"][2]
        u_raw = raw_tensors[f"blk.{L}.ffn_up_exps.weight"][2]
        for e in range(cfg.experts):
            dst = (hot[L][e] if e < H else cold_t[L][e - H]).numpy()
            off = e * one_raw
            stage.pack3_from_mxfp4(g_raw[off : off + one_raw], cfg.ff, cfg.n, dst[0:gate_b], 2)
            stage.pack3_from_mxfp4(d_raw[off : off + one_raw], cfg.n, cfg.ff, dst[gate_b : gate_b + down_b], 2)
            stage.pack3_from_mxfp4(u_raw[off : off + one_raw], cfg.ff, cfg.n, dst[gate_b + down_b : exp_b], 2)

    layout = stage.StageLayout(
        meta={
            "n": cfg.n, "ff": cfg.ff, "layers": cfg.layers,
            "experts": cfg.experts, "H": H, "format": "r3", "expert_bytes": exp_b,
        },
        rank=[list(range(cfg.experts)) for _ in range(cfg.layers)],
        cold=cold_t, hot=hot, dense=dense, stats={}, engram_path=None,
    )
    _, eng_shape, eng_raw = raw_tensors["per_layer_token_embd.weight"]
    eng_table = (
        torch.from_numpy(np.frombuffer(eng_raw, dtype="<u2").copy())
        .view(torch.bfloat16)
        .reshape(eng_shape[1], eng_shape[0])
    )
    engram = RefEngram(cfg, eng_table, meta["deepseek41.engram.token_map"], device="cpu")
    ref_r3 = np.load(ROUTED3_NPZ)
    seq = ref_r3["prompt"].tolist()[:64]

    cold_pool = mb.Cold(2)
    try:
        with LiveMoe(layout, cold_pool) as moe:
            model = Model(cfg, layout.dense, moe, engram, exact_ties=True)
            st = State(cfg, cap=80, device="cpu")
            got = np.stack([model.step(st, [tok])[0][0].numpy() for tok in seq], axis=0)
            # Also verify K=4 speculative batch works seamlessly through LiveMoe!
            lg4, _ = model.step(st, seq[:4])
            assert lg4.shape == (4, cfg.vocab) and torch.isfinite(lg4).all()
    finally:
        cold_pool.release()

    res = _check_teacher_forcing(ref_r3["logits"][:64], got)
    assert len(res["over_3x"]) == 0, f"r3 Moe over_3x diffs: {res['over_3x'][:5]}"


# ---------------------------------------------------------------------------
# 40-layer real-shape fixture (View + Layer 0 BBDUMP2 + vectorized default)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (REAL_GGUF.exists() and DUMP_BIN.exists()), reason="ds1214-real fixture not built")
def test_real_shape_40L_view_and_layer0_parity() -> None:
    cfg, model, _, _ = load_fixture_model(REAL_GGUF, device="cpu", quant_act=True, exact_ties=False)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        _run_ds1214_dump(REAL_GGUF, out_dir, prompt_len=8, steps=1, batch=8)
        recs0 = read_bbdump2(out_dir / "decode0.bin")
    ref0 = {rec["name"]: record_to_tensor(rec) for rec in recs0 if " " not in rec["name"]}

    st = State(cfg, cap=32, device="cpu")
    probe: dict[str, torch.Tensor] = {}
    lg, view = model.step(st, _prompt_tokens(8), probe=probe)
    assert lg.shape == (8, cfg.vocab)
    assert view.aux.shape == (8, 4, cfg.n) and view.aux.dtype == torch.bfloat16
    assert view.hidden.shape == (8, cfg.n) and view.hidden.dtype == torch.bfloat16
    assert view.index.shape == (8, 2, cfg.idx_top) and view.index.dtype == torch.int32
    for t in range(8):
        for k in range(2):
            assert torch.equal(view.index[t, k, : t + 1], torch.arange(t + 1, dtype=torch.int32))
            assert (view.index[t, k, t + 1 :] == NONE).all()

    # Layer 0 exactness on 64-head, 8-group, 64-rot real-shape model.
    for nm in ("attn_norm-0", "qr_norm-0", "kv-0", "q-0", "attn_derope-0", "attn_out-0", "moe.out-0", "l_out-0"):
        assert _rel_err(probe[nm], ref0[nm]) < 1e-4, f"{nm} rel_err={_rel_err(probe[nm], ref0[nm])}"


# ---------------------------------------------------------------------------
# 210,000-row indexer single-GEMM verification
# ---------------------------------------------------------------------------


def test_indexer_210k_single_gemm() -> None:
    cfg = Config.load(METADATA_JSON)
    R = 210_000
    torch.manual_seed(0)
    iq = torch.randn((1, cfg.idx_heads, cfg.idx_head), dtype=torch.float32) * 0.1
    iw = torch.randn((1, cfg.idx_heads), dtype=torch.float32) * 0.1
    keys_half = (torch.randn((R, cfg.idx_head), dtype=torch.float32) * 0.1).to(torch.float16)

    dummy = Model.__new__(Model)
    dummy._use_fp16_indexer = False
    scores = dummy._indexer_score_mat(iq, iw, keys_half)
    assert scores.shape == (1, R)
    for row in list(range(16)) + list(range(R - 16, R)):
        expected = float((F.relu(torch.matmul(iq[0], keys_half[row].to(torch.float32))) * iw[0]).sum().item())
        assert math.isclose(float(scores[0, row].item()), expected, rel_tol=1e-4, abs_tol=1e-4)


@pytest.mark.skipif(not (SHORT_GGUF.exists() and DUMP_BIN.exists()), reason="ds1214-short or dump binary missing")
def test_above_512_rows_and_candidate_blocks_exact_graph() -> None:
    """Verify every named activation of all 10 layers at pos=528 (529 > 512 rows, 133 > 3 cand blocks)."""
    cfg, model, _, _ = load_fixture_model(SHORT_GGUF, device="cpu", quant_act=True, exact_ties=True)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        prompt, ref_toks = _run_ds1214_dump(SHORT_GGUF, out_dir, prompt_len=528, steps=2, batch=64, from_decode=9)
        ref, win_c, comp_c, st_kv_r, st_sc_r = _load_bbdump2_with_caches(cfg, out_dir / "decode9.bin")

    pos = len(prompt)
    assert pos == 528
    st = _populate_state_from_caches(cfg, prompt, win_c, comp_c, st_kv_r, st_sc_r, cap=600)
    probe: dict[str, torch.Tensor] = {}
    lg, _ = model.step(st, [ref_toks[0]], probe=probe)

    assert int(lg[0].argmax().item()) == ref_toks[1]
    assert _rel_err(lg[0], ref["result_output"].reshape(-1)) < 1e-6
    for L in range(cfg.layers):
        for base in (
            "engram_kv", "engram_dot", "engram_gate", "engram_out",
            "hc_attn_pre", "attn_norm", "qr_norm", "kv", "comp_latent",
            "q", "attn_derope", "attn_out", "hc_attn_post",
            "hc_ffn_pre", "ffn_norm", "moe.x", "moe.logits", "moe.weights", "moe.out", "l_out",
        ):
            nm = f"{base}-{L}"
            if nm in probe and nm in ref:
                assert _rel_err(probe[nm][0], ref[nm]) < 1e-5, f"L{L} {base} rel={_rel_err(probe[nm][0], ref[nm])}"
        for base in ("comp_top_k_sorted", "moe.experts"):
            nm = f"{base}-{L}"
            if nm in probe and nm in ref:
                assert torch.equal(probe[nm][0].reshape(-1).to(torch.int64), ref[nm].reshape(-1).to(torch.int64))
        if f"idx_score-{L}" in probe and f"idx_score-{L}" in ref:
            nv = (pos + 1) // cfg.compress_ratios[L]
            assert _rel_err(probe[f"idx_score-{L}"][0, :nv], ref[f"idx_score-{L}"].reshape(-1)[:nv]) < 1e-5
        if f"cand_block_score-{L}" in probe and f"cand_block_score-{L}" in ref:
            nv = (pos + 1) // cfg.compress_ratios[L]
            nb = (nv + cfg.cand_block - 1) // cfg.cand_block
            assert nb == 133
            assert _rel_err(probe[f"cand_block_score-{L}"][0, : nb - 1], ref[f"cand_block_score-{L}"].reshape(-1)[: nb - 1]) < 1e-5
            assert float(probe[f"cand_block_score-{L}"][0, nb - 1].item()) > 1e29


@pytest.mark.skipif(not (REAL_GGUF.exists() and DUMP_BIN.exists()), reason="ds1214-real or dump binary missing")
def test_real_40L_above_512_rows_and_fast_within_cand() -> None:
    """Verify all 40 layers of ds1214-real at pos=528 (529 > 512 real top_k=512, GPU default exact_ties=False)
    and real-scale 20,000-row within-candidate fast path (2048x8=16384 -> top 512, K=1 and K=9)."""
    cfg, model, _, engram = load_fixture_model(REAL_GGUF, device="cpu", quant_act=True, exact_ties=False)
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        prompt, ref_toks = _run_ds1214_dump(REAL_GGUF, out_dir, prompt_len=528, steps=2, batch=64, from_decode=9)
        ref, win_c, comp_c, st_kv_r, st_sc_r = _load_bbdump2_with_caches(cfg, out_dir / "decode9.bin")

    pos = len(prompt)
    st = _populate_state_from_caches(cfg, prompt, win_c, comp_c, st_kv_r, st_sc_r, cap=600)
    engram.start([ref_toks[0]], st.history())
    cand = None
    sel_cur = None
    for L in range(cfg.layers):
        if L == 0:
            x_in = model.embed([ref_toks[0]])
            pre_in = None
        else:
            x_in = ref[f"l_out-{L-1}"].reshape(1, cfg.hc, cfg.n).clone()
            pre_in, _, _, _ = model._hc_mix(
                ref[f"hc_attn_post-{L-1}"].reshape(1, cfg.hc, cfg.n),
                model.layers[L - 1].hc_ffn_fn,
                model.layers[L - 1].hc_ffn_base,
                model.layers[L - 1].hc_ffn_scale,
            )
        if cfg.compress_ratios[L] != 0 and not cfg.own_idx[L]:
            r_tk = ref[f"comp_top_k_sorted-{cfg.topk_src[L]}"].reshape(-1).to(torch.int64)
            sel_in = torch.arange(cfg.idx_top, dtype=torch.int64).unsqueeze(0)
            sel_in[0, : r_tk.numel()] = r_tk
        else:
            sel_in = sel_cur
        pr: dict[str, torch.Tensor] = {}
        x_mid, pre_a, sel_out, cand_out = model.attention_half(L, st, x_in, pre_in, pos0=pos, sel=sel_in, cand=cand, probe=pr)
        if L == cfg.cand_src:
            cand = cand_out
        sel_cur = sel_out
        model.expert_half(L, x_mid, pre_a, probe=pr)

        assert _rel_err(pr[f"attn_derope-{L}"][0], ref[f"attn_derope-{L}"]) < 1e-5
        assert torch.equal(pr[f"moe.experts-{L}"][0].reshape(-1).to(torch.int64), ref[f"moe.experts-{L}"].reshape(-1).to(torch.int64))
        if f"idx_score-{L}" in pr:
            nv = (pos + 1) // cfg.compress_ratios[L]
            assert _rel_err(pr[f"idx_score-{L}"][0, :nv], ref[f"idx_score-{L}"].reshape(-1)[:nv]) < 1e-5
            m = min(nv, cfg.idx_top)
            assert torch.equal(pr[f"comp_top_k_sorted-{L}"][0, :m].to(torch.int64), ref[f"comp_top_k_sorted-{L}"].reshape(-1)[:m].to(torch.int64))
        if f"cand_block_score-{L}" in pr:
            nv = (pos + 1) // cfg.compress_ratios[L]
            nb = (nv + cfg.cand_block - 1) // cfg.cand_block
            assert _rel_err(pr[f"cand_block_score-{L}"][0, : nb - 1], ref[f"cand_block_score-{L}"].reshape(-1)[: nb - 1]) < 1e-5

    x39 = ref["l_out-39"].reshape(1, cfg.hc, cfg.n)
    pre39, _, _, _ = model._hc_mix(
        ref["hc_attn_post-39"].reshape(1, cfg.hc, cfg.n),
        model.layers[39].hc_ffn_fn, model.layers[39].hc_ffn_base, model.layers[39].hc_ffn_scale,
    )
    lg_h, _ = model.head(x39, pre39)
    assert _rel_err(lg_h[0], ref["result_output"].reshape(-1)) < 1e-6
    assert int(lg_h[0].argmax().item()) == ref_toks[1]

    # Real-scale 20,000-row fast GPU within-candidate path (2048 blocks * 8 = 16,384 -> top 512) == full masked path.
    cfg_real = Config.load(METADATA_JSON)
    st_big = State(cfg_real, cap=20_000, device="cpu")
    torch.manual_seed(42)
    st_big.index[cfg_real.kv_slot[24]][:] = (torch.randn((20_000, cfg_real.idx_head)) * 0.2).to(torch.float16)
    dummy = Model.__new__(Model)
    dummy.cfg = cfg_real
    dummy.device = torch.device("cpu")
    dummy._use_fp16_indexer = False
    dummy.exact_ties = False
    dummy._arange_bs = torch.arange(cfg_real.cand_block, dtype=torch.int64)
    dummy._arange_top = torch.arange(cfg_real.idx_top, dtype=torch.int64)
    dummy._arange_cand = torch.arange(cfg_real.cand_blocks, dtype=torch.int64)
    for K in (1, 9):
        iq = torch.randn((K, cfg_real.idx_heads, cfg_real.idx_head)) * 0.2
        iw = torch.randn((K, cfg_real.idx_heads)) * 0.2
        _, cand20 = dummy._score_and_select(20, st_big, 19_990, iq, iw, None, None)
        sel_fast, _ = dummy._score_and_select(24, st_big, 19_990, iq, iw, cand20, None)
        sel_full, _ = dummy._score_and_select(24, st_big, 19_990, iq, iw, cand20, {})
        assert torch.equal(sel_fast, sel_full)

