#!/usr/bin/env python3
"""Streaming, zero-PyTorch Safetensors -> Blood GGUF v3 converter for DeepSeek-V4.1 DSpine2.

Converts Tencent's `tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8` safetensors shards
into a single Blood-compatible GGUF v3 file:
  - Routed MXFP4 experts (I8 + F8_E8M0) -> stacked GGUF MXFP4 (type 39, 17 B / 32 weights)
    with nibble repacking from OCP interleaved (even=lo, odd=hi) to GGUF split-half
    (c<16=lo, c>=16=hi) matching `blood/engine/layer/moe.blood` (`pack4`/`dot4`).
  - Block-32x32 FP8 matrices (F8_E4M3 + F8_E8M0) -> widened to BF16 (GGUF type 30).
  - Native BF16 (type 30), F32 (type 0), and I64 (type 27) tensors -> streamed directly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# GGUF v3 constants (matching blood/.local/wide/src/pkg/gguf/gguf.blood)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGML tensor element types
GGML_TYPE_F32 = 0
GGML_TYPE_I64 = 27
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

# GGUF metadata value types
GGUF_VAL_UINT8 = 0
GGUF_VAL_INT8 = 1
GGUF_VAL_UINT16 = 2
GGUF_VAL_INT16 = 3
GGUF_VAL_UINT32 = 4
GGUF_VAL_INT32 = 5
GGUF_VAL_FLOAT32 = 6
GGUF_VAL_BOOL = 7
GGUF_VAL_STRING = 8
GGUF_VAL_ARRAY = 9
GGUF_VAL_UINT64 = 10
GGUF_VAL_INT64 = 11
GGUF_VAL_FLOAT64 = 12

# Safetensors dtype -> (GGML type, itemsize in bytes)
DIRECT_DTYPE_MAP: Dict[str, Tuple[int, int]] = {
    "F32": (GGML_TYPE_F32, 4),
    "BF16": (GGML_TYPE_BF16, 2),
    "I64": (GGML_TYPE_I64, 8),
}

# ---------------------------------------------------------------------------
# Numeric lookup tables (E2M1, E4M3FN, UE8M0)
# ---------------------------------------------------------------------------
E2M1_LUT = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _build_e4m3_lut() -> np.ndarray:
    """Build exact 256-entry FP8 E4M3FN -> float32 LUT (matches moe.blood:e4m3_value)."""
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 15 and mant == 7:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = sign * (mant * (2.0 ** -9))
        else:
            lut[code] = sign * ((8 + mant) * (2.0 ** (exp - 10)))
    return lut


def _build_e8m0_lut() -> np.ndarray:
    """Build exact 256-entry UE8M0 -> float32 LUT (matches moe.blood:e8m0)."""
    bits = np.empty(256, dtype=np.uint32)
    bits[0] = np.uint32(0x00400000)  # 2^-127 (subnormal in IEEE f32)
    for b in range(1, 255):
        bits[b] = np.uint32(b << 23)
    bits[255] = np.uint32(0x7FC00000)  # NaN
    return bits.view(np.float32)


E4M3_LUT = _build_e4m3_lut()
E8M0_LUT = _build_e8m0_lut()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 uint16 using IEEE round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16)
    return bf16


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert BF16 uint16 array to float32."""
    u16 = np.ascontiguousarray(arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def pack_mxfp4_interleaved_to_gguf(
    weight_u8: np.ndarray, scale_u8: np.ndarray
) -> np.ndarray:
    """Repack one MXFP4 matrix from Safetensors interleaved layout to GGUF kind 39.

    Safetensors layout (`tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8`, verified +38.4 sigma):
      - `weight_u8`: shape `[rows, cols // 2]` uint8; for each 16-byte block `b[0..15]`,
        `elem[2*j] = b[j] & 0x0F` (even = low nibble),
        `elem[2*j + 1] = (b[j] >> 4) & 0x0F` (odd = high nibble).
      - `scale_u8`: shape `[rows, cols // 32]` uint8 (UE8M0).

    GGUF MXFP4 (GGML type 39, `blood/engine/layer/moe.blood:dot4` & `pack4`):
      - Output shape `[rows, cols // 32, 17]` uint8:
        - byte 0: UE8M0 scale byte
        - bytes 1..16: `g[c] = elem[c] | (elem[16 + c] << 4)` for `c = 0..15`.
    """
    if weight_u8.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(f"Expected 2D weight/scale, got {weight_u8.shape} / {scale_u8.shape}")
    rows, half_cols = weight_u8.shape
    if half_cols % 16 != 0:
        raise ValueError(f"MXFP4 half_cols must be multiple of 16, got {half_cols}")
    blocks = half_cols // 16
    if scale_u8.shape != (rows, blocks):
        raise ValueError(f"Scale shape {scale_u8.shape} != expected {(rows, blocks)}")

    wb = np.ascontiguousarray(weight_u8, dtype=np.uint8).reshape(rows, blocks, 16)
    sb = np.ascontiguousarray(scale_u8, dtype=np.uint8)

    # First 8 bytes hold elements 0..15; last 8 bytes hold elements 16..31.
    b_lo_half = wb[:, :, :8]
    b_hi_half = wb[:, :, 8:]

    e_lo = np.empty((rows, blocks, 16), dtype=np.uint8)
    e_lo[:, :, 0::2] = b_lo_half & np.uint8(0x0F)
    e_lo[:, :, 1::2] = (b_lo_half >> np.uint8(4)) & np.uint8(0x0F)

    e_hi = np.empty((rows, blocks, 16), dtype=np.uint8)
    e_hi[:, :, 0::2] = b_hi_half & np.uint8(0x0F)
    e_hi[:, :, 1::2] = (b_hi_half >> np.uint8(4)) & np.uint8(0x0F)

    out = np.empty((rows, blocks, 17), dtype=np.uint8)
    out[:, :, 0] = sb
    out[:, :, 1:] = e_lo | (e_hi << np.uint8(4))
    return out


def decode_gguf_mxfp4(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode GGUF MXFP4 (type 39) bytes into float32 `[rows, cols]`."""
    blocks = cols // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, blocks, 17)
    scales = E8M0_LUT[arr[:, :, 0]][:, :, None]
    packed = arr[:, :, 1:]
    out = np.empty((rows, blocks, 32), dtype=np.float32)
    out[:, :, :16] = E2M1_LUT[packed & np.uint8(0x0F)]
    out[:, :, 16:] = E2M1_LUT[(packed >> np.uint8(4)) & np.uint8(0x0F)]
    return (out * scales).reshape(rows, cols)


def dequant_fp8_block32_to_bf16(
    weight_u8: np.ndarray, scale_u8: np.ndarray, block_size: int = 32
) -> np.ndarray:
    """Widen block-32x32 FP8 E4M3 + UE8M0 matrix to BF16 uint16."""
    rows, cols = weight_u8.shape
    s_rows, s_cols = scale_u8.shape
    exp_sr = (rows + block_size - 1) // block_size
    exp_sc = (cols + block_size - 1) // block_size
    if (s_rows, s_cols) != (exp_sr, exp_sc):
        raise ValueError(
            f"FP8 scale shape {(s_rows, s_cols)} != expected {(exp_sr, exp_sc)} for weight {(rows, cols)}"
        )

    w_f32 = E4M3_LUT[np.ascontiguousarray(weight_u8, dtype=np.uint8)]
    s_f32 = E8M0_LUT[np.ascontiguousarray(scale_u8, dtype=np.uint8)]
    # Expand scales across each 32x32 block (handles non-multiple dimensions safely too).
    s_exp = np.repeat(np.repeat(s_f32, block_size, axis=0), block_size, axis=1)[:rows, :cols]
    return f32_to_bf16_u16(w_f32 * s_exp)


# ---------------------------------------------------------------------------
# Safetensors reader (header-only index, zero-copy streaming reads)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetensorEntry:
    name: str
    shard_path: Path
    dtype: str
    shape: Tuple[int, ...]
    data_start: int  # absolute file offset in shard_path
    nbytes: int


class SafetensorsIndex:
    """Memory-light reader over single-file or sharded safetensors checkpoints."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.entries: Dict[str, SafetensorEntry] = {}
        self._load_headers()

    def _load_headers(self) -> None:
        index_path = self.checkpoint_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shard_names = sorted(set(idx["weight_map"].values()))
            shard_paths = [self.checkpoint_dir / s for s in shard_names]
        else:
            single = self.checkpoint_dir / "model.safetensors"
            if single.exists():
                shard_paths = [single]
            else:
                shard_paths = sorted(self.checkpoint_dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {self.checkpoint_dir}")

        for shard_path in shard_paths:
            with open(shard_path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            base_offset = 8 + hlen
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                off0, off1 = meta["data_offsets"]
                self.entries[name] = SafetensorEntry(
                    name=name,
                    shard_path=shard_path,
                    dtype=meta["dtype"],
                    shape=tuple(int(x) for x in meta["shape"]),
                    data_start=base_offset + int(off0),
                    nbytes=int(off1) - int(off0),
                )

    def read_bytes(self, name: str) -> bytes:
        e = self.entries[name]
        with open(e.shard_path, "rb") as f:
            f.seek(e.data_start)
            data = f.read(e.nbytes)
        if len(data) != e.nbytes:
            raise IOError(f"Short read for {name}: got {len(data)}, expected {e.nbytes}")
        return data

    def read_slice(self, name: str, rel_offset: int, nbytes: int) -> bytes:
        e = self.entries[name]
        if rel_offset < 0 or rel_offset + nbytes > e.nbytes:
            raise ValueError(f"Slice [{rel_offset}:{rel_offset+nbytes}] out of bounds for {name} ({e.nbytes})")
        with open(e.shard_path, "rb") as f:
            f.seek(e.data_start + rel_offset)
            data = f.read(nbytes)
        if len(data) != nbytes:
            raise IOError(f"Short slice read for {name}: got {len(data)}, expected {nbytes}")
        return data


# ---------------------------------------------------------------------------
# Tensor name mapping (Tencent DSpine2 -> Blood GGUF)
# ---------------------------------------------------------------------------
_EXPERT_RE = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$")
_MTP_STAGE_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")

# Standard per-stage mappings matching blood/engine/layer/model.blood:PARTS & EXPERT_PARTS
_STAGE_DIRECT_MAP: Dict[str, str] = {
    "attn_norm.weight": "attn_norm.weight",
    "attn.attn_sink": "attn_sinks.weight",
    "attn.wq_a.weight": "attn_q_a.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight",
    "attn.wq_b.weight": "attn_q_b.weight",
    "attn.wkv.weight": "attn_kv.weight",
    "attn.kv_norm.weight": "attn_kv_a_norm.weight",
    "attn.wo_a.weight": "attn_output_a.weight",
    "attn.wo_b.weight": "attn_output_b.weight",
    "attn.swa_wkv.weight": "attn_swa_wkv.weight",
    "attn.swa_gate": "attn_swa_gate",
    "attn.swa_in_norm.weight": "attn_swa_in_norm.weight",
    "attn.swa_kv_norm.weight": "attn_swa_kv_norm.weight",
    "hc_attn_fn": "hc_attn_fn.weight",
    "hc_attn_base": "hc_attn_base.weight",
    "hc_attn_scale": "hc_attn_scale.weight",
    "hc_ffn_fn": "hc_ffn_fn.weight",
    "hc_ffn_base": "hc_ffn_base.weight",
    "hc_ffn_scale": "hc_ffn_scale.weight",
    "ffn.gate.weight": "ffn_gate_inp.weight",
    "ffn.gate.bias": "exp_probs_b.bias",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn.shared_experts.w1.weight": "ffn_gate_shexp.weight",
    "ffn.shared_experts.w2.weight": "ffn_down_shexp.weight",
    "ffn.shared_experts.w3.weight": "ffn_up_shexp.weight",
}

_EXPERT_PROJ_MAP: Dict[str, str] = {
    "w1": "ffn_gate_exps.weight",
    "w2": "ffn_down_exps.weight",
    "w3": "ffn_up_exps.weight",
}

# Prefixes inside mtp.0.* that keep their exact Tencent names
_KEEP_MTP_PREFIXES = (
    "mtp_fusion.",
    "slot_conv.",
    "ctx_slot_init.",
)


def map_tensor_name(st_name: str, num_stages: int) -> str:
    """Map a non-expert safetensors name to its Blood GGUF tensor name."""
    if st_name.startswith("aux_hidden_fusion.") or st_name.startswith("selected_prefix_bridge."):
        return st_name
    m = _MTP_STAGE_RE.match(st_name)
    if not m:
        return st_name
    stage = int(m.group(1))
    rest = m.group(2)
    if any(rest.startswith(p) for p in _KEEP_MTP_PREFIXES):
        return st_name
    if rest == "norm.weight" and stage == num_stages - 1:
        return "output_norm.weight"
    if rest in _STAGE_DIRECT_MAP:
        return f"blk.{stage}.{_STAGE_DIRECT_MAP[rest]}"
    return f"blk.{stage}.{rest}"


# ---------------------------------------------------------------------------
# GGUF v3 binary encoding helpers
# ---------------------------------------------------------------------------
def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_gguf_kv(key: str, val_type: int, value: object) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    out += struct.pack("<I", val_type)
    if val_type == GGUF_VAL_UINT32:
        out += struct.pack("<I", int(value))
    elif val_type == GGUF_VAL_INT32:
        out += struct.pack("<i", int(value))
    elif val_type == GGUF_VAL_UINT64:
        out += struct.pack("<Q", int(value))
    elif val_type == GGUF_VAL_FLOAT32:
        out += struct.pack("<f", float(value))
    elif val_type == GGUF_VAL_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif val_type == GGUF_VAL_STRING:
        out += _pack_gguf_str(str(value))
    elif val_type == GGUF_VAL_ARRAY:
        elem_type, items = value  # type: ignore[misc]
        out += struct.pack("<IQ", elem_type, len(items))
        if elem_type == GGUF_VAL_UINT32:
            out += struct.pack(f"<{len(items)}I", *(int(x) for x in items))
        elif elem_type == GGUF_VAL_INT32:
            out += struct.pack(f"<{len(items)}i", *(int(x) for x in items))
        elif elem_type == GGUF_VAL_FLOAT32:
            out += struct.pack(f"<{len(items)}f", *(float(x) for x in items))
        elif elem_type == GGUF_VAL_STRING:
            for item in items:
                out += _pack_gguf_str(str(item))
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF value type: {val_type}")
    return bytes(out)


def _align_up(offset: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return (offset + alignment - 1) // alignment * alignment


def resolve_mask_token_id(config: dict) -> int:
    """Token that fills the block's slots behind the anchor, as `config.json` names it.

    The first `mask_token_id` of dspine2_config, text_config and the top level counts, then DSpark's name for it,
    `dspark_noise_token_id`. It is NOT the last row of the vocabulary: the real checkpoint has 128799 of 129280.
    """
    tc = config.get("text_config", config)
    dc = tc.get("dspine2_config", config.get("dspine2_config", {}))
    vocab = int(tc["vocab_size"])
    found = [
        (f"{where}.{key}", holder[key])
        for key in ("mask_token_id", "dspark_noise_token_id")
        for where, holder in (("dspine2_config", dc), ("text_config", tc), ("config", config))
        if holder.get(key) is not None
    ]
    if not found:
        print(f"warning: config.json has no mask_token_id; using vocab_size - 1 = {vocab - 1}", file=sys.stderr)
        return vocab - 1
    for name, value in found:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < vocab:
            raise ValueError(f"{name}={value!r} is not a token of the vocabulary of {vocab}")
    if any(value != found[0][1] for _, value in found):
        print(f"warning: config.json disagrees on the mask token, using the first of {found}", file=sys.stderr)
    return found[0][1]


def build_metadata_kvs(config: dict) -> List[Tuple[str, int, object]]:
    """Build GGUF v3 metadata KV pairs from DeepSeek-V4.1 DSpine2 `config.json`."""
    tc = config.get("text_config", config)
    dc = tc.get("dspine2_config", config.get("dspine2_config", {}))

    num_stages = int(dc.get("num_stages", tc.get("num_nextn_predict_layers", 3)))
    expert_count = int(tc.get("dspark_n_routed_experts", tc.get("n_routed_experts", 128)))
    expert_used = int(tc.get("dspark_num_experts_per_tok", tc.get("num_experts_per_tok", 3)))
    ff_len = int(tc.get("moe_intermediate_size", 2304))
    rope_freq_base = float(tc.get("compress_rope_theta", tc.get("rope_theta", 160000.0)))

    kvs: List[Tuple[str, int, object]] = [
        ("general.architecture", GGUF_VAL_STRING, "dspine2"),
        ("general.alignment", GGUF_VAL_UINT32, GGUF_ALIGNMENT),
        ("dspine2.block_count", GGUF_VAL_UINT32, num_stages),
        ("dspine2.embedding_length", GGUF_VAL_UINT32, int(tc["hidden_size"])),
        ("dspine2.feed_forward_length", GGUF_VAL_UINT32, ff_len),
        ("dspine2.expert_feed_forward_length", GGUF_VAL_UINT32, ff_len),
        ("dspine2.vocab_size", GGUF_VAL_UINT32, int(tc["vocab_size"])),
        ("dspine2.mask_token_id", GGUF_VAL_UINT32, resolve_mask_token_id(config)),
        ("dspine2.expert_count", GGUF_VAL_UINT32, expert_count),
        ("dspine2.expert_used_count", GGUF_VAL_UINT32, expert_used),
        ("dspine2.expert_weights_scale", GGUF_VAL_FLOAT32, float(tc.get("routed_scaling_factor", 1.5))),
        ("dspine2.attention.head_count", GGUF_VAL_UINT32, int(tc["num_attention_heads"])),
        ("dspine2.attention.head_count_kv", GGUF_VAL_UINT32, int(tc.get("num_key_value_heads", 1))),
        ("dspine2.attention.key_length", GGUF_VAL_UINT32, int(tc["head_dim"])),
        ("dspine2.attention.q_lora_rank", GGUF_VAL_UINT32, int(tc["q_lora_rank"])),
        ("dspine2.attention.output_lora_rank", GGUF_VAL_UINT32, int(tc["o_lora_rank"])),
        ("dspine2.attention.output_group_count", GGUF_VAL_UINT32, int(tc["o_groups"])),
        (
            "dspine2.attention.sliding_window",
            GGUF_VAL_UINT32,
            int(dc.get("sliding_window", tc.get("sliding_window", 128))),
        ),
        ("dspine2.attention.layer_norm_rms_epsilon", GGUF_VAL_FLOAT32, float(tc.get("rms_norm_eps", 1e-20))),
        ("dspine2.rope.dimension_count", GGUF_VAL_UINT32, int(tc["qk_rope_head_dim"])),
        ("dspine2.rope.freq_base", GGUF_VAL_FLOAT32, rope_freq_base),
        ("dspine2.hyper_connection.count", GGUF_VAL_UINT32, int(tc.get("hc_mult", 4))),
        ("dspine2.hyper_connection.sinkhorn_iterations", GGUF_VAL_UINT32, int(tc.get("hc_sinkhorn_iters", 20))),
        ("dspine2.hyper_connection.epsilon", GGUF_VAL_FLOAT32, float(tc.get("hc_eps", 1e-6))),
        ("dspine2.swiglu_limit", GGUF_VAL_FLOAT32, float(tc.get("swiglu_limit", 10.0))),
    ]

    # DSpine2-specific architecture metadata from dspine2_config
    if "target_layer_ids" in dc:
        kvs.append(("dspine2.target_layers", GGUF_VAL_ARRAY, (GGUF_VAL_UINT32, dc["target_layer_ids"])))
    if "window_kv_layers" in dc:
        kvs.append(("dspine2.window_kv_layers", GGUF_VAL_ARRAY, (GGUF_VAL_UINT32, dc["window_kv_layers"])))
    if "global_kv_layer" in dc:
        kvs.append(("dspine2.global_kv_layer", GGUF_VAL_UINT32, int(dc["global_kv_layer"])))
    if "gamma" in dc:
        kvs.append(("dspine2.gamma", GGUF_VAL_UINT32, int(dc["gamma"])))
    if "block_size" in dc:
        kvs.append(("dspine2.block_size", GGUF_VAL_UINT32, int(dc["block_size"])))
    if "verify_num_draft_tokens" in dc:
        kvs.append(("dspine2.verify_num_draft_tokens", GGUF_VAL_UINT32, int(dc["verify_num_draft_tokens"])))
    if "sample_from_anchor" in dc:
        kvs.append(("dspine2.sample_from_anchor", GGUF_VAL_BOOL, bool(dc["sample_from_anchor"])))

    for key in (
        "sparse_topk",
        "aux_fusion_rank",
        "ctx_slot_rank",
        "qsp_num_hops",
        "qsp_core_k",
        "qsp_top_m",
        "qsp_translator_rank",
        "qsp_spine_dim",
        "qsp_spine_heads",
        "tail_intermediate_size",
        "pass1_topk_cand",
    ):
        if key in dc:
            kvs.append((f"dspine2.{key}", GGUF_VAL_UINT32, int(dc[key])))

    if "qsp_hop_stages" in dc:
        kvs.append(("dspine2.qsp_hop_stages", GGUF_VAL_ARRAY, (GGUF_VAL_UINT32, dc["qsp_hop_stages"])))

    for key in ("multi_index", "block_attention_mode", "hybrid_swa", "mtp_fusion"):
        if key in dc:
            kvs.append((f"dspine2.{key}", GGUF_VAL_STRING, str(dc[key])))

    for key in ("aux_hidden_fusion", "slot_embed_only", "ctx_slot_init", "protect_slot0", "tail_protect_slot0"):
        if key in dc:
            kvs.append((f"dspine2.{key}", GGUF_VAL_BOOL, bool(dc[key])))

    return kvs


# ---------------------------------------------------------------------------
# Conversion plan & streaming GGUF writer
# ---------------------------------------------------------------------------
@dataclass
class PlannedTensor:
    gguf_name: str
    ggml_type: int
    gguf_dims: Tuple[int, ...]  # GGML order: innermost-first (cols, rows[, experts])
    nbytes: int
    kind: str  # "direct" | "fp8_to_bf16" | "mxfp4_stack"
    sources: Tuple[str, ...]  # safetensors tensor names (for stack: interleaved w0,s0,w1,s1,...)
    data_offset: int = 0  # relative to GGUF data section start


def plan_conversion(index: SafetensorsIndex, config: dict) -> List[PlannedTensor]:
    """Build deterministic conversion plan covering 100% of safetensors entries."""
    tc = config.get("text_config", config)
    dc = tc.get("dspine2_config", config.get("dspine2_config", {}))
    num_stages = int(dc.get("num_stages", tc.get("num_nextn_predict_layers", 3)))

    # Group expert tensors by (stage, proj) -> {expert_id: {"weight": name, "scale": name}}
    expert_groups: Dict[Tuple[int, str], Dict[int, Dict[str, str]]] = {}
    consumed: set[str] = set()

    for name in sorted(index.entries):
        m = _EXPERT_RE.match(name)
        if m:
            stage = int(m.group(1))
            eid = int(m.group(2))
            proj = m.group(3)
            kind = m.group(4)
            expert_groups.setdefault((stage, proj), {}).setdefault(eid, {})[kind] = name
            consumed.add(name)

    planned: List[PlannedTensor] = []

    # 1. Plan non-expert tensors
    for name in sorted(index.entries):
        if name in consumed:
            continue
        entry = index.entries[name]

        # Skip FP8 scales here; they are paired with their `.weight` tensor.
        if entry.dtype == "F8_E8M0" and name.endswith(".scale"):
            w_name = name[:-6] + ".weight"
            if w_name in index.entries and index.entries[w_name].dtype == "F8_E4M3":
                consumed.add(name)
                continue
            raise ValueError(f"Unpaired F8_E8M0 scale tensor: {name}")

        gguf_name = map_tensor_name(name, num_stages)
        gguf_dims = tuple(reversed(entry.shape))

        if entry.dtype == "F8_E4M3":
            if not name.endswith(".weight"):
                raise ValueError(f"Unexpected FP8 tensor name without .weight suffix: {name}")
            s_name = name[:-7] + ".scale"
            if s_name not in index.entries:
                raise ValueError(f"Missing scale tensor {s_name} for FP8 tensor {name}")
            n_elems = math.prod(entry.shape)
            planned.append(
                PlannedTensor(
                    gguf_name=gguf_name,
                    ggml_type=GGML_TYPE_BF16,
                    gguf_dims=gguf_dims,
                    nbytes=n_elems * 2,
                    kind="fp8_to_bf16",
                    sources=(name, s_name),
                )
            )
            consumed.add(name)
            consumed.add(s_name)
        elif entry.dtype in DIRECT_DTYPE_MAP:
            ggml_ty, itemsize = DIRECT_DTYPE_MAP[entry.dtype]
            n_elems = math.prod(entry.shape)
            expected_bytes = n_elems * itemsize
            if entry.nbytes != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for {name}: header={entry.nbytes}, expected={expected_bytes}"
                )
            planned.append(
                PlannedTensor(
                    gguf_name=gguf_name,
                    ggml_type=ggml_ty,
                    gguf_dims=gguf_dims,
                    nbytes=expected_bytes,
                    kind="direct",
                    sources=(name,),
                )
            )
            consumed.add(name)
        else:
            raise ValueError(f"Unsupported safetensors dtype {entry.dtype} for {name}")

    # 2. Plan stacked MXFP4 routed experts (one 3D tensor per (stage, proj))
    for (stage, proj) in sorted(expert_groups):
        experts_map = expert_groups[(stage, proj)]
        n_experts = len(experts_map)
        expected_ids = list(range(n_experts))
        if sorted(experts_map.keys()) != expected_ids:
            raise ValueError(
                f"Non-contiguous expert IDs for mtp.{stage}.{proj}: {sorted(experts_map.keys())[:10]}"
            )
        w0 = index.entries[experts_map[0]["weight"]]
        s0 = index.entries[experts_map[0]["scale"]]
        if w0.dtype != "I8" or s0.dtype != "F8_E8M0":
            raise ValueError(f"Unexpected expert dtypes for mtp.{stage}.{proj}: {w0.dtype}, {s0.dtype}")
        if len(w0.shape) != 2:
            raise ValueError(f"Expected 2D expert weight, got {w0.shape}")
        rows, half_cols = w0.shape
        cols = half_cols * 2
        if cols % 32 != 0:
            raise ValueError(f"MXFP4 cols must be multiple of 32, got {cols}")
        blocks = cols // 32
        if s0.shape != (rows, blocks):
            raise ValueError(f"Expert scale shape {s0.shape} != {(rows, blocks)}")

        sources: List[str] = []
        for eid in range(n_experts):
            pair = experts_map[eid]
            wn, sn = pair["weight"], pair["scale"]
            if index.entries[wn].shape != w0.shape or index.entries[sn].shape != s0.shape:
                raise ValueError(f"Shape mismatch on expert {eid} of mtp.{stage}.{proj}")
            sources.append(wn)
            sources.append(sn)

        one_expert_bytes = rows * blocks * 17
        gguf_name = f"blk.{stage}.{_EXPERT_PROJ_MAP[proj]}"
        planned.append(
            PlannedTensor(
                gguf_name=gguf_name,
                ggml_type=GGML_TYPE_MXFP4,
                gguf_dims=(cols, rows, n_experts),
                nbytes=n_experts * one_expert_bytes,
                kind="mxfp4_stack",
                sources=tuple(sources),
            )
        )

    # Verify 100% coverage
    if len(consumed) != len(index.entries):
        missing = sorted(set(index.entries) - consumed)
        raise RuntimeError(f"Unconsumed safetensors entries ({len(missing)}): {missing[:10]}")

    # Assign 32-byte aligned offsets in data section
    cur = 0
    for pt in planned:
        pt.data_offset = cur
        cur = _align_up(cur + pt.nbytes, GGUF_ALIGNMENT)

    return planned


def _stream_direct(out_f: BinaryIO, index: SafetensorsIndex, name: str, chunk_bytes: int = 16 * 1024 * 1024) -> int:
    entry = index.entries[name]
    written = 0
    with open(entry.shard_path, "rb") as src:
        src.seek(entry.data_start)
        remaining = entry.nbytes
        while remaining > 0:
            buf = src.read(min(remaining, chunk_bytes))
            if not buf:
                raise IOError(f"Unexpected EOF streaming {name}")
            out_f.write(buf)
            written += len(buf)
            remaining -= len(buf)
    return written


def _stream_fp8_to_bf16(
    out_f: BinaryIO,
    index: SafetensorsIndex,
    w_name: str,
    s_name: str,
    row_chunk: int = 1024,
) -> int:
    """Stream FP8 E4M3 + UE8M0 -> BF16 in row-block chunks to bound peak RAM."""
    w_entry = index.entries[w_name]
    s_entry = index.entries[s_name]
    if len(w_entry.shape) != 2:
        raise ValueError(f"Expected 2D FP8 matrix for {w_name}, got {w_entry.shape}")
    rows, cols = w_entry.shape
    s_rows, s_cols = s_entry.shape
    row_chunk = max(32, (row_chunk // 32) * 32)

    written = 0
    with open(w_entry.shard_path, "rb") as wf, open(s_entry.shard_path, "rb") as sf:
        for r0 in range(0, rows, row_chunk):
            r1 = min(rows, r0 + row_chunk)
            chunk_rows = r1 - r0
            sr0 = r0 // 32
            sr1 = (r1 + 31) // 32

            wf.seek(w_entry.data_start + r0 * cols)
            w_raw = wf.read(chunk_rows * cols)
            sf.seek(s_entry.data_start + sr0 * s_cols)
            s_raw = sf.read((sr1 - sr0) * s_cols)

            w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(chunk_rows, cols)
            s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(sr1 - sr0, s_cols)
            bf16 = dequant_fp8_block32_to_bf16(w_u8, s_u8, block_size=32)
            raw_out = bf16.tobytes()
            out_f.write(raw_out)
            written += len(raw_out)
    return written


def _stream_mxfp4_stack(out_f: BinaryIO, index: SafetensorsIndex, sources: Tuple[str, ...]) -> int:
    """Stream routed experts one at a time, repacking interleaved -> GGUF kind 39."""
    written = 0
    for i in range(0, len(sources), 2):
        w_name, s_name = sources[i], sources[i + 1]
        w_entry = index.entries[w_name]
        s_entry = index.entries[s_name]
        w_u8 = np.frombuffer(index.read_bytes(w_name), dtype=np.uint8).reshape(w_entry.shape)
        s_u8 = np.frombuffer(index.read_bytes(s_name), dtype=np.uint8).reshape(s_entry.shape)
        packed = pack_mxfp4_interleaved_to_gguf(w_u8, s_u8)
        raw_out = packed.tobytes()
        out_f.write(raw_out)
        written += len(raw_out)
    return written


def convert_checkpoint(
    checkpoint_dir: Path,
    output_path: Path,
    verbose: bool = True,
) -> Dict[str, object]:
    """Convert a DSpine2 Safetensors checkpoint directory to a single Blood GGUF v3 file."""
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {checkpoint_dir}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    index = SafetensorsIndex(checkpoint_dir)
    kvs = build_metadata_kvs(config)
    planned = plan_conversion(index, config)

    # Assemble GGUF v3 header + KV section + tensor info section
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(planned), len(kvs))
    for k, vt, v in kvs:
        header += _pack_gguf_kv(k, vt, v)
    for pt in planned:
        header += _pack_gguf_str(pt.gguf_name)
        header += struct.pack("<I", len(pt.gguf_dims))
        for d in pt.gguf_dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", pt.ggml_type, pt.data_offset)

    data_section_start = _align_up(len(header), GGUF_ALIGNMENT)
    header_pad = data_section_start - len(header)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as out_f:
        out_f.write(header)
        if header_pad:
            out_f.write(b"\x00" * header_pad)

        for idx_i, pt in enumerate(planned):
            expected_pos = data_section_start + pt.data_offset
            cur_pos = out_f.tell()
            if cur_pos < expected_pos:
                out_f.write(b"\x00" * (expected_pos - cur_pos))
            elif cur_pos != expected_pos:
                raise RuntimeError(
                    f"Alignment drift before {pt.gguf_name}: pos={cur_pos}, expected={expected_pos}"
                )

            if pt.kind == "direct":
                written = _stream_direct(out_f, index, pt.sources[0])
            elif pt.kind == "fp8_to_bf16":
                written = _stream_fp8_to_bf16(out_f, index, pt.sources[0], pt.sources[1])
            elif pt.kind == "mxfp4_stack":
                written = _stream_mxfp4_stack(out_f, index, pt.sources)
            else:
                raise ValueError(f"Unknown planned kind: {pt.kind}")

            if written != pt.nbytes:
                raise RuntimeError(
                    f"Byte count mismatch writing {pt.gguf_name}: wrote {written}, planned {pt.nbytes}"
                )
            if verbose and (pt.kind == "mxfp4_stack" or idx_i == len(planned) - 1):
                print(
                    f"[{idx_i + 1}/{len(planned)}] wrote {pt.gguf_name} "
                    f"(type={pt.ggml_type}, dims={pt.gguf_dims}, bytes={written})",
                    flush=True,
                )

        # Pad final file size to GGUF_ALIGNMENT
        end_pos = out_f.tell()
        tail_pad = _align_up(end_pos, GGUF_ALIGNMENT) - end_pos
        if tail_pad:
            out_f.write(b"\x00" * tail_pad)

    return {
        "output_path": str(output_path),
        "safetensors_count": len(index.entries),
        "gguf_tensor_count": len(planned),
        "gguf_kv_count": len(kvs),
        "total_bytes": output_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Empirical Q4 MXFP4 nibble-order check via HuggingFace HTTP Range reads
# ---------------------------------------------------------------------------
HF_DSPINE2_BASE = "https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8/resolve/main/"
HF_SHARD1 = "model-00001-of-00002.safetensors"


def _http_range_get(url: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end_inclusive}",
            "User-Agent": "busbar-dspine2-converter/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    expected = end_inclusive - start + 1
    if len(data) != expected:
        raise IOError(f"HTTP Range {start}-{end_inclusive} returned {len(data)} bytes, expected {expected}")
    return data


def _within_block_center(vec: np.ndarray, block: int = 32) -> np.ndarray:
    m = vec.reshape(-1, block)
    return (m - m.mean(axis=1, keepdims=True)).ravel()


def check_nibble_order(cache_dir: Path = Path("/tmp/p3e-dspine")) -> Dict[str, object]:
    """Empirically verify MXFP4 nibble order on real HF DSpine2-b8 weights via HTTP Range.

    Tests all 4 possible nibble-to-element mappings on `mtp.0.ffn.experts.0.w1` (2304x5120)
    and `mtp.0.ffn.experts.0.w2` (first 1024x2304):
      1) `w1` column-RMS vs `|mtp.0.ffn_norm.weight|` (same 5120 hidden channels)
      2) `w2` column-RMS vs `w1` row-RMS (same 2304 SwiGLU intermediate neurons!)
         Note that `w1` row-RMS is invariant to nibble order, while `w2` columns are
         nibble-packed, giving a ~38-sigma discriminator!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = HF_DSPINE2_BASE + HF_SHARD1

    meta_cache = cache_dir / "q4_check_meta.json"
    if meta_cache.exists():
        with open(meta_cache, "r", encoding="utf-8") as f:
            meta = json.load(f)
        data_start = int(meta["data_start"])
        hdr = meta["tensors"]
    else:
        hlen = struct.unpack("<Q", _http_range_get(url, 0, 7))[0]
        hdr_full = json.loads(_http_range_get(url, 8, 8 + hlen - 1).decode("utf-8"))
        data_start = 8 + hlen
        want = [
            "mtp.0.ffn_norm.weight",
            "mtp.0.ffn.experts.0.w1.weight",
            "mtp.0.ffn.experts.0.w1.scale",
            "mtp.0.ffn.experts.0.w2.weight",
            "mtp.0.ffn.experts.0.w2.scale",
        ]
        hdr = {k: hdr_full[k] for k in want}
        with open(meta_cache, "w", encoding="utf-8") as f:
            json.dump({"data_start": data_start, "tensors": hdr}, f, indent=2)

    def fetch_cached(name: str, max_rows: Optional[int] = None) -> bytes:
        tag = f"{name}.r{max_rows}" if max_rows is not None else name
        cpath = cache_dir / f"q4_{tag.replace('.', '_')}.bin"
        info = hdr[name]
        off0, off1 = info["data_offsets"]
        shape = info["shape"]
        if max_rows is not None and len(shape) == 2:
            row_bytes = (off1 - off0) // shape[0]
            nbytes = max_rows * row_bytes
        else:
            nbytes = off1 - off0
        if cpath.exists() and cpath.stat().st_size == nbytes:
            return cpath.read_bytes()
        raw = _http_range_get(url, data_start + off0, data_start + off0 + nbytes - 1)
        cpath.write_bytes(raw)
        return raw

    norm_f32 = bf16_u16_to_f32(np.frombuffer(fetch_cached("mtp.0.ffn_norm.weight"), dtype=np.uint16))
    w1_raw = fetch_cached("mtp.0.ffn.experts.0.w1.weight")
    s1_raw = fetch_cached("mtp.0.ffn.experts.0.w1.scale")
    w2_rows = 1024
    w2_raw = fetch_cached("mtp.0.ffn.experts.0.w2.weight", max_rows=w2_rows)
    s2_raw = fetch_cached("mtp.0.ffn.experts.0.w2.scale", max_rows=w2_rows)

    def unpack_hypotheses(w_raw: bytes, s_raw: bytes, rows: int, cols: int) -> Dict[str, np.ndarray]:
        blocks = cols // 32
        wb = np.frombuffer(w_raw, dtype=np.uint8).reshape(rows, blocks, 16)
        sb = np.frombuffer(s_raw, dtype=np.uint8).reshape(rows, blocks)
        sc = E8M0_LUT[sb][:, :, None]
        lo = E2M1_LUT[wb & np.uint8(0x0F)]
        hi = E2M1_LUT[(wb >> np.uint8(4)) & np.uint8(0x0F)]

        out: Dict[str, np.ndarray] = {}
        a = np.empty((rows, blocks, 32), dtype=np.float32)
        a[:, :, 0::2] = lo
        a[:, :, 1::2] = hi
        out["interleaved_even_lo_odd_hi"] = (a * sc).reshape(rows, cols)

        b = np.empty((rows, blocks, 32), dtype=np.float32)
        b[:, :, :16] = lo
        b[:, :, 16:] = hi
        out["split_half_lo_first_gguf"] = (b * sc).reshape(rows, cols)

        c = np.empty((rows, blocks, 32), dtype=np.float32)
        c[:, :, 0::2] = hi
        c[:, :, 1::2] = lo
        out["interleaved_even_hi_odd_lo"] = (c * sc).reshape(rows, cols)

        d = np.empty((rows, blocks, 32), dtype=np.float32)
        d[:, :, :16] = hi
        d[:, :, 16:] = lo
        out["split_half_hi_first"] = (d * sc).reshape(rows, cols)
        return out

    w1_dec = unpack_hypotheses(w1_raw, s1_raw, 2304, 5120)
    w2_dec = unpack_hypotheses(w2_raw, s2_raw, w2_rows, 2304)
    w1_row_rms = np.sqrt(np.mean(w1_dec["interleaved_even_lo_odd_hi"] ** 2, axis=1))

    results: Dict[str, Dict[str, float]] = {}
    print("Q4 MXFP4 Nibble-Order Empirical Verification (tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8)")
    print("  Test 1: mtp.0.ffn.experts.0.w1 [2304, 5120] col_rms vs |mtp.0.ffn_norm.weight [5120]|")
    print("  Test 2: mtp.0.ffn.experts.0.w2 [1024, 2304] col_rms vs w1 row_rms [2304] (SwiGLU neuron parity)")
    for label in w1_dec:
        w1_crms = np.sqrt(np.mean(w1_dec[label] ** 2, axis=0))
        r1 = float(np.corrcoef(_within_block_center(w1_crms), _within_block_center(np.abs(norm_f32)))[0, 1])
        z1 = r1 * math.sqrt(len(w1_crms))

        w2_crms = np.sqrt(np.mean(w2_dec[label] ** 2, axis=0))
        r2 = float(np.corrcoef(_within_block_center(w2_crms), _within_block_center(w1_row_rms))[0, 1])
        z2 = r2 * math.sqrt(len(w2_crms))

        results[label] = {"r_norm_wb": r1, "z_norm": z1, "r_swiglu_wb": r2, "z_swiglu": z2}
        print(f"  {label:28s} | norm r={r1:+.5f} (z={z1:+6.2f}) | swiglu r={r2:+.5f} (z={z2:+6.2f})")

    winner = max(results, key=lambda k: results[k]["z_swiglu"])
    assert winner == "interleaved_even_lo_odd_hi", f"Unexpected nibble-order winner: {winner}"
    assert results[winner]["z_swiglu"] > 10.0, f"Weak SwiGLU signal: {results[winner]}"

    # Also verify our repacker preserves exact values when decoded with GGUF kind 39 split-half!
    w1_u8 = np.frombuffer(w1_raw, dtype=np.uint8).reshape(2304, 2560)
    s1_u8 = np.frombuffer(s1_raw, dtype=np.uint8).reshape(2304, 160)
    gguf_packed = pack_mxfp4_interleaved_to_gguf(w1_u8[:64], s1_u8[:64])
    decoded_gguf = decode_gguf_mxfp4(gguf_packed.tobytes(), 64, 5120)
    max_diff = float(np.max(np.abs(decoded_gguf - w1_dec[winner][:64])))
    assert max_diff == 0.0, f"Repack mismatch: max_diff={max_diff}"

    print(
        f"VERDICT: Safetensors MXFP4 is {winner} (z={results[winner]['z_swiglu']:+.2f} sigma); "
        f"Blood GGUF kind 39 is split_half_lo_first_gguf -> nibble repack REQUIRED & bit-exact (max_diff={max_diff})."
    )
    return {"winner": winner, "results": results, "repack_max_diff": max_diff}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert DeepSeek-V4.1 DSpine2 Safetensors checkpoint to Blood GGUF v3."
    )
    parser.add_argument(
        "--check-nibble-order",
        action="store_true",
        help="Empirically verify MXFP4 nibble order via small HTTP Range reads from HuggingFace.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/p3e-dspine"),
        help="Cache directory for --check-nibble-order HTTP Range slices.",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        help="Input Safetensors checkpoint directory containing config.json and *.safetensors.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Output GGUF v3 file path.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-tensor progress output.",
    )
    args = parser.parse_args(argv)

    if args.check_nibble_order:
        check_nibble_order(cache_dir=args.cache_dir)
        return 0

    if not args.input or not args.output:
        parser.error("Provide --input and --output (or --check-nibble-order).")

    summary = convert_checkpoint(args.input, args.output, verbose=not args.quiet)
    if not args.quiet:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
