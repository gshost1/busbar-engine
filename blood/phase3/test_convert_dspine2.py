#!/usr/bin/env python3
"""Unit tests & synthetic round-trip parity verification for convert_dspine2.py."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from blood.phase3.convert_dspine2 import (
    E2M1_LUT,
    E4M3_LUT,
    E8M0_LUT,
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    GGML_TYPE_I64,
    GGML_TYPE_MXFP4,
    GGUF_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VAL_ARRAY,
    GGUF_VAL_BOOL,
    GGUF_VAL_FLOAT32,
    GGUF_VAL_FLOAT64,
    GGUF_VAL_INT8,
    GGUF_VAL_INT16,
    GGUF_VAL_INT32,
    GGUF_VAL_INT64,
    GGUF_VAL_STRING,
    GGUF_VAL_UINT8,
    GGUF_VAL_UINT16,
    GGUF_VAL_UINT32,
    GGUF_VAL_UINT64,
    GGUF_VERSION,
    bf16_u16_to_f32,
    convert_checkpoint,
    decode_gguf_mxfp4,
    dequant_fp8_block32_to_bf16,
    f32_to_bf16_u16,
    pack_mxfp4_interleaved_to_gguf,
    resolve_mask_token_id,
)


# ---------------------------------------------------------------------------
# Strict independent GGUF v3 reader for verification
# ---------------------------------------------------------------------------
@dataclass
class GgufTensor:
    name: str
    dims: Tuple[int, ...]
    elem_type: int
    offset: int
    byte_len: int


def _ggml_tensor_nbytes(elem_type: int, dims: Tuple[int, ...]) -> int:
    n_elems = 1
    for d in dims:
        n_elems *= d
    if elem_type == GGML_TYPE_F32:
        return n_elems * 4
    if elem_type == GGML_TYPE_I64:
        return n_elems * 8
    if elem_type == GGML_TYPE_BF16:
        return n_elems * 2
    if elem_type == GGML_TYPE_MXFP4:
        if dims[0] % 32 != 0:
            raise AssertionError(f"MXFP4 inner dim must be multiple of 32: {dims}")
        return (n_elems // 32) * 17
    raise AssertionError(f"Unexpected GGML elem_type: {elem_type}")


class StrictGgufReader:
    """Strict GGUF v3 parser verifying alignment, offsets, KVs, and tensor spans."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.raw = path.read_bytes()
        self.pos = 0
        self.kvs: Dict[str, object] = {}
        self.tensors: Dict[str, GgufTensor] = {}
        self.data_offset = 0
        self._parse()

    def _read(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.raw):
            raise AssertionError(f"Unexpected EOF at {self.pos} reading {n} bytes")
        out = self.raw[self.pos : end]
        self.pos = end
        return out

    def _read_u32(self) -> int:
        return struct.unpack("<I", self._read(4))[0]

    def _read_u64(self) -> int:
        return struct.unpack("<Q", self._read(8))[0]

    def _read_str(self) -> str:
        n = self._read_u64()
        return self._read(n).decode("utf-8")

    def _read_val(self, vt: int) -> object:
        if vt == GGUF_VAL_UINT8:
            return struct.unpack("<B", self._read(1))[0]
        if vt == GGUF_VAL_INT8:
            return struct.unpack("<b", self._read(1))[0]
        if vt == GGUF_VAL_UINT16:
            return struct.unpack("<H", self._read(2))[0]
        if vt == GGUF_VAL_INT16:
            return struct.unpack("<h", self._read(2))[0]
        if vt == GGUF_VAL_UINT32:
            return struct.unpack("<I", self._read(4))[0]
        if vt == GGUF_VAL_INT32:
            return struct.unpack("<i", self._read(4))[0]
        if vt == GGUF_VAL_FLOAT32:
            return struct.unpack("<f", self._read(4))[0]
        if vt == GGUF_VAL_BOOL:
            b = struct.unpack("<B", self._read(1))[0]
            assert b in (0, 1), f"Invalid GGUF bool byte: {b}"
            return bool(b)
        if vt == GGUF_VAL_STRING:
            return self._read_str()
        if vt == GGUF_VAL_UINT64:
            return struct.unpack("<Q", self._read(8))[0]
        if vt == GGUF_VAL_INT64:
            return struct.unpack("<q", self._read(8))[0]
        if vt == GGUF_VAL_FLOAT64:
            return struct.unpack("<d", self._read(8))[0]
        if vt == GGUF_VAL_ARRAY:
            et = self._read_u32()
            cnt = self._read_u64()
            return [self._read_val(et) for _ in range(cnt)]
        raise AssertionError(f"Unknown GGUF value type: {vt}")

    def _parse(self) -> None:
        magic = self._read(4)
        assert magic == GGUF_MAGIC, f"Bad magic: {magic!r}"
        version = self._read_u32()
        assert version == GGUF_VERSION, f"Bad version: {version}"
        tensor_count = self._read_u64()
        kv_count = self._read_u64()

        for _ in range(kv_count):
            k = self._read_str()
            vt = self._read_u32()
            self.kvs[k] = self._read_val(vt)

        alignment = int(self.kvs.get("general.alignment", GGUF_ALIGNMENT))
        assert alignment == GGUF_ALIGNMENT, f"Unexpected alignment: {alignment}"

        for _ in range(tensor_count):
            name = self._read_str()
            ndims = self._read_u32()
            assert 1 <= ndims <= 4, f"Invalid ndims {ndims} for {name}"
            dims = tuple(self._read_u64() for _ in range(ndims))
            elem_type = self._read_u32()
            offset = self._read_u64()
            assert offset % alignment == 0, f"Unaligned tensor offset {offset} for {name}"
            byte_len = _ggml_tensor_nbytes(elem_type, dims)
            assert name not in self.tensors, f"Duplicate tensor name: {name}"
            self.tensors[name] = GgufTensor(name, dims, elem_type, offset, byte_len)

        self.data_offset = (self.pos + alignment - 1) // alignment * alignment
        assert self.data_offset % alignment == 0
        assert len(self.raw) % alignment == 0, f"File size {len(self.raw)} not aligned to {alignment}"

        # Verify non-overlapping spans inside file bounds
        spans = sorted((t.offset, t.offset + t.byte_len, t.name) for t in self.tensors.values())
        prev_end = 0
        for start, end, name in spans:
            assert start >= prev_end, f"Overlapping tensor span at {name}: {start} < {prev_end}"
            assert self.data_offset + end <= len(self.raw), f"Tensor {name} extends past EOF"
            prev_end = end

    def tensor_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        s = self.data_offset + t.offset
        return self.raw[s : s + t.byte_len]


# ---------------------------------------------------------------------------
# Synthetic Safetensors checkpoint writer (2 shards + index.json + config.json)
# ---------------------------------------------------------------------------
def _write_safetensors_shard(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]]) -> None:
    header: Dict[str, object] = {}
    body = bytearray()
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        off0 = len(body)
        body += raw
        off1 = len(body)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off0, off1]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(body)


def _decode_safetensors_mxfp4_interleaved(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    rows, half_cols = w_u8.shape
    blocks = half_cols // 16
    wb = w_u8.reshape(rows, blocks, 16)
    sc = E8M0_LUT[s_u8][:, :, None]
    out = np.empty((rows, blocks, 32), dtype=np.float32)
    out[:, :, 0::2] = E2M1_LUT[wb & np.uint8(0x0F)]
    out[:, :, 1::2] = E2M1_LUT[(wb >> np.uint8(4)) & np.uint8(0x0F)]
    return (out * sc).reshape(rows, blocks * 32)


MASK_TOKEN_ID = 300  # of 512: not the last token, as in the real checkpoint


def _build_synthetic_dspine2_checkpoint(
    root: Path,
    hidden: int = 64,
    ff: int = 64,
    experts: int = 4,
    vocab: int = 512,
    stages: int = 3,
    seed: int = 12345,
) -> Tuple[dict, Dict[str, Tuple[str, Tuple[int, ...], bytes]]]:
    """Create a deterministic tiny 2-shard DSpine2 checkpoint covering every real tensor family."""
    rng = np.random.default_rng(seed)
    q_rank = 32
    head_dim = 32
    n_heads = 4
    o_groups = 2
    o_rank = 32
    o_wide = o_groups * o_rank
    hc_mult = 4
    hc_rows = 24
    core_k = 32
    spine_dim = 32
    aux_rank = 32
    ctx_rank = 32

    config = {
        "architectures": ["DeepseekV4DSpine2DraftModel"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "mask_token_id": MASK_TOKEN_ID,
            "hidden_size": hidden,
            "moe_intermediate_size": ff,
            "num_hidden_layers": 40,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": 16,
            "q_lora_rank": q_rank,
            "o_lora_rank": o_rank,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "compress_rope_theta": 160000,
            "routed_scaling_factor": 1.5,
            "sliding_window": 128,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "dspark_n_routed_experts": experts,
            "dspark_num_experts_per_tok": 3,
            "dspine2_config": {
                "arch": "deepseek_v4_dspine2",
                "num_stages": stages,
                "block_size": 8,
                "gamma": 8,
                "verify_num_draft_tokens": 9,
                "sample_from_anchor": True,
                "target_layer_ids": [21, 37, 38, 39],
                "window_kv_layers": [37, 38, 39],
                "global_kv_layer": 20,
                "multi_index": "union_l32_l36",
                "sliding_window": 128,
                "sparse_topk": 768,
                "block_attention_mode": "causal",
                "hybrid_swa": "residual",
                "mtp_fusion": "slot0",
                "aux_hidden_fusion": True,
                "aux_fusion_rank": aux_rank,
                "slot_embed_only": True,
                "ctx_slot_init": True,
                "ctx_slot_rank": ctx_rank,
                "qsp_num_hops": 2,
                "qsp_hop_stages": [1, 2],
                "qsp_core_k": core_k,
                "qsp_top_m": 16,
                "qsp_translator_rank": 32,
                "qsp_spine_dim": spine_dim,
                "qsp_spine_heads": 4,
                "protect_slot0": True,
                "tail_intermediate_size": hidden,
                "tail_protect_slot0": True,
                "pass1_topk_cand": 64,
            },
        },
    }

    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    def add_bf16(name: str, shape: Tuple[int, ...]) -> None:
        arr = f32_to_bf16_u16(rng.standard_normal(shape, dtype=np.float32) * 0.25)
        tensors[name] = ("BF16", shape, arr.tobytes())

    def add_f32(name: str, shape: Tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.25).astype(np.float32)
        tensors[name] = ("F32", shape, arr.tobytes())

    def add_fp8(prefix: str, rows: int, cols: int) -> None:
        # Exclude 0x7F and 0xFF (FP8 E4M3FN NaNs) so every element is finite.
        codes = rng.integers(0, 255, size=(rows, cols), dtype=np.uint8)
        codes = np.where((codes & 0x7F) == 0x7F, np.uint8(0x7E), codes)
        scales = rng.integers(118, 134, size=(rows // 32, cols // 32), dtype=np.uint8)
        tensors[f"{prefix}.weight"] = ("F8_E4M3", (rows, cols), codes.tobytes())
        tensors[f"{prefix}.scale"] = ("F8_E8M0", (rows // 32, cols // 32), scales.tobytes())

    def add_mxfp4(prefix: str, rows: int, cols: int) -> None:
        w = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        s = rng.integers(120, 126, size=(rows, cols // 32), dtype=np.uint8)
        tensors[f"{prefix}.weight"] = ("I8", (rows, cols // 2), w.tobytes())
        tensors[f"{prefix}.scale"] = ("F8_E8M0", (rows, cols // 32), s.tobytes())

    # aux_hidden_fusion.*
    for i in range(4):
        add_bf16(f"aux_hidden_fusion.aux_norms.{i}.weight", (hidden,))
    add_bf16("aux_hidden_fusion.down.weight", (aux_rank, 4 * hidden))
    add_bf16("aux_hidden_fusion.gate.bias", (aux_rank,))
    add_bf16("aux_hidden_fusion.gate.weight", (aux_rank, hidden))
    add_bf16("aux_hidden_fusion.l40_norm.weight", (hidden,))
    add_bf16("aux_hidden_fusion.up.weight", (hidden, aux_rank))

    # mtp.0 special modules
    add_bf16("mtp.0.mtp_fusion.eh_proj.weight", (hidden, 2 * hidden))
    add_bf16("mtp.0.mtp_fusion.enorm.weight", (hidden,))
    add_bf16("mtp.0.mtp_fusion.gate", (hidden,))
    add_bf16("mtp.0.mtp_fusion.hnorm.weight", (hidden,))
    add_bf16("mtp.0.slot_conv.slot_embed", (hidden, 7))
    add_bf16("mtp.0.ctx_slot_init.down.weight", (7 * ctx_rank, 2 * hidden))
    add_bf16("mtp.0.ctx_slot_init.enorm.weight", (hidden,))
    add_bf16("mtp.0.ctx_slot_init.hnorm.weight", (hidden,))
    for i in range(7):
        add_bf16(f"mtp.0.ctx_slot_init.up.{i}.weight", (hidden, ctx_rank))

    # Per-stage tensors
    for s in range(stages):
        add_f32(f"mtp.{s}.attn.attn_sink", (n_heads,))
        add_bf16(f"mtp.{s}.attn.kv_norm.weight", (head_dim,))
        add_bf16(f"mtp.{s}.attn.q_norm.weight", (q_rank,))
        add_bf16(f"mtp.{s}.attn.swa_gate", (head_dim,))
        add_bf16(f"mtp.{s}.attn.swa_in_norm.weight", (hidden,))
        add_bf16(f"mtp.{s}.attn.swa_kv_norm.weight", (head_dim,))
        add_bf16(f"mtp.{s}.attn.swa_wkv.weight", (head_dim, hidden))

        add_fp8(f"mtp.{s}.attn.wkv", head_dim, hidden)
        add_fp8(f"mtp.{s}.attn.wq_a", q_rank, hidden)
        add_fp8(f"mtp.{s}.attn.wq_b", n_heads * head_dim, q_rank)
        add_fp8(f"mtp.{s}.attn.wo_a", o_wide, (n_heads * head_dim) // o_groups)
        add_fp8(f"mtp.{s}.attn.wo_b", hidden, o_wide)

        add_bf16(f"mtp.{s}.attn_norm.weight", (hidden,))
        add_f32(f"mtp.{s}.ffn.gate.bias", (experts,))
        add_bf16(f"mtp.{s}.ffn.gate.weight", (experts, hidden))

        add_fp8(f"mtp.{s}.ffn.shared_experts.w1", ff, hidden)
        add_fp8(f"mtp.{s}.ffn.shared_experts.w2", hidden, ff)
        add_fp8(f"mtp.{s}.ffn.shared_experts.w3", ff, hidden)

        for e in range(experts):
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w1", ff, hidden)
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w2", hidden, ff)
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w3", ff, hidden)

        add_bf16(f"mtp.{s}.ffn_norm.weight", (hidden,))
        add_f32(f"mtp.{s}.hc_attn_base", (hc_rows,))
        add_f32(f"mtp.{s}.hc_attn_fn", (hc_rows, hc_mult * hidden))
        add_f32(f"mtp.{s}.hc_attn_scale", (3,))
        add_f32(f"mtp.{s}.hc_ffn_base", (hc_rows,))
        add_f32(f"mtp.{s}.hc_ffn_fn", (hc_rows, hc_mult * hidden))
        add_f32(f"mtp.{s}.hc_ffn_scale", (3,))

    add_bf16(f"mtp.{stages - 1}.norm.weight", (hidden,))

    # selected_prefix_bridge.* (including I64 core_ids and F32 controls)
    core_ids = rng.integers(0, vocab, size=(core_k,), dtype=np.int64)
    tensors["selected_prefix_bridge.core_ids"] = ("I64", (core_k,), core_ids.tobytes())
    add_f32("selected_prefix_bridge.fp32_controls.raw_inv_temp", (2,))
    add_f32("selected_prefix_bridge.fp32_controls.read_res_scales", (2,))
    add_f32("selected_prefix_bridge.fp32_controls.rec_gate_biases", (1, spine_dim))
    add_f32("selected_prefix_bridge.fp32_controls.tail_scales", (3,))
    add_f32("selected_prefix_bridge.fp32_controls.write_scales", (2,))
    for h in range(2):
        add_bf16(f"selected_prefix_bridge.emb_norms.{h}.weight", (hidden,))
        add_bf16(f"selected_prefix_bridge.read_down.{h}.weight", (spine_dim, hidden))
        add_bf16(f"selected_prefix_bridge.read_gate.{h}.weight", (spine_dim, hidden))
        add_bf16(f"selected_prefix_bridge.read_norms.{h}.weight", (hidden,))
        add_bf16(f"selected_prefix_bridge.read_up.{h}.weight", (hidden, spine_dim))
        add_bf16(f"selected_prefix_bridge.state_norms.{h}.weight", (hidden,))
        add_bf16(f"selected_prefix_bridge.write_projs.{h}.weight", (hidden, spine_dim))
    add_bf16("selected_prefix_bridge.spine_pfx_k.weight", (spine_dim, hidden))
    add_bf16("selected_prefix_bridge.spine_pfx_q.weight", (spine_dim, hidden))
    add_bf16("selected_prefix_bridge.spine_pfx_v.weight", (spine_dim, hidden))
    add_bf16("selected_prefix_bridge.tail_down_proj.weight", (hidden, hidden))
    add_bf16("selected_prefix_bridge.tail_embed_norm.weight", (hidden,))
    add_bf16("selected_prefix_bridge.tail_gate_proj.weight", (hidden, 2 * hidden))
    add_bf16("selected_prefix_bridge.tail_h_norm.weight", (hidden,))
    add_bf16("selected_prefix_bridge.tail_up_proj.weight", (hidden, 2 * hidden))

    # Split across 2 shards + write index.json and config.json
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    all_names = sorted(tensors)
    mid = len(all_names) // 2
    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    s1_map = {k: tensors[k] for k in all_names[:mid]}
    s2_map = {k: tensors[k] for k in all_names[mid:]}
    _write_safetensors_shard(root / s1_name, s1_map)
    _write_safetensors_shard(root / s2_name, s2_map)

    weight_map = {k: (s1_name if k in s1_map else s2_name) for k in all_names}
    with open(root / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": sum(len(v[2]) for v in tensors.values())}, "weight_map": weight_map}, f)

    return config, tensors


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
class TestDSpine2Converter(unittest.TestCase):
    def test_mxfp4_repack_nibble_order_exact(self) -> None:
        """Every single position c in 0..31 maps accurately from interleaved to GGUF split-half."""
        # Construct one 32-element block with distinct known nibbles at every index 0..31.
        elems = np.array([i % 16 for i in range(32)], dtype=np.uint8)
        # Pack into Safetensors interleaved format: b[j] = elems[2j] | (elems[2j+1] << 4)
        st_bytes = (elems[0::2] | (elems[1::2] << np.uint8(4))).reshape(1, 16)
        scale_u8 = np.array([[129]], dtype=np.uint8)  # 2^(129-127) = 4.0

        gguf_block = pack_mxfp4_interleaved_to_gguf(st_bytes, scale_u8)
        self.assertEqual(gguf_block.shape, (1, 1, 17))
        self.assertEqual(int(gguf_block[0, 0, 0]), 129)

        # Verify GGUF split-half nibble layout directly (matching blood/engine/layer/moe.blood:dot4)
        for c in range(32):
            code = int(gguf_block[0, 0, 1 + c] & 0x0F) if c < 16 else int(gguf_block[0, 0, 1 + c - 16] >> 4)
            self.assertEqual(code, int(elems[c]), f"Mismatch at position {c}")

        # Verify decoded float32 values match bit-for-bit (0.0 diff)
        expected = E2M1_LUT[elems].reshape(1, 32) * 4.0
        actual = decode_gguf_mxfp4(gguf_block.tobytes(), 1, 32)
        np.testing.assert_array_equal(actual, expected)

    def test_e4m3_e8m0_and_bf16_edge_cases(self) -> None:
        """Check E4M3FN subnormals, max normal (448), NaN, E8M0 extremes, and BF16 RNE rounding."""
        # E4M3FN: 0x00=0, 0x01=2^-9, 0x7E=448, 0xFE=-448, 0x7F=NaN
        self.assertEqual(float(E4M3_LUT[0x00]), 0.0)
        self.assertEqual(float(E4M3_LUT[0x01]), 2.0 ** -9)
        self.assertEqual(float(E4M3_LUT[0x7E]), 448.0)
        self.assertEqual(float(E4M3_LUT[0xFE]), -448.0)
        self.assertTrue(np.isnan(E4M3_LUT[0x7F]))
        self.assertTrue(np.isnan(E4M3_LUT[0xFF]))

        # UE8M0: 127 -> 1.0, 128 -> 2.0, 0 -> 2^-127, 255 -> NaN
        self.assertEqual(float(E8M0_LUT[127]), 1.0)
        self.assertEqual(float(E8M0_LUT[128]), 2.0)
        self.assertEqual(float(E8M0_LUT[0]), 2.0 ** -127)
        self.assertTrue(np.isnan(E8M0_LUT[255]))

        # BF16 RNE tie-to-even test:
        # 1.0 in f32 = 0x3F800000; 1 ULP in BF16 = 0x00010000; half ULP = 0x00008000
        # 0x3F808000 (tie, LSB=0) -> rounds to even 0x3F80
        # 0x3F818000 (tie, LSB=1) -> rounds up to even 0x3F82
        ties = np.array([0x3F808000, 0x3F818000], dtype=np.uint32).view(np.float32)
        bf = f32_to_bf16_u16(ties)
        self.assertEqual(int(bf[0]), 0x3F80)
        self.assertEqual(int(bf[1]), 0x3F82)

    def test_mask_token_id_from_config(self) -> None:
        """The mask token is the one config.json names, wherever it does; an impossible one stops the conversion."""
        vocab, real = 129280, 128799
        for config in (
            {"vocab_size": vocab, "mask_token_id": real},
            {"mask_token_id": real, "text_config": {"vocab_size": vocab}},
            {"text_config": {"vocab_size": vocab, "mask_token_id": real}},
            {"text_config": {"vocab_size": vocab, "dspine2_config": {"mask_token_id": real}}},
            {"text_config": {"vocab_size": vocab, "mask_token_id": None, "dspark_noise_token_id": real}},
            {"mask_token_id": 0, "text_config": {"vocab_size": vocab, "mask_token_id": real}},
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(resolve_mask_token_id(config), real, config)
        for bad in (vocab, -1, "128799", 1.5, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                resolve_mask_token_id({"text_config": {"vocab_size": vocab, "mask_token_id": bad}})
        said = io.StringIO()
        with contextlib.redirect_stderr(said):
            self.assertEqual(resolve_mask_token_id({"text_config": {"vocab_size": vocab}}), vocab - 1)
        self.assertIn("no mask_token_id", said.getvalue())

    def test_synthetic_checkpoint_round_trip(self) -> None:
        """End-to-end synthetic DSpine2 conversion + strict GGUF v3 read-back parity."""
        with tempfile.TemporaryDirectory(prefix="p3e_test_") as td:
            tmp = Path(td)
            ckpt_dir = tmp / "ckpt"
            gguf_path = tmp / "dspine2.gguf"

            _config, src_tensors = _build_synthetic_dspine2_checkpoint(
                ckpt_dir, hidden=64, ff=64, experts=4, vocab=512, stages=3
            )
            summary = convert_checkpoint(ckpt_dir, gguf_path, verbose=False)

            reader = StrictGgufReader(gguf_path)

            # 1. Metadata verification
            self.assertEqual(reader.kvs["general.architecture"], "dspine2")
            self.assertEqual(reader.kvs["general.alignment"], 32)
            self.assertEqual(reader.kvs["dspine2.block_count"], 3)
            self.assertEqual(reader.kvs["dspine2.target_layers"], [21, 37, 38, 39])
            self.assertEqual(reader.kvs["dspine2.window_kv_layers"], [37, 38, 39])
            self.assertEqual(reader.kvs["dspine2.global_kv_layer"], 20)
            self.assertEqual(reader.kvs["dspine2.gamma"], 8)
            self.assertEqual(reader.kvs["dspine2.expert_count"], 4)
            self.assertEqual(reader.kvs["dspine2.expert_used_count"], 3)
            self.assertEqual(reader.kvs["dspine2.embedding_length"], 64)
            self.assertEqual(reader.kvs["dspine2.feed_forward_length"], 64)
            self.assertEqual(reader.kvs["dspine2.vocab_size"], 512)
            self.assertEqual(reader.kvs["dspine2.mask_token_id"], MASK_TOKEN_ID)
            self.assertNotEqual(reader.kvs["dspine2.mask_token_id"], reader.kvs["dspine2.vocab_size"] - 1)
            self.assertAlmostEqual(float(reader.kvs["dspine2.rope.freq_base"]), 160000.0, places=3)

            # 2. Tensor count & key naming verification
            # 104 direct + 24 FP8->BF16 + 9 stacked MXFP4 = 137 GGUF tensors
            self.assertEqual(summary["gguf_tensor_count"], 137)
            self.assertEqual(len(reader.tensors), 137)

            for required_name in (
                "aux_hidden_fusion.down.weight",
                "selected_prefix_bridge.core_ids",
                "selected_prefix_bridge.fp32_controls.tail_scales",
                "mtp.0.mtp_fusion.eh_proj.weight",
                "mtp.0.slot_conv.slot_embed",
                "mtp.0.ctx_slot_init.down.weight",
                "blk.0.attn_swa_wkv.weight",
                "blk.2.attn_q_a.weight",
                "blk.1.ffn_gate_shexp.weight",
                "blk.0.ffn_gate_exps.weight",
                "blk.1.ffn_down_exps.weight",
                "blk.2.ffn_up_exps.weight",
                "output_norm.weight",
            ):
                self.assertIn(required_name, reader.tensors, f"Missing expected tensor {required_name}")

            # 3. Verify MXFP4 stacked expert tensors are 0.0-error exact across all stages & experts
            for s in range(3):
                for proj, gguf_suffix, rows, cols in (
                    ("w1", "ffn_gate_exps.weight", 64, 64),
                    ("w2", "ffn_down_exps.weight", 64, 64),
                    ("w3", "ffn_up_exps.weight", 64, 64),
                ):
                    gname = f"blk.{s}.{gguf_suffix}"
                    gt = reader.tensors[gname]
                    self.assertEqual(gt.elem_type, GGML_TYPE_MXFP4)
                    self.assertEqual(gt.dims, (cols, rows, 4))
                    raw = reader.tensor_bytes(gname)
                    one_bytes = rows * (cols // 32) * 17
                    self.assertEqual(len(raw), 4 * one_bytes)
                    for e in range(4):
                        w_raw = src_tensors[f"mtp.{s}.ffn.experts.{e}.{proj}.weight"][2]
                        s_raw = src_tensors[f"mtp.{s}.ffn.experts.{e}.{proj}.scale"][2]
                        w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(rows, cols // 2)
                        s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(rows, cols // 32)
                        ref = _decode_safetensors_mxfp4_interleaved(w_u8, s_u8)
                        got = decode_gguf_mxfp4(raw[e * one_bytes : (e + 1) * one_bytes], rows, cols)
                        np.testing.assert_array_equal(got, ref)

            # 4. Verify FP8 E4M3 + UE8M0 -> BF16 parity (exact BF16 RNE + tight f32 tolerance)
            for s in range(3):
                for st_base, gguf_name in (
                    (f"mtp.{s}.attn.wq_a", f"blk.{s}.attn_q_a.weight"),
                    (f"mtp.{s}.attn.wq_b", f"blk.{s}.attn_q_b.weight"),
                    (f"mtp.{s}.attn.wkv", f"blk.{s}.attn_kv.weight"),
                    (f"mtp.{s}.attn.wo_a", f"blk.{s}.attn_output_a.weight"),
                    (f"mtp.{s}.attn.wo_b", f"blk.{s}.attn_output_b.weight"),
                    (f"mtp.{s}.ffn.shared_experts.w1", f"blk.{s}.ffn_gate_shexp.weight"),
                    (f"mtp.{s}.ffn.shared_experts.w2", f"blk.{s}.ffn_down_shexp.weight"),
                    (f"mtp.{s}.ffn.shared_experts.w3", f"blk.{s}.ffn_up_shexp.weight"),
                ):
                    gt = reader.tensors[gguf_name]
                    self.assertEqual(gt.elem_type, GGML_TYPE_BF16)
                    _, w_shape, w_raw = src_tensors[f"{st_base}.weight"]
                    _, s_shape, s_raw = src_tensors[f"{st_base}.scale"]
                    self.assertEqual(gt.dims, tuple(reversed(w_shape)))

                    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(w_shape)
                    s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(s_shape)
                    ref_bf16 = dequant_fp8_block32_to_bf16(w_u8, s_u8)
                    got_bf16 = np.frombuffer(reader.tensor_bytes(gguf_name), dtype=np.uint16).reshape(w_shape)
                    np.testing.assert_array_equal(got_bf16, ref_bf16)

                    # Also check against float32 reference within BF16 rounding (<= 0.5% rel error)
                    ref_f32 = E4M3_LUT[w_u8] * np.repeat(np.repeat(E8M0_LUT[s_u8], 32, axis=0), 32, axis=1)
                    got_f32 = bf16_u16_to_f32(got_bf16)
                    np.testing.assert_allclose(got_f32, ref_f32, rtol=4e-3, atol=0.0)

            # 5. Verify direct copies (BF16, F32, I64) are bit-for-bit identical
            self.assertEqual(reader.tensors["selected_prefix_bridge.core_ids"].elem_type, GGML_TYPE_I64)
            self.assertEqual(
                reader.tensor_bytes("selected_prefix_bridge.core_ids"),
                src_tensors["selected_prefix_bridge.core_ids"][2],
            )
            self.assertEqual(reader.tensors["blk.0.attn_sinks.weight"].elem_type, GGML_TYPE_F32)
            self.assertEqual(
                reader.tensor_bytes("blk.0.attn_sinks.weight"),
                src_tensors["mtp.0.attn.attn_sink"][2],
            )
            self.assertEqual(reader.tensors["output_norm.weight"].elem_type, GGML_TYPE_BF16)
            self.assertEqual(
                reader.tensor_bytes("output_norm.weight"),
                src_tensors["mtp.2.norm.weight"][2],
            )
            self.assertEqual(reader.tensors["blk.0.attn_swa_wkv.weight"].elem_type, GGML_TYPE_BF16)
            self.assertEqual(
                reader.tensor_bytes("blk.0.attn_swa_wkv.weight"),
                src_tensors["mtp.0.attn.swa_wkv.weight"][2],
            )


if __name__ == "__main__":
    unittest.main()
