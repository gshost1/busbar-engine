#!/usr/bin/env python3
"""Offline tiny-checkpoint DSpine2-b8 NumPy reference & GGUF parity fixture generator.

Pure Python + NumPy (zero torch dependency). Implements:
  1. `make_tiny_safetensors(...)`: deterministic tiny DeepSeek-V4.1 DSpine2-b8 checkpoint
     in Tencent Safetensors layout (interleaved MXFP4 routed experts, block-32x32 FP8 E4M3
     + UE8M0 dense weights, BF16/F32 norms/biases/spine/tail, I64 core_ids) that converts
     cleanly via `blood/phase3/convert_dspine2.py`.
  2. `DSpine2Reference.from_safetensors(st_dir)` and `.from_gguf(gguf_path)`: exact NumPy
     forward pass matching Tencent's `deepseek_v4_dspine2.py` + `runtime.py`:
       - Multi-layer aux hidden fusion (`[21, 37, 38, 39] -> L40`)
       - Slot-0 MTP fusion + learned slot_embed + context-aware slot init + 4-stream mHC
       - 3-stage parallel B=8 MoE backbone (Shared Target MLA + Hybrid Own-SWA residual +
         L20 Global union_l32_l36 + Causal Block-8 + attn_sink; 128->8E MXFP4 top-3
         sqrtsoftplus MoE + shared FP8 expert + 4-stream Sinkhorn mHC)
       - Pillar 2 Pre-MoE 2-Hop Top-16 Sharp Soft-Token Spine (stages 1 & 2)
       - Pillar 3 7-step autoregressive Single-Vocab E 1-Hop SwiGLU Tail
  3. CLI `--emit-fixture <dir>`: writes `tiny_dspine2.gguf`, `tiny_target_inputs.bin`,
     and `tiny_golden.json` for direct `<2s` validation by `dspine.blood`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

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
    SafetensorsIndex,
    bf16_u16_to_f32,
    convert_checkpoint,
    decode_gguf_mxfp4,
    dequant_fp8_block32_to_bf16,
    f32_to_bf16_u16,
    resolve_mask_token_id,
)

_ALIBI_8_SLOPES = np.array([0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0], dtype=np.float32)
TARGET_BIN_MAGIC = b"DSP2INP1"


# ---------------------------------------------------------------------------
# Low-level numeric primitives (exact match to Tencent runtime.py & Blood)
# ---------------------------------------------------------------------------
def _bf16_round(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 and widen back to float32."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) * _sigmoid(x)).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    return np.where(x32 > 20.0, x32, np.log1p(np.exp(np.clip(x32, -60.0, 20.0)))).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64, axis=axis, keepdims=True)
    # Handle all -inf rows gracefully
    finite_m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(x64 - finite_m)
    s = np.sum(e, axis=axis, keepdims=True)
    out = np.where(s > 0.0, e / np.where(s > 0.0, s, 1.0), 0.0)
    return out.astype(np.float32)


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + float(eps))
    return (x32 * inv * weight.astype(np.float32)).astype(np.float32)


def _build_alibi_slopes(num_heads: int) -> np.ndarray:
    nh = int(num_heads)
    if nh == 8:
        return _ALIBI_8_SLOPES.copy()
    if nh <= 1:
        return np.array([0.5], dtype=np.float32)
    return np.linspace(0.0, 4.0, num=nh, dtype=np.float32)


def _precompute_freqs_cis(rope_dim: int, max_pos: int, base: float) -> np.ndarray:
    """Complex RoPE table `[max_pos, rope_dim // 2]` in complex64."""
    half = rope_dim // 2
    inv_freq = 1.0 / (float(base) ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
    t = np.arange(max_pos, dtype=np.float64)
    angles = np.outer(t, inv_freq)
    return (np.cos(angles) + 1j * np.sin(angles)).astype(np.complex64)


def _apply_rope(x: np.ndarray, freqs: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Apply complex RoPE to trailing `2 * freqs.shape[-1]` channels of `x`.

    `x`: `[N, ..., D]`, `freqs`: `[N, rd // 2]`.
    """
    rd = freqs.shape[-1] * 2
    out = x.astype(np.float32).copy()
    tail = out[..., -rd:]
    xc = tail[..., 0::2] + 1j * tail[..., 1::2]
    f = np.conj(freqs) if inverse else freqs
    while f.ndim < xc.ndim:
        f = np.expand_dims(f, axis=1)
    rot = xc * f
    out[..., -rd::2] = rot.real.astype(np.float32)
    out[..., -rd + 1 :: 2] = rot.imag.astype(np.float32)
    return out


def _float32_to_e4m3fn_f32(vals: np.ndarray) -> np.ndarray:
    """Round float32 values in [-448, 448] to nearest representable E4M3FN value (as float32)."""
    v = np.clip(vals.astype(np.float32), -448.0, 448.0)
    # Use exact sorted finite E4M3FN positive table (127 entries: 0x00..0x7E)
    pos_lut = E4M3_LUT[:127]
    sign = np.sign(v)
    av = np.abs(v)
    idx = np.searchsorted(pos_lut, av)
    idx_hi = np.clip(idx, 0, 126)
    idx_lo = np.clip(idx - 1, 0, 126)
    lo = pos_lut[idx_lo]
    hi = pos_lut[idx_hi]
    dl = av - lo
    dh = hi - av
    # Ties to even index (since pos_lut is monotonic in code 0..126, even code = even LSB)
    pick_hi = (dh < dl) | ((dh == dl) & ((idx_hi & 1) == 0))
    mag = np.where(pick_hi, hi, lo)
    return np.where(v == 0.0, 0.0, sign * mag).astype(np.float32)


def quantize_cache_fp8(values: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Bit-exact NumPy port of `runtime.py:quantize_cache_fp8` (block-32 E4M3FN + ceil UE8M0)."""
    orig_shape = values.shape
    channels = orig_shape[-1]
    pad = (-channels) % block_size
    src = values.astype(np.float32)
    if pad:
        pad_width = [(0, 0)] * (src.ndim - 1) + [(0, pad)]
        src = np.pad(src, pad_width, mode="constant")
    grouped = src.reshape(*orig_shape[:-1], -1, block_size)
    maximum = np.max(np.abs(grouped), axis=-1, keepdims=True)
    val = np.maximum(maximum, np.float32(1e-4)) * np.float32(1.0 / 448.0)
    bits = val.astype(np.float32).view(np.uint32)
    exponent = (bits >> np.uint32(23)) & np.uint32(255)
    increment = ((bits & np.uint32((1 << 23) - 1)) != 0).astype(np.uint32)
    scale = ((exponent + increment) << np.uint32(23)).view(np.float32)
    rounded = _float32_to_e4m3fn_f32(grouped / scale)
    out = (rounded * scale).reshape(*orig_shape[:-1], -1)
    return out[..., :channels].astype(np.float32)


def union_l32_l36_indices(l36: np.ndarray, l32: np.ndarray, target_k: int) -> np.ndarray:
    """Order-preserving union of L36 slots followed by novel L32 slots up to `target_k`.

    Matches `sglang_dspine/deepseek_v4/runtime.py:853-882` & `kernels.py:4170-4200`.
    """
    l36_i = np.asarray(l36, dtype=np.int32)
    l32_i = np.asarray(l32, dtype=np.int32)
    squeeze = l36_i.ndim == 1
    if squeeze:
        l36_i = l36_i[None, :]
        l32_i = l32_i[None, :]
    n_rows, base_k = l36_i.shape
    out_k = int(target_k)
    if out_k <= base_k:
        res = l36_i[:, :out_k].copy()
        return res[0] if squeeze else res
    extra_k = out_k - base_k
    out = np.full((n_rows, out_k), -1, dtype=np.int32)
    out[:, :base_k] = l36_i
    for r in range(n_rows):
        seen = set(int(v) for v in l36_i[r] if v >= 0)
        dst = base_k
        for v in l32_i[r]:
            iv = int(v)
            if iv >= 0 and iv not in seen:
                out[r, dst] = iv
                dst += 1
                if dst >= out_k:
                    break
    return out[0] if squeeze else out


# ---------------------------------------------------------------------------
# Configuration & TargetView dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DSpine2Config:
    hidden_size: int = 64
    ff_size: int = 32
    num_stages: int = 3
    n_experts: int = 8
    top_k: int = 3
    n_heads: int = 4
    head_dim: int = 16
    qk_rope_head_dim: int = 8
    q_lora_rank: int = 32
    o_lora_rank: int = 16
    o_groups: int = 2
    block_size: int = 8
    vocab_size: int = 128
    core_vocab: int = 32
    qsp_top_m: int = 16
    qsp_translator_rank: int = 16
    qsp_spine_dim: int = 32
    qsp_spine_heads: int = 8
    qsp_hop_stages: Tuple[int, ...] = (1, 2)
    aux_fusion_rank: int = 32
    ctx_slot_rank: int = 16
    tail_intermediate_size: int = 64
    refine_k: int = 16
    sliding_window: int = 16
    sparse_topk: int = 24
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    rms_norm_eps: float = 1e-20
    bridge_rms_norm_eps: float = 1e-6
    rope_freq_base: float = 160000.0
    swiglu_limit: float = 10.0
    routed_scaling_factor: float = 1.5
    hybrid_swa: str = "residual"
    protect_slot0: bool = True
    tail_protect_slot0: bool = True
    causal_block: bool = True
    mask_token_id: int = 123
    target_layer_ids: Tuple[int, ...] = (21, 37, 38, 39)
    window_kv_layers: Tuple[int, ...] = (37, 38, 39)
    global_kv_layer: int = 20

    @classmethod
    def from_hf_config(cls, cfg: dict) -> DSpine2Config:
        tc = cfg.get("text_config", cfg)
        dc = tc.get("dspine2_config", cfg.get("dspine2_config", {}))
        vocab = int(tc["vocab_size"])
        return cls(
            hidden_size=int(tc["hidden_size"]),
            ff_size=int(tc["moe_intermediate_size"]),
            num_stages=int(dc.get("num_stages", tc.get("num_nextn_predict_layers", 3))),
            n_experts=int(tc.get("dspark_n_routed_experts", tc.get("n_routed_experts", 8))),
            top_k=int(tc.get("dspark_num_experts_per_tok", tc.get("num_experts_per_tok", 3))),
            n_heads=int(tc["num_attention_heads"]),
            head_dim=int(tc["head_dim"]),
            qk_rope_head_dim=int(tc["qk_rope_head_dim"]),
            q_lora_rank=int(tc["q_lora_rank"]),
            o_lora_rank=int(tc["o_lora_rank"]),
            o_groups=int(tc["o_groups"]),
            block_size=int(dc.get("block_size", 8)),
            vocab_size=vocab,
            core_vocab=int(dc.get("qsp_core_k", 32)),
            qsp_top_m=int(dc.get("qsp_top_m", 16)),
            qsp_translator_rank=int(dc.get("qsp_translator_rank", 16)),
            qsp_spine_dim=int(dc.get("qsp_spine_dim", 32)),
            qsp_spine_heads=int(dc.get("qsp_spine_heads", 8)),
            qsp_hop_stages=tuple(int(x) for x in dc.get("qsp_hop_stages", [1, 2])),
            aux_fusion_rank=int(dc.get("aux_fusion_rank", 32)),
            ctx_slot_rank=int(dc.get("ctx_slot_rank", 16)),
            tail_intermediate_size=int(dc.get("tail_intermediate_size", tc["hidden_size"])),
            refine_k=int(dc.get("pass1_topk_cand", 16)),
            sliding_window=int(dc.get("sliding_window", tc.get("sliding_window", 16))),
            sparse_topk=int(dc.get("sparse_topk", 24)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            bridge_rms_norm_eps=float(dc.get("bridge_rms_norm_eps", 1e-6)),
            rope_freq_base=float(tc.get("compress_rope_theta", tc.get("rope_theta", 160000.0))),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.5)),
            hybrid_swa=str(dc.get("hybrid_swa", "residual")).lower(),
            protect_slot0=bool(dc.get("protect_slot0", True)),
            tail_protect_slot0=bool(dc.get("tail_protect_slot0", True)),
            causal_block=str(dc.get("block_attention_mode", "causal")).lower() == "causal",
            mask_token_id=resolve_mask_token_id(cfg),
            target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", [21, 37, 38, 39])),
            window_kv_layers=tuple(int(x) for x in dc.get("window_kv_layers", [37, 38, 39])),
            global_kv_layer=int(dc.get("global_kv_layer", 20)),
        )

    @classmethod
    def from_gguf_kvs(cls, kvs: Dict[str, object]) -> DSpine2Config:
        vocab = int(kvs["dspine2.vocab_size"])  # type: ignore[arg-type]
        if "dspine2.mask_token_id" not in kvs:
            raise ValueError("GGUF without dspine2.mask_token_id: convert the checkpoint again")
        mask = int(kvs["dspine2.mask_token_id"])  # type: ignore[arg-type]
        if not 0 <= mask < vocab:
            raise ValueError(f"dspine2.mask_token_id={mask} is outside of the vocabulary of {vocab}")
        return cls(
            hidden_size=int(kvs["dspine2.embedding_length"]),  # type: ignore[arg-type]
            ff_size=int(kvs["dspine2.feed_forward_length"]),  # type: ignore[arg-type]
            num_stages=int(kvs["dspine2.block_count"]),  # type: ignore[arg-type]
            n_experts=int(kvs["dspine2.expert_count"]),  # type: ignore[arg-type]
            top_k=int(kvs["dspine2.expert_used_count"]),  # type: ignore[arg-type]
            n_heads=int(kvs["dspine2.attention.head_count"]),  # type: ignore[arg-type]
            head_dim=int(kvs["dspine2.attention.key_length"]),  # type: ignore[arg-type]
            qk_rope_head_dim=int(kvs["dspine2.rope.dimension_count"]),  # type: ignore[arg-type]
            q_lora_rank=int(kvs["dspine2.attention.q_lora_rank"]),  # type: ignore[arg-type]
            o_lora_rank=int(kvs["dspine2.attention.output_lora_rank"]),  # type: ignore[arg-type]
            o_groups=int(kvs["dspine2.attention.output_group_count"]),  # type: ignore[arg-type]
            block_size=int(kvs.get("dspine2.block_size", 8)),  # type: ignore[arg-type]
            vocab_size=vocab,
            core_vocab=int(kvs.get("dspine2.qsp_core_k", 32)),  # type: ignore[arg-type]
            qsp_top_m=int(kvs.get("dspine2.qsp_top_m", 16)),  # type: ignore[arg-type]
            qsp_translator_rank=int(kvs.get("dspine2.qsp_translator_rank", 16)),  # type: ignore[arg-type]
            qsp_spine_dim=int(kvs.get("dspine2.qsp_spine_dim", 32)),  # type: ignore[arg-type]
            qsp_spine_heads=int(kvs.get("dspine2.qsp_spine_heads", 8)),  # type: ignore[arg-type]
            qsp_hop_stages=tuple(int(x) for x in kvs.get("dspine2.qsp_hop_stages", [1, 2])),  # type: ignore[union-attr]
            aux_fusion_rank=int(kvs.get("dspine2.aux_fusion_rank", 32)),  # type: ignore[arg-type]
            ctx_slot_rank=int(kvs.get("dspine2.ctx_slot_rank", 16)),  # type: ignore[arg-type]
            tail_intermediate_size=int(kvs.get("dspine2.tail_intermediate_size", kvs["dspine2.embedding_length"])),  # type: ignore[arg-type]
            refine_k=int(kvs.get("dspine2.pass1_topk_cand", 16)),  # type: ignore[arg-type]
            sliding_window=int(kvs.get("dspine2.attention.sliding_window", 16)),  # type: ignore[arg-type]
            sparse_topk=int(kvs.get("dspine2.sparse_topk", 24)),  # type: ignore[arg-type]
            hc_mult=int(kvs.get("dspine2.hyper_connection.count", 4)),  # type: ignore[arg-type]
            hc_sinkhorn_iters=int(kvs.get("dspine2.hyper_connection.sinkhorn_iterations", 20)),  # type: ignore[arg-type]
            hc_eps=float(kvs.get("dspine2.hyper_connection.epsilon", 1e-6)),  # type: ignore[arg-type]
            rms_norm_eps=float(kvs.get("dspine2.attention.layer_norm_rms_epsilon", 1e-20)),  # type: ignore[arg-type]
            bridge_rms_norm_eps=1e-6,
            rope_freq_base=float(kvs.get("dspine2.rope.freq_base", 160000.0)),  # type: ignore[arg-type]
            swiglu_limit=float(kvs.get("dspine2.swiglu_limit", 10.0)),  # type: ignore[arg-type]
            routed_scaling_factor=float(kvs.get("dspine2.expert_weights_scale", 1.5)),  # type: ignore[arg-type]
            hybrid_swa=str(kvs.get("dspine2.hybrid_swa", "residual")).lower(),
            protect_slot0=bool(kvs.get("dspine2.protect_slot0", True)),
            tail_protect_slot0=bool(kvs.get("dspine2.tail_protect_slot0", True)),
            causal_block=str(kvs.get("dspine2.block_attention_mode", "causal")).lower() == "causal",
            mask_token_id=mask,
            target_layer_ids=tuple(int(x) for x in kvs.get("dspine2.target_layers", [21, 37, 38, 39])),  # type: ignore[union-attr]
            window_kv_layers=tuple(int(x) for x in kvs.get("dspine2.window_kv_layers", [37, 38, 39])),  # type: ignore[union-attr]
            global_kv_layer=int(kvs.get("dspine2.global_kv_layer", 20)),  # type: ignore[arg-type]
        )


@dataclass
class TargetView:
    """Target-model inputs supplied to DSpine2 for one draft step (bs=1)."""

    anchor_token_id: int
    anchor_pos: int
    hidden_l40: np.ndarray          # [H] float32 (post-target-output-norm)
    aux_hiddens: np.ndarray         # [4, H] float32 (pre-layer 4-stream means at [21, 37, 38, 39])
    win_kv: np.ndarray              # [stages, win_len, head_dim] float32 (target L37..L39 SWA KV)
    win_visible: np.ndarray         # [win_len] bool
    glob_kv: np.ndarray             # [glob_len, head_dim] float32 (target L20 Global KV)
    glob_visible: np.ndarray        # [glob_len] bool
    embed_tokens: np.ndarray        # [vocab, H] float32 (shared target E)
    lm_head: np.ndarray             # [vocab, H] float32 (shared target W_lm)
    swa_prev_hiddens: Optional[np.ndarray] = None    # [win_len, H] float32 (fused target hiddens for hybrid SWA residual)
    swa_prev_positions: Optional[np.ndarray] = None  # [win_len] int32


@dataclass
class DSpine2Output:
    draft_token_ids: np.ndarray     # [B] int64
    tail_scores: np.ndarray         # [B, refine_k] float32
    tail_cand_ids: np.ndarray       # [B, refine_k] int64
    pass1_logits: np.ndarray        # [B, vocab] float32
    confidence: np.ndarray          # [B] float32 (max softmax prob over tail candidates)
    fused_anchor_hidden: np.ndarray # [H] float32
    stage_hiddens: List[np.ndarray] # list of [B, H] float32 (collapsed hidden after each stage)
    h_base: np.ndarray              # [B, H] float32 (post output_norm)


# ---------------------------------------------------------------------------
# Synthetic Safetensors checkpoint generator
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


def make_tiny_safetensors(
    out_dir: str | Path,
    seed: int = 42,
    *,
    hidden: int = 64,
    ff: int = 32,
    stages: int = 3,
    n_experts: int = 8,
    top_k: int = 3,
    n_heads: int = 4,
    head_dim: int = 16,
    block_size: int = 8,
    vocab: int = 128,
    core_vocab: int = 32,
    refine_k: int = 16,
    mask_token_id: Optional[int] = None,
) -> DSpine2Config:
    """Generate a deterministic tiny DSpine2-b8 Safetensors checkpoint compatible with `convert_dspine2.py`.

    The mask token is vocab - 5 by default: as in the real checkpoint, not the last one.
    """
    mask = vocab - 5 if mask_token_id is None else mask_token_id
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    q_rank = 32
    o_groups = 2
    o_rank = 16
    o_wide = o_groups * o_rank
    rope_dim = head_dim // 2
    hc_mult = 4
    hc_rows = 24
    aux_rank = 32
    ctx_rank = 16
    spine_dim = 32
    spine_heads = 8
    translator_rank = 16
    top_m = min(16, core_vocab)
    sliding_window = 16
    sparse_topk = 24

    config = {
        "architectures": ["DeepseekV4DSpine2DraftModel"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "moe_intermediate_size": ff,
            "num_hidden_layers": 40,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_rank,
            "o_lora_rank": o_rank,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "compress_rope_theta": 160000,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": sliding_window,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "mask_token_id": mask,
            "dspark_n_routed_experts": n_experts,
            "dspark_num_experts_per_tok": top_k,
            "dspine2_config": {
                "arch": "deepseek_v4_dspine2",
                "num_stages": stages,
                "block_size": block_size,
                "gamma": block_size,
                "verify_num_draft_tokens": block_size + 1,
                "sample_from_anchor": True,
                "target_layer_ids": [21, 37, 38, 39],
                "window_kv_layers": [37, 38, 39],
                "global_kv_layer": 20,
                "multi_index": "union_l32_l36",
                "sliding_window": sliding_window,
                "sparse_topk": sparse_topk,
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
                "qsp_core_k": core_vocab,
                "qsp_top_m": top_m,
                "qsp_translator_rank": translator_rank,
                "qsp_spine_dim": spine_dim,
                "qsp_spine_heads": spine_heads,
                "protect_slot0": True,
                "tail_intermediate_size": hidden,
                "tail_protect_slot0": True,
                "pass1_topk_cand": refine_k,
                "fp8_expert_stages": [],
            },
        },
    }

    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}

    def add_bf16(name: str, shape: Tuple[int, ...], scale: float = 0.2, bias: float = 0.0) -> None:
        arr = f32_to_bf16_u16((rng.standard_normal(shape) * scale + bias).astype(np.float32))
        tensors[name] = ("BF16", shape, arr.tobytes())

    def add_f32(name: str, shape: Tuple[int, ...], scale: float = 0.2, bias: float = 0.0) -> None:
        arr = (rng.standard_normal(shape) * scale + bias).astype(np.float32)
        tensors[name] = ("F32", shape, arr.tobytes())

    def add_fp8(prefix: str, rows: int, cols: int) -> None:
        # Exclude E4M3FN NaNs (0x7F, 0xFF) and keep small well-conditioned scales (2^-7..2^-4)
        codes = rng.integers(0, 255, size=(rows, cols), dtype=np.uint8)
        codes = np.where((codes & 0x7F) == 0x7F, np.uint8(0x7E), codes)
        sr = (rows + 31) // 32
        sc = (cols + 31) // 32
        scales = rng.integers(119, 123, size=(sr, sc), dtype=np.uint8)
        tensors[f"{prefix}.weight"] = ("F8_E4M3", (rows, cols), codes.tobytes())
        tensors[f"{prefix}.scale"] = ("F8_E8M0", (sr, sc), scales.tobytes())

    def add_mxfp4(prefix: str, rows: int, cols: int) -> None:
        assert cols % 32 == 0
        w = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        s = rng.integers(120, 124, size=(rows, cols // 32), dtype=np.uint8)
        tensors[f"{prefix}.weight"] = ("I8", (rows, cols // 2), w.tobytes())
        tensors[f"{prefix}.scale"] = ("F8_E8M0", (rows, cols // 32), s.tobytes())

    # aux_hidden_fusion.*
    for i in range(4):
        add_bf16(f"aux_hidden_fusion.aux_norms.{i}.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("aux_hidden_fusion.down.weight", (aux_rank, 4 * hidden), scale=0.15)
    add_bf16("aux_hidden_fusion.gate.bias", (aux_rank,), scale=0.1)
    add_bf16("aux_hidden_fusion.gate.weight", (aux_rank, hidden), scale=0.15)
    add_bf16("aux_hidden_fusion.l40_norm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("aux_hidden_fusion.up.weight", (hidden, aux_rank), scale=0.15)

    # mtp.0 entry modules
    add_bf16("mtp.0.mtp_fusion.eh_proj.weight", (hidden, 2 * hidden), scale=0.15)
    add_bf16("mtp.0.mtp_fusion.enorm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("mtp.0.mtp_fusion.gate", (hidden,), scale=0.15)
    add_bf16("mtp.0.mtp_fusion.hnorm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("mtp.0.slot_conv.slot_embed", (hidden, block_size - 1), scale=0.15)
    add_bf16("mtp.0.ctx_slot_init.down.weight", ((block_size - 1) * ctx_rank, 2 * hidden), scale=0.15)
    add_bf16("mtp.0.ctx_slot_init.enorm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("mtp.0.ctx_slot_init.hnorm.weight", (hidden,), scale=0.1, bias=1.0)
    for i in range(block_size - 1):
        add_bf16(f"mtp.0.ctx_slot_init.up.{i}.weight", (hidden, ctx_rank), scale=0.15)

    # Per-stage tensors
    for s in range(stages):
        add_f32(f"mtp.{s}.attn.attn_sink", (n_heads,), scale=0.2)
        add_bf16(f"mtp.{s}.attn.kv_norm.weight", (head_dim,), scale=0.1, bias=1.0)
        add_bf16(f"mtp.{s}.attn.q_norm.weight", (q_rank,), scale=0.1, bias=1.0)
        add_bf16(f"mtp.{s}.attn.swa_gate", (head_dim,), scale=0.15)
        add_bf16(f"mtp.{s}.attn.swa_in_norm.weight", (hidden,), scale=0.1, bias=1.0)
        add_bf16(f"mtp.{s}.attn.swa_kv_norm.weight", (head_dim,), scale=0.1, bias=1.0)
        add_bf16(f"mtp.{s}.attn.swa_wkv.weight", (head_dim, hidden), scale=0.15)

        add_fp8(f"mtp.{s}.attn.wkv", head_dim, hidden)
        add_fp8(f"mtp.{s}.attn.wq_a", q_rank, hidden)
        add_fp8(f"mtp.{s}.attn.wq_b", n_heads * head_dim, q_rank)
        add_fp8(f"mtp.{s}.attn.wo_a", o_wide, (n_heads * head_dim) // o_groups)
        add_fp8(f"mtp.{s}.attn.wo_b", hidden, o_wide)

        add_bf16(f"mtp.{s}.attn_norm.weight", (hidden,), scale=0.1, bias=1.0)
        add_f32(f"mtp.{s}.ffn.gate.bias", (n_experts,), scale=0.1)
        add_bf16(f"mtp.{s}.ffn.gate.weight", (n_experts, hidden), scale=0.2)

        add_fp8(f"mtp.{s}.ffn.shared_experts.w1", ff, hidden)
        add_fp8(f"mtp.{s}.ffn.shared_experts.w2", hidden, ff)
        add_fp8(f"mtp.{s}.ffn.shared_experts.w3", ff, hidden)

        for e in range(n_experts):
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w1", ff, hidden)
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w2", hidden, ff)
            add_mxfp4(f"mtp.{s}.ffn.experts.{e}.w3", ff, hidden)

        add_bf16(f"mtp.{s}.ffn_norm.weight", (hidden,), scale=0.1, bias=1.0)
        add_f32(f"mtp.{s}.hc_attn_base", (hc_rows,), scale=0.15)
        add_f32(f"mtp.{s}.hc_attn_fn", (hc_rows, hc_mult * hidden), scale=0.1)
        add_f32(f"mtp.{s}.hc_attn_scale", (3,), scale=0.05, bias=0.15)
        add_f32(f"mtp.{s}.hc_ffn_base", (hc_rows,), scale=0.15)
        add_f32(f"mtp.{s}.hc_ffn_fn", (hc_rows, hc_mult * hidden), scale=0.1)
        add_f32(f"mtp.{s}.hc_ffn_scale", (3,), scale=0.05, bias=0.15)

    add_bf16(f"mtp.{stages - 1}.norm.weight", (hidden,), scale=0.1, bias=1.0)

    # selected_prefix_bridge.* (Spine + Tail)
    core_ids = rng.choice(vocab, size=core_vocab, replace=False).astype(np.int64)
    tensors["selected_prefix_bridge.core_ids"] = ("I64", (core_vocab,), core_ids.tobytes())
    add_f32("selected_prefix_bridge.fp32_controls.raw_inv_temp", (2,), scale=0.2, bias=-1.0)
    add_f32("selected_prefix_bridge.fp32_controls.read_res_scales", (2,), scale=0.05, bias=0.25)
    add_f32("selected_prefix_bridge.fp32_controls.rec_gate_biases", (1, spine_dim), scale=0.2)
    add_f32("selected_prefix_bridge.fp32_controls.tail_scales", (3,), scale=0.05, bias=0.15)
    add_f32("selected_prefix_bridge.fp32_controls.write_scales", (2,), scale=0.05, bias=0.12)
    for h in range(2):
        add_bf16(f"selected_prefix_bridge.emb_norms.{h}.weight", (hidden,), scale=0.1, bias=1.0)
        add_bf16(f"selected_prefix_bridge.read_down.{h}.weight", (translator_rank, hidden), scale=0.15)
        add_bf16(f"selected_prefix_bridge.read_gate.{h}.weight", (translator_rank, hidden), scale=0.15)
        add_bf16(f"selected_prefix_bridge.read_norms.{h}.weight", (hidden,), scale=0.1, bias=1.0)
        add_bf16(f"selected_prefix_bridge.read_up.{h}.weight", (hidden, translator_rank), scale=0.15)
        add_bf16(f"selected_prefix_bridge.state_norms.{h}.weight", (hidden,), scale=0.1, bias=1.0)
        add_bf16(f"selected_prefix_bridge.write_projs.{h}.weight", (hidden, spine_dim), scale=0.15)
    add_bf16("selected_prefix_bridge.spine_pfx_k.weight", (spine_dim, hidden), scale=0.15)
    add_bf16("selected_prefix_bridge.spine_pfx_q.weight", (spine_dim, hidden), scale=0.15)
    add_bf16("selected_prefix_bridge.spine_pfx_v.weight", (spine_dim, hidden), scale=0.15)
    add_bf16("selected_prefix_bridge.tail_down_proj.weight", (hidden, hidden), scale=0.15)
    add_bf16("selected_prefix_bridge.tail_embed_norm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("selected_prefix_bridge.tail_gate_proj.weight", (hidden, 2 * hidden), scale=0.15)
    add_bf16("selected_prefix_bridge.tail_h_norm.weight", (hidden,), scale=0.1, bias=1.0)
    add_bf16("selected_prefix_bridge.tail_up_proj.weight", (hidden, 2 * hidden), scale=0.15)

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
        json.dump(
            {"metadata": {"total_size": sum(len(v[2]) for v in tensors.values())}, "weight_map": weight_map},
            f,
            indent=2,
        )

    return DSpine2Config.from_hf_config(config)


def make_tiny_target_view(cfg: DSpine2Config, seed: int = 101) -> TargetView:
    """Create deterministic synthetic target KV/aux/hidden_l40/E/W_lm inputs."""
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    win_len = cfg.sliding_window
    glob_len = cfg.sparse_topk
    anchor_pos = 12
    anchor_token_id = 7

    hidden_l40 = _bf16_round((rng.standard_normal(h) * 0.4).astype(np.float32))
    aux_hiddens = _bf16_round((rng.standard_normal((4, h)) * 0.4).astype(np.float32))
    win_kv = _bf16_round((rng.standard_normal((cfg.num_stages, win_len, cfg.head_dim)) * 0.3).astype(np.float32))
    win_visible = np.zeros(win_len, dtype=bool)
    win_visible[max(0, win_len - anchor_pos) :] = True
    glob_kv = _bf16_round((rng.standard_normal((glob_len, cfg.head_dim)) * 0.3).astype(np.float32))
    glob_visible = np.ones(glob_len, dtype=bool)
    glob_visible[-4:] = False  # exercise masked-out global slots
    embed_tokens = _bf16_round((rng.standard_normal((cfg.vocab_size, h)) * 0.35).astype(np.float32))
    lm_head = _bf16_round((rng.standard_normal((cfg.vocab_size, h)) * 0.35).astype(np.float32))
    swa_prev_hiddens = _bf16_round((rng.standard_normal((win_len, h)) * 0.35).astype(np.float32))
    swa_prev_positions = np.maximum(0, anchor_pos - win_len + np.arange(win_len, dtype=np.int32))

    return TargetView(
        anchor_token_id=anchor_token_id,
        anchor_pos=anchor_pos,
        hidden_l40=hidden_l40,
        aux_hiddens=aux_hiddens,
        win_kv=win_kv,
        win_visible=win_visible,
        glob_kv=glob_kv,
        glob_visible=glob_visible,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        swa_prev_hiddens=swa_prev_hiddens,
        swa_prev_positions=swa_prev_positions,
    )


# ---------------------------------------------------------------------------
# Compact binary serialization for `tiny_target_inputs.bin` (for dspine.blood)
# ---------------------------------------------------------------------------
def write_target_inputs_bin(path: str | Path, tv: TargetView) -> None:
    """Serialize `TargetView` in a simple little-endian binary format for `dspine.blood`."""
    stages, win_len, head_dim = tv.win_kv.shape
    glob_len = tv.glob_kv.shape[0]
    vocab, hidden = tv.embed_tokens.shape
    has_swa_prev = 1 if (tv.swa_prev_hiddens is not None and tv.swa_prev_positions is not None) else 0

    with open(path, "wb") as f:
        f.write(TARGET_BIN_MAGIC)
        f.write(
            struct.pack(
                "<9I",
                int(tv.anchor_token_id),
                int(tv.anchor_pos),
                int(hidden),
                int(stages),
                int(win_len),
                int(glob_len),
                int(head_dim),
                int(vocab),
                int(has_swa_prev),
            )
        )
        f.write(np.ascontiguousarray(tv.hidden_l40, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(tv.aux_hiddens, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(tv.win_kv, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(tv.win_visible, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(tv.glob_kv, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(tv.glob_visible, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(tv.embed_tokens, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(tv.lm_head, dtype="<f4").tobytes())
        if has_swa_prev:
            assert tv.swa_prev_hiddens is not None and tv.swa_prev_positions is not None
            f.write(np.ascontiguousarray(tv.swa_prev_hiddens, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(tv.swa_prev_positions, dtype="<i4").tobytes())


def read_target_inputs_bin(path: str | Path) -> TargetView:
    raw = Path(path).read_bytes()
    if raw[:8] != TARGET_BIN_MAGIC:
        raise ValueError(f"Bad target inputs magic: {raw[:8]!r}")
    pos = 8
    (
        anchor_token_id,
        anchor_pos,
        hidden,
        stages,
        win_len,
        glob_len,
        head_dim,
        vocab,
        has_swa_prev,
    ) = struct.unpack_from("<9I", raw, pos)
    pos += 36

    def take_f32(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        n = math.prod(shape) * 4
        arr = np.frombuffer(raw[pos : pos + n], dtype="<f4").reshape(shape).copy()
        pos += n
        return arr

    def take_u8_bool(n: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(raw[pos : pos + n], dtype=np.uint8).astype(bool).copy()
        pos += n
        return arr

    hidden_l40 = take_f32((hidden,))
    aux_hiddens = take_f32((4, hidden))
    win_kv = take_f32((stages, win_len, head_dim))
    win_visible = take_u8_bool(win_len)
    glob_kv = take_f32((glob_len, head_dim))
    glob_visible = take_u8_bool(glob_len)
    embed_tokens = take_f32((vocab, hidden))
    lm_head = take_f32((vocab, hidden))
    swa_prev_hiddens = None
    swa_prev_positions = None
    if has_swa_prev:
        swa_prev_hiddens = take_f32((win_len, hidden))
        n = win_len * 4
        swa_prev_positions = np.frombuffer(raw[pos : pos + n], dtype="<i4").copy()
        pos += n
    if pos != len(raw):
        raise ValueError(f"Trailing bytes in target inputs bin: {pos} != {len(raw)}")
    return TargetView(
        anchor_token_id=anchor_token_id,
        anchor_pos=anchor_pos,
        hidden_l40=hidden_l40,
        aux_hiddens=aux_hiddens,
        win_kv=win_kv,
        win_visible=win_visible,
        glob_kv=glob_kv,
        glob_visible=glob_visible,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        swa_prev_hiddens=swa_prev_hiddens,
        swa_prev_positions=swa_prev_positions,
    )


# ---------------------------------------------------------------------------
# Lightweight GGUF v3 reader (pure Python + NumPy)
# ---------------------------------------------------------------------------
def _read_gguf(path: Path) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    raw = path.read_bytes()
    pos = 0

    def read(n: int) -> bytes:
        nonlocal pos
        out = raw[pos : pos + n]
        pos += n
        return out

    def read_str() -> str:
        n = struct.unpack("<Q", read(8))[0]
        return read(n).decode("utf-8")

    def read_val(vt: int) -> object:
        if vt == GGUF_VAL_UINT8:
            return struct.unpack("<B", read(1))[0]
        if vt == GGUF_VAL_INT8:
            return struct.unpack("<b", read(1))[0]
        if vt == GGUF_VAL_UINT16:
            return struct.unpack("<H", read(2))[0]
        if vt == GGUF_VAL_INT16:
            return struct.unpack("<h", read(2))[0]
        if vt == GGUF_VAL_UINT32:
            return struct.unpack("<I", read(4))[0]
        if vt == GGUF_VAL_INT32:
            return struct.unpack("<i", read(4))[0]
        if vt == GGUF_VAL_FLOAT32:
            return struct.unpack("<f", read(4))[0]
        if vt == GGUF_VAL_BOOL:
            return bool(struct.unpack("<B", read(1))[0])
        if vt == GGUF_VAL_STRING:
            return read_str()
        if vt == GGUF_VAL_UINT64:
            return struct.unpack("<Q", read(8))[0]
        if vt == GGUF_VAL_INT64:
            return struct.unpack("<q", read(8))[0]
        if vt == GGUF_VAL_FLOAT64:
            return struct.unpack("<d", read(8))[0]
        if vt == GGUF_VAL_ARRAY:
            et = struct.unpack("<I", read(4))[0]
            cnt = struct.unpack("<Q", read(8))[0]
            return [read_val(et) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF val_type {vt}")

    if read(4) != GGUF_MAGIC:
        raise ValueError("Invalid GGUF magic")
    ver = struct.unpack("<I", read(4))[0]
    if ver != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version {ver}")
    n_tensors = struct.unpack("<Q", read(8))[0]
    n_kvs = struct.unpack("<Q", read(8))[0]

    kvs: Dict[str, object] = {}
    for _ in range(n_kvs):
        k = read_str()
        vt = struct.unpack("<I", read(4))[0]
        kvs[k] = read_val(vt)

    align = int(kvs.get("general.alignment", GGUF_ALIGNMENT))  # type: ignore[arg-type]
    tinfo: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name = read_str()
        ndims = struct.unpack("<I", read(4))[0]
        dims = tuple(struct.unpack("<Q", read(8))[0] for _ in range(ndims))
        etype = struct.unpack("<I", read(4))[0]
        off = struct.unpack("<Q", read(8))[0]
        tinfo.append((name, dims, etype, off))

    data_start = (pos + align - 1) // align * align
    tensors: Dict[str, np.ndarray] = {}
    for name, dims, etype, off in tinfo:
        # GGUF dims are innermost-first; reverse to NumPy/PyTorch row-major order.
        shape = tuple(reversed(dims))
        n_elems = math.prod(shape)
        s0 = data_start + off
        if etype == GGML_TYPE_F32:
            arr = np.frombuffer(raw[s0 : s0 + n_elems * 4], dtype="<f4").reshape(shape).copy()
        elif etype == GGML_TYPE_BF16:
            u16 = np.frombuffer(raw[s0 : s0 + n_elems * 2], dtype="<u2").reshape(shape)
            arr = bf16_u16_to_f32(u16)
        elif etype == GGML_TYPE_I64:
            arr = np.frombuffer(raw[s0 : s0 + n_elems * 8], dtype="<i8").reshape(shape).copy()
        elif etype == GGML_TYPE_MXFP4:
            # 3D stacked experts: shape = (n_experts, rows, cols)
            if len(shape) == 3:
                n_exp, rows, cols = shape
                one_bytes = rows * (cols // 32) * 17
                arr = np.empty((n_exp, rows, cols), dtype=np.float32)
                for e in range(n_exp):
                    arr[e] = decode_gguf_mxfp4(raw[s0 + e * one_bytes : s0 + (e + 1) * one_bytes], rows, cols)
            elif len(shape) == 2:
                rows, cols = shape
                nbytes = rows * (cols // 32) * 17
                arr = decode_gguf_mxfp4(raw[s0 : s0 + nbytes], rows, cols)
            else:
                raise ValueError(f"Unsupported MXFP4 ndims for {name}: {shape}")
        else:
            raise ValueError(f"Unsupported GGML type {etype} for {name}")
        tensors[name] = arr
    return kvs, tensors


def _decode_st_mxfp4_interleaved(w_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
    rows, half_cols = w_u8.shape
    blocks = half_cols // 16
    wb = w_u8.reshape(rows, blocks, 16)
    sc = E8M0_LUT[s_u8][:, :, None]
    out = np.empty((rows, blocks, 32), dtype=np.float32)
    out[:, :, 0::2] = E2M1_LUT[wb & np.uint8(0x0F)]
    out[:, :, 1::2] = E2M1_LUT[(wb >> np.uint8(4)) & np.uint8(0x0F)]
    return (out * sc).reshape(rows, blocks * 32)


# ---------------------------------------------------------------------------
# DSpine2 NumPy Reference Model
# ---------------------------------------------------------------------------
class DSpine2Reference:
    """Exact NumPy reference implementation of DeepSeek-V4.1 DSpine2-b8."""

    def __init__(self, cfg: DSpine2Config, weights: Dict[str, np.ndarray]) -> None:
        self.cfg = cfg
        self.w = weights
        self.alibi_slopes = _build_alibi_slopes(cfg.qsp_spine_heads)

    @classmethod
    def from_gguf(cls, gguf_path: str | Path) -> DSpine2Reference:
        kvs, tensors = _read_gguf(Path(gguf_path))
        cfg = DSpine2Config.from_gguf_kvs(kvs)
        return cls(cfg, tensors)

    @classmethod
    def from_safetensors(cls, st_dir: str | Path) -> DSpine2Reference:
        root = Path(st_dir)
        cfg_dict = json.loads((root / "config.json").read_text(encoding="utf-8"))
        cfg = DSpine2Config.from_hf_config(cfg_dict)
        idx = SafetensorsIndex(root)

        from blood.phase3.convert_dspine2 import map_tensor_name

        weights: Dict[str, np.ndarray] = {}
        expert_buf: Dict[Tuple[int, str], Dict[int, np.ndarray]] = {}

        for name, entry in sorted(idx.entries.items()):
            # Expert tensors -> decode interleaved MXFP4 and stack into blk.{s}.ffn_{gate,down,up}_exps.weight
            if ".ffn.experts." in name:
                if name.endswith(".scale"):
                    continue
                parts = name.split(".")
                stage = int(parts[1])
                eid = int(parts[4])
                proj = parts[5]  # w1/w2/w3
                s_name = name[:-7] + ".scale"
                w_u8 = np.frombuffer(idx.read_bytes(name), dtype=np.uint8).reshape(entry.shape)
                s_u8 = np.frombuffer(idx.read_bytes(s_name), dtype=np.uint8).reshape(idx.entries[s_name].shape)
                expert_buf.setdefault((stage, proj), {})[eid] = _decode_st_mxfp4_interleaved(w_u8, s_u8)
                continue

            if entry.dtype == "F8_E8M0" and name.endswith(".scale"):
                continue

            gname = map_tensor_name(name, cfg.num_stages)
            if entry.dtype == "F8_E4M3":
                s_name = name[:-7] + ".scale"
                w_u8 = np.frombuffer(idx.read_bytes(name), dtype=np.uint8).reshape(entry.shape)
                s_u8 = np.frombuffer(idx.read_bytes(s_name), dtype=np.uint8).reshape(idx.entries[s_name].shape)
                bf16_u16 = dequant_fp8_block32_to_bf16(w_u8, s_u8)
                weights[gname] = bf16_u16_to_f32(bf16_u16)
            elif entry.dtype == "BF16":
                u16 = np.frombuffer(idx.read_bytes(name), dtype="<u2").reshape(entry.shape)
                weights[gname] = bf16_u16_to_f32(u16)
            elif entry.dtype == "F32":
                weights[gname] = np.frombuffer(idx.read_bytes(name), dtype="<f4").reshape(entry.shape).copy()
            elif entry.dtype == "I64":
                weights[gname] = np.frombuffer(idx.read_bytes(name), dtype="<i8").reshape(entry.shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {entry.dtype} for {name}")

        proj_map = {"w1": "ffn_gate_exps.weight", "w2": "ffn_down_exps.weight", "w3": "ffn_up_exps.weight"}
        for (stage, proj), emap in sorted(expert_buf.items()):
            stacked = np.stack([emap[e] for e in range(len(emap))], axis=0)
            weights[f"blk.{stage}.{proj_map[proj]}"] = stacked

        return cls(cfg, weights)

    # ---- Sub-module forward helpers ----

    def _aux_hidden_fusion(self, h_l40: np.ndarray, aux_hiddens: np.ndarray) -> np.ndarray:
        eps = self.cfg.rms_norm_eps
        aux_parts = [
            _rms_norm(aux_hiddens[i], self.w[f"aux_hidden_fusion.aux_norms.{i}.weight"], eps)
            for i in range(4)
        ]
        aux_cat = np.concatenate(aux_parts, axis=-1)
        a_lat = _silu(aux_cat @ self.w["aux_hidden_fusion.down.weight"].T)
        h_n = _rms_norm(h_l40, self.w["aux_hidden_fusion.l40_norm.weight"], eps)
        g = _sigmoid(h_n @ self.w["aux_hidden_fusion.gate.weight"].T + self.w["aux_hidden_fusion.gate.bias"])
        delta = (a_lat * g) @ self.w["aux_hidden_fusion.up.weight"].T
        return (h_l40.astype(np.float32) + delta).astype(np.float32)

    def _slot0_fusion_and_expand(
        self,
        anchor_token_id: int,
        anchor_pos: int,
        anchor_prev_hidden: np.ndarray,
        embed_tokens: np.ndarray,
    ) -> np.ndarray:
        cfg = self.cfg
        B = cfg.block_size
        eps = cfg.rms_norm_eps
        block_ids = np.full(B, cfg.mask_token_id, dtype=np.int64)
        block_ids[0] = int(anchor_token_id)
        x = embed_tokens[block_ids].astype(np.float32).copy()  # [B, H]
        raw_slot0 = x[0].copy()
        valid = anchor_pos > 0

        # 1. MTPFusionSlot0
        e = _rms_norm(raw_slot0, self.w["mtp.0.mtp_fusion.enorm.weight"], eps)
        h = _rms_norm(anchor_prev_hidden, self.w["mtp.0.mtp_fusion.hnorm.weight"], eps)
        delta0 = (np.concatenate([e, h], axis=-1) @ self.w["mtp.0.mtp_fusion.eh_proj.weight"].T) * self.w["mtp.0.mtp_fusion.gate"]
        if valid:
            x[0] = raw_slot0 + delta0

        # 2. SlotEmbedOnlyInference (uses post-mtp_fusion slot 0 RMS)
        anchor_rms = float(np.sqrt(max(float(np.mean(x[0] * x[0])), 1e-6)))
        x[1:] = x[1:] + anchor_rms * self.w["mtp.0.slot_conv.slot_embed"].T

        # 3. ContextAwareSlotInitInference (uses raw_slot0 RMS)
        raw_rms = float(np.sqrt(max(float(np.mean(raw_slot0 * raw_slot0)), 1e-6)))
        ec = _rms_norm(raw_slot0, self.w["mtp.0.ctx_slot_init.enorm.weight"], eps)
        hc = _rms_norm(anchor_prev_hidden, self.w["mtp.0.ctx_slot_init.hnorm.weight"], eps)
        if not valid:
            hc = np.zeros_like(hc)
        latents = _silu(np.concatenate([ec, hc], axis=-1) @ self.w["mtp.0.ctx_slot_init.down.weight"].T)
        latents = latents.reshape(B - 1, cfg.ctx_slot_rank)
        for i in range(B - 1):
            delta_i = latents[i] @ self.w[f"mtp.0.ctx_slot_init.up.{i}.weight"].T
            x[i + 1] = x[i + 1] + raw_rms * delta_i

        # Expand to 4 identical mHC streams: [B, 4, H]
        return np.repeat(x[:, None, :], cfg.hc_mult, axis=1).astype(np.float32)

    def _mhc_mix_coeffs(
        self, streams: np.ndarray, fn_w: np.ndarray, base_w: np.ndarray, scale_w: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(pre [B,4], post [B,4], comb [B,4,4])` matching `blood/engine/layer/layer.blood:525-595`."""
        B, hc, H = streams.shape
        flat = streams.reshape(B, hc * H).astype(np.float32)
        rms_scale = 1.0 / np.sqrt(np.mean(flat * flat, axis=-1, keepdims=True) + self.cfg.rms_norm_eps)
        raw = (flat * rms_scale) @ fn_w.T  # [B, 24]

        s0, s1, s2 = float(scale_w[0]), float(scale_w[1]), float(scale_w[2])
        pre = _sigmoid(raw[:, 0:4] * s0 + base_w[0:4]) + self.cfg.hc_eps
        post = _sigmoid(raw[:, 4:8] * s1 + base_w[4:8]) * 2.0

        # comb[b, src, dst] stored as raw[:, 8 + dst + 4*src] -> shape [B, 4, 4]
        comb_logits = raw[:, 8:24].reshape(B, 4, 4) * s2 + base_w[8:24].reshape(1, 4, 4)
        comb = _softmax(comb_logits, axis=-1) + self.cfg.hc_eps  # softmax per source over dst
        for rnd in range(2 * self.cfg.hc_sinkhorn_iters - 1):
            if (rnd & 1) == 0:
                # Even rounds: scale each destination (column)
                col_sum = np.sum(comb, axis=1, keepdims=True) + self.cfg.hc_eps
                comb = comb / col_sum
            else:
                # Odd rounds: scale each source (row)
                row_sum = np.sum(comb, axis=2, keepdims=True) + self.cfg.hc_eps
                comb = comb / row_sum
        return pre.astype(np.float32), post.astype(np.float32), comb.astype(np.float32)

    @staticmethod
    def _mhc_pre(streams: np.ndarray, pre: Optional[np.ndarray]) -> np.ndarray:
        if pre is None:
            return streams[:, 0, :].copy()
        return np.einsum("bsh,bs->bh", streams, pre).astype(np.float32)

    @staticmethod
    def _mhc_post(y: np.ndarray, streams: np.ndarray, post: np.ndarray, comb: np.ndarray) -> np.ndarray:
        # comb is [B, src, dst]; new_streams[b, dst, h] = y[b, h]*post[b, dst] + sum_src streams[b, src, h]*comb[b, src, dst]
        mixed = np.einsum("bsh,bsd->bdh", streams, comb)
        added = y[:, None, :] * post[:, :, None]
        return (added + mixed).astype(np.float32)

    def _project_hybrid_swa_stage(
        self, stage: int, prev_hiddens: np.ndarray, prev_positions: np.ndarray, freqs_cis: np.ndarray
    ) -> np.ndarray:
        p = f"blk.{stage}"
        eps = self.cfg.rms_norm_eps
        x = _rms_norm(prev_hiddens, self.w[f"{p}.attn_swa_in_norm.weight"], eps)
        k = _rms_norm(x @ self.w[f"{p}.attn_swa_wkv.weight"].T, self.w[f"{p}.attn_swa_kv_norm.weight"], eps)
        if self.cfg.hybrid_swa == "residual":
            k = k * self.w[f"{p}.attn_swa_gate"]
        safe_pos = np.clip(prev_positions.astype(np.int64), 0, freqs_cis.shape[0] - 1)
        k = _apply_rope(k, freqs_cis[safe_pos], inverse=False)
        if self.cfg.hybrid_swa == "replace":
            k = quantize_cache_fp8(k, block_size=32)
        return k.astype(np.float32)

    def _stage_attention(
        self,
        stage: int,
        xa: np.ndarray,
        positions: np.ndarray,
        freqs_cis: np.ndarray,
        win_kv: np.ndarray,
        win_visible: np.ndarray,
        glob_kv: np.ndarray,
        glob_visible: np.ndarray,
    ) -> np.ndarray:
        cfg = self.cfg
        p = f"blk.{stage}"
        B = xa.shape[0]
        eps = cfg.rms_norm_eps

        q_a = _rms_norm(xa @ self.w[f"{p}.attn_q_a.weight"].T, self.w[f"{p}.attn_q_a_norm.weight"], eps)
        q = (q_a @ self.w[f"{p}.attn_q_b.weight"].T).reshape(B, cfg.n_heads, cfg.head_dim)
        safe_pos = np.clip(positions, 0, freqs_cis.shape[0] - 1)
        q = _apply_rope(q, freqs_cis[safe_pos], inverse=False)

        kv = _rms_norm(xa @ self.w[f"{p}.attn_kv.weight"].T, self.w[f"{p}.attn_kv_a_norm.weight"], eps)
        kv = _apply_rope(kv, freqs_cis[safe_pos], inverse=False)
        draft_kv = quantize_cache_fp8(kv, block_size=32)

        # Shared MQA online attention: [Win | Global | Block | Sink]
        keys = np.concatenate([win_kv, glob_kv, draft_kv], axis=0)  # [total_keys, head_dim]
        win_w = win_kv.shape[0]
        glob_w = glob_kv.shape[0]
        # scores: [n_heads, B, total_keys]
        scores = np.einsum("bhd,kd->hbk", q, keys) * (cfg.head_dim ** -0.5)
        scores[:, :, :win_w] = np.where(win_visible[None, None, :], scores[:, :, :win_w], -np.inf)
        scores[:, :, win_w : win_w + glob_w] = np.where(
            glob_visible[None, None, :], scores[:, :, win_w : win_w + glob_w], -np.inf
        )
        if cfg.causal_block:
            causal_mask = np.triu(np.ones((B, B), dtype=bool), k=1)
            scores[:, :, win_w + glob_w :] = np.where(
                causal_mask[None, :, :], -np.inf, scores[:, :, win_w + glob_w :]
            )
        sinks = self.w[f"{p}.attn_sinks.weight"][: cfg.n_heads, None, None]
        sinks_exp = np.broadcast_to(sinks, (cfg.n_heads, B, 1))
        probs = _softmax(np.concatenate([scores, sinks_exp], axis=-1), axis=-1)
        # Drop sink probability column, weight keys
        o = np.einsum("hbk,kd->bhd", probs[:, :, :-1], keys).astype(np.float32)

        # Inverse RoPE on output (`deepseek_v4_dspine2.py:389-392`)
        o = _apply_rope(o, freqs_cis[safe_pos], inverse=True)

        # Grouped wo_a + wo_b
        o_grp = o.reshape(B, cfg.o_groups, (cfg.n_heads * cfg.head_dim) // cfg.o_groups)
        wo_a = self.w[f"{p}.attn_output_a.weight"].reshape(cfg.o_groups, cfg.o_lora_rank, -1)
        val = np.einsum("bgd,grd->bgr", o_grp, wo_a).reshape(B, cfg.o_groups * cfg.o_lora_rank)
        return (val @ self.w[f"{p}.attn_output_b.weight"].T).astype(np.float32)

    def _swiglu_clamped(self, x: np.ndarray, w1: np.ndarray, w3: np.ndarray, w2: np.ndarray) -> np.ndarray:
        lim = self.cfg.swiglu_limit
        g = np.minimum(x @ w1.T, lim)
        u = np.clip(x @ w3.T, -lim, lim)
        return ((_silu(g) * u) @ w2.T).astype(np.float32)

    def _stage_moe_ffn(self, stage: int, xf: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        p = f"blk.{stage}"
        B, H = xf.shape
        # Shared expert
        shared_out = self._swiglu_clamped(
            xf,
            self.w[f"{p}.ffn_gate_shexp.weight"],
            self.w[f"{p}.ffn_up_shexp.weight"],
            self.w[f"{p}.ffn_down_shexp.weight"],
        )

        # Router: sqrt(softplus(logit)), noaux_tc selection with bias, norm_topk_prob * routed_scaling_factor
        logits = xf @ self.w[f"{p}.ffn_gate_inp.weight"].T  # [B, n_experts]
        scores = np.sqrt(_softplus(logits))
        bias = self.w[f"{p}.exp_probs_b.bias"]
        keys = scores + bias[None, :]

        w1_all = self.w[f"{p}.ffn_gate_exps.weight"]
        w2_all = self.w[f"{p}.ffn_down_exps.weight"]
        w3_all = self.w[f"{p}.ffn_up_exps.weight"]

        routed_out = np.zeros((B, H), dtype=np.float32)
        for b in range(B):
            # Stable descending sort with lower expert index winning ties
            order = np.argsort(-keys[b], kind="stable")[: cfg.top_k]
            top_scores = scores[b, order]
            weights = (top_scores / (float(np.sum(top_scores)) + 1e-20)) * cfg.routed_scaling_factor
            acc = np.zeros(H, dtype=np.float32)
            xb = xf[b : b + 1]
            for eid, wt in zip(order, weights):
                acc += float(wt) * self._swiglu_clamped(xb, w1_all[eid], w3_all[eid], w2_all[eid])[0]
            routed_out[b] = acc
        return (shared_out + routed_out).astype(np.float32)

    def _spine_controls(self) -> Dict[str, np.ndarray]:
        def collapse(arr: np.ndarray, expected_ndim: int) -> np.ndarray:
            a = arr.astype(np.float32)
            return np.mean(a, axis=0) if a.ndim == expected_ndim + 1 else a

        return {
            "read_res_scales": collapse(self.w["selected_prefix_bridge.fp32_controls.read_res_scales"], 1),
            "raw_inv_temp": collapse(self.w["selected_prefix_bridge.fp32_controls.raw_inv_temp"], 1),
            "write_scales": collapse(self.w["selected_prefix_bridge.fp32_controls.write_scales"], 1),
            "rec_gate_biases": collapse(self.w["selected_prefix_bridge.fp32_controls.rec_gate_biases"], 2).reshape(-1),
            "tail_scales": collapse(self.w["selected_prefix_bridge.fp32_controls.tail_scales"], 1),
        }

    def _spine_hop(
        self,
        h_pre: np.ndarray,
        anchor_token_id: int,
        hop: int,
        embed_tokens: np.ndarray,
        lm_head: np.ndarray,
        u_prev: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact NumPy port of `DeepseekV4DSpine2BridgeModule.forward_hop_reference` (`runtime.py:567-670`)."""
        cfg = self.cfg
        B = h_pre.shape[0]
        eps = cfg.bridge_rms_norm_eps
        ctrls = self._spine_controls()
        core_ids = self.w["selected_prefix_bridge.core_ids"].astype(np.int64)
        emb_core = embed_tokens[core_ids]
        lm_core = lm_head[core_ids]

        # 1. Layer-to-lexical SwiGLU translator on sender slots 0..B-2
        h_snd = h_pre[:-1]
        hn_s = _rms_norm(h_snd, self.w[f"selected_prefix_bridge.read_norms.{hop}.weight"], eps)
        g = hn_s @ self.w[f"selected_prefix_bridge.read_gate.{hop}.weight"].T
        d = hn_s @ self.w[f"selected_prefix_bridge.read_down.{hop}.weight"].T
        up_out = (_silu(g) * d) @ self.w[f"selected_prefix_bridge.read_up.{hop}.weight"].T
        h_q = hn_s + float(ctrls["read_res_scales"][hop]) * up_out

        # 2. Core shortlist + Top-M sharp softmax expectation
        logits_core = h_q @ lm_core.T  # [B-1, core_k]
        top_m = min(cfg.qsp_top_m, logits_core.shape[-1])
        beta = 0.5 + 11.5 * float(_sigmoid(np.array(ctrls["raw_inv_temp"][hop], dtype=np.float32)))
        e_pred = np.empty((B - 1, cfg.hidden_size), dtype=np.float32)
        for s in range(B - 1):
            top_idx = np.argsort(-logits_core[s], kind="stable")[:top_m]
            p_top = _softmax(logits_core[s, top_idx] * beta, axis=-1)
            e_pred[s] = p_top @ emb_core[top_idx]

        e_slot0 = embed_tokens[int(anchor_token_id)][None, :]
        e_in = np.concatenate([e_slot0, e_pred], axis=0)  # [B, H]
        en = _rms_norm(e_in, self.w[f"selected_prefix_bridge.emb_norms.{hop}.weight"], eps)

        # 3. 8-head causal ALiBi prefix attention + gated recurrence
        sn = _rms_norm(h_pre, self.w[f"selected_prefix_bridge.state_norms.{hop}.weight"], eps)
        sh = cfg.qsp_spine_heads
        shd = cfg.qsp_spine_dim // sh
        q = (sn @ self.w["selected_prefix_bridge.spine_pfx_q.weight"].T).reshape(B, sh, shd).transpose(1, 0, 2)
        k = (en @ self.w["selected_prefix_bridge.spine_pfx_k.weight"].T).reshape(B, sh, shd).transpose(1, 0, 2)
        v = (en @ self.w["selected_prefix_bridge.spine_pfx_v.weight"].T).reshape(B, sh, shd).transpose(1, 0, 2)
        scores = np.einsum("hid,hjd->hij", q, k) * (shd ** -0.5)
        idx = np.arange(B)
        dist = idx[:, None] - idx[None, :]
        causal = dist >= 0
        alibi = -self.alibi_slopes[:, None, None] * np.maximum(dist, 0).astype(np.float32)[None, :, :]
        scores = np.where(causal[None, :, :], scores + alibi, -np.inf)
        attn = _softmax(scores, axis=-1)
        msg = np.einsum("hij,hjd->ihd", attn, v).reshape(B, cfg.qsp_spine_dim)

        if hop >= 1:
            assert u_prev is not None
            rg = _sigmoid(ctrls["rec_gate_biases"])[None, :]
            u_next = rg * u_prev + msg
        else:
            u_next = msg

        # 4. RMS-scaled write (Slot 0 protected)
        ws = float(ctrls["write_scales"][hop])
        w_proj = self.w[f"selected_prefix_bridge.write_projs.{hop}.weight"]
        if cfg.protect_slot0:
            w_out = u_next[1:] @ w_proj.T
            rms_h = np.sqrt(np.maximum(np.mean(h_pre[1:] ** 2, axis=-1, keepdims=True), 1e-6))
            h_post = np.concatenate([h_pre[:1], h_pre[1:] + rms_h * ws * w_out], axis=0)
        else:
            w_out = u_next @ w_proj.T
            rms_h = np.sqrt(np.maximum(np.mean(h_pre ** 2, axis=-1, keepdims=True), 1e-6))
            h_post = h_pre + rms_h * ws * w_out
        return h_post.astype(np.float32), u_next.astype(np.float32)

    def _walk_tail(
        self,
        h_base: np.ndarray,
        embed_tokens: np.ndarray,
        lm_head: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact NumPy port of Pass-1 top-K shortlist + 7-step hoisted Single-Vocab E Tail."""
        cfg = self.cfg
        B, H = h_base.shape
        eps = cfg.bridge_rms_norm_eps
        ctrls = self._spine_controls()
        ts1 = float(ctrls["tail_scales"][1])
        k_cand = min(cfg.refine_k, cfg.vocab_size)

        pass1_logits = (h_base @ lm_head.T).astype(np.float32)  # [B, vocab]
        cand_ids = np.empty((B, k_cand), dtype=np.int64)
        cand_vals = np.empty((B, k_cand), dtype=np.float32)
        for j in range(B):
            order = np.argsort(-pass1_logits[j], kind="stable")[:k_cand]
            cand_ids[j] = order
            cand_vals[j] = pass1_logits[j, order]

        out_toks = np.empty(B, dtype=np.int64)
        out_scores = np.empty((B, k_cand), dtype=np.float32)

        # Slot 0: direct Pass-1 selection (tail_protect_slot0 = True)
        out_scores[0] = cand_vals[0]
        y_prev = int(cand_ids[0, 0])
        out_toks[0] = y_prev

        w_gate = self.w["selected_prefix_bridge.tail_gate_proj.weight"]
        w_up = self.w["selected_prefix_bridge.tail_up_proj.weight"]
        w_down = self.w["selected_prefix_bridge.tail_down_proj.weight"]
        w_h_norm = self.w["selected_prefix_bridge.tail_h_norm.weight"]
        w_e_norm = self.w["selected_prefix_bridge.tail_embed_norm.weight"]

        h_slots = h_base[1:]
        rms_base = np.sqrt(np.maximum(np.mean(h_slots ** 2, axis=-1, keepdims=True), 1e-8))
        hn_all = _rms_norm(h_slots, w_h_norm, eps)
        g_h_all = hn_all @ w_gate[:, :H].T
        u_h_all = hn_all @ w_up[:, :H].T

        for j in range(1, B):
            e_prev = embed_tokens[y_prev]
            en = _rms_norm(e_prev, w_e_norm, eps)
            g = g_h_all[j - 1] + en @ w_gate[:, H:].T
            u = u_h_all[j - 1] + en @ w_up[:, H:].T
            down_out = (_silu(g) * u) @ w_down.T
            m = h_base[j] + ts1 * down_out
            rms_corr = float(np.sqrt(max(float(np.mean(m * m)), 1e-8)))
            h_corr = m * (float(rms_base[j - 1, 0]) / rms_corr)

            c_j = cand_ids[j]
            scores_j = (lm_head[c_j] @ h_corr).astype(np.float32)
            out_scores[j] = scores_j
            best_pos = int(np.argmax(scores_j))
            y_prev = int(c_j[best_pos])
            out_toks[j] = y_prev

        return out_toks, out_scores, cand_ids, pass1_logits

    def forward(self, tv: TargetView) -> DSpine2Output:
        """Run full DSpine2-b8 forward pass (parallel B=8 backbone + 2-hop Spine + 7-step Tail)."""
        cfg = self.cfg
        B = cfg.block_size
        max_pos = max(int(tv.anchor_pos) + B + 4, cfg.sliding_window + 4)
        freqs_cis = _precompute_freqs_cis(cfg.qk_rope_head_dim, max_pos, cfg.rope_freq_base)
        positions = np.arange(tv.anchor_pos, tv.anchor_pos + B, dtype=np.int64)

        # 0. Multi-layer aux hidden fusion
        fused_hidden = self._aux_hidden_fusion(tv.hidden_l40, tv.aux_hiddens)

        # 1. Slot-0 entry fusion + slot init + 4-stream expansion
        streams = self._slot0_fusion_and_expand(
            tv.anchor_token_id, tv.anchor_pos, fused_hidden, tv.embed_tokens
        )
        pre: Optional[np.ndarray] = None
        stage_to_hop = {st: h for h, st in enumerate(cfg.qsp_hop_stages)}
        u_state: Optional[np.ndarray] = None
        stage_hiddens: List[np.ndarray] = []

        # 2. 3-Stage Backbone
        for s in range(cfg.num_stages):
            p = f"blk.{s}"
            # Compute effective window KV (with Hybrid Own-SWA residual if provided)
            win_kv_eff = tv.win_kv[s].astype(np.float32)
            if (
                cfg.hybrid_swa != "none"
                and tv.swa_prev_hiddens is not None
                and tv.swa_prev_positions is not None
            ):
                proj = self._project_hybrid_swa_stage(s, tv.swa_prev_hiddens, tv.swa_prev_positions, freqs_cis)
                if cfg.hybrid_swa == "residual":
                    win_kv_eff = win_kv_eff + proj
                else:
                    win_kv_eff = proj
                win_kv_eff = np.where(tv.win_visible[:, None], win_kv_eff, 0.0)

            pre_a, post_a, comb_a = self._mhc_mix_coeffs(
                streams,
                self.w[f"{p}.hc_attn_fn.weight"],
                self.w[f"{p}.hc_attn_base.weight"],
                self.w[f"{p}.hc_attn_scale.weight"],
            )
            cur_a = self._mhc_pre(streams, pre)
            xa = _rms_norm(cur_a, self.w[f"{p}.attn_norm.weight"], cfg.rms_norm_eps)
            attn_out = self._stage_attention(
                s, xa, positions, freqs_cis, win_kv_eff, tv.win_visible, tv.glob_kv, tv.glob_visible
            )
            streams = self._mhc_post(attn_out, streams, post_a, comb_a)
            pre = pre_a

            # Pillar 2: Pre-MoE 2-Hop Spine on configured hop stages (1 & 2)
            if s in stage_to_hop:
                hop = stage_to_hop[s]
                h_pre = self._mhc_pre(streams, pre)
                h_post, u_state = self._spine_hop(
                    h_pre, tv.anchor_token_id, hop, tv.embed_tokens, tv.lm_head, u_state
                )
                delta_full = h_post - h_pre
                denom = np.maximum(np.sum(pre, axis=-1, keepdims=True), 1e-6)
                streams = streams + (delta_full / denom)[:, None, :]

            pre_f, post_f, comb_f = self._mhc_mix_coeffs(
                streams,
                self.w[f"{p}.hc_ffn_fn.weight"],
                self.w[f"{p}.hc_ffn_base.weight"],
                self.w[f"{p}.hc_ffn_scale.weight"],
            )
            cur_f = self._mhc_pre(streams, pre)
            xf = _rms_norm(cur_f, self.w[f"{p}.ffn_norm.weight"], cfg.rms_norm_eps)
            ffn_out = self._stage_moe_ffn(s, xf)
            streams = self._mhc_post(ffn_out, streams, post_f, comb_f)
            pre = pre_f
            stage_hiddens.append(self._mhc_pre(streams, pre))

        # 3. Final collapse + output norm + Pillar 3 Tail Walk
        x_post_hc = stage_hiddens[-1]
        h_base = _rms_norm(x_post_hc, self.w["output_norm.weight"], cfg.rms_norm_eps)
        draft_ids, tail_scores, tail_cands, pass1_logits = self._walk_tail(
            h_base, tv.embed_tokens, tv.lm_head
        )
        probs = _softmax(tail_scores, axis=-1)
        confidence = np.max(probs, axis=-1).astype(np.float32)

        return DSpine2Output(
            draft_token_ids=draft_ids,
            tail_scores=tail_scores,
            tail_cand_ids=tail_cands,
            pass1_logits=pass1_logits,
            confidence=confidence,
            fused_anchor_hidden=fused_hidden,
            stage_hiddens=stage_hiddens,
            h_base=h_base,
        )


# ---------------------------------------------------------------------------
# Fixture emission & CLI
# ---------------------------------------------------------------------------
def _array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<f4").tobytes()).hexdigest()


def emit_fixture(out_dir: str | Path, seed: int = 42, target_seed: int = 101) -> Dict[str, object]:
    """Emit `tiny_dspine2.gguf`, `tiny_target_inputs.bin`, and `tiny_golden.json`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    gguf_path = dest / "tiny_dspine2.gguf"
    inputs_path = dest / "tiny_target_inputs.bin"
    golden_path = dest / "tiny_golden.json"

    with tempfile.TemporaryDirectory() as tmp:
        st_dir = Path(tmp) / "st"
        cfg = make_tiny_safetensors(st_dir, seed=seed)
        convert_checkpoint(st_dir, gguf_path, verbose=False)

    ref = DSpine2Reference.from_gguf(gguf_path)
    tv = make_tiny_target_view(cfg, seed=target_seed)
    write_target_inputs_bin(inputs_path, tv)
    out = ref.forward(tv)

    golden: Dict[str, object] = {
        "seed": seed,
        "target_seed": target_seed,
        "config": {
            "hidden_size": cfg.hidden_size,
            "ff_size": cfg.ff_size,
            "num_stages": cfg.num_stages,
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
            "n_heads": cfg.n_heads,
            "head_dim": cfg.head_dim,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
            "mask_token_id": cfg.mask_token_id,
            "core_vocab": cfg.core_vocab,
            "refine_k": cfg.refine_k,
        },
        "draft_token_ids": [int(x) for x in out.draft_token_ids],
        "confidence": [round(float(x), 6) for x in out.confidence],
        "fused_anchor_hidden_l2": float(np.linalg.norm(out.fused_anchor_hidden)),
        "stage_hidden_l2": [float(np.linalg.norm(sh)) for sh in out.stage_hiddens],
        "stage_hidden_sha256": [_array_sha256(sh) for sh in out.stage_hiddens],
        "h_base_l2": float(np.linalg.norm(out.h_base)),
        "h_base_sha256": _array_sha256(out.h_base),
        "tail_cand_ids": [[int(x) for x in row] for row in out.tail_cand_ids],
        "tail_scores": [[float(x) for x in row] for row in out.tail_scores],
    }
    golden_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    return golden


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tiny DSpine2-b8 NumPy reference & GGUF parity fixture generator.")
    parser.add_argument("--emit-fixture", type=Path, required=True, help="Output directory for tiny fixture files.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic DSpine2 weights.")
    parser.add_argument("--target-seed", type=int, default=101, help="Seed for synthetic target inputs.")
    args = parser.parse_args(argv)

    golden = emit_fixture(args.emit_fixture, seed=args.seed, target_seed=args.target_seed)
    print(
        f"Emitted DSpine2 tiny fixture to {args.emit_fixture}: "
        f"draft_token_ids={golden['draft_token_ids']}, "
        f"h_base_l2={golden['h_base_l2']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
