"""DeepSeek-V4.1-Flash-1214 in PyTorch for one chat (Mode B hybrid engine).

The arithmetic follows blood/engine/layer/layer.blood (steps 0..14 and Head),
num.blood (RMSNorm, plain/YaRN RoPE, Sinkhorn), and moe.blood (sqrt-softplus router).
All operations are device-independent (CPU and CUDA) with no host-device syncs inside
layers and no Python loops over heads or rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

KEEP = 32
VIEW_TAPS = (21, 37, 38, 39)
VIEW_KEYS = (37, 38, 39)
VIEW_INDEX = (36, 32)
VIEW_ROWS = 20
NONE = -1

_NEG_INF = float("-inf")
_FLT_MIN_NEG = -3.4028234663852886e38  # -FLT_MAX (0xff7fffff)


def _get_meta(meta: Mapping[str, Any], key: str, default: Any = None) -> Any:
    full = f"deepseek41.{key}"
    if full in meta:
        return meta[full]
    if key in meta:
        return meta[key]
    if default is not None:
        return default
    raise KeyError(f"missing metadata key {full!r}")


def _meta_vocab(meta: Mapping[str, Any]) -> int:
    if "deepseek41.vocab_size" in meta:
        return int(meta["deepseek41.vocab_size"])
    if "vocab_size" in meta:
        return int(meta["vocab_size"])
    toks = meta.get("tokenizer.ggml.tokens")
    if isinstance(toks, Mapping) and "length" in toks:
        return int(toks["length"])
    if isinstance(toks, Sequence) and not isinstance(toks, (str, bytes)):
        return len(toks)
    tmap = meta.get("deepseek41.engram.token_map")
    if isinstance(tmap, Mapping) and "length" in tmap:
        return int(tmap["length"])
    if isinstance(tmap, Sequence) and not isinstance(tmap, (str, bytes)):
        return len(tmap)
    raise KeyError("missing vocab_size and tokenizer.ggml.tokens in metadata")


@dataclass(frozen=True)
class Config:
    layers: int
    n: int
    vocab: int
    ff: int
    experts: int
    top_experts: int
    heads: int
    head: int
    rank: int
    groups: int
    out_rank: int
    window: int
    idx_heads: int
    idx_head: int
    idx_top: int
    cand_src: int
    cand_blocks: int
    cand_block: int
    hc: int
    sinkhorn: int
    hc_eps: float
    eps: float
    rot: int
    rope_base: float
    comp_base: float
    yarn_factor: float
    ctx_orig: int
    beta_fast: float
    beta_slow: float
    weights_scale: float
    swiglu_clamp_exp: tuple[float, ...]
    swiglu_clamp_shexp: tuple[float, ...]
    compress_ratios: tuple[int, ...]
    kv_source_layers: tuple[int, ...]
    idx_source_layers: tuple[int, ...]
    engram_layers: tuple[int, ...]
    gram: int
    hashes: int
    row_width: int
    pad: int
    engram_multipliers: tuple[int, ...]
    engram_head_offsets: tuple[int, ...]
    engram_head_vocab_sizes: tuple[int, ...]
    # Derived wiring per layer
    kv_src: tuple[int, ...]
    topk_src: tuple[int, ...]
    kv_slot: tuple[int, ...]
    own_kv: tuple[bool, ...]
    own_idx: tuple[bool, ...]
    engram_slot: tuple[int, ...]

    @property
    def mix(self) -> int:
        return (2 + self.hc) * self.hc

    @property
    def kv_slots(self) -> int:
        return len(self.kv_source_layers)

    @property
    def engram_cols(self) -> int:
        return (self.gram - 1) * self.hashes

    @property
    def engram_width(self) -> int:
        return self.engram_cols * self.row_width

    @classmethod
    def load(cls, meta: str | Path | Mapping[str, Any]) -> Config:
        if isinstance(meta, (str, Path)):
            with open(meta, "r", encoding="utf-8") as f:
                data: Mapping[str, Any] = json.load(f)
        else:
            data = meta

        layers = int(_get_meta(data, "block_count"))
        n = int(_get_meta(data, "embedding_length"))
        vocab = _meta_vocab(data)
        ff = int(_get_meta(data, "expert_feed_forward_length"))
        experts = int(_get_meta(data, "expert_count"))
        top_experts = int(_get_meta(data, "expert_used_count", 6))
        heads = int(_get_meta(data, "attention.head_count"))
        head = int(_get_meta(data, "attention.key_length"))
        rank = int(_get_meta(data, "attention.q_lora_rank"))
        groups = int(_get_meta(data, "attention.output_group_count"))
        out_rank = int(_get_meta(data, "attention.output_lora_rank"))
        window = int(_get_meta(data, "attention.sliding_window"))
        idx_heads = int(_get_meta(data, "attention.indexer.head_count"))
        idx_head = int(_get_meta(data, "attention.indexer.key_length"))
        idx_top = int(_get_meta(data, "attention.indexer.top_k"))
        cand_src = int(_get_meta(data, "attention.indexer.candidate_source_layer", -1))
        cand_blocks = int(_get_meta(data, "attention.indexer.candidate_top_k_blocks", 0)) if cand_src >= 0 else 0
        cand_block = int(_get_meta(data, "attention.indexer.candidate_block_size", 0)) if cand_src >= 0 else 0
        hc = int(_get_meta(data, "hyper_connection.count", 4))
        sinkhorn = int(_get_meta(data, "hyper_connection.sinkhorn_iterations", 20))
        hc_eps = float(_get_meta(data, "hyper_connection.epsilon", 1e-6))
        eps = float(_get_meta(data, "attention.layer_norm_rms_epsilon", 1e-20))
        rot = int(_get_meta(data, "rope.dimension_count"))
        rope_base = float(_get_meta(data, "rope.freq_base", 10000.0))
        comp_base = float(_get_meta(data, "attention.compress_rope_freq_base", 160000.0))
        yarn_factor = float(_get_meta(data, "rope.scaling.factor", 16.0))
        ctx_orig = int(_get_meta(data, "rope.scaling.original_context_length", 65536))
        beta_fast = float(_get_meta(data, "rope.scaling.yarn_beta_fast", 32.0))
        beta_slow = float(_get_meta(data, "rope.scaling.yarn_beta_slow", 1.0))
        weights_scale = float(_get_meta(data, "expert_weights_scale", 1.5))

        raw_clamp_exp = _get_meta(data, "swiglu_clamp_exp", [10.0] * layers)
        raw_clamp_sh = _get_meta(data, "swiglu_clamp_shexp", [10.0] * layers)
        swiglu_clamp_exp = tuple(float(v) for v in raw_clamp_exp[:layers])
        swiglu_clamp_shexp = tuple(float(v) for v in raw_clamp_sh[:layers])

        raw_ratios = _get_meta(data, "attention.compress_ratios")
        if len(raw_ratios) < layers:
            raise ValueError(f"compress_ratios has {len(raw_ratios)} entries, need at least {layers}")
        compress_ratios = tuple(int(v) for v in raw_ratios[:layers])
        kv_source_layers = tuple(int(v) for v in _get_meta(data, "attention.kv_source_layers"))
        idx_source_layers = tuple(int(v) for v in _get_meta(data, "attention.indexer.source_layers"))
        engram_layers = tuple(int(v) for v in _get_meta(data, "ple.layers", ()))
        gram = int(_get_meta(data, "ple.ngram_size", 4))
        hashes = int(_get_meta(data, "ple.heads_per_ngram", 8))
        row_width = int(_get_meta(data, "embedding_length_per_layer_input", 256))
        pad = int(_get_meta(data, "engram.pad_token_id", 2))
        engram_multipliers = tuple(int(v) for v in _get_meta(data, "ple.layer_multipliers", ()))
        engram_head_offsets = tuple(int(v) for v in _get_meta(data, "ple.head_offsets", ()))
        engram_head_vocab_sizes = tuple(int(v) for v in _get_meta(data, "ple.head_vocab_sizes", ()))

        # Validate & derive wiring (matches model.blood lines 273-297).
        if hc != 4:
            raise ValueError(f"expected hyper_connection.count == 4, got {hc}")
        if idx_top <= 0 or window <= 0:
            raise ValueError("window and idx_top must be positive")
        if rot > head or rot > idx_head or groups <= 0 or (heads * head) % groups != 0:
            raise ValueError("invalid head/group/rot dimensions")
        if cand_src >= 0 and (cand_blocks <= 0 or cand_block <= 0 or cand_src not in idx_source_layers):
            raise ValueError("invalid candidate block configuration")

        kv_set = set(kv_source_layers)
        idx_set = set(idx_source_layers)
        kv_slot_map = {layer_id: slot for slot, layer_id in enumerate(kv_source_layers)}
        engram_map = {layer_id: slot for slot, layer_id in enumerate(engram_layers)}

        kv_src_list: list[int] = []
        topk_src_list: list[int] = []
        kv_slot_list: list[int] = []
        own_kv_list: list[bool] = []
        own_idx_list: list[bool] = []
        engram_slot_list: list[int] = []

        last_kv = -1
        last_idx = -1
        for l in range(layers):
            if l in kv_set:
                last_kv = l
            if l in idx_set:
                last_idx = l
            on = compress_ratios[l] != 0
            if on:
                if last_kv < 0 or last_idx < 0 or compress_ratios[last_kv] != compress_ratios[l]:
                    raise ValueError(f"layer {l} reads compressed rows with invalid kv_src {last_kv}")
                if compress_ratios[last_idx] != compress_ratios[l]:
                    raise ValueError(f"layer {l} uses indexer source {last_idx} with mismatched ratio")
                if cand_src >= 0 and last_idx > cand_src and compress_ratios[cand_src] != compress_ratios[l]:
                    raise ValueError(f"layer {l} scores within candidate blocks of mismatched ratio")
                kv_src_list.append(last_kv)
                topk_src_list.append(last_idx)
                kv_slot_list.append(kv_slot_map[last_kv])
                own_kv_list.append(last_kv == l)
                own_idx_list.append(last_idx == l)
            else:
                kv_src_list.append(-1)
                topk_src_list.append(-1)
                kv_slot_list.append(-1)
                own_kv_list.append(False)
                own_idx_list.append(False)
            engram_slot_list.append(engram_map.get(l, -1))

        return cls(
            layers=layers,
            n=n,
            vocab=vocab,
            ff=ff,
            experts=experts,
            top_experts=top_experts,
            heads=heads,
            head=head,
            rank=rank,
            groups=groups,
            out_rank=out_rank,
            window=window,
            idx_heads=idx_heads,
            idx_head=idx_head,
            idx_top=idx_top,
            cand_src=cand_src,
            cand_blocks=cand_blocks,
            cand_block=cand_block,
            hc=hc,
            sinkhorn=sinkhorn,
            hc_eps=hc_eps,
            eps=eps,
            rot=rot,
            rope_base=rope_base,
            comp_base=comp_base,
            yarn_factor=yarn_factor,
            ctx_orig=ctx_orig,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
            weights_scale=weights_scale,
            swiglu_clamp_exp=swiglu_clamp_exp,
            swiglu_clamp_shexp=swiglu_clamp_shexp,
            compress_ratios=compress_ratios,
            kv_source_layers=kv_source_layers,
            idx_source_layers=idx_source_layers,
            engram_layers=engram_layers,
            gram=gram,
            hashes=hashes,
            row_width=row_width,
            pad=pad,
            engram_multipliers=engram_multipliers,
            engram_head_offsets=engram_head_offsets,
            engram_head_vocab_sizes=engram_head_vocab_sizes,
            kv_src=tuple(kv_src_list),
            topk_src=tuple(topk_src_list),
            kv_slot=tuple(kv_slot_list),
            own_kv=tuple(own_kv_list),
            own_idx=tuple(own_idx_list),
            engram_slot=tuple(engram_slot_list),
        )


@dataclass
class View:
    """Per-token taps for the DSpine2 drafter (see blood/engine/layer/dspine.blood)."""

    aux: torch.Tensor     # [K, 4, n] bfloat16: mean of 4 streams entering VIEW_TAPS
    hidden: torch.Tensor  # [K, n] bfloat16: output_norm(hc_out) before output.weight
    index: torch.Tensor   # [K, 2, top_k] int32: chosen compressed rows at VIEW_INDEX, -1 if none


class State:
    """KV, compressed row, index key, and compressor ring state for one chat."""

    KEEP = KEEP

    def __init__(self, cfg: Config, cap: int, device: torch.device | str = "cpu") -> None:
        if cap < 0:
            raise ValueError(f"cap must be non-negative, got {cap}")
        self.cfg = cfg
        self.cap = int(cap)
        self.device = torch.device(device)
        self.raw_cap = cfg.window + self.KEEP

        self.raw: list[torch.Tensor] = [
            torch.zeros((self.raw_cap, cfg.head), dtype=torch.float16, device=self.device)
            for _ in range(cfg.layers)
        ]
        self.comp: list[torch.Tensor] = []
        self.index: list[torch.Tensor] = []
        self.st_kv: list[torch.Tensor] = []
        self.st_gate: list[torch.Tensor] = []
        for src_layer in cfg.kv_source_layers:
            ratio = cfg.compress_ratios[src_layer]
            rows = self.cap // ratio
            st_cap = self.KEEP + ratio
            self.comp.append(torch.zeros((rows, cfg.head), dtype=torch.float16, device=self.device))
            self.index.append(torch.zeros((rows, cfg.idx_head), dtype=torch.float16, device=self.device))
            self.st_kv.append(torch.zeros((st_cap, cfg.head), dtype=torch.float32, device=self.device))
            self.st_gate.append(torch.zeros((st_cap, cfg.head), dtype=torch.float32, device=self.device))

        self.length: int = 0
        self._high: int = 0
        self.tokens: list[int] = []

    def rewind(self, length: int) -> None:
        """Roll back to `length`, at most KEEP positions behind the furthest written position."""
        length = int(length)
        if length < 0 or length > self.length:
            raise ValueError(f"cannot rewind from {self.length} to {length}")
        if self._high - length > self.KEEP:
            raise ValueError(
                f"rewind distance {self._high - length} exceeds KEEP={self.KEEP} "
                f"(high={self._high}, target={length})"
            )
        self.length = length
        del self.tokens[length:]

    def reset(self) -> None:
        """Clear position counters so the state can be reused for a new chat."""
        self.length = 0
        self._high = 0
        self.tokens.clear()

    def history(self, max_len: int | None = None) -> list[int]:
        """Recent token IDs before `self.length` for Engram rolling hashes."""
        if max_len is None:
            max_len = self.cfg.gram - 1
        if max_len <= 0 or self.length == 0:
            return []
        start = max(0, self.length - max_len)
        return self.tokens[start : self.length]


@dataclass
class _LayerWeights:
    attn_norm: torch.Tensor
    attn_sinks: torch.Tensor
    q_a: torch.Tensor
    q_a_norm: torch.Tensor
    q_b: torch.Tensor
    kv: torch.Tensor
    kv_a_norm: torch.Tensor
    out_a: torch.Tensor      # [groups, out_rank, heads*head // groups] BF16
    out_b: torch.Tensor      # [n, groups*out_rank] BF16
    hc_attn_fn: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn: torch.Tensor
    hc_ffn_base: torch.Tensor
    hc_ffn_scale: torch.Tensor
    gate_inp: torch.Tensor
    probs_b: torch.Tensor
    ffn_norm: torch.Tensor
    # Optional per-layer weights
    comp_kv: torch.Tensor | None = None
    comp_norm: torch.Tensor | None = None
    comp_gate: torch.Tensor | None = None
    idx_k: torch.Tensor | None = None
    idx_k_norm: torch.Tensor | None = None
    idx_q_b: torch.Tensor | None = None
    idx_proj: torch.Tensor | None = None
    engram_kv: torch.Tensor | None = None
    engram_gate: torch.Tensor | None = None


def _bind_tensor(
    dense: Mapping[str, tuple[str, tuple[int, ...], torch.Tensor]],
    name: str,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Bind a tensor from StageLayout.dense ({name: (dtype_str, ggml_shape, tensor)}).

    GGUF/StageLayout stores 2D matrices with GGML shape (cols, rows) = (in_features, out_features)
    while memory is contiguous row-major [out_features, in_features]. Reshaping to
    `expected_shape` is a zero-copy view.
    """
    if name not in dense:
        raise KeyError(f"missing dense weight {name!r}")
    dtype_str, _ggml_shape, tensor = dense[name]
    if not isinstance(tensor, torch.Tensor):
        tensor = torch.as_tensor(tensor)
    if dtype_str == "BF16" and tensor.dtype != torch.bfloat16:
        if tensor.dtype in (torch.uint16, torch.int16):
            tensor = tensor.view(torch.bfloat16)
        else:
            tensor = tensor.to(torch.bfloat16)
    elif dtype_str == "F32" and tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    if expected_dtype is not None and tensor.dtype != expected_dtype:
        raise TypeError(f"weight {name!r}: expected {expected_dtype}, got {tensor.dtype} ({dtype_str})")
    want_numel = math.prod(expected_shape)
    if tensor.numel() != want_numel:
        raise ValueError(f"weight {name!r}: numel {tensor.numel()} != {want_numel} for shape {expected_shape}")
    return tensor.reshape(expected_shape)


def _rms_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    """1 / sqrt(mean(x^2) + eps) with float64 sum of squares (matches num.blood rms_scale)."""
    sq_mean = (x * x).mean(dim=-1, keepdim=True, dtype=torch.float64).to(torch.float32)
    return torch.rsqrt(sq_mean + eps)


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * _rms_scale(x, eps)


def _rms_weight(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (x * _rms_scale(x, eps)) * w


def _rope_inv_freq(
    dims: int,
    base: float,
    yarn: bool,
    factor: float,
    ctx_orig: int,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Compute per-pair RoPE frequencies and mscale matching num.blood Rope.plain / Rope.yarn."""
    half = dims // 2
    theta_scale = float(math.pow(base, -2.0 / dims))
    # Compute base powers in float32 using the sequential recurrence of num.blood.
    freqs = torch.empty(half, dtype=torch.float32)
    cur = 1.0
    for k in range(half):
        freqs[k] = cur
        cur = float(torch.tensor(cur, dtype=torch.float32) * torch.tensor(theta_scale, dtype=torch.float32))
    if not yarn:
        return freqs.to(device), 1.0

    freq_scale = 1.0 / factor
    pi = math.pi

    def corr_dim(rot_val: float) -> float:
        return dims * math.log(ctx_orig / (rot_val * 2.0 * pi)) / (2.0 * math.log(base))

    low = max(0.0, math.floor(corr_dim(beta_fast)))
    high = min(float(dims - 1), math.ceil(corr_dim(beta_slow)))
    span = max(0.001, high - low)
    k_idx = torch.arange(half, dtype=torch.float32)
    y = (k_idx - low) / span
    mix = 1.0 - torch.clamp(y, 0.0, 1.0)
    eff = freqs * (freq_scale * (1.0 - mix) + mix)
    # In num.blood: attn = 1 / (0.1*log(factor)+1); mscale = attn * (0.1*log(factor)+1) == 1.0
    return eff.to(device), 1.0


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot: int, back: bool = False) -> torch.Tensor:
    """Apply interleaved-pair RoPE to the last `rot` elements of `x`.

    x: [..., D] float32
    cos, sin: broadcastable to [..., rot // 2] float32
    """
    if rot == 0:
        return x
    head_dim = x.shape[-1]
    tail = x[..., head_dim - rot :]
    pairs = tail.reshape(*tail.shape[:-1], rot // 2, 2)
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    s = -sin if back else sin
    d0 = x0 * cos - x1 * s
    d1 = x0 * s + x1 * cos
    rotated = torch.stack((d0, d1), dim=-1).reshape_as(tail)
    if rot == head_dim:
        return rotated
    return torch.cat((x[..., : head_dim - rot], rotated), dim=-1)


def _top_rows_exact(scores_1d: torch.Tensor, n: int, k: int) -> list[int]:
    """Exact libstdc++ std::partial_sort min-heap tie-breaking (blood/engine/layer/layer.blood top_rows)."""
    if n <= k:
        return list(range(k))
    sc = scores_1d[:n].detach().cpu().tolist()
    h = list(range(k))

    def sift(hole0: int, value: int) -> None:
        hole = hole0
        second = hole0
        while second < (k - 1) // 2:
            second = 2 * (second + 1)
            if sc[h[second]] > sc[h[second - 1]]:
                second -= 1
            h[hole] = h[second]
            hole = second
        if k % 2 == 0 and second == (k - 2) // 2:
            second = 2 * (second + 1)
            h[hole] = h[second - 1]
            hole = second - 1
        while hole > hole0 and sc[h[(hole - 1) // 2]] > sc[value]:
            h[hole] = h[(hole - 1) // 2]
            hole = (hole - 1) // 2
        h[hole] = value

    if k >= 2:
        parent = (k - 2) // 2
        while True:
            sift(parent, h[parent])
            if parent == 0:
                break
            parent -= 1
    for i in range(k, n):
        if sc[i] > sc[h[0]]:
            sift(0, i)
    h.sort()
    return h


def _softplus_router(x: torch.Tensor) -> torch.Tensor:
    """Exact match to moe.blood softplus: x if x > 20 else float(log1p(exp(double(x))))."""
    clamped = x.clamp(max=20.0)
    sp = torch.log1p(torch.exp(clamped.to(torch.float64))).to(torch.float32)
    return torch.where(x > 20.0, x, sp)


class Model:
    """DeepSeek-V4.1-Flash-1214 model executing dense/attention on `device` with pluggable MoE & Engram."""

    def __init__(
        self,
        cfg: Config,
        dense: Mapping[str, tuple[str, tuple[int, ...], torch.Tensor]],
        moe: Any,
        engram: Any = None,
        *,
        exact_ties: bool = False,
    ) -> None:
        self.cfg = cfg
        self.moe = moe
        self.engram = engram
        self.exact_ties = bool(exact_ties)

        # Bind global tensors first to infer device.
        self.token_embd = _bind_tensor(dense, "token_embd.weight", (cfg.vocab, cfg.n), torch.bfloat16)
        self.device = self.token_embd.device
        self.output_norm = _bind_tensor(dense, "output_norm.weight", (cfg.n,), torch.float32)
        self.output = _bind_tensor(dense, "output.weight", (cfg.vocab, cfg.n), torch.bfloat16)

        gw = (cfg.heads * cfg.head) // cfg.groups
        self.layers: list[_LayerWeights] = []
        for l in range(cfg.layers):
            p = f"blk.{l}."
            lw = _LayerWeights(
                attn_norm=_bind_tensor(dense, p + "attn_norm.weight", (cfg.n,), torch.float32),
                attn_sinks=_bind_tensor(dense, p + "attn_sinks.weight", (cfg.heads,), torch.float32),
                q_a=_bind_tensor(dense, p + "attn_q_a.weight", (cfg.rank, cfg.n), torch.bfloat16),
                q_a_norm=_bind_tensor(dense, p + "attn_q_a_norm.weight", (cfg.rank,), torch.float32),
                q_b=_bind_tensor(dense, p + "attn_q_b.weight", (cfg.heads * cfg.head, cfg.rank), torch.bfloat16),
                kv=_bind_tensor(dense, p + "attn_kv.weight", (cfg.head, cfg.n), torch.bfloat16),
                kv_a_norm=_bind_tensor(dense, p + "attn_kv_a_norm.weight", (cfg.head,), torch.float32),
                out_a=_bind_tensor(dense, p + "attn_output_a.weight", (cfg.groups, cfg.out_rank, gw), torch.bfloat16),
                out_b=_bind_tensor(dense, p + "attn_output_b.weight", (cfg.n, cfg.groups * cfg.out_rank), torch.bfloat16),
                hc_attn_fn=_bind_tensor(dense, p + "hc_attn_fn.weight", (cfg.mix, cfg.hc * cfg.n)),
                hc_attn_base=_bind_tensor(dense, p + "hc_attn_base.weight", (cfg.mix,), torch.float32),
                hc_attn_scale=_bind_tensor(dense, p + "hc_attn_scale.weight", (3,), torch.float32),
                hc_ffn_fn=_bind_tensor(dense, p + "hc_ffn_fn.weight", (cfg.mix, cfg.hc * cfg.n)),
                hc_ffn_base=_bind_tensor(dense, p + "hc_ffn_base.weight", (cfg.mix,), torch.float32),
                hc_ffn_scale=_bind_tensor(dense, p + "hc_ffn_scale.weight", (3,), torch.float32),
                gate_inp=_bind_tensor(dense, p + "ffn_gate_inp.weight", (cfg.experts, cfg.n)),
                probs_b=_bind_tensor(dense, p + "exp_probs_b.bias", (cfg.experts,), torch.float32),
                ffn_norm=_bind_tensor(dense, p + "ffn_norm.weight", (cfg.n,), torch.float32),
            )
            if cfg.own_kv[l]:
                lw.comp_kv = _bind_tensor(dense, p + "attn_compressor_kv.weight", (cfg.head, cfg.n), torch.bfloat16)
                lw.comp_norm = _bind_tensor(dense, p + "attn_compressor_norm.weight", (cfg.head,), torch.float32)
                if cfg.compress_ratios[l] > 1:
                    lw.comp_gate = _bind_tensor(
                        dense, p + "attn_compressor_gate.weight", (cfg.head, cfg.n), torch.bfloat16
                    )
                lw.idx_k = _bind_tensor(dense, p + "indexer.attn_k.weight", (cfg.idx_head, cfg.head), torch.bfloat16)
                lw.idx_k_norm = _bind_tensor(dense, p + "indexer.k_norm.weight", (cfg.idx_head,), torch.float32)
            if cfg.own_idx[l]:
                lw.idx_q_b = _bind_tensor(
                    dense, p + "indexer.attn_q_b.weight", (cfg.idx_heads * cfg.idx_head, cfg.rank), torch.bfloat16
                )
                lw.idx_proj = _bind_tensor(dense, p + "indexer.proj.weight", (cfg.idx_heads, cfg.n), torch.bfloat16)
            if cfg.engram_slot[l] >= 0:
                lw.engram_kv = _bind_tensor(
                    dense, p + "engram_kv.weight", ((cfg.hc + 1) * cfg.n, cfg.engram_width), torch.bfloat16
                )
                lw.engram_gate = _bind_tensor(dense, p + "engram_gate.weight", (cfg.hc, cfg.n), torch.float32)
            self.layers.append(lw)

        # Precompute RoPE frequencies on device.
        self._freq_plain, self._mscale_plain = _rope_inv_freq(
            cfg.rot, cfg.rope_base, False, cfg.yarn_factor, cfg.ctx_orig, cfg.beta_fast, cfg.beta_slow, self.device
        )
        self._freq_yarn, self._mscale_yarn = _rope_inv_freq(
            cfg.rot, cfg.comp_base, True, cfg.yarn_factor, cfg.ctx_orig, cfg.beta_fast, cfg.beta_slow, self.device
        )

        # Preallocated small index buffers on device (avoid per-step allocations for decode).
        self._arange_bs = (
            torch.arange(max(cfg.cand_block, 1), dtype=torch.int64, device=self.device)
            if cfg.cand_block > 0
            else torch.zeros(1, dtype=torch.int64, device=self.device)
        )
        self._arange_top = torch.arange(cfg.idx_top, dtype=torch.int64, device=self.device)
        self._arange_cand = torch.arange(max(cfg.cand_blocks, 1), dtype=torch.int64, device=self.device)

        # Check once whether bf16 -> fp32 matmul (torch.mm with out_dtype=float32) works on this device.
        self._use_mm_out_f32 = self._probe_mm_out_f32()
        # Check once whether fp16 matmul works natively on this device (CUDA Tensor Cores: yes; some CPU builds: slower).
        self._use_fp16_indexer = self.device.type == "cuda"

        self._attn_scale = 1.0 / math.sqrt(cfg.head)
        self._idx_scale = 1.0 / math.sqrt(cfg.idx_heads * cfg.idx_head)
        self._engram_scale = 1.0 / math.sqrt(cfg.n)
        self._view_tap_map = {layer_id: idx for idx, layer_id in enumerate(VIEW_TAPS)}
        self._view_idx_map = {layer_id: idx for idx, layer_id in enumerate(VIEW_INDEX)}

    def _probe_mm_out_f32(self) -> bool:
        if self.device.type != "cuda":
            return False
        try:
            a = torch.zeros((2, 16), dtype=torch.bfloat16, device=self.device)
            b = torch.zeros((16, 2), dtype=torch.bfloat16, device=self.device)
            out = torch.mm(a, b, out_dtype=torch.float32)
            return out.dtype == torch.float32
        except Exception:
            return False

    def _bf16_linear(self, x_bf: torch.Tensor, w_bf: torch.Tensor) -> torch.Tensor:
        """BF16 matrix product returning float32.

        - On CUDA with `torch.mm(..., out_dtype=torch.float32)` (PyTorch 2.14+ / Blackwell):
          runs BF16 Tensor Core GEMM reading BF16 weights and writing FP32 output directly.
        - On CPU (where `aten::mm.dtype` is unavailable and BF16 linear falls back to FP32 BLAS):
          widens BF16 operands to FP32 so the FP32 accumulator is preserved without BF16 output
          truncation (matching CUDA `out_dtype=torch.float32` and layer.blood).
        - On CUDA without `out_dtype` support: falls back to `F.linear(x_bf, w_bf).float()`.
        """
        if self._use_mm_out_f32:
            if x_bf.ndim == 2:
                return torch.mm(x_bf, w_bf.t(), out_dtype=torch.float32)
            lead = x_bf.shape[:-1]
            y = torch.mm(x_bf.reshape(-1, x_bf.shape[-1]), w_bf.t(), out_dtype=torch.float32)
            return y.reshape(*lead, w_bf.shape[0])
        if self.device.type == "cpu":
            return F.linear(x_bf.to(torch.float32), w_bf.to(torch.float32))
        return F.linear(x_bf, w_bf).to(torch.float32)

    def _rope_cos_sin(self, positions: torch.Tensor, yarn: bool) -> tuple[torch.Tensor, torch.Tensor]:
        freq = self._freq_yarn if yarn else self._freq_plain
        angles = positions.to(torch.float32).unsqueeze(-1) * freq.unsqueeze(0)
        return torch.cos(angles), torch.sin(angles)

    def _hc_mix(
        self,
        x: torch.Tensor,
        w_fn: torch.Tensor,
        w_base: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step 1 / Step 11: hyper-connection pre [K,4], post [K,4], comb [K,4,4], and raw [K,24]."""
        cfg = self.cfg
        K = x.shape[0]
        x_flat = x.reshape(K, cfg.hc * cfg.n)
        x_normed = x_flat * _rms_scale(x_flat, cfg.eps)
        if w_fn.dtype == torch.bfloat16:
            raw = self._bf16_linear(x_normed.to(torch.bfloat16), w_fn)
        else:
            raw = F.linear(x_normed, w_fn)

        s0, s1, s2 = w_scale[0], w_scale[1], w_scale[2]
        pre = torch.sigmoid(raw[:, 0:4] * s0 + w_base[0:4]) + cfg.hc_eps
        post = torch.sigmoid(raw[:, 4:8] * s1 + w_base[4:8]) * 2.0

        # comb[k, src, dst] = raw[k, 8 + dst + 4*src] * s2 + base[8 + dst + 4*src]
        logits = raw[:, 8:24].reshape(K, 4, 4) * s2 + w_base[8:24].reshape(1, 4, 4)
        comb = torch.softmax(logits, dim=-1) + cfg.hc_eps
        # 2 * sinkhorn - 1 alternating column (dim=-2) and row (dim=-1) normalizations.
        eps = cfg.hc_eps
        for r in range(2 * cfg.sinkhorn - 1):
            dim = -2 if (r & 1) == 0 else -1
            comb = comb / (comb.sum(dim=dim, keepdim=True) + eps)
        return pre, post, comb, raw

    @staticmethod
    def hc_post(x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        """Step 10 / Step 14: x_new[dst] = y * post[dst] + sum_src x[src] * comb[src, dst]."""
        mixed = torch.bmm(comb.transpose(1, 2), x)
        return mixed + post.unsqueeze(-1) * y.unsqueeze(1)

    def embed(self, ids: torch.Tensor | Sequence[int]) -> torch.Tensor:
        """Embed token IDs into 4 identical residual streams [K, 4, n] float32."""
        if not isinstance(ids, torch.Tensor):
            ids_t = torch.tensor(ids, dtype=torch.int64, device=self.device)
        else:
            ids_t = ids.to(device=self.device, dtype=torch.int64)
        emb = self.token_embd[ids_t].to(torch.float32)  # [K, n]
        return emb.unsqueeze(1).expand(-1, self.cfg.hc, -1).contiguous()

    def _apply_engram(
        self,
        L: int,
        x: torch.Tensor,
        rows: torch.Tensor,
        probe: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Step 0: gated addition of projected Engram table rows to each stream."""
        cfg = self.cfg
        lw = self.layers[L]
        assert lw.engram_kv is not None and lw.engram_gate is not None
        K = x.shape[0]
        rows_bf = rows.to(device=self.device, dtype=torch.bfloat16)
        kv = self._bf16_linear(rows_bf, lw.engram_kv)  # [K, (HC + 1) * n]
        keys = kv[:, : cfg.hc * cfg.n].reshape(K, cfg.hc, cfg.n)
        val = kv[:, cfg.hc * cfg.n :].reshape(K, 1, cfg.n)

        a = _rms_norm(x, cfg.eps)
        b = _rms_norm(keys, cfg.eps)
        dot = ((a * b) * lw.engram_gate.unsqueeze(0)).sum(dim=-1, dtype=torch.float64).to(torch.float32)
        dot = dot * self._engram_scale  # [K, HC]
        mag = dot.abs().clamp_min(1e-6)
        root = torch.sqrt(mag)
        sign = torch.where(-dot > 0.0, -1.0, 1.0)
        gate = torch.sigmoid(root * sign)  # [K, HC]
        x_out = x + val * gate.unsqueeze(-1)

        if probe is not None:
            probe[f"engram_kv-{L}"] = kv
            probe[f"engram_dot-{L}"] = dot
            probe[f"engram_gate-{L}"] = gate
            probe[f"engram_out-{L}"] = x_out
        return x_out

    def _compress_rows(
        self,
        L: int,
        state: State,
        pos0: int,
        comp_kv_in: torch.Tensor,
        comp_gate_in: torch.Tensor | None,
        probe: dict[str, torch.Tensor] | None,
    ) -> None:
        """Step 5: pool every `ratio` tokens into compressed KV and index key rows."""
        cfg = self.cfg
        lw = self.layers[L]
        slot = cfg.kv_slot[L]
        r = cfg.compress_ratios[L]
        K = comp_kv_in.shape[0]
        st_kv = state.st_kv[slot]
        st_gate = state.st_gate[slot]
        st_cap = st_kv.shape[0]

        b_first = pos0 // r
        b_last_excl = (pos0 + K) // r
        n_blocks = b_last_excl - b_first

        if n_blocks > 0:
            if r == 1:
                pooled = comp_kv_in  # [K, head]
            else:
                assert comp_gate_in is not None
                lead = pos0 % r
                if lead > 0:
                    pre_pos = torch.arange(pos0 - lead, pos0, dtype=torch.int64, device=self.device) % st_cap
                    all_kv = torch.cat((st_kv[pre_pos], comp_kv_in), dim=0)
                    all_gate = torch.cat((st_gate[pre_pos], comp_gate_in), dim=0)
                else:
                    all_kv = comp_kv_in
                    all_gate = comp_gate_in
                use = n_blocks * r
                kv_blk = all_kv[:use].reshape(n_blocks, r, cfg.head)
                gate_blk = all_gate[:use].reshape(n_blocks, r, cfg.head)
                weights = torch.softmax(gate_blk, dim=1)
                pooled = (kv_blk * weights).sum(dim=1, dtype=torch.float64).to(torch.float32)

            assert lw.comp_norm is not None and lw.idx_k is not None and lw.idx_k_norm is not None
            lat = _rms_weight(pooled, lw.comp_norm, cfg.eps)
            if probe is not None:
                probe[f"comp_latent-{L}"] = lat
            lat_bf = lat.to(torch.bfloat16)
            ik = self._bf16_linear(lat_bf, lw.idx_k)
            ikn = _rms_weight(ik, lw.idx_k_norm, cfg.eps)

            blk_pos = torch.arange(b_first, b_last_excl, dtype=torch.int64, device=self.device) * r
            cos_b, sin_b = self._rope_cos_sin(blk_pos, yarn=True)
            ikn_rot = _apply_rope(ikn, cos_b, sin_b, cfg.rot, back=False)
            lat_rot = _apply_rope(lat, cos_b, sin_b, cfg.rot, back=False)

            state.comp[slot][b_first:b_last_excl] = lat_rot.to(torch.float16)
            state.index[slot][b_first:b_last_excl] = ikn_rot.to(torch.float16)

        # Save the latest min(K, st_cap) compressor inputs into the ring for rewind/next block.
        n_write = min(K, st_cap)
        start_k = K - n_write
        write_idx = torch.arange(pos0 + start_k, pos0 + K, dtype=torch.int64, device=self.device) % st_cap
        st_kv[write_idx] = comp_kv_in[start_k:]
        if comp_gate_in is not None:
            st_gate[write_idx] = comp_gate_in[start_k:]

    def _indexer_score_mat(
        self,
        iq: torch.Tensor,
        iw: torch.Tensor,
        keys_half: torch.Tensor,
    ) -> torch.Tensor:
        """One matrix product scoring `keys_half [R, idx_head]` against `iq [C, H, idx_head]`."""
        C, H, D = iq.shape
        R = keys_half.shape[0]
        if self._use_fp16_indexer:
            qk = torch.matmul(iq.to(torch.float16).reshape(C * H, D), keys_half.t())
            qk = F.relu(qk.to(torch.float32)).reshape(C, H, R)
        else:
            qk = torch.matmul(iq.reshape(C * H, D), keys_half.to(torch.float32).t())
            qk = F.relu(qk).reshape(C, H, R)
        return torch.bmm(iw.unsqueeze(1), qk).squeeze(1)  # [C, R]

    def _score_and_select(
        self,
        L: int,
        state: State,
        pos0: int,
        iq: torch.Tensor,
        iw: torch.Tensor,
        cand: torch.Tensor | None,
        probe: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Step 7: indexer scoring, candidate block selection, and ascending top-k row IDs."""
        cfg = self.cfg
        K = iq.shape[0]
        ratio = cfg.compress_ratios[L]
        slot = cfg.kv_slot[L]
        seen = (pos0 + K) // ratio
        pick = cfg.cand_src == L
        within = cfg.cand_src >= 0 and cfg.cand_src < L and cand is not None
        bs = max(cfg.cand_block, 1)
        nb_max = (seen + bs - 1) // bs if seen > 0 else 0

        need_score = (
            probe is not None
            or seen > cfg.idx_top
            or (pick and nb_max > cfg.cand_blocks)
        )

        if not need_score:
            sel = self._arange_top.unsqueeze(0).expand(K, cfg.idx_top).clone()
            if pick:
                cand_out = self._arange_cand[: cfg.cand_blocks].unsqueeze(0).expand(K, cfg.cand_blocks).clone()
            else:
                cand_out = cand
            return sel, cand_out

        # Per-token visible compressed row count: nv[t] = (pos0 + t + 1) // ratio.
        pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=self.device)
        nv = (pos_t + 1) // ratio  # [K]

        # Fast static-shape candidate path for layers after cand_src when seen > cand_blocks * bs
        # (and not dumping full scores or using exact_ties heap order). Reduces 210K rows down to
        # cand_blocks * bs (16,384) candidate rows per token.
        if within and probe is None and not self.exact_ties and nb_max > cfg.cand_blocks:
            assert cand is not None
            # For any token whose nb <= cand_blocks, all rows 0..nv-1 are eligible; for nb > cand_blocks,
            # cand[t] holds the sorted cand_blocks block IDs.
            cand_rows = cand.unsqueeze(-1) * bs + self._arange_bs.view(1, 1, bs)  # [K, CB, bs]
            cand_rows = cand_rows.reshape(K, cfg.cand_blocks * bs)  # [K, M_cand]
            valid = cand_rows < nv.unsqueeze(1)
            safe_rows = cand_rows.clamp(min=0, max=max(seen - 1, 0))

            # Chunk along K only when K is large (prefill) to bound temporary activation memory.
            M_cand = cand_rows.shape[1]
            max_chunk = max(1, (64 * 1024 * 1024) // max(1, cfg.idx_heads * M_cand))
            sel = torch.empty((K, cfg.idx_top), dtype=torch.int64, device=self.device)
            idx_table = state.index[slot]
            for c0 in range(0, K, max_chunk):
                c1 = min(K, c0 + max_chunk)
                ck = idx_table[safe_rows[c0:c1]]  # [C, M_cand, D] half
                iq_c = iq[c0:c1]
                iw_c = iw[c0:c1]
                if self._use_fp16_indexer:
                    qk = torch.bmm(iq_c.to(torch.float16), ck.transpose(1, 2)).to(torch.float32)
                else:
                    qk = torch.bmm(iq_c, ck.to(torch.float32).transpose(1, 2))
                sc = torch.bmm(iw_c.unsqueeze(1), F.relu(qk)).squeeze(1)  # [C, M_cand]
                sc = sc.masked_fill(~valid[c0:c1], _NEG_INF)
                top_pos = torch.topk(sc, cfg.idx_top, dim=-1, largest=True, sorted=True).indices
                chosen = cand_rows[c0:c1].gather(-1, top_pos)
                # Invalid slots get large sentinel (>= seen) so ascending sort puts valid rows first.
                chosen = torch.where(
                    sc.gather(-1, top_pos) > _NEG_INF, chosen, torch.full_like(chosen, max(seen, cfg.idx_top))
                )
                sel[c0:c1] = chosen.sort(dim=-1).values
            return sel, cand

        # Full scoring path: ONE matrix product per chunk against all `seen` visible index keys.
        # For decode (K <= 9, seen <= 210K): 9 * 32 * 210K * 4 = 242 MB -> always 1 single GEMM!
        # For prefill (large K): chunk K so working buffer stays <= 256 MB.
        idx_keys = state.index[slot][:seen]  # [seen, idx_head] float16
        max_chunk = max(1, (64 * 1024 * 1024) // max(1, cfg.idx_heads * max(seen, 1)))
        if K <= 9:
            max_chunk = K  # Guaranteed single GEMM for decode K = 1..9

        sel = torch.empty((K, cfg.idx_top), dtype=torch.int64, device=self.device)
        cand_out = (
            torch.empty((K, cfg.cand_blocks), dtype=torch.int64, device=self.device)
            if pick
            else cand
        )
        probe_scores = (
            torch.full((K, seen), _NEG_INF, dtype=torch.float32, device=self.device)
            if probe is not None
            else None
        )
        probe_blocks = (
            torch.full((K, max(nb_max, 1)), _FLT_MIN_NEG, dtype=torch.float32, device=self.device)
            if (probe is not None and pick)
            else None
        )

        row_ids = torch.arange(seen, dtype=torch.int64, device=self.device).unsqueeze(0)  # [1, seen]

        for c0 in range(0, K, max_chunk):
            c1 = min(K, c0 + max_chunk)
            C = c1 - c0
            nv_c = nv[c0:c1]  # [C]
            if seen > 0:
                sc = self._indexer_score_mat(iq[c0:c1], iw[c0:c1], idx_keys)  # [C, seen]
                sc = sc.masked_fill(row_ids >= nv_c.unsqueeze(1), _NEG_INF)
            else:
                sc = torch.empty((C, 0), dtype=torch.float32, device=self.device)

            if probe_scores is not None and seen > 0:
                probe_scores[c0:c1] = sc

            if pick:
                assert cand_out is not None
                if nb_max <= cfg.cand_blocks:
                    cand_out[c0:c1] = self._arange_cand[: cfg.cand_blocks].unsqueeze(0).expand(C, cfg.cand_blocks)
                    if probe_blocks is not None and seen > 0:
                        pad = nb_max * bs - seen
                        sc_pad = F.pad(sc, (0, pad), value=_FLT_MIN_NEG) if pad > 0 else sc
                        blk_sc = sc_pad.reshape(C, nb_max, bs).max(dim=-1).values
                        blk_sc = torch.where(blk_sc == _NEG_INF, torch.full_like(blk_sc, _FLT_MIN_NEG), blk_sc)
                        nb_c = (nv_c + bs - 1) // bs
                        last_b = (nv_c - 1).clamp(min=0) // bs
                        has_any = nv_c > 0
                        pin = torch.zeros_like(blk_sc)
                        pin.scatter_(1, last_b.unsqueeze(1), has_any.to(torch.float32).unsqueeze(1) * 1e30)
                        blk_sc = blk_sc + pin
                        probe_blocks[c0:c1, :nb_max] = blk_sc
                else:
                    pad = nb_max * bs - seen
                    sc_pad = F.pad(sc, (0, pad), value=_FLT_MIN_NEG) if pad > 0 else sc
                    blk_sc = sc_pad.reshape(C, nb_max, bs).max(dim=-1).values  # [C, nb_max]
                    blk_sc = torch.where(blk_sc == _NEG_INF, torch.full_like(blk_sc, _FLT_MIN_NEG), blk_sc)
                    # Pin newest valid block for each token with +1e30 (layer.blood line 1722).
                    last_b = (nv_c - 1).clamp(min=0) // bs
                    has_any = nv_c > 0
                    pin = torch.zeros_like(blk_sc)
                    pin.scatter_(1, last_b.unsqueeze(1), has_any.to(torch.float32).unsqueeze(1) * 1e30)
                    blk_sc = blk_sc + pin
                    if probe_blocks is not None:
                        probe_blocks[c0:c1, :nb_max] = blk_sc
                    # For tokens with nb_c <= cand_blocks, all blocks 0..cand_blocks-1 win anyway;
                    # masking b >= nb_c to -inf ensures only valid blocks win when nb_c > cand_blocks.
                    nb_c = (nv_c + bs - 1) // bs
                    if self.exact_ties:
                        nb_list = nb_c.detach().cpu().tolist()
                        for ti in range(C):
                            nb_i = int(nb_list[ti])
                            if nb_i <= cfg.cand_blocks:
                                cand_out[c0 + ti] = self._arange_cand[: cfg.cand_blocks]
                            else:
                                chosen_b = _top_rows_exact(blk_sc[ti], nb_i, cfg.cand_blocks)
                                cand_out[c0 + ti] = torch.tensor(chosen_b, dtype=torch.int64, device=self.device)
                    else:
                        b_idx = torch.arange(nb_max, dtype=torch.int64, device=self.device).unsqueeze(0)
                        blk_for_top = blk_sc.masked_fill(b_idx >= nb_c.unsqueeze(1), _NEG_INF)
                        top_b = torch.topk(blk_for_top, cfg.cand_blocks, dim=-1, largest=True, sorted=True).indices
                        top_b = top_b.sort(dim=-1).values
                        all_b = self._arange_cand[: cfg.cand_blocks].unsqueeze(0).expand(C, cfg.cand_blocks)
                        cand_out[c0:c1] = torch.where((nb_c <= cfg.cand_blocks).unsqueeze(1), all_b, top_b)
            elif within and nb_max > cfg.cand_blocks:
                # Mask rows outside cand[c0:c1] for tokens where nb_c > cand_blocks.
                assert cand is not None
                nb_c = (nv_c + bs - 1) // bs
                cand_mask = torch.zeros((C, nb_max), dtype=torch.bool, device=self.device)
                cand_clamped = cand[c0:c1].clamp(min=0, max=nb_max - 1)
                cand_mask.scatter_(1, cand_clamped, True)
                # Expand block mask to row mask [C, seen].
                row_allowed = cand_mask.unsqueeze(-1).expand(C, nb_max, bs).reshape(C, nb_max * bs)[:, :seen]
                row_allowed = row_allowed | (nb_c <= cfg.cand_blocks).unsqueeze(1)
                sc = sc.masked_fill(~row_allowed, _NEG_INF)

            if seen <= cfg.idx_top:
                sel[c0:c1] = self._arange_top.unsqueeze(0).expand(C, cfg.idx_top)
            elif self.exact_ties:
                nv_list = nv_c.detach().cpu().tolist()
                for ti in range(C):
                    nv_i = int(nv_list[ti])
                    if nv_i <= cfg.idx_top:
                        sel[c0 + ti] = self._arange_top
                    else:
                        chosen_r = _top_rows_exact(sc[ti], nv_i, cfg.idx_top)
                        sel[c0 + ti] = torch.tensor(chosen_r, dtype=torch.int64, device=self.device)
            else:
                top_r = torch.topk(sc, cfg.idx_top, dim=-1, largest=True, sorted=True).indices
                # Tokens with nv_c < idx_top get rows 0..idx_top-1 (attention masks id >= nv_c).
                top_r = top_r.sort(dim=-1).values
                all_r = self._arange_top.unsqueeze(0).expand(C, cfg.idx_top)
                sel[c0:c1] = torch.where((nv_c <= cfg.idx_top).unsqueeze(1), all_r, top_r)

        if probe is not None:
            probe[f"idx_score-{L}"] = probe_scores  # type: ignore[assignment]
            probe[f"comp_top_k_sorted-{L}"] = sel
            if probe_blocks is not None:
                probe[f"cand_block_score-{L}"] = probe_blocks

        return sel, cand_out

    def _attend(
        self,
        L: int,
        state: State,
        pos0: int,
        q: torch.Tensor,
        kv_half: torch.Tensor,
        sel: torch.Tensor | None,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
    ) -> torch.Tensor:
        """Step 8: joint softmax over window + chosen compressed rows + sink, then undo RoPE."""
        cfg = self.cfg
        lw = self.layers[L]
        K = q.shape[0]
        raw_cap = state.raw_cap
        ratio = cfg.compress_ratios[L]
        sinks = lw.attn_sinks.view(1, cfg.heads, 1)  # [1, H, 1]

        # Build the contiguous window-key buffer covering [w_pre_start, pos0 + K - 1]
        # before updating state.raw[L], so arbitrary batch sizes K (decode or prefill) work identically.
        w_pre_start = max(0, pos0 + 1 - cfg.window)
        if pos0 > w_pre_start:
            pre_idx = torch.arange(w_pre_start, pos0, dtype=torch.int64, device=self.device) % raw_cap
            full_win_half = torch.cat((state.raw[L][pre_idx], kv_half), dim=0)
        else:
            full_win_half = kv_half

        # Write the last min(K, raw_cap) keys into state.raw[L] ring.
        n_write = min(K, raw_cap)
        start_k = K - n_write
        write_idx = torch.arange(pos0 + start_k, pos0 + K, dtype=torch.int64, device=self.device) % raw_cap
        state.raw[L][write_idx] = kv_half[start_k:]

        # Process queries in chunks (1 chunk for all decode K <= 32; bounded memory for long prefill).
        chunk_size = 32 if K > 32 else K
        out = torch.empty_like(q)  # [K, heads, head] float32

        comp_table = state.comp[cfg.kv_slot[L]] if ratio != 0 else None
        seen_total = (pos0 + K) // ratio if ratio != 0 else 0

        for c0 in range(0, K, chunk_size):
            c1 = min(K, c0 + chunk_size)
            C = c1 - c0
            q_c = q[c0:c1]  # [C, H, D]
            p_start = pos0 + c0
            p_end = pos0 + c1 - 1
            w0 = max(0, p_start + 1 - cfg.window)
            k_win = full_win_half[w0 - w_pre_start : p_end + 1 - w_pre_start].to(torch.float32)  # [W, D]
            W = k_win.shape[0]

            s_win = torch.matmul(q_c, k_win.t()) * self._attn_scale  # [C, H, W]
            pos_q = torch.arange(p_start, p_end + 1, dtype=torch.int64, device=self.device).unsqueeze(1)  # [C, 1]
            pos_k = torch.arange(w0, p_end + 1, dtype=torch.int64, device=self.device).unsqueeze(0)  # [1, W]
            win_valid = (pos_k <= pos_q) & (pos_k > pos_q - cfg.window)  # [C, W]
            s_win = s_win.masked_fill(~win_valid.unsqueeze(1), _NEG_INF)

            sink_col = sinks.expand(C, cfg.heads, 1)

            if ratio != 0 and seen_total > 0:
                assert sel is not None and comp_table is not None
                sel_c = sel[c0:c1]  # [C, top_k]
                nv_c = (pos_q + 1) // ratio  # [C, 1]
                comp_valid = sel_c < nv_c  # [C, top_k]
                # Trim unused tail columns when seen_total < idx_top.
                M = min(cfg.idx_top, seen_total)
                sel_m = sel_c[:, :M]
                valid_m = comp_valid[:, :M]
                safe_sel = sel_m.clamp(min=0, max=seen_total - 1)
                k_comp = comp_table[safe_sel].to(torch.float32)  # [C, M, D]

                s_comp = torch.bmm(q_c, k_comp.transpose(1, 2)) * self._attn_scale  # [C, H, M]
                s_comp = s_comp.masked_fill(~valid_m.unsqueeze(1), _NEG_INF)

                logits_all = torch.cat((s_win, s_comp, sink_col), dim=-1)  # [C, H, W + M + 1]
                probs = torch.softmax(logits_all, dim=-1)
                p_win = probs[:, :, :W]
                p_comp = probs[:, :, W : W + M]
                acc = torch.matmul(p_win, k_win) + torch.bmm(p_comp, k_comp)
            else:
                logits_all = torch.cat((s_win, sink_col), dim=-1)  # [C, H, W + 1]
                probs = torch.softmax(logits_all, dim=-1)
                p_win = probs[:, :, :W]
                acc = torch.matmul(p_win, k_win)

            out[c0:c1] = _apply_rope(acc, cos_q[c0:c1].unsqueeze(1), sin_q[c0:c1].unsqueeze(1), cfg.rot, back=True)

        return out

    def attention_half(
        self,
        L: int,
        state: State,
        x: torch.Tensor,
        pre: torch.Tensor | None,
        pos0: int | None = None,
        sel: torch.Tensor | None = None,
        cand: torch.Tensor | None = None,
        engram_rows: torch.Tensor | None = None,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Steps 0..10 for layer L over any batch of K consecutive tokens starting at pos0.

        Usable for both decode (K = 1..9) and prefill (thousands of tokens).
        Does NOT mutate `state.length`; updates `state.raw[L]` and (when own_kv)
        `state.comp`/`state.index`/`state.st_kv`/`state.st_gate`.
        """
        cfg = self.cfg
        lw = self.layers[L]
        K = x.shape[0]
        if pos0 is None:
            pos0 = state.length

        # Step 0: Engram input on layers 1 and 14 (or configured ple.layers).
        if cfg.engram_slot[L] >= 0:
            if engram_rows is None and self.engram is not None:
                engram_rows = self.engram.rows(L)
            if engram_rows is not None:
                x = self._apply_engram(L, x, engram_rows, probe)

        # Step 1: Attention hyper-connection mixes.
        pre_a, post_a, comb_a, raw_a = self._hc_mix(x, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale)

        # Step 2: Attention input = weighted streams (layer 0: stream 0), then RMSNorm.
        if pre is None:
            cur = x[:, 0, :]
        else:
            cur = torch.bmm(pre.unsqueeze(1), x).squeeze(1)
        xa = _rms_weight(cur, lw.attn_norm, cfg.eps)
        xa_bf = xa.to(torch.bfloat16)

        if probe is not None:
            probe[f"hc_attn_pre-{L}"] = cur
            probe[f"attn_norm-{L}"] = xa
            probe[f"hc_mixes-{L}:0"] = raw_a

        # Step 3: Front projections (q_a, kv, compressor inputs, indexer weights).
        q_a = self._bf16_linear(xa_bf, lw.q_a)
        kv_raw = self._bf16_linear(xa_bf, lw.kv)

        comp_kv_in = self._bf16_linear(xa_bf, lw.comp_kv) if (cfg.own_kv[L] and lw.comp_kv is not None) else None
        comp_gate_in = (
            self._bf16_linear(xa_bf, lw.comp_gate)
            if (cfg.own_kv[L] and cfg.compress_ratios[L] > 1 and lw.comp_gate is not None)
            else None
        )

        # Step 4: qr_norm, kv_norm, RoPE on kv, store half floats in window ring (done in _attend).
        positions = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=self.device)
        yarn = cfg.compress_ratios[L] != 0
        cos_q, sin_q = self._rope_cos_sin(positions, yarn=yarn)

        qr = _rms_weight(q_a, lw.q_a_norm, cfg.eps)
        qr_bf = qr.to(torch.bfloat16)
        kv = _rms_weight(kv_raw, lw.kv_a_norm, cfg.eps)
        kv = _apply_rope(kv, cos_q, sin_q, cfg.rot, back=False)
        kv_half = kv.to(torch.float16)

        if probe is not None:
            probe[f"qr_norm-{L}"] = qr
            probe[f"kv-{L}"] = kv

        # Step 5: Compressor (own_kv layers).
        if cfg.own_kv[L]:
            assert comp_kv_in is not None
            self._compress_rows(L, state, pos0, comp_kv_in, comp_gate_in, probe)

        # Step 6: q_b + RoPE, and indexer queries + weights when scoring.
        q = self._bf16_linear(qr_bf, lw.q_b).reshape(K, cfg.heads, cfg.head)
        q = _apply_rope(q, cos_q.unsqueeze(1), sin_q.unsqueeze(1), cfg.rot, back=False)
        if probe is not None:
            probe[f"q-{L}"] = q

        # Step 7: Indexer scoring, candidate blocks, top-k rows (own_idx layers).
        if cfg.own_idx[L]:
            ratio = cfg.compress_ratios[L]
            seen = (pos0 + K) // ratio
            bs = max(cfg.cand_block, 1)
            nb_max = (seen + bs - 1) // bs if seen > 0 else 0
            pick = cfg.cand_src == L
            need_score = (
                probe is not None
                or seen > cfg.idx_top
                or (pick and nb_max > cfg.cand_blocks)
            )
            if need_score:
                assert lw.idx_q_b is not None and lw.idx_proj is not None
                iq = self._bf16_linear(qr_bf, lw.idx_q_b).reshape(K, cfg.idx_heads, cfg.idx_head)
                iq = _apply_rope(iq, cos_q.unsqueeze(1), sin_q.unsqueeze(1), cfg.rot, back=False)
                iw = self._bf16_linear(xa_bf, lw.idx_proj) * self._idx_scale
            else:
                iq = torch.empty((K, cfg.idx_heads, cfg.idx_head), dtype=torch.float32, device=self.device)
                iw = torch.empty((K, cfg.idx_heads), dtype=torch.float32, device=self.device)
            sel, cand = self._score_and_select(L, state, pos0, iq, iw, cand, probe)

        # Step 8: Attention (window + chosen compressed rows + sink, RoPE undone).
        att = self._attend(L, state, pos0, q, kv_half, sel, cos_q, sin_q)
        if probe is not None:
            probe[f"attn_derope-{L}"] = att

        # Step 9: Grouped output projection (8 groups) then out_b.
        gw = (cfg.heads * cfg.head) // cfg.groups
        att_bf = att.reshape(K, cfg.groups, gw).to(torch.bfloat16)
        # [groups, K, gw] @ [groups, gw, out_rank] -> [groups, K, out_rank] -> [K, groups * out_rank]
        if self.device.type == "cpu":
            out_a_bf = (
                torch.bmm(att_bf.to(torch.float32).transpose(0, 1), lw.out_a.to(torch.float32).transpose(1, 2))
                .transpose(0, 1)
                .to(torch.bfloat16)
            )
        else:
            out_a_bf = torch.bmm(att_bf.transpose(0, 1), lw.out_a.transpose(1, 2)).transpose(0, 1)
        out_a_bf = out_a_bf.reshape(K, cfg.groups * cfg.out_rank)
        y = self._bf16_linear(out_a_bf, lw.out_b)

        # Step 10: Hyper-connection post mix.
        x_out = self.hc_post(x, y, post_a, comb_a)

        if probe is not None:
            probe[f"attn_out-{L}"] = y
            probe[f"hc_attn_post-{L}"] = x_out

        return x_out, pre_a, sel, cand

    def route(
        self,
        L: int,
        x: torch.Tensor,
        pre_a: torch.Tensor,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Steps 11b + 12: FFN input collapse/norm and sqrt-softplus top-6 router."""
        cfg = self.cfg
        lw = self.layers[L]
        cur = torch.bmm(pre_a.unsqueeze(1), x).squeeze(1)
        xf = _rms_weight(cur, lw.ffn_norm, cfg.eps)
        xf_bf = xf.to(torch.bfloat16)
        xf_w = xf_bf.to(torch.float32)

        if lw.gate_inp.dtype == torch.bfloat16:
            router_logits = self._bf16_linear(xf_bf, lw.gate_inp)
        else:
            router_logits = F.linear(xf_w, lw.gate_inp)

        score = torch.sqrt(_softplus_router(router_logits))
        cand_key = score + lw.probs_b.unsqueeze(0)
        _, top_ids = torch.topk(cand_key, cfg.top_experts, dim=-1, largest=True, sorted=True)
        top_scores = score.gather(-1, top_ids)
        divisor = top_scores.sum(dim=-1, keepdim=True) + 1e-20
        top_w = (top_scores / divisor) * cfg.weights_scale

        if probe is not None:
            probe[f"hc_ffn_pre-{L}"] = cur
            probe[f"ffn_norm-{L}"] = xf
            probe[f"moe.x-{L}"] = xf_bf
            probe[f"moe.logits-{L}"] = router_logits
            probe[f"moe.experts-{L}"] = top_ids
            probe[f"moe.weights-{L}"] = top_w

        return xf_bf, top_ids, top_w

    def expert_half(
        self,
        L: int,
        x: torch.Tensor,
        pre_a: torch.Tensor,
        moe: Any = None,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Steps 11..14 for layer L over any batch of K tokens.

        Launches `moe.begin` before computing `hc_ffn` Sinkhorn mixes so cold CPU expert
        execution can overlap with the mix calculation.
        """
        lw = self.layers[L]
        m = self.moe if moe is None else moe

        xf_bf, top_ids, top_w = self.route(L, x, pre_a, probe=probe)
        m.begin(L, xf_bf, top_ids, top_w)
        pre_f, post_f, comb_f, raw_f = self._hc_mix(x, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale)
        moe_out = m.end()
        y = moe_out.to(torch.float32)
        x_out = self.hc_post(x, y, post_f, comb_f)

        if probe is not None:
            probe[f"hc_mixes-{L}:1"] = raw_f
            probe[f"moe.out-{L}"] = y
            probe[f"l_out-{L}"] = x_out

        return x_out, pre_f

    def head(
        self,
        x: torch.Tensor,
        pre: torch.Tensor,
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Final collapse, output RMSNorm, and vocab projection. Returns (logits [K, vocab], hidden [K, n] BF16)."""
        cur = torch.bmm(pre.unsqueeze(1), x).squeeze(1)
        xn = _rms_weight(cur, self.output_norm, self.cfg.eps)
        xn_bf = xn.to(torch.bfloat16)
        logits = self._bf16_linear(xn_bf, self.output)

        if probe is not None:
            probe["hc_out"] = cur
            probe["result_norm"] = xn
            probe["result_output"] = logits

        return logits, xn_bf

    @torch.no_grad()
    def step(
        self,
        state: State,
        ids: torch.Tensor | Sequence[int],
        probe: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, View]:
        """Run K (1..9) consecutive tokens of one chat through all layers and the output head."""
        cfg = self.cfg
        if isinstance(ids, torch.Tensor):
            if ids.ndim != 1:
                raise ValueError(f"ids must be 1D, got shape {tuple(ids.shape)}")
            K = int(ids.shape[0])
            ids_list = [int(v) for v in ids.detach().cpu().tolist()]
            ids_t = ids.to(device=self.device, dtype=torch.int64)
        else:
            ids_list = [int(v) for v in ids]
            K = len(ids_list)
            ids_t = torch.tensor(ids_list, dtype=torch.int64, device=self.device)

        if K < 1:
            raise ValueError("ids must contain at least 1 token")
        pos0 = state.length
        if pos0 + K > state.cap:
            raise ValueError(f"state capacity {state.cap} exceeded: pos0={pos0}, K={K}")

        # Kick off asynchronous Engram table reads before layer 0.
        if self.engram is not None and len(cfg.engram_layers) > 0:
            self.engram.start(ids_list, state.history())

        x = self.embed(ids_t)  # [K, 4, n] float32
        pre: torch.Tensor | None = None
        sel: torch.Tensor | None = None
        cand: torch.Tensor | None = None

        view_aux = torch.zeros((K, len(VIEW_TAPS), cfg.n), dtype=torch.bfloat16, device=self.device)
        view_index = torch.full((K, len(VIEW_INDEX), cfg.idx_top), NONE, dtype=torch.int32, device=self.device)
        pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=self.device).unsqueeze(1)

        for L in range(cfg.layers):
            tap_k = self._view_tap_map.get(L)
            if tap_k is not None:
                view_aux[:, tap_k, :] = x.mean(dim=1).to(torch.bfloat16)

            x, pre_a, sel, cand = self.attention_half(L, state, x, pre, pos0=pos0, sel=sel, cand=cand, probe=probe)

            idx_k = self._view_idx_map.get(L)
            if idx_k is not None and sel is not None:
                nv = (pos_t + 1) // cfg.compress_ratios[L]
                valid = sel < nv
                view_index[:, idx_k, :] = torch.where(
                    valid, sel.to(torch.int32), torch.full((K, cfg.idx_top), NONE, dtype=torch.int32, device=self.device)
                )

            x, pre = self.expert_half(L, x, pre_a, probe=probe)

        assert pre is not None
        logits, hidden_bf = self.head(x, pre, probe=probe)

        # Advance state position and token history.
        state.tokens.extend(ids_list)
        state.length = pos0 + K
        if state.length > state._high:
            state._high = state.length

        return logits, View(aux=view_aux, hidden=hidden_bf, index=view_index)


def layer_profile(cfg: Config, K: int = 1, pos: int = 210_000) -> list[dict[str, Any]]:
    """Compute dense weight + KV/index tensor bytes read and approximate op count per layer.

    Useful for CUDA roofline budgeting (excludes routed/shared MoE expert weights).
    """
    rows: list[dict[str, Any]] = []
    gw = (cfg.heads * cfg.head) // cfg.groups
    for L in range(cfg.layers):
        ratio = cfg.compress_ratios[L]
        own_kv = cfg.own_kv[L]
        own_idx = cfg.own_idx[L]
        has_engram = cfg.engram_slot[L] >= 0
        within = cfg.cand_src >= 0 and cfg.cand_src < L
        seen = (pos + K) // ratio if ratio > 0 else 0
        bs = max(cfg.cand_block, 1)
        nb = (seen + bs - 1) // bs if ratio > 0 else 0

        # Dense weights read (bytes):
        w_bytes = 0
        w_bytes += 2 * cfg.mix * (cfg.hc * cfg.n) * 4  # hc_attn_fn + hc_ffn_fn (F32)
        w_bytes += 2 * (cfg.mix + 3) * 4  # hc bases + scales
        w_bytes += (cfg.n + cfg.heads + cfg.rank + cfg.head + cfg.n + cfg.experts) * 4  # norms, sinks, bias
        w_bytes += cfg.experts * cfg.n * 4  # ffn_gate_inp (F32)
        w_bytes += (
            cfg.rank * cfg.n
            + cfg.heads * cfg.head * cfg.rank
            + cfg.head * cfg.n
            + cfg.groups * cfg.out_rank * gw
            + cfg.n * cfg.groups * cfg.out_rank
        ) * 2  # BF16 attention projections
        ops = 10  # hc_attn + attn_norm + q_a + kv + qr_norm + kv_norm + rope + q_b + out_a + out_b + hc_post
        ops += 10  # hc_ffn + ffn_norm + router + topk + hc_post (excludes sinkhorn unroll & moe)

        if has_engram:
            w_bytes += ((cfg.hc + 1) * cfg.n * cfg.engram_width) * 2 + (cfg.hc * cfg.n) * 4
            w_bytes += K * cfg.engram_width * 2  # engram table rows
            ops += 6
        if own_kv:
            w_bytes += (cfg.head * cfg.n) * 2 + cfg.head * 4
            if ratio > 1:
                w_bytes += (cfg.head * cfg.n) * 2
            w_bytes += (cfg.idx_head * cfg.head) * 2 + cfg.idx_head * 4
            ops += 6
        if own_idx:
            w_bytes += (cfg.idx_heads * cfg.idx_head * cfg.rank + cfg.idx_heads * cfg.n) * 2
            ops += 5

        # KV & Indexer cache bytes read (FP16):
        nk = min(pos + K, cfg.window + K - 1)
        kv_bytes = nk * cfg.head * 2
        if ratio > 0:
            nc = min(seen, cfg.idx_top)
            kv_bytes += K * nc * cfg.head * 2  # chosen compressed rows
        idx_bytes = 0
        if own_idx and (seen > cfg.idx_top or (cfg.cand_src == L and nb > cfg.cand_blocks)):
            if within and nb > cfg.cand_blocks:
                idx_bytes = K * cfg.cand_blocks * bs * cfg.idx_head * 2
            else:
                idx_bytes = seen * cfg.idx_head * 2
            ops += 4

        rows.append(
            {
                "layer": L,
                "kind": (
                    ("engram+" if has_engram else "")
                    + ("plain" if ratio == 0 else f"r{ratio}")
                    + ("+kv" if own_kv else "")
                    + ("+cand" if cfg.cand_src == L else ("+idx" if own_idx else ""))
                ),
                "weight_bytes": w_bytes,
                "kv_bytes": kv_bytes,
                "idx_bytes": idx_bytes,
                "total_bytes": w_bytes + kv_bytes + idx_bytes,
                "ops": ops,
            }
        )
    return rows
