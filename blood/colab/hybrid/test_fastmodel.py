"""Unit, parity, and PAIR4-hook tests for blood/colab/hybrid/fastmodel.py (CPU & CUDA)."""

from __future__ import annotations

import dataclasses
import gc
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from blood.colab import mode_b_bench as mb
from blood.colab import stage
from blood.colab.hybrid import reference as ref_mod
from blood.colab.hybrid.fast import FastDenseOps, FastKernels, QuantMatrix, SharedExpertFast, bind_dense
from blood.colab.hybrid.fastmodel import (
    FastIndexer,
    FastModel,
    FastModelGpuLaunch,
    FastModelHostLaunch,
)
from blood.colab.hybrid.model import Config, Model, State
from blood.colab.hybrid.test_model import (
    EXACT1_NPZ,
    SHORT_GGUF,
    RefEngram,
    RefMoe,
    _check_teacher_forcing,
    _prompt_tokens,
    _rel_err,
    read_gguf,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Item 1: Fused Indexer & Exact 32-bit Radix Top-K Tests
# ---------------------------------------------------------------------------

def _ref_score_full_f64(
    iq: torch.Tensor,
    iw: torch.Tensor,
    keys_fp16: torch.Tensor,
    seen: int,
    pos0: int,
    ratio: int,
    pick: bool,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    K, H, D = iq.shape
    iq64 = iq.to(torch.float64)
    iw64 = iw.to(torch.float64)
    k64 = keys_fp16[:seen].to(torch.float32).to(torch.float64)
    qk = torch.einsum("khd,rd->khr", iq64, k64)
    sc = (F.relu(qk) * iw64.unsqueeze(-1)).sum(dim=1)
    pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=iq.device)
    nv = (pos_t + 1) // ratio
    row_ids = torch.arange(seen, dtype=torch.int64, device=iq.device).unsqueeze(0)
    sc = sc.masked_fill(row_ids >= nv.unsqueeze(1), float("-inf"))
    blk_sc = None
    if pick:
        nb_max = (seen + bs - 1) // bs
        pad = nb_max * bs - seen
        flt_min_neg = -3.4028234663852886e+38
        sc_pad = F.pad(sc, (0, pad), value=flt_min_neg) if pad > 0 else sc
        blk_sc = sc_pad.reshape(K, nb_max, bs).max(dim=-1).values
        blk_sc = torch.where(torch.isneginf(blk_sc), torch.full_like(blk_sc, flt_min_neg), blk_sc)
        for t in range(K):
            nvt = int(nv[t].item())
            if nvt > 0:
                blk_sc[t, (nvt - 1) // bs] += 1e30
    return sc.to(torch.float32), (blk_sc.to(torch.float32) if blk_sc is not None else None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape_cfg", [
    (32, 128, 1024, 512, 8, 64, 1, 2000),
    (32, 128, 777, 512, 8, 70, 2, 1550),
    (2, 32, 130, 8, 4, 3, 1, 125),
])
def test_indexer_score_full_and_cand_parity(device: str, shape_cfg) -> None:
    H, D, R, top_k, bs, cb, ratio, pos0 = shape_cfg
    K = 5
    torch.manual_seed(123 + H)
    dev = torch.device(device)
    seen = (pos0 + K) // ratio
    n_rows = max(R, seen + 8)
    iq = torch.randn((K, H, D), dtype=torch.float32, device=dev) * 0.2
    iw = torch.randn((K, H), dtype=torch.float32, device=dev) * 0.2
    keys = (torch.randn((n_rows, D), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)

    idxer = FastIndexer(device=device, max_k=K, max_rows=n_rows, cand_blocks=cb, cand_block=bs)
    sc, blk = idxer.score_full(iq, iw, keys, seen=seen, pos0=pos0, ratio=ratio, pick=True, bs=bs)
    ref_sc, ref_blk = _ref_score_full_f64(iq, iw, keys, seen=seen, pos0=pos0, ratio=ratio, pick=True, bs=bs)

    finite = torch.isfinite(ref_sc)
    assert torch.equal(torch.isfinite(sc), finite)
    assert (sc[finite] - ref_sc[finite]).abs().max().item() < 1e-4

    assert blk is not None and ref_blk is not None
    nb_max = blk.shape[1]
    pin_mask = ref_blk > 1e20
    assert torch.equal(blk > 1e20, pin_mask)
    assert ((blk[pin_mask] - ref_blk[pin_mask]).abs() / ref_blk[pin_mask].abs()).max().item() < 1e-5
    non_pin = (~pin_mask) & (ref_blk > -1e37)
    assert (blk[non_pin] - ref_blk[non_pin]).abs().max().item() < 1e-4

    if nb_max > cb:
        cand_rad = idxer.topk_radix_sort(blk, cb, pos0=pos0, ratio=ratio, is_blocks=True, bs=bs)
        pos_t = torch.arange(pos0, pos0 + K, dtype=torch.int64, device=dev)
        nb_c = ((pos_t + 1) // ratio + bs - 1) // bs
        b_idx = torch.arange(nb_max, dtype=torch.int64, device=dev).unsqueeze(0)
        blk_masked = blk.masked_fill(b_idx >= nb_c.unsqueeze(1), float("-inf"))
        cand_ref = torch.topk(blk_masked, cb, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values.to(torch.int32)
        assert torch.equal(cand_rad, cand_ref)

        csc, crows = idxer.score_cand(iq, iw, keys, cand_rad, seen=seen, pos0=pos0, ratio=ratio, bs=bs)
        for t in range(K):
            nv_t = (pos0 + t + 1) // ratio
            r_t = crows[t].to(torch.int64)
            valid = (r_t >= 0) & (r_t < nv_t) & (r_t < seen)
            assert torch.equal(torch.isfinite(csc[t]), valid)
            assert (csc[t][valid] - sc[t][r_t[valid]]).abs().max().item() < 1e-5

        sel_cand_rad = idxer.topk_radix_sort(
            csc, top_k, pos0=pos0, ratio=ratio, is_blocks=False, bs=bs,
            row_map=crows, sentinel_val=max(seen, top_k),
        )
        top_pos = torch.topk(csc, top_k, dim=-1, largest=True, sorted=False).indices
        chosen = crows.gather(-1, top_pos)
        chosen = torch.where(csc.gather(-1, top_pos) > float("-inf"), chosen, torch.full_like(chosen, max(seen, top_k)))
        sel_cand_ref = chosen.sort(dim=-1).values.to(torch.int32)
        assert torch.equal(sel_cand_rad, sel_cand_ref)

    sel_rad = idxer.topk_radix_sort(sc, top_k, pos0=pos0, ratio=ratio, is_blocks=False, bs=bs)
    sel_ref = torch.topk(sc, top_k, dim=-1, largest=True, sorted=False).indices.sort(dim=-1).values.to(torch.int32)
    assert torch.equal(sel_rad, sel_ref)


@pytest.mark.parametrize("device", DEVICES)
def test_topk_radix_edge_cases(device: str) -> None:
    dev = torch.device(device)
    idxer = FastIndexer(device=device, max_k=4, max_rows=4096)
    N = 4096
    M = 512

    sc_zero = torch.zeros((4, N), dtype=torch.float32, device=dev)
    out = idxer.topk_radix_sort(sc_zero, M, pos0=N - 1, ratio=1)
    assert out.shape == (4, M)
    expected_ties = list(range(M))
    for t in range(4):
        vals = out[t].cpu().tolist()
        assert vals == expected_ties

    sc_tie = torch.full((3, N), -0.0, dtype=torch.float32, device=dev)
    sc_tie[:, :100] = torch.linspace(1.0, 2.0, 100, device=dev)
    sc_tie[:, 100:600] = -1.5
    sc_tie[:, 600:900] = 0.0
    out2 = idxer.topk_radix_sort(sc_tie, M, pos0=N - 1, ratio=1)
    for t in range(3):
        vals = out2[t].cpu().tolist()
        assert len(set(vals)) == M and vals == sorted(vals)
        assert set(range(100)).issubset(set(vals))
        assert set(range(100, 600)).isdisjoint(set(vals))

    out3 = idxer.topk_radix_sort(sc_zero, M, pos0=100, ratio=1)
    expected = torch.arange(M, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, M)
    assert torch.equal(out3, expected)


# ---------------------------------------------------------------------------
# Item 2: Synthetic & Short-Fixture Full FastModel vs Model Parity
# ---------------------------------------------------------------------------

class _TinyMoe:
    """Deterministic BF16 MoE stub exercising begin/end and routing weights."""
    def __init__(self, layers: int, n: int, device: torch.device):
        torch.manual_seed(999)
        self.w = [torch.randn((n, n), dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(n)) for _ in range(layers)]
        self._out: torch.Tensor | None = None

    def begin(self, L: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> None:
        # Weighted mix of expert IDs so routing differences show up immediately!
        scale = (w * (1.0 + (ids.to(torch.float32) % 7) * 0.05)).sum(dim=-1, keepdim=True)
        y = F.linear(x.to(torch.float32), self.w[L].to(torch.float32)) * scale
        self._out = y.to(torch.bfloat16)

    def end(self) -> torch.Tensor:
        assert self._out is not None
        r = self._out
        self._out = None
        return r


class _TinyEngram:
    def __init__(self, cfg: Config, device: torch.device):
        torch.manual_seed(777)
        self.cfg = cfg
        self.device = device
        self.tables = {
            L: (torch.randn((256, cfg.engram_width), dtype=torch.float32, device=device) * 0.1).to(torch.bfloat16)
            for L in cfg.engram_layers
        }
        self._cur: dict[int, torch.Tensor] = {}

    def start(self, ids, history) -> None:
        idx = torch.tensor([int(x) % 256 for x in ids], dtype=torch.int64, device=self.device)
        self._cur = {L: tbl[idx] for L, tbl in self.tables.items()}

    def rows(self, L: int) -> torch.Tensor:
        return self._cur[L]


def _make_synthetic_short_cfg_and_dense(device: str, **changes) -> tuple[Config, dict[str, tuple[str, tuple[int, ...], torch.Tensor]]]:
    """Build a 10-layer short-shape model exercising Engram, ratio-2/1 compressor, cand_src, and within-cand."""
    dev = torch.device(device)
    torch.manual_seed(2026)
    cfg = Config(
        layers=10, n=64, vocab=128, ff=96, experts=64, top_experts=6, weights_scale=1.5,
        heads=4, head=64, rank=32, groups=2, out_rank=16, window=8,
        idx_heads=2, idx_head=32, idx_top=8, cand_src=6, cand_blocks=3, cand_block=4,
        hc=4, sinkhorn=20, hc_eps=1e-6, eps=1e-20, rot=8, rope_base=10000.0, comp_base=160000.0,
        yarn_factor=16.0, ctx_orig=65536, beta_fast=32.0, beta_slow=1.0,
        compress_ratios=(0, 0, 2, 2, 2, 2, 1, 1, 1, 1),
        kv_source_layers=(2, 6),
        idx_source_layers=(2, 6, 8),
        engram_layers=(1, 2),
        row_width=32, gram=4, hashes=8, pad=0,
        swiglu_clamp_exp=(10.0,) * 10, swiglu_clamp_shexp=(10.0,) * 10,
        kv_src=(-1, -1, 2, 2, 2, 2, 6, 6, 6, 6),
        topk_src=(-1, -1, 2, 2, 2, 2, 6, 6, 8, 8),
        kv_slot=(-1, -1, 0, 0, 0, 0, 1, 1, 1, 1),
        own_kv=(False, False, True, False, False, False, True, False, False, False),
        own_idx=(False, False, True, False, False, False, True, False, True, False),
        engram_slot=(-1, 0, 1, -1, -1, -1, -1, -1, -1, -1),
        engram_multipliers=(), engram_head_vocab_sizes=(), engram_head_offsets=(),
    )
    cfg = dataclasses.replace(cfg, **changes)
    gw = (cfg.heads * cfg.head) // cfg.groups
    dense: dict[str, tuple[str, tuple[int, ...], torch.Tensor]] = {}

    def add_bf16(name: str, rows: int, cols: int, scale: float = 0.08):
        t = (torch.randn((rows, cols), dtype=torch.float32, device=dev) * scale).to(torch.bfloat16)
        dense[name] = ("BF16", (cols, rows), t)

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.08, bias: float = 0.0):
        t = torch.randn(shape, dtype=torch.float32, device=dev) * scale + bias
        ggml = (shape[1], shape[0]) if len(shape) == 2 else shape
        dense[name] = ("F32", ggml, t)

    add_bf16("token_embd.weight", cfg.vocab, cfg.n, 0.2)
    add_f32("output_norm.weight", (cfg.n,), 0.1, 1.0)
    add_bf16("output.weight", cfg.vocab, cfg.n, 0.08)

    for L in range(cfg.layers):
        p = f"blk.{L}."
        add_f32(p + "hc_attn_fn.weight", (cfg.mix, cfg.hc * cfg.n), 0.05)
        add_f32(p + "hc_attn_base.weight", (cfg.mix,), 0.1)
        add_f32(p + "hc_attn_scale.weight", (3,), 0.05, 0.2)
        add_f32(p + "attn_norm.weight", (cfg.n,), 0.1, 1.0)
        add_bf16(p + "attn_q_a.weight", cfg.rank, cfg.n)
        add_f32(p + "attn_q_a_norm.weight", (cfg.rank,), 0.1, 1.0)
        add_bf16(p + "attn_q_b.weight", cfg.heads * cfg.head, cfg.rank)
        add_bf16(p + "attn_kv.weight", cfg.head, cfg.n)
        add_f32(p + "attn_kv_a_norm.weight", (cfg.head,), 0.1, 1.0)
        add_f32(p + "attn_sinks.weight", (cfg.heads,), 0.1)
        add_bf16(p + "attn_output_a.weight", cfg.groups * cfg.out_rank, gw)
        add_bf16(p + "attn_output_b.weight", cfg.n, cfg.groups * cfg.out_rank)
        add_f32(p + "hc_ffn_fn.weight", (cfg.mix, cfg.hc * cfg.n), 0.05)
        add_f32(p + "hc_ffn_base.weight", (cfg.mix,), 0.1)
        add_f32(p + "hc_ffn_scale.weight", (3,), 0.05, 0.2)
        add_f32(p + "ffn_norm.weight", (cfg.n,), 0.1, 1.0)
        add_f32(p + "ffn_gate_inp.weight", (cfg.experts, cfg.n), 0.08)
        add_f32(p + "exp_probs_b.bias", (cfg.experts,), 0.05)
        if cfg.engram_slot[L] >= 0:
            add_bf16(p + "engram_kv.weight", (cfg.hc + 1) * cfg.n, cfg.engram_width, 0.05)
            add_f32(p + "engram_gate.weight", (cfg.hc, cfg.n), 0.1, 1.0)
        if cfg.own_kv[L]:
            add_bf16(p + "attn_compressor_kv.weight", cfg.head, cfg.n)
            if cfg.compress_ratios[L] > 1:
                add_bf16(p + "attn_compressor_gate.weight", cfg.head, cfg.n)
            add_f32(p + "attn_compressor_norm.weight", (cfg.head,), 0.1, 1.0)
            add_bf16(p + "indexer.attn_k.weight", cfg.idx_head, cfg.head)
            add_f32(p + "indexer.k_norm.weight", (cfg.idx_head,), 0.1, 1.0)
        if cfg.own_idx[L]:
            add_bf16(p + "indexer.attn_q_b.weight", cfg.idx_heads * cfg.idx_head, cfg.rank)
            add_bf16(p + "indexer.proj.weight", cfg.idx_heads, cfg.n)
    return cfg, dense


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("K", [1, 2, 9])
def test_fastmodel_vs_model_full_step_and_probe(device: str, K: int) -> None:
    cfg, dense = _make_synthetic_short_cfg_and_dense(device)
    dev = torch.device(device)
    moe_ref = _TinyMoe(cfg.layers, cfg.n, dev)
    moe_fm = _TinyMoe(cfg.layers, cfg.n, dev)
    eng = _TinyEngram(cfg, dev)

    ref_m = Model(cfg, dense, moe_ref, eng, exact_ties=False)
    # Match CPU FP32 indexer precision on CUDA too so scores match tightly
    ref_m._use_fp16_indexer = False
    fm = FastModel(cfg, dense, moe_fm, eng, exact_ties=False, dense_format="bf16", max_k=9, max_index_rows=256)

    seq = [(i * 37 + 5) % cfg.vocab for i in range(54)]
    st_ref = State(cfg, cap=128, device=device)
    st_fm = State(cfg, cap=128, device=device)

    ref_logits, fm_logits = [], []
    last_pr_ref: dict[str, torch.Tensor] = {}
    last_pr_fm: dict[str, torch.Tensor] = {}
    for i in range(0, len(seq), K):
        chunk = seq[i : i + K]
        pr_r = {} if i + K >= len(seq) else None
        pr_f = {} if i + K >= len(seq) else None
        lr, vr = ref_m.step(st_ref, chunk, probe=pr_r)
        lf, vf = fm.step(st_fm, chunk, probe=pr_f)
        ref_logits.append(lr.cpu())
        fm_logits.append(lf.cpu())
        assert torch.equal(vf.index, vr.index)
        if pr_r is not None and pr_f is not None:
            last_pr_ref, last_pr_fm = pr_r, pr_f

    rl = torch.cat(ref_logits, dim=0)
    fl = torch.cat(fm_logits, dim=0)
    res = _check_teacher_forcing(rl.numpy(), fl.numpy())
    assert len(res["over_3x"]) == 0, f"K={K} device={device} over_3x={res['over_3x'][:5]}"
    assert res["top1"] >= 0.95 and res["kl"] < 5e-3, f"K={K} device={device} res={res}"
    # Layer 0..2 exactness (before multi-layer router-tie amplification)
    for key in ("engram_out-1", "engram_out-2", "comp_latent-2", "l_out-0"):
        assert _rel_err(last_pr_fm[key], last_pr_ref[key]) < 1e-3, f"{key} err={_rel_err(last_pr_fm[key], last_pr_ref[key])}"
    assert _rel_err(last_pr_fm["result_output"], last_pr_ref["result_output"]) < 5e-2

    # Verify bitwise rewind + replay on FastModel (exact self-consistency!)
    st_fm.rewind(st_fm.length - 9)
    tail = seq[-9:]
    lf_rw1, _ = fm.step(st_fm, tail)
    st_fm.rewind(st_fm.length - 9)
    lf_rw2, _ = fm.step(st_fm, tail)
    assert torch.equal(lf_rw1.view(torch.int32), lf_rw2.view(torch.int32))


@pytest.mark.parametrize("device", DEVICES)
def test_pair4_prepacked_hook_all_consumers(device: str) -> None:
    """Verify ("PAIR4", shape, QuantMatrix) hook in FastEngine.bind_all, FastDenseOps, SharedExpertFast, FastModel."""
    cfg, dense = _make_synthetic_short_cfg_and_dense(device)
    dev = torch.device(device)
    fk = FastKernels(device=device, max_k=9)

    # Pre-pack q_b, out_a, out_b (and shared experts for FastEngine/FastDenseOps/SharedExpertFast)
    dense_p4 = dict(dense)
    gw = (cfg.heads * cfg.head) // cfg.groups
    for L in range(cfg.layers):
        p = f"blk.{L}."
        for name, groups in (("attn_q_b.weight", 1), ("attn_output_a.weight", cfg.groups), ("attn_output_b.weight", 1)):
            _, orig_shape, t = dense[p + name]
            if groups > 1:
                qm = fk.pack_dense(t.reshape(groups, cfg.out_rank, gw).contiguous(), "pair4")
            else:
                qm = fk.pack_dense(t.contiguous(), "pair4")
            dense_p4[p + name] = ("PAIR4", orig_shape, qm)

    moe = _TinyMoe(cfg.layers, cfg.n, dev)
    eng = _TinyEngram(cfg, dev)
    # Must raise if dense_format != "pair4"
    with pytest.raises(ValueError, match="PAIR4"):
        FastModel(cfg, dense_p4, moe, eng, dense_format="bf16")

    fm_p4 = FastModel(cfg, dense_p4, moe, eng, dense_format="pair4", max_k=9, max_index_rows=128)
    # Verify exact object identity (zero second packing!)
    assert fm_p4._qm_qb[0] is dense_p4["blk.0.attn_q_b.weight"][2]
    assert fm_p4._qm_out_a[0] is dense_p4["blk.0.attn_output_a.weight"][2]
    assert fm_p4._qm_out_b[0] is dense_p4["blk.0.attn_output_b.weight"][2]
    st = State(cfg, cap=64, device=device)
    lg, _ = fm_p4.step(st, [1, 2, 3])
    assert lg.shape == (3, cfg.vocab) and torch.isfinite(lg).all()

    # Also test FastEngine.bind_all, FastDenseOps, and SharedExpertFast with PAIR4 entries
    n, ff, experts = 64, 96, 16
    layout_dense = {}
    for name, (rows, cols) in mb.dense_shapes(n, ff, experts, **mb.TINY).items():
        ggml_shape = (cols,) if rows == 1 else (cols, rows)
        if rows == 1:
            t = torch.ones((cols,), dtype=torch.float32, device=dev)
            layout_dense[f"blk.0.{name}"] = ("F32", ggml_shape, t)
        else:
            t = (torch.randn((rows, cols), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16)
            layout_dense[f"blk.0.{name}"] = ("BF16", ggml_shape, t)
    # Replace shared gate + out_b with pre-packed PAIR4
    for name in ("attn_output_b.weight", "ffn_gate_shexp.weight"):
        _, shape, t = layout_dense[f"blk.0.{name}"]
        layout_dense[f"blk.0.{name}"] = ("PAIR4", shape, fk.pack_dense(t, "pair4"))

    layout = stage.StageLayout(
        meta={"n": n, "ff": ff, "layers": 1, "experts": experts, "H": 4, "format": "r3", "expert_bytes": mb.expert_size(n, ff)},
        rank=[list(range(experts))],
        cold=[torch.zeros((experts - 4, mb.expert_size(n, ff)), dtype=torch.uint8)],
        hot=[torch.zeros((4, mb.expert_size(n, ff)), dtype=torch.uint8, device=dev)],
        dense=layout_dense,
        stats={},
        engram_path=None,
    )
    with pytest.raises(ValueError, match="PAIR4"):
        bind_dense(layout, fk, dense_format="bf16")
    with pytest.raises(ValueError, match="PAIR4"):
        SharedExpertFast(layout, dense_format="bf16", fk=fk)
    with pytest.raises(ValueError, match="PAIR4"):
        FastDenseOps(layout, dense_format="bf16", fk=fk)

    params, _, _ = bind_dense(layout, fk, dense_format="pair4")
    assert params[0]["attn_output_b.weight"] is layout_dense["blk.0.attn_output_b.weight"][2]
    sh = SharedExpertFast(layout, dense_format="pair4", fk=fk)
    assert sh.weights[0][0] is layout_dense["blk.0.ffn_gate_shexp.weight"][2]
    fdo = FastDenseOps(layout, dense_format="pair4", fk=fk)
    assert fdo.params[0]["attn_output_b.weight"] is layout_dense["blk.0.attn_output_b.weight"][2]


# ---------------------------------------------------------------------------
# Item 2b: Short GGUF Fixture Parity against Model & exact1.npz (K=1, 2, 9)
# ---------------------------------------------------------------------------

def _load_short_both(gguf_path: Path, device: str, exact_ties: bool = False):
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
    eng_table = torch.from_numpy(np.frombuffer(eng_raw, dtype="<u2").copy()).view(torch.bfloat16).reshape(eng_shape[1], eng_shape[0])
    eng_r = RefEngram(cfg, eng_table, meta["deepseek41.engram.token_map"], device=device)
    eng_f = RefEngram(cfg, eng_table, meta["deepseek41.engram.token_map"], device=device)
    moe_r = RefMoe(cfg, raw_tensors, device=device, quant_act=True)
    moe_f = RefMoe(cfg, raw_tensors, device=device, quant_act=True)
    m_ref = Model(cfg, dense, moe_r, eng_r, exact_ties=exact_ties)
    m_fm = FastModel(cfg, dense, moe_f, eng_f, exact_ties=exact_ties, dense_format="bf16", max_k=9, max_index_rows=512)
    return cfg, m_ref, m_fm


_SHORT_GGUF = Path(os.environ.get("BUSBAR_SHORT_GGUF", str(SHORT_GGUF)))
_EXACT1_NPZ = Path(os.environ.get("BUSBAR_EXACT1_NPZ", str(EXACT1_NPZ)))


@pytest.mark.skipif(not (_SHORT_GGUF.exists() and _EXACT1_NPZ.exists()), reason="ds1214-short.gguf or exact1.npz missing")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("K", [1, 2, 9])
def test_short_fixture_teacher_forced_parity(device: str, K: int) -> None:
    """Item 2: Teacher-forced parity on short fixture vs Model at K=1, 2, 9 (CPU & CUDA)."""
    ref = np.load(_EXACT1_NPZ)
    prompt = ref["prompt"].tolist()
    ref_toks = ref["tokens"].tolist()
    seq = (prompt + ref_toks[:-1])[:90]  # 90 tokens = 10*9, exercises window, comp, cand blocks

    cfg, m_ref, m_fm = _load_short_both(_SHORT_GGUF, device=device, exact_ties=False)
    st_r = State(cfg, cap=128, device=device)
    st_f = State(cfg, cap=128, device=device)

    out_r, out_f = [], []
    for i in range(0, len(seq), K):
        chunk = seq[i : i + K]
        lr, vr = m_ref.step(st_r, chunk)
        lf, vf = m_fm.step(st_f, chunk)
        out_r.append(lr.cpu().numpy())
        out_f.append(lf.cpu().numpy())

    arr_r = np.concatenate(out_r, axis=0)
    arr_f = np.concatenate(out_f, axis=0)
    res = _check_teacher_forcing(arr_r, arr_f)
    assert len(res["over_3x"]) == 0, f"short fixture K={K} {device} over_3x: {res['over_3x'][:5]}"
    assert res["top1"] >= 0.95 and res["kl"] < 0.01, f"short fixture K={K} {device}: {res}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for C dispatch")
@pytest.mark.parametrize("dense_format", ["bf16", "pair4"])
@pytest.mark.parametrize("K", [1, 4])
def test_c_dispatch_bit_identical(dense_format: str, K: int) -> None:
    """FastModel C-level cuLaunchKernel dispatcher must be bit-identical to Python dispatch."""
    cfg, dense = _make_synthetic_short_cfg_and_dense("cuda")
    dev = torch.device("cuda")
    moe_py = _TinyMoe(cfg.layers, cfg.n, dev)
    moe_cd = _TinyMoe(cfg.layers, cfg.n, dev)
    eng = _TinyEngram(cfg, dev)

    fm_py = FastModel(cfg, dense, moe_py, eng, dense_format=dense_format, max_k=9, max_index_rows=256, use_c_dispatch=False)
    fm_cd = FastModel(cfg, dense, moe_cd, eng, dense_format=dense_format, max_k=9, max_index_rows=256, use_c_dispatch=True)
    assert fm_cd._c_dispatch is not None

    seq = [(i * 37 + 5) % cfg.vocab for i in range(48)]
    st_py = State(cfg, cap=128, device="cuda")
    st_cd = State(cfg, cap=128, device="cuda")
    for i in range(0, len(seq), K):
        chunk = seq[i : i + K]
        lp, vp = fm_py.step(st_py, chunk)
        lc, vc = fm_cd.step(st_cd, chunk)
        assert torch.equal(lp.view(torch.int32), lc.view(torch.int32)), f"logits mismatch at i={i} {dense_format} K={K}"
        assert torch.equal(vp.hidden.view(torch.int16), vc.hidden.view(torch.int16))
        assert torch.equal(vp.aux.view(torch.int16), vc.aux.view(torch.int16))
        assert torch.equal(vp.index, vc.index)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Tensor Core indexer")
@pytest.mark.parametrize("K", [1, 5, 9])
def test_indexer_tc_parity(K: int) -> None:
    """Tensor Core m16n8k16 indexer must match FP16 Model._indexer_score_mat tightly and FP64 closely."""
    H, D, top_k, bs, cb, ratio, pos0 = 32, 128, 512, 8, 64, 1, 2040
    seen = (pos0 + K) // ratio
    torch.manual_seed(777 + K)
    dev = torch.device("cuda")
    iq = torch.randn((K, H, D), dtype=torch.float32, device=dev) * 0.2
    iw = torch.randn((K, H), dtype=torch.float32, device=dev) * 0.2
    keys = (torch.randn((seen + 16, D), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)

    idx_tc = FastIndexer(device="cuda", max_k=K, max_rows=seen + 16, cand_blocks=cb, cand_block=bs, fp16_tc=True)
    sc_tc, blk_tc = idx_tc.score_full(iq, iw, keys, seen=seen, pos0=pos0, ratio=ratio, pick=True, bs=bs)
    ref_sc, ref_blk = _ref_score_full_f64(iq.to(torch.float16).to(torch.float32), iw, keys, seen=seen, pos0=pos0, ratio=ratio, pick=True, bs=bs)

    finite = torch.isfinite(ref_sc)
    assert torch.equal(torch.isfinite(sc_tc), finite)
    assert (sc_tc[finite] - ref_sc[finite]).abs().max().item() < 1e-4
    assert blk_tc is not None and ref_blk is not None
    pin_mask = ref_blk > 1e20
    assert torch.equal(blk_tc > 1e20, pin_mask)
    non_pin = (~pin_mask) & (ref_blk > -1e37)
    assert (blk_tc[non_pin] - ref_blk[non_pin]).abs().max().item() < 1e-4

    cand_rad = idx_tc.topk_radix_sort(blk_tc, cb, pos0=pos0, ratio=ratio, is_blocks=True, bs=bs)
    csc, crows = idx_tc.score_cand(iq, iw, keys, cand_rad, seen=seen, pos0=pos0, ratio=ratio, bs=bs)
    for t in range(K):
        nv_t = (pos0 + t + 1) // ratio
        r_t = crows[t].to(torch.int64)
        valid = (r_t >= 0) & (r_t < nv_t) & (r_t < seen)
        assert torch.equal(torch.isfinite(csc[t]), valid)
        assert (csc[t][valid] - sc_tc[t][r_t[valid]]).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Split-KV attention")
@pytest.mark.parametrize("K", [1, 2])
def test_attention_split_kv_parity(K: int) -> None:
    """Split-KV attention_fm_split_p1/p2 must match single-pass attention_fm to < 1e-5."""
    import ctypes
    from blood.colab.hybrid.fastmodel import FastModelGpuLaunch, _ptr
    from blood.colab.hybrid.fast import make_rope_freqs

    torch.manual_seed(321 + K)
    dev = torch.device("cuda")
    heads, head, rot, window, ring_len, top_k = 64, 512, 64, 128, 160, 512
    pos0, ratio, seen_total = 200000, 1, 200000 + K
    q = torch.randn((K, heads, head), dtype=torch.float32, device=dev) * 0.2
    raw_k = (torch.randn((ring_len, head), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)
    comp_k = (torch.randn((1024, head), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)
    sel = torch.randint(0, 1024, (K, top_k), dtype=torch.int32, device=dev)
    sinks = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.5
    freqs_np, mscale = make_rope_freqs(rot, yarn=True)
    freqs = torch.from_numpy(freqs_np).to(dev)

    launch = FastModelGpuLaunch()
    out_ref = torch.empty((K, heads, head), dtype=torch.float32, device=dev)
    out_bf_ref = torch.empty((K, heads, head), dtype=torch.bfloat16, device=dev)
    q_ref = torch.empty((K, heads * head), dtype=torch.int8, device=dev)
    u_ref = torch.empty((K, heads * (head // 32)), dtype=torch.float32, device=dev)
    s_ref = torch.empty((K, heads * (head // 32)), dtype=torch.int32, device=dev)
    launch.launch(
        "attention_fm", (heads, K, 1), (256, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(head), ctypes.c_int64(pos0),
        ctypes.c_int(window), ctypes.c_int(ring_len), ctypes.c_int(ratio), ctypes.c_int(seen_total),
        _ptr(q), _ptr(raw_k), _ptr(comp_k), _ptr(sel), ctypes.c_int(top_k),
        _ptr(sinks), _ptr(freqs), ctypes.c_float(mscale), ctypes.c_int(rot),
        _ptr(out_bf_ref), _ptr(out_ref), _ptr(q_ref), _ptr(u_ref), _ptr(s_ref),
    )

    splits = 4
    pt = torch.empty((K, heads, splits), dtype=torch.float32, device=dev)
    pl = torch.empty((K, heads, splits), dtype=torch.float32, device=dev)
    pa = torch.empty((K, heads, splits, head), dtype=torch.float32, device=dev)
    out_sp = torch.empty_like(out_ref)
    out_bf_sp = torch.empty_like(out_bf_ref)
    q_sp = torch.empty_like(q_ref)
    u_sp = torch.empty_like(u_ref)
    s_sp = torch.empty_like(s_ref)
    launch.launch(
        "attention_fm_split_p1", (heads, splits, K), (128, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(splits), ctypes.c_int64(pos0),
        ctypes.c_int(window), ctypes.c_int(ring_len), ctypes.c_int(ratio), ctypes.c_int(seen_total),
        _ptr(q), _ptr(raw_k), _ptr(comp_k), _ptr(sel), ctypes.c_int(top_k),
        _ptr(pt), _ptr(pl), _ptr(pa),
    )
    launch.launch(
        "attention_fm_split_p2", (heads, K, 1), (256, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(splits), ctypes.c_int64(pos0),
        _ptr(pt), _ptr(pl), _ptr(pa), _ptr(sinks), _ptr(freqs), ctypes.c_float(mscale), ctypes.c_int(rot),
        _ptr(out_bf_sp), _ptr(out_sp), _ptr(q_sp), _ptr(u_sp), _ptr(s_sp),
    )
    torch.cuda.synchronize()
    assert (out_sp - out_ref).abs().max().item() < 1e-5
    assert (out_bf_sp.float() - out_bf_ref.float()).abs().max().item() <= 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MLA TC attention")
@pytest.mark.parametrize("K", [1, 2, 6, 9])
def test_attention_mla_tc_parity(K: int) -> None:
    """MLA Shared-KV Tensor Core attention_fm_mla_tc_p1 + split_p2 matches attention_fm tightly."""
    import ctypes
    from blood.colab.hybrid.fastmodel import FastModelGpuLaunch, _ptr
    from blood.colab.hybrid.fast import make_rope_freqs

    torch.manual_seed(654 + K)
    dev = torch.device("cuda")
    heads, head, rot, window, ring_len, top_k = 64, 512, 64, 128, 160, 512
    pos0, ratio, seen_total = 200000, 1, 200000 + K
    q = torch.randn((K, heads, head), dtype=torch.float32, device=dev) * 0.2
    raw_k = (torch.randn((ring_len, head), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)
    comp_k = (torch.randn((1024, head), dtype=torch.float32, device=dev) * 0.2).to(torch.float16)
    sel = torch.randint(0, 1024, (K, top_k), dtype=torch.int32, device=dev)
    sel[:, -7:] = -1  # exercise invalid/skipped compressed rows
    sinks = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.5
    freqs_np, mscale = make_rope_freqs(rot, yarn=True)
    freqs = torch.from_numpy(freqs_np).to(dev)

    launch = FastModelGpuLaunch()
    out_ref = torch.empty((K, heads, head), dtype=torch.float32, device=dev)
    out_bf_ref = torch.empty((K, heads, head), dtype=torch.bfloat16, device=dev)
    q_ref = torch.empty((K, heads * head), dtype=torch.int8, device=dev)
    u_ref = torch.empty((K, heads * (head // 32)), dtype=torch.float32, device=dev)
    s_ref = torch.empty((K, heads * (head // 32)), dtype=torch.int32, device=dev)
    launch.launch(
        "attention_fm", (heads, K, 1), (256, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(head), ctypes.c_int64(pos0),
        ctypes.c_int(window), ctypes.c_int(ring_len), ctypes.c_int(ratio), ctypes.c_int(seen_total),
        _ptr(q), _ptr(raw_k), _ptr(comp_k), _ptr(sel), ctypes.c_int(top_k),
        _ptr(sinks), _ptr(freqs), ctypes.c_float(mscale), ctypes.c_int(rot),
        _ptr(out_bf_ref), _ptr(out_ref), _ptr(q_ref), _ptr(u_ref), _ptr(s_ref),
    )

    splits = 32 if K == 1 else (16 if K <= 3 else (12 if K == 4 else 8))
    pt = torch.empty((K, heads, splits), dtype=torch.float32, device=dev)
    pl = torch.empty((K, heads, splits), dtype=torch.float32, device=dev)
    pa = torch.empty((K, heads, splits, head), dtype=torch.float32, device=dev)
    out_tc = torch.empty_like(out_ref)
    out_bf_tc = torch.empty_like(out_bf_ref)
    q_tc = torch.empty_like(q_ref)
    u_tc = torch.empty_like(u_ref)
    s_tc = torch.empty_like(s_ref)
    launch.launch(
        "attention_fm_mla_tc_p1", (heads // 16, splits, K), (256, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(splits), ctypes.c_int64(pos0),
        ctypes.c_int(window), ctypes.c_int(ring_len), ctypes.c_int(ratio), ctypes.c_int(seen_total),
        _ptr(q), _ptr(raw_k), _ptr(comp_k), _ptr(sel), ctypes.c_int(top_k),
        _ptr(pt), _ptr(pl), _ptr(pa),
    )
    launch.launch(
        "attention_fm_split_p2", (heads, K, 1), (256, 1, 1),
        ctypes.c_int(K), ctypes.c_int(heads), ctypes.c_int(splits), ctypes.c_int64(pos0),
        _ptr(pt), _ptr(pl), _ptr(pa), _ptr(sinks), _ptr(freqs), ctypes.c_float(mscale), ctypes.c_int(rot),
        _ptr(out_bf_tc), _ptr(out_tc), _ptr(q_tc), _ptr(u_tc), _ptr(s_tc),
    )
    torch.cuda.synchronize()
    diff = (out_tc - out_ref).abs().max().item()
    rel = (out_tc - out_ref).norm().item() / max(out_ref.norm().item(), 1e-12)
    assert diff < 5e-4, f"K={K} max_abs={diff} rel={rel}"
    assert rel < 1e-3, f"K={K} max_abs={diff} rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for C-dispatch indexer growth test")
def test_indexer_growth_syncs_c_dispatch() -> None:
    """Growing FastIndexer buffers past max_index_rows must update the C descriptor pointers."""
    dev = torch.device("cuda")
    torch.manual_seed(2027)
    cfg = Config(
        layers=4, n=64, vocab=64, ff=64, experts=32, top_experts=6, weights_scale=1.5,
        heads=4, head=64, rank=32, groups=2, out_rank=16, window=8,
        idx_heads=32, idx_head=128, idx_top=8, cand_src=2, cand_blocks=2, cand_block=8,
        hc=4, sinkhorn=20, hc_eps=1e-6, eps=1e-20, rot=8, rope_base=10000.0, comp_base=160000.0,
        yarn_factor=16.0, ctx_orig=65536, beta_fast=32.0, beta_slow=1.0,
        compress_ratios=(0, 2, 1, 1),
        kv_source_layers=(1, 2),
        idx_source_layers=(1, 2, 3),
        engram_layers=(),
        row_width=32, gram=4, hashes=8, pad=0,
        swiglu_clamp_exp=(10.0,) * 4, swiglu_clamp_shexp=(10.0,) * 4,
        kv_src=(-1, 1, 2, 2),
        topk_src=(-1, 1, 2, 3),
        kv_slot=(-1, 0, 1, 1),
        own_kv=(False, True, True, False),
        own_idx=(False, True, True, True),
        engram_slot=(-1, -1, -1, -1),
        engram_multipliers=(), engram_head_vocab_sizes=(), engram_head_offsets=(),
    )
    gw = (cfg.heads * cfg.head) // cfg.groups
    dense: dict[str, tuple[str, tuple[int, ...], torch.Tensor]] = {}

    def add_bf16(name: str, rows: int, cols: int, scale: float = 0.08):
        t = (torch.randn((rows, cols), dtype=torch.float32, device=dev) * scale).to(torch.bfloat16)
        dense[name] = ("BF16", (cols, rows), t)

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.08, bias: float = 0.0):
        t = torch.randn(shape, dtype=torch.float32, device=dev) * scale + bias
        ggml = (shape[1], shape[0]) if len(shape) == 2 else shape
        dense[name] = ("F32", ggml, t)

    add_bf16("token_embd.weight", cfg.vocab, cfg.n, 0.2)
    add_f32("output_norm.weight", (cfg.n,), 0.1, 1.0)
    add_bf16("output.weight", cfg.vocab, cfg.n, 0.08)
    for L in range(cfg.layers):
        p = f"blk.{L}."
        add_f32(p + "hc_attn_fn.weight", (cfg.mix, cfg.hc * cfg.n), 0.05)
        add_f32(p + "hc_attn_base.weight", (cfg.mix,), 0.1)
        add_f32(p + "hc_attn_scale.weight", (3,), 0.05, 0.2)
        add_f32(p + "attn_norm.weight", (cfg.n,), 0.1, 1.0)
        add_bf16(p + "attn_q_a.weight", cfg.rank, cfg.n)
        add_f32(p + "attn_q_a_norm.weight", (cfg.rank,), 0.1, 1.0)
        add_bf16(p + "attn_q_b.weight", cfg.heads * cfg.head, cfg.rank)
        add_bf16(p + "attn_kv.weight", cfg.head, cfg.n)
        add_f32(p + "attn_kv_a_norm.weight", (cfg.head,), 0.1, 1.0)
        add_f32(p + "attn_sinks.weight", (cfg.heads,), 0.1)
        add_bf16(p + "attn_output_a.weight", cfg.groups * cfg.out_rank, gw)
        add_bf16(p + "attn_output_b.weight", cfg.n, cfg.groups * cfg.out_rank)
        add_f32(p + "hc_ffn_fn.weight", (cfg.mix, cfg.hc * cfg.n), 0.05)
        add_f32(p + "hc_ffn_base.weight", (cfg.mix,), 0.1)
        add_f32(p + "hc_ffn_scale.weight", (3,), 0.05, 0.2)
        add_f32(p + "ffn_norm.weight", (cfg.n,), 0.1, 1.0)
        add_f32(p + "ffn_gate_inp.weight", (cfg.experts, cfg.n), 0.08)
        add_f32(p + "exp_probs_b.bias", (cfg.experts,), 0.05)
        if cfg.own_kv[L]:
            add_bf16(p + "attn_compressor_kv.weight", cfg.head, cfg.n)
            if cfg.compress_ratios[L] > 1:
                add_bf16(p + "attn_compressor_gate.weight", cfg.head, cfg.n)
            add_f32(p + "attn_compressor_norm.weight", (cfg.head,), 0.1, 1.0)
            add_bf16(p + "indexer.attn_k.weight", cfg.idx_head, cfg.head)
            add_f32(p + "indexer.k_norm.weight", (cfg.idx_head,), 0.1, 1.0)
        if cfg.own_idx[L]:
            add_bf16(p + "indexer.attn_q_b.weight", cfg.idx_heads * cfg.idx_head, cfg.rank)
            add_bf16(p + "indexer.proj.weight", cfg.idx_heads, cfg.n)

    fm_py = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), max_k=4, max_index_rows=10, use_c_dispatch=False)
    fm_cd = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), max_k=4, max_index_rows=10, use_c_dispatch=True)
    assert fm_cd._c_dispatch is not None
    old_ptr = fm_cd._c_dispatch.g.idx_scores
    st_py = State(cfg, cap=64, device="cuda")
    st_cd = State(cfg, cap=64, device="cuda")

    seq = [i % cfg.vocab for i in range(28)]
    for i in range(0, len(seq), 4):
        chunk = seq[i : i + 4]
        lp, vp = fm_py.step(st_py, chunk)
        lc, vc = fm_cd.step(st_cd, chunk)
        torch.cuda.synchronize()
        assert torch.equal(lp.view(torch.int32), lc.view(torch.int32)), f"mismatch at i={i}"
        assert torch.equal(vp.index, vc.index)

    assert fm_cd.indexer._scores.shape[1] >= 28
    assert fm_cd._c_dispatch.g.idx_scores == int(fm_cd.indexer._scores.data_ptr())
    assert fm_cd._c_dispatch.g.idx_blk_scores == int(fm_cd.indexer._blk_scores.data_ptr())
    assert fm_cd._c_dispatch.idx_max_rows == int(fm_cd.indexer._scores.shape[1])
    assert fm_cd._c_dispatch.g.idx_scores != old_ptr

    # Rewind back below the original max_index_rows and step again to verify no stale pointers remain.
    st_py.rewind(8)
    st_cd.rewind(8)
    lp, _ = fm_py.step(st_py, [1, 2, 3, 4])
    lc, _ = fm_cd.step(st_cd, [1, 2, 3, 4])
    torch.cuda.synchronize()
    assert torch.equal(lp.view(torch.int32), lc.view(torch.int32))


@pytest.mark.parametrize("device", DEVICES)
def test_k_exceeds_max_k_prepacked_raises_and_bf16_falls_back(device: str) -> None:
    """K > max_k raises ValueError when any matrix is pre-packed PAIR4, but falls back for real BF16."""
    cfg, dense = _make_synthetic_short_cfg_and_dense(device)
    dev = torch.device(device)
    eng = _TinyEngram(cfg, dev)

    # Real BF16 matrices keep the base-class fallback for K > max_k.
    m_ref = Model(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), eng)
    fm_bf16 = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), eng, dense_format="bf16", max_k=2, max_index_rows=64)
    st_ref = State(cfg, cap=32, device=device)
    st_bf16 = State(cfg, cap=32, device=device)
    l_ref, _ = m_ref.step(st_ref, [1, 2, 3])
    l_bf16, _ = fm_bf16.step(st_bf16, [1, 2, 3])
    assert torch.allclose(l_bf16, l_ref, atol=1e-5, rtol=1e-5)

    # Pre-packed PAIR4 matrices must raise ValueError instead of reading dummy zero matrices.
    fk = FastKernels(device=device, max_k=2)
    dense_p4: dict[str, tuple[str, tuple[int, ...], Any]] = dict(dense)
    k0 = "blk.0.attn_q_b.weight"
    _, shape0, w0 = dense[k0]
    dense_p4[k0] = ("PAIR4", shape0, fk.pack_dense(w0.contiguous(), "pair4"))
    fm_p4 = FastModel(cfg, dense_p4, _TinyMoe(cfg.layers, cfg.n, dev), eng, dense_format="pair4", max_k=2, max_index_rows=64, fk=fk)
    st_p4 = State(cfg, cap=32, device=device)
    with pytest.raises(ValueError, match="max_k=2"):
        fm_p4.step(st_p4, [1, 2, 3])
    x = fm_p4.embed([1, 2, 3])
    with pytest.raises(ValueError, match="max_k=2"):
        fm_p4.attention_half(0, st_p4, x, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the FP16 attention is a CUDA kernel")
def test_use_mla_tc_attn_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """On by default where the heads fit it, off in both dispatches by the argument or the variable."""
    cfg, dense = _make_synthetic_short_cfg_and_dense("cuda", heads=16, head=512)
    dev = torch.device("cuda")

    def made(**kw):
        fm = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), _TinyEngram(cfg, dev), max_k=2, max_index_rows=32, **kw)
        assert fm._c_dispatch is not None and fm._c_dispatch.g.use_mla_tc_attn == int(fm.use_mla_tc_attn)
        return fm.use_mla_tc_attn

    monkeypatch.delenv("BUSBAR_MLA_TC_ATTN", raising=False)
    assert made() and not made(use_mla_tc_attn=False)
    monkeypatch.setenv("BUSBAR_MLA_TC_ATTN", "0")
    assert not made() and made(use_mla_tc_attn=True)


def test_indexer_growth_out_of_memory_keeps_the_old_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The C descriptor still points at them, and only a new generation makes it look again."""
    idx = FastIndexer("cpu", max_k=2, max_rows=64, cand_blocks=4, cand_block=8)
    names = ("_scores", "_blk_scores", "_cand_scores", "_cand_rows", "_hist1", "_hist2", "_hist3", "_meta")
    before, real = {n: getattr(idx, n) for n in names}, torch.empty
    for good in range(8):
        left = [good]

        def empty(*a, **kw):
            left[0] -= 1
            if left[0] < 0:
                raise torch.OutOfMemoryError("test")
            return real(*a, **kw)

        with monkeypatch.context() as m:
            m.setattr(torch, "empty", empty)
            with pytest.raises(torch.OutOfMemoryError):
                idx._ensure_cap(3, 128, 16, 64)
        assert idx._gen == 0 and all(getattr(idx, n) is t for n, t in before.items())
    idx._ensure_cap(3, 128, 16, 64)
    assert idx._gen == 1 and idx._scores.shape == (3, 128) and idx._hist1.shape == (3, 4096) and idx._cand_rows.shape == (3, 64)


def test_topk_beyond_its_shared_memory_is_refused() -> None:
    idx = FastIndexer("cpu", max_k=1, max_rows=4096)
    with pytest.raises(ValueError, match="2048"):
        idx.topk_radix_sort(torch.zeros(1, 4096), 2049, 0, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the ids of the C dispatch")
def test_ids_wait_for_the_embedding_that_reads_them() -> None:
    """A slot of the ring keeps its token until the embedding before has been waited for, and that one is marked every time."""
    cfg, dense = _make_synthetic_short_cfg_and_dense("cuda")
    dev = torch.device("cuda")
    fm = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), _TinyEngram(cfg, dev), max_k=2, max_index_rows=32)
    assert fm._c_dispatch is not None
    log, ring = [], fm._ids_cpu_ring

    class Spy:
        def __init__(self, slot):
            self.slot = slot

        def synchronize(self):
            log.append(("waited", self.slot, int(ring[self.slot][0])))

        def record(self, stream):
            log.append(("marked", self.slot, int(ring[self.slot][0])))

    fm._ids_read = [Spy(i) for i in range(4)]
    for slot in ring:
        slot.fill_(0)
    st = State(cfg, cap=32, device="cuda")
    for token in range(1, 7):
        fm.step(st, [token])
    assert log == [x for t in range(1, 7) for x in (("waited", (t - 1) % 4, max(t - 4, 0)), ("marked", (t - 1) % 4, t))]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the ids of the C dispatch")
def test_ids_outlive_a_failed_mark_and_the_model(monkeypatch) -> None:
    """The stream is waited for if the embedding's end could not be marked, and every slot is before a dropped model's memory goes."""
    cfg, dense = _make_synthetic_short_cfg_and_dense("cuda")
    dev = torch.device("cuda")
    fm = FastModel(cfg, dense, _TinyMoe(cfg.layers, cfg.n, dev), _TinyEngram(cfg, dev), max_k=2, max_index_rows=32)
    log, real = [], torch.cuda.Stream.synchronize

    class Spy:
        def __init__(self, slot):
            self.slot = slot

        def synchronize(self):
            log.append(self.slot)

        def record(self, stream):
            raise RuntimeError("no mark")

    fm._ids_read[:] = [Spy(i) for i in range(4)]
    monkeypatch.setattr(torch.cuda.Stream, "synchronize", lambda self: (log.append("stream"), real(self))[1])
    with pytest.raises(RuntimeError, match="no mark"):
        fm.step(State(cfg, cap=32, device="cuda"), [1])
    assert log == [0, "stream"]
    log.clear()
    del fm
    gc.collect()
    assert log == [0, 1, 2, 3]
