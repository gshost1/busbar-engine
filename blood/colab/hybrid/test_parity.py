"""Unit tests for blood/colab/hybrid/parity.py."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from blood.colab.hybrid import generate as gen
from blood.colab.hybrid import parity
from blood.colab.hybrid.test_drafter import Stand, checkpoint


PROMPT = random.Random(7).choices(range(128), k=37)


def _greedy(model, ids, count):
    s = model.state()
    logits, _ = model.prefill(s, ids)
    out = [int(logits.argmax())]
    while len(out) < count:
        out.append(int(model.step(s, out[-1:])[0][0].argmax()))
    return out


def test_score_logits_exact_agreement():
    logits = torch.tensor(
        [
            [5.0, 1.0, 0.0, -2.0],
            [0.0, 4.0, 1.0, 0.5],
            [-1.0, 0.0, 3.0, 2.0],
        ],
        dtype=torch.float32,
    )
    m = parity.score_logits(logits, [0, 1, 2])
    assert m["tokens"] == 3
    assert m["top1_agreed"] == 3
    assert m["top1_rate"] == 1.0
    assert m["disagreement_count"] == 0
    assert m["max_disagreement_margin"] == 0.0
    assert m["max_ref_rank"] == 1
    assert m["mean_ref_rank"] == 1.0
    assert m["ref_rank_counts"] == {"1": 3}
    assert m["first_disagreement"] is None
    assert m["mean_nll"] > 0.0


def test_score_logits_disagreements_ranks_margins_and_nll():
    logits = torch.tensor(
        [
            [4.0, 2.0, 1.0, 0.0],   # ref=0 -> agree, rank 1, margin 0
            [1.0, 3.5, 3.0, 0.0],   # ref=2 -> disagree, ours=1, margin=0.5, rank=2
            [2.0, 5.0, 4.0, 1.0],   # ref=3 -> disagree, ours=1, margin=4.0, rank=4
            [2.0, 2.0, 1.0, 0.0],   # exact tie 0 vs 1; argmax=0, ref=1 -> disagree, margin=0.0, rank=2
        ],
        dtype=torch.float32,
    )
    ref = [0, 2, 3, 1]
    m = parity.score_logits(logits, ref)
    assert m["tokens"] == 4
    assert m["top1_agreed"] == 1
    assert m["top1_rate"] == pytest.approx(0.25)
    assert m["disagreement_count"] == 3
    assert m["max_disagreement_margin"] == pytest.approx(4.0)
    assert m["median_disagreement_margin"] == pytest.approx(0.5)
    assert m["max_ref_rank"] == 4
    assert m["ref_rank_counts"] == {"1": 1, "2": 2, "4": 1}
    assert m["first_disagreement"]["index"] == 1
    assert m["first_disagreement"]["ours"] == 1
    assert m["first_disagreement"]["ref"] == 2
    assert m["first_disagreement"]["margin"] == pytest.approx(0.5)
    assert m["first_disagreement"]["ref_rank"] == 2

    # Check exact NLL against log_softmax in float64
    expected_nll = float(
        torch.stack([-torch.log_softmax(logits[i].double(), dim=-1)[ref[i]] for i in range(4)]).mean().item()
    )
    assert m["mean_nll"] == pytest.approx(expected_nll, rel=1e-6, abs=1e-6)
    assert len(m["per_position_nll"]) == 4
    assert m["quartile_disagreements"] == [0, 1, 1, 1]
    assert len(m["quartile_mean_nll"]) == 4


def test_score_logits_rejects_nan():
    logits = torch.tensor([[1.0, float("nan")]], dtype=torch.float32)
    with pytest.raises(ArithmeticError):
        parity.score_logits(logits, [0])


def test_compare_logits_identical_and_perturbed():
    a = torch.tensor([[3.0, 1.0, 0.0, -10.0], [1.0, 1.05, 0.0, -12.0]], dtype=torch.float32)
    same = parity.compare_logits(a, a.clone(), label_a="K=1", label_b="K=4", prompt_tokens=64, k_b=4)
    assert same["top1_agreed"] == 2
    assert same["disagreement_count"] == 0
    assert same["max_abs_diff"] == 0.0
    assert same["max_top10_abs_diff"] == 0.0
    assert same["delta_nll_a_under_b"] == pytest.approx(0.0, abs=1e-9)
    assert same["max_kl"] == 0.0
    assert same["per_position_kl"] == [0.0, 0.0]
    assert same["positions_over_2_abs_diff"] == 0

    b = torch.tensor([[3.0, 1.0, 0.0, -10.0], [1.08, 1.05, 0.0, -35.0]], dtype=torch.float32)
    diff = parity.compare_logits(a, b, label_a="K=1", label_b="K=4", prompt_tokens=64, k_b=4)
    assert diff["top1_agreed"] == 1
    assert diff["disagreement_count"] == 1
    assert diff["max_abs_diff"] == pytest.approx(23.0, abs=1e-5)
    assert diff["positions_over_2_abs_diff"] == 1
    assert diff["disagreements"][0]["index"] == 1
    assert diff["disagreements"][0]["abs_pos"] == 65
    assert diff["disagreements"][0]["a_token"] == 1
    assert diff["disagreements"][0]["b_token"] == 0
    assert diff["disagreements"][0]["margin_in_b"] == pytest.approx(0.03, abs=1e-5)
    assert diff["disagreements"][0]["margin_in_a"] == pytest.approx(0.05, abs=1e-5)
    assert diff["disagreements"][0]["rank_of_a_in_b"] == 2
    assert diff["max_kl"] > 0.0
    assert len(diff["per_position_kl"]) == 2
    assert len(diff["per_position_max_abs_diff"]) == 2
    assert len(diff["per_position_rms_diff"]) == 2
    w0 = diff["worst_abs_diff_positions"][0]
    assert w0["index"] == 1
    assert w0["abs_pos"] == 65
    assert w0["mod64"] == 1
    assert w0["k_slot"] == 0
    assert w0["worst_tokens"][0]["token"] == 3
    assert w0["worst_tokens"][0]["diff"] == pytest.approx(23.0, abs=1e-4)
    assert w0["top5_a"][0][0] == 1
    assert w0["top5_b"][0][0] == 0


def test_teacher_force_k1_matches_k4_on_stand_in():
    model = Stand(checkpoint()[1], seed=11)
    ref_tokens = _greedy(model, PROMPT, 31)

    s1 = model.state()
    first1, _ = model.prefill(s1, PROMPT)
    logits_k1, _ = parity.teacher_force(model, s1, first1, ref_tokens, k=1)

    s4 = model.state()
    first4, _ = model.prefill(s4, PROMPT)
    logits_k4, _ = parity.teacher_force(model, s4, first4, ref_tokens, k=4)

    m1 = parity.score_logits(logits_k1, ref_tokens)
    m4 = parity.score_logits(logits_k4, ref_tokens)
    assert m1["top1_agreed"] == len(ref_tokens)
    assert m4["top1_agreed"] == len(ref_tokens)

    cmp_14 = parity.compare_logits(logits_k1, logits_k4, label_a="K=1", label_b="K=4")
    assert cmp_14["top1_agreed"] == len(ref_tokens)
    assert cmp_14["max_abs_diff"] < 1e-4
    assert cmp_14["max_kl"] < 1e-7


def test_teacher_force_with_corrupted_ref_still_uses_ref_tokens():
    """Verify teacher forcing feeds ref_tokens even when the model disagrees with them."""
    model = Stand(checkpoint()[1], seed=12)
    greedy = _greedy(model, PROMPT, 10)
    # Flip token 2 to a wrong token; token 3's logits must depend on the forced wrong token 2, not greedy[2].
    forced = list(greedy)
    forced[2] = (forced[2] + 7) % 128

    s = model.state()
    first, _ = model.prefill(s, PROMPT)
    logits_tf, _ = parity.teacher_force(model, s, first, forced, k=1)

    # Compare position 3 against a direct prefill of PROMPT + forced[:3]
    s_direct = model.state()
    direct_logits, _ = model.prefill(s_direct, PROMPT + forced[:3])
    assert torch.allclose(logits_tf[3], direct_logits.reshape(-1).float(), atol=1e-4)

    m = parity.score_logits(logits_tf, forced)
    assert m["first_disagreement"]["index"] == 2
    assert m["first_disagreement"]["ours"] == greedy[2]
    assert m["first_disagreement"]["ref"] == forced[2]


def test_open_and_restore_state_roundtrip(tmp_path: Path):
    """Ensure parity.open_state/restore_state round-trips the wip/phase6/live state schema."""
    from types import SimpleNamespace

    class FakeState:
        def __init__(self, cap=16):
            self.cfg = SimpleNamespace(compress_ratios={0: 2}, kv_source_layers=[0])
            self.device = torch.device("cpu")
            self.raw = [torch.zeros((8, 4), dtype=torch.float16)]
            self.st_kv = [torch.zeros((4, 4), dtype=torch.float32)]
            self.st_gate = [torch.zeros((4, 4), dtype=torch.float32)]
            self.comp = [torch.zeros((cap // 2, 4), dtype=torch.float16)]
            self.index = [torch.zeros((cap // 2, 2), dtype=torch.float16)]
            self.length = 0
            self._high = 0
            self.tokens = []

        def reset(self):
            self.length = 0
            self._high = 0
            self.tokens.clear()

    ids = [3, 5, 7, 9, 11, 13]
    s1 = FakeState()
    s1.raw[0].fill_(1.5)
    s1.st_kv[0].fill_(2.25)
    s1.st_gate[0].fill_(0.75)
    s1.comp[0][:3].fill_(3.0)
    s1.index[0][:3].fill_(4.0)
    s1.tokens = list(ids)
    s1.length = s1._high = len(ids)
    first = torch.tensor([0.1, 0.9, -0.2], dtype=torch.float32)

    snap = parity.snapshot_state(s1, first, ids, dense="pair4", model="fast")
    path = tmp_path / "state.pt"
    torch.save(snap, path)

    loaded = parity.open_state(path, ids)
    s2 = FakeState(cap=32)
    restored_logits = parity.restore_state(loaded, s2)

    assert s2.length == len(ids)
    assert s2.tokens == ids
    assert torch.equal(restored_logits, first)
    assert torch.equal(s2.raw[0], s1.raw[0])
    assert torch.equal(s2.st_kv[0], s1.st_kv[0])
    assert torch.equal(s2.st_gate[0], s1.st_gate[0])
    assert torch.equal(s2.comp[0][:3], s1.comp[0][:3])
    assert torch.equal(s2.index[0][:3], s1.index[0][:3])

    with pytest.raises(ValueError, match="another prompt"):
        parity.open_state(path, [3, 5, 7, 9, 11, 99])
    loaded["index"][0] = loaded["index"][0][:-1]
    with pytest.raises(ValueError, match="index of the file"):
        parity.restore_state(loaded, FakeState())


def test_parse_k_values_and_format_report():
    assert parity.parse_k_values("1, 4, 1") == [1, 4]
    with pytest.raises(ValueError):
        parity.parse_k_values("0")

    report = dict(
        case="short",
        model="fast",
        dense="pair4",
        reference_preset="p3_mix344_most4_c0",
        vs_reference={
            "1": dict(
                k=1,
                step_s=1.23,
                metrics=dict(
                    tokens=64,
                    top1_agreed=59,
                    top1_rate=59 / 64,
                    disagreement_count=5,
                    max_disagreement_margin=0.42,
                    max_ref_rank=3,
                    mean_ref_rank=1.12,
                    mean_nll=0.25,
                ),
            )
        },
        k_comparisons={
            "K=1 vs K=4": dict(
                tokens=64,
                top1_agreed=64,
                top1_rate=1.0,
                disagreement_count=0,
                max_disagreement_margin=0.0,
                max_rank_of_a_in_b=1,
                mean_rank_of_a_in_b=1.0,
                mean_nll_of_a_under_b=0.21,
                max_abs_diff=0.002,
                mean_kl=1e-6,
            )
        },
    )
    md = parity.format_report(report)
    assert "K=1 vs CPU ref" in md
    assert "K=1 vs K=4" in md
    assert "p3_mix344_most4_c0" in md
