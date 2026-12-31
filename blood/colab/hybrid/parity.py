"""Teacher-forced numerical parity against the CPU reference engine and across K / dense formats.

Greedy decoding can diverge at a single near-tie (e.g. logit gap 0.03 at token 4 of long_210000),
so equal greedy text is not a fair test when dense weights are quantized differently. This script
feeds the reference engine's own continuation tokens into our engine after the prompt and measures:
- top-1 agreement
- at each disagreement: margin between our top-1 logit and the reference token's logit
- largest disagreement margin
- reference token's 1-based rank (and rank distribution)
- mean negative log-likelihood (NLL, in nats) of the reference tokens

It also compares K=1 stepping against drafted multi-token passes (e.g. K=4) on the exact same
tokens, and can save/compare logits across dense formats (e.g. BF16 vs PAIR4) to separate
quantization differences from arithmetic differences.

    python3 -m blood.colab.hybrid.parity --proof short --holder /content/holder-v2 --engram /content/engram
    python3 -m blood.colab.hybrid.parity --proof long_210000 --load-state /content/state_long_210000.pt --holder /content/holder-v2 --engram /content/engram
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import json
import math
import os
from pathlib import Path
import time
from typing import Sequence

import torch

from blood.colab.hybrid import generate as gen

STATE_FORMAT = 1
RINGS = ("raw", "st_kv", "st_gate")
ROWS = ("comp", "index")

DEFAULT_REFERENCE_PATH = Path(__file__).resolve().parent / "references" / "phase5_proof.json"

# Quantized dense presets used to generate references/phase5_proof.json (see reference.py).
PROOF_PRESETS = {
    "short": "p3_mix344_most4_c0",
    "long_210000": "d2_fast4_skip048_36c_mk_code",
}


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else 0.5 * float(s[mid - 1] + s[mid])


def _rank_of(row: torch.Tensor, token: int) -> int:
    """1-based rank of `token` in 1D logits `row`, matching PyTorch argmax tie-breaking (lower index wins)."""
    val = row[token]
    higher = int((row > val).sum().item())
    earlier_ties = int((row[:token] == val).sum().item())
    return 1 + higher + earlier_ties


def score_logits(logits: torch.Tensor, ref_tokens: Sequence[int]) -> dict:
    """Teacher-forced parity metrics of [N, vocab] logits against N reference token IDs."""
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    if logits.ndim != 2:
        raise ValueError(f"expected 2D logits [N, vocab], got shape {tuple(logits.shape)}")
    n = len(ref_tokens)
    if logits.shape[0] != n:
        raise ValueError(f"logits rows ({logits.shape[0]}) != len(ref_tokens) ({n})")
    if n == 0:
        return dict(
            tokens=0,
            top1_agreed=0,
            top1_rate=1.0,
            disagreement_count=0,
            max_disagreement_margin=0.0,
            median_disagreement_margin=0.0,
            mean_disagreement_margin=0.0,
            max_ref_rank=0,
            mean_ref_rank=0.0,
            ref_rank_counts={},
            mean_nll=0.0,
            max_nll=0.0,
            quartile_mean_nll=[],
            quartile_disagreements=[],
            per_position_nll=[],
            first_disagreement=None,
            disagreements=[],
        )

    logits_cpu = logits.detach().to("cpu", dtype=torch.float32)
    if not torch.isfinite(logits_cpu).all():
        raise ArithmeticError("non-finite logits encountered")

    agreed = 0
    ranks: list[int] = []
    nlls: list[float] = []
    disagreements: list[dict] = []

    for i, raw_ref in enumerate(ref_tokens):
        ref_tok = int(raw_ref)
        row = logits_cpu[i]
        row64 = row.double()
        ours = int(row.argmax().item())
        top1_val = float(row64[ours].item())
        ref_val = float(row64[ref_tok].item())
        rank = _rank_of(row, ref_tok)
        log_z = float(torch.logsumexp(row64, dim=-1).item())
        nll = log_z - ref_val

        ranks.append(rank)
        nlls.append(nll)
        if ours == ref_tok:
            agreed += 1
        else:
            top2 = row.topk(2).values
            margin_to_second = float(row64[ours].item() - float(top2[1].double().item()))
            disagreements.append(
                dict(
                    index=i,
                    ours=ours,
                    ref=ref_tok,
                    margin=top1_val - ref_val,
                    margin_to_second=margin_to_second,
                    ref_rank=rank,
                    nll=nll,
                )
            )

    margins = [d["margin"] for d in disagreements]
    rank_counts = Counter(ranks)
    disagree_set = {d["index"] for d in disagreements}
    quartile_mean_nll: list[float] = []
    quartile_disagreements: list[int] = []
    if n >= 4:
        for q in range(4):
            lo, hi = (q * n) // 4, ((q + 1) * n) // 4
            quartile_mean_nll.append(round(sum(nlls[lo:hi]) / (hi - lo), 4))
            quartile_disagreements.append(sum(1 for idx in range(lo, hi) if idx in disagree_set))
    return dict(
        tokens=n,
        top1_agreed=agreed,
        top1_rate=agreed / n,
        disagreement_count=len(disagreements),
        max_disagreement_margin=max(margins, default=0.0),
        median_disagreement_margin=_median(margins),
        mean_disagreement_margin=(sum(margins) / len(margins)) if margins else 0.0,
        max_ref_rank=max(ranks),
        mean_ref_rank=sum(ranks) / n,
        ref_rank_counts={str(r): rank_counts[r] for r in sorted(rank_counts)},
        mean_nll=sum(nlls) / n,
        max_nll=max(nlls),
        quartile_mean_nll=quartile_mean_nll,
        quartile_disagreements=quartile_disagreements,
        per_position_nll=[round(x, 4) for x in nlls],
        first_disagreement=disagreements[0] if disagreements else None,
        disagreements=disagreements,
    )


def _position_diagnostic(
    a_row: torch.Tensor,
    b_row: torch.Tensor,
    index: int,
    *,
    prompt_tokens: int = 0,
    k_b: int | None = None,
    kl: float,
    top_n: int = 5,
) -> dict:
    """Detailed snapshot of one position's logit differences between A and B."""
    vocab = a_row.shape[0]
    k_show = min(top_n, vocab)
    k_active = min(10, vocab)
    a64 = a_row.double()
    b64 = b_row.double()
    diff = (a64 - b64).abs()

    top_a = a_row.topk(k_show)
    top_b = b_row.topk(k_show)
    active = sorted(set(a_row.topk(k_active).indices.tolist()) | set(b_row.topk(k_active).indices.tolist()))
    top10_max = float(diff[active].max().item()) if active else 0.0

    worst = diff.topk(k_show)
    worst_tokens = []
    for tok_idx, d_val in zip(worst.indices.tolist(), worst.values.tolist()):
        worst_tokens.append(
            dict(
                token=int(tok_idx),
                a=round(float(a64[tok_idx].item()), 4),
                b=round(float(b64[tok_idx].item()), 4),
                diff=round(float(d_val), 4),
                rank_a=_rank_of(a_row, int(tok_idx)),
                rank_b=_rank_of(b_row, int(tok_idx)),
            )
        )

    abs_pos = prompt_tokens + index
    k_slot = ((index - 1) % k_b) if (k_b and index > 0) else -1
    return dict(
        index=index,
        abs_pos=abs_pos,
        mod64=abs_pos % 64,
        k_slot=k_slot,
        max_abs_diff=round(float(diff.max().item()), 4),
        top10_max_abs_diff=round(top10_max, 4),
        rms_diff=round(math.sqrt(float((diff * diff).mean().item())), 4),
        mean_abs_diff=round(float(diff.mean().item()), 4),
        kl=round(float(kl), 6),
        top5_a=[[int(t), round(float(v), 4)] for t, v in zip(top_a.indices.tolist(), top_a.values.tolist())],
        top5_b=[[int(t), round(float(v), 4)] for t, v in zip(top_b.indices.tolist(), top_b.values.tolist())],
        worst_tokens=worst_tokens,
    )


def compare_logits(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    *,
    label_a: str = "a",
    label_b: str = "b",
    prompt_tokens: int = 0,
    k_b: int | None = None,
    top_n: int = 5,
) -> dict:
    """Compare two [N, vocab] logit tensors directly (e.g. K=1 vs K=4, or BF16 vs PAIR4)."""
    if logits_a.ndim == 1:
        logits_a = logits_a.unsqueeze(0)
    if logits_b.ndim == 1:
        logits_b = logits_b.unsqueeze(0)
    if logits_a.shape != logits_b.shape or logits_a.ndim != 2:
        raise ValueError(f"shape mismatch: {tuple(logits_a.shape)} vs {tuple(logits_b.shape)}")

    a = logits_a.detach().to("cpu", dtype=torch.float32)
    b = logits_b.detach().to("cpu", dtype=torch.float32)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ArithmeticError("non-finite logits encountered")

    n = a.shape[0]
    a_top1 = a.argmax(dim=-1).tolist()
    parity_a_self = score_logits(a, a_top1)
    parity_b_vs_a = score_logits(b, a_top1)

    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    total_elems = a.numel()
    kls: list[float] = []
    per_pos_max_abs: list[float] = []
    per_pos_rms: list[float] = []
    per_pos_top10_max_abs: list[float] = []
    k_active = min(10, a.shape[1])

    for i in range(n):
        a64 = a[i].double()
        b64 = b[i].double()
        diff = (a64 - b64).abs()
        row_max = float(diff.max().item())
        row_rms = math.sqrt(float((diff * diff).mean().item()))
        per_pos_max_abs.append(row_max)
        per_pos_rms.append(row_rms)
        if row_max > max_abs:
            max_abs = row_max
        sum_abs += float(diff.sum().item())
        sum_sq += float((diff * diff).sum().item())

        active = sorted(set(a[i].topk(k_active).indices.tolist()) | set(b[i].topk(k_active).indices.tolist()))
        per_pos_top10_max_abs.append(float(diff[active].max().item()) if active else 0.0)

        log_pa = a64 - torch.logsumexp(a64, dim=-1)
        log_pb = b64 - torch.logsumexp(b64, dim=-1)
        kl = float((log_pa.exp() * (log_pa - log_pb)).sum().item())
        kls.append(max(0.0, kl))

    # Annotate each disagreement with A's own margin to second-best so near-ties are obvious.
    disagreements = []
    for d in parity_b_vs_a["disagreements"]:
        i = d["index"]
        row_a = a[i].double()
        a_tok = d["ref"]
        b_tok = d["ours"]
        disagreements.append(
            dict(
                index=i,
                abs_pos=prompt_tokens + i,
                a_token=a_tok,
                b_token=b_tok,
                margin_in_b=d["margin"],
                margin_in_a=float(row_a[a_tok].item() - row_a[b_tok].item()),
                rank_of_a_in_b=d["ref_rank"],
                max_abs_diff=per_pos_max_abs[i],
                top10_max_abs_diff=per_pos_top10_max_abs[i],
                kl=kls[i],
            )
        )

    by_abs = sorted(range(n), key=lambda idx: -per_pos_max_abs[idx])[:top_n]
    by_kl = sorted(range(n), key=lambda idx: -kls[idx])[:top_n]
    worst_abs_positions = [
        _position_diagnostic(a[i], b[i], i, prompt_tokens=prompt_tokens, k_b=k_b, kl=kls[i], top_n=top_n)
        for i in by_abs
    ]
    worst_kl_positions = [
        _position_diagnostic(a[i], b[i], i, prompt_tokens=prompt_tokens, k_b=k_b, kl=kls[i], top_n=top_n)
        for i in by_kl
    ]

    return dict(
        label_a=label_a,
        label_b=label_b,
        tokens=n,
        top1_agreed=parity_b_vs_a["top1_agreed"],
        top1_rate=parity_b_vs_a["top1_rate"],
        disagreement_count=len(disagreements),
        max_disagreement_margin=parity_b_vs_a["max_disagreement_margin"],
        max_rank_of_a_in_b=parity_b_vs_a["max_ref_rank"],
        mean_rank_of_a_in_b=parity_b_vs_a["mean_ref_rank"],
        rank_of_a_in_b_counts=parity_b_vs_a["ref_rank_counts"],
        mean_self_nll_a=parity_a_self["mean_nll"],
        mean_nll_of_a_under_b=parity_b_vs_a["mean_nll"],
        delta_nll_a_under_b=parity_b_vs_a["mean_nll"] - parity_a_self["mean_nll"],
        max_abs_diff=max_abs,
        max_top10_abs_diff=max(per_pos_top10_max_abs, default=0.0),
        positions_over_2_abs_diff=sum(1 for x in per_pos_max_abs if x > 2.0),
        mean_abs_diff=(sum_abs / total_elems) if total_elems else 0.0,
        rms_diff=math.sqrt(sum_sq / total_elems) if total_elems else 0.0,
        max_kl=max(kls, default=0.0),
        mean_kl=(sum(kls) / n) if n else 0.0,
        per_position_kl=[round(x, 6) for x in kls],
        per_position_max_abs_diff=[round(x, 4) for x in per_pos_max_abs],
        per_position_rms_diff=[round(x, 4) for x in per_pos_rms],
        per_position_top10_max_abs_diff=[round(x, 4) for x in per_pos_top10_max_abs],
        worst_abs_diff_positions=worst_abs_positions,
        worst_kl_positions=worst_kl_positions,
        disagreements=disagreements,
    )


def _sync_and_cpu(model, logits: torch.Tensor) -> torch.Tensor:
    """Finish any asynchronous MoE worker before reading logits back to CPU."""
    moe = getattr(model, "moe", None)
    if hasattr(moe, "synchronize"):
        moe.synchronize()
    return logits.detach().to("cpu", dtype=torch.float32)


@torch.inference_mode()
def teacher_force(
    model,
    state,
    first_logits: torch.Tensor,
    ref_tokens: Sequence[int],
    *,
    k: int = 1,
) -> tuple[torch.Tensor, float]:
    """Feed `ref_tokens[:-1]` into `model.step(state, ...)` in chunks of size `k`.

    `first_logits` is the output of prefill (predicting `ref_tokens[0]`).
    Returns `(logits [N, vocab] float32 on CPU, step_seconds)`.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    n = len(ref_tokens)
    if n < 1:
        raise ValueError("ref_tokens must be non-empty")

    first = _sync_and_cpu(model, first_logits).reshape(-1)
    vocab = first.shape[0]
    out = torch.empty((n, vocab), dtype=torch.float32)
    out[0] = first

    feed = [int(t) for t in ref_tokens[:-1]]
    pos = 1
    t0 = time.perf_counter()
    for start in range(0, len(feed), k):
        chunk = feed[start : start + k]
        step_logits, _ = model.step(state, chunk)
        step_cpu = _sync_and_cpu(model, step_logits)
        if step_cpu.ndim == 1:
            step_cpu = step_cpu.unsqueeze(0)
        if step_cpu.shape != (len(chunk), vocab):
            raise RuntimeError(f"expected step logits {(len(chunk), vocab)}, got {tuple(step_cpu.shape)}")
        out[pos : pos + len(chunk)] = step_cpu
        pos += len(chunk)
    elapsed = time.perf_counter() - t0
    assert pos == n
    return out, elapsed


def snapshot_state(state, logits: torch.Tensor, ids: Sequence[int], **made) -> dict:
    """In-memory snapshot of a post-prefill State in the same schema as generate.save_state."""
    if state.length != len(ids) or state.tokens != list(ids):
        raise ValueError(f"state has {state.length} tokens, expected {len(ids)}")
    host = lambda t: t.detach().to("cpu", copy=True)
    rows = [len(ids) // state.cfg.compress_ratios[l] for l in state.cfg.kv_source_layers]
    kept = dict(
        format=STATE_FORMAT,
        ids=torch.tensor(list(ids), dtype=torch.int32),
        digest=gen.digest(ids),
        made=made,
        logits=host(logits),
    )
    kept |= {k: [host(t) for t in getattr(state, k)] for k in RINGS}
    kept |= {k: [host(t[:n]) for t, n in zip(getattr(state, k), rows)] for k in ROWS}
    return kept


def open_state(path: str | Path, ids: Sequence[int]) -> dict:
    """Open a prefill state file (compatible with wip/phase6/live generate.save_state)."""
    kept = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if kept.get("format") != STATE_FORMAT:
        raise ValueError(f"{path} has format {kept.get('format')}, not {STATE_FORMAT}")
    want_digest = gen.digest(ids)
    if kept["digest"] != want_digest or gen.digest(kept["ids"].tolist()) != kept["digest"]:
        raise ValueError(
            f"{path} is for another prompt: {len(kept['ids'])} tokens ({kept['digest'][:12]}), "
            f"expected {len(ids)} ({want_digest[:12]})"
        )
    return kept


def restore_state(kept: dict, state) -> torch.Tensor:
    """Reset `state` and restore a prefill snapshot into it. Returns `first_logits` on `state.device`."""
    state.reset()
    for into, out in gen.matched(kept, state):
        into[: len(out)].copy_(out)
    state.tokens = kept["ids"].tolist()
    state.length = state._high = len(state.tokens)
    return kept["logits"].to(state.device)


def parse_k_values(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(k < 1 or k > gen.SPARE for k in vals):
        raise ValueError(f"K values must be in 1..{gen.SPARE}, got {raw!r}")
    seen: list[int] = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    return seen


def format_report(report: dict) -> str:
    """Render a compact markdown table summarizing teacher-forced parity and K/dense comparisons."""
    lines = []
    case = report.get("case", "custom")
    dense = report.get("dense", "?")
    model = report.get("model", "?")
    ref_preset = report.get("reference_preset")
    header = f"### Parity: `{case}` (model={model}, dense={dense}"
    if ref_preset:
        header += f", CPU ref preset={ref_preset}"
    if report.get("state_made_with"):
        header += f", prefill state={report['state_made_with']}"
    header += ")"
    lines.append(header)
    lines.append("")
    lines.append("| Comparison | Tokens | Top-1 | Disagreements | Max margin | Max rank | Mean rank | Mean NLL | Extra |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")

    for k_str, entry in report.get("vs_reference", {}).items():
        m = entry["metrics"]
        top1 = f"{m['top1_agreed']}/{m['tokens']} ({100.0 * m['top1_rate']:.1f}%)"
        extra = f"step={entry['step_s']:.2f}s"
        lines.append(
            f"| K={k_str} vs CPU ref | {m['tokens']} | {top1} | {m['disagreement_count']} | "
            f"{m['max_disagreement_margin']:.4f} | {m['max_ref_rank']} | {m['mean_ref_rank']:.3f} | "
            f"{m['mean_nll']:.4f} | {extra} |"
        )

    for key, cmp_entry in report.get("k_comparisons", {}).items():
        top1 = f"{cmp_entry['top1_agreed']}/{cmp_entry['tokens']} ({100.0 * cmp_entry['top1_rate']:.1f}%)"
        dnll = cmp_entry.get("delta_nll_a_under_b", cmp_entry.get("mean_nll_of_a_under_b", 0.0))
        extra = f"max|d|={cmp_entry['max_abs_diff']:.4g}, mean_kl={cmp_entry['mean_kl']:.4g}"
        if "max_top10_abs_diff" in cmp_entry:
            extra += f", top10|d|={cmp_entry['max_top10_abs_diff']:.4g}"
        if cmp_entry.get("worst_abs_diff_positions"):
            w0 = cmp_entry["worst_abs_diff_positions"][0]
            extra += f", worst@{w0['index']}"
        lines.append(
            f"| {key} | {cmp_entry['tokens']} | {top1} | {cmp_entry['disagreement_count']} | "
            f"{cmp_entry['max_disagreement_margin']:.4f} | {cmp_entry['max_rank_of_a_in_b']} | "
            f"{cmp_entry['mean_rank_of_a_in_b']:.3f} | {dnll:+.4f} (dNLL) | {extra} |"
        )

    if "vs_baseline_logits" in report:
        c = report["vs_baseline_logits"]
        top1 = f"{c['top1_agreed']}/{c['tokens']} ({100.0 * c['top1_rate']:.1f}%)"
        dnll = c.get("delta_nll_a_under_b", c.get("mean_nll_of_a_under_b", 0.0))
        extra = f"max|d|={c['max_abs_diff']:.4g}, mean_kl={c['mean_kl']:.4g}"
        if "max_top10_abs_diff" in c:
            extra += f", top10|d|={c['max_top10_abs_diff']:.4g}"
        lines.append(
            f"| {c['label_a']} vs {c['label_b']} | {c['tokens']} | {top1} | {c['disagreement_count']} | "
            f"{c['max_disagreement_margin']:.4f} | {c['max_rank_of_a_in_b']} | "
            f"{c['mean_rank_of_a_in_b']:.3f} | {dnll:+.4f} (dNLL) | {extra} |"
        )

    return "\n".join(lines)


def arguments(argv: Sequence[str] | None = None):
    from blood.colab import stage

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--proof", choices=("short", "long_210000"), help="Phase 5 proof case (see reference.py)")
    what.add_argument("--prompt", metavar="FILE", help="prompt text or JSON list of token IDs")
    p.add_argument("--reference", metavar="FILE[:KEY]", help="reference continuation token IDs (default: phase5_proof.json:<proof>)")
    p.add_argument("--load-state", metavar="FILE", help="saved prefill state (.pt) to skip prefill")
    p.add_argument("--k-values", default="1,4", help="comma-separated step sizes to evaluate (default: 1,4)")
    p.add_argument("--limit", type=int, help="evaluate only the first N reference tokens")
    p.add_argument("--save-logits", metavar="FILE", help="save first-K logits [N, vocab] as float32 .pt for cross-format comparison")
    p.add_argument("--baseline-logits", metavar="FILE", help="compare first-K logits against a saved baseline .pt (e.g. BF16 vs PAIR4)")
    p.add_argument("--baseline-label", default="baseline", help="label for --baseline-logits in the report")
    p.add_argument("--json", metavar="OUT", default=os.getenv("HFJOB_REPORT"), help="write full JSON report to OUT (default: that of an hfjob session)")
    p.add_argument("--engram", metavar="FILE", help="packed Engram file")
    p.add_argument("--holder", metavar="DIR", default=os.getenv("HFJOB_HOLDER"), help="attach to a running weight holder (default: that of an hfjob session)")
    p.add_argument("--tokenizer", metavar="DIR", help="tokenizer directory")
    p.add_argument("--model", choices=("fast", "plain"), default="fast")
    p.add_argument("--hot-set", choices=("follow", "fixed"), default="follow")
    p.add_argument("--threads", type=int, help="threads for cold experts")
    p.add_argument("--thinking", default="max")
    stage._add_plan_args(p)
    p.set_defaults(dspine2_gb=0.0)
    a = p.parse_args(argv)
    if a.engram:
        a.engram_mode = "skip"
    if not a.proof and not a.reference:
        p.error("--reference is required when --prompt is used")
    a.k_list = parse_k_values(a.k_values)
    # generate.load() expects these attributes
    a.draft = "0"
    a.drafter_holder = None
    a.needle = None
    a.engram_ram, a.engram_store = 2, "/dev/shm/engram"
    return a


def main(argv: Sequence[str] | None = None, load=gen.load, codec=None) -> int:
    from blood.colab.hybrid.prefill import prefill

    a = arguments(argv)
    case = a.proof or Path(a.prompt).name
    ref_spec = a.reference or f"{DEFAULT_REFERENCE_PATH}:{a.proof}"
    report = gen.Report(
        a.json,
        case=case,
        reference_source=ref_spec,
        reference_preset=PROOF_PRESETS.get(a.proof),
        k_values=a.k_list,
    )

    with report.phase("prompt"):
        if a.proof:
            from blood.colab.hybrid.reference import prompt_ids as build_proof_ids

            if a.tokenizer and codec is None:
                from blood.serve.encoding_bridge import DeepSeekCodec

                codec = DeepSeekCodec(Path(a.tokenizer))
            ids = build_proof_ids(a.proof, codec)
        else:
            if codec is None:
                from blood.serve.download_tokenizer import download_all
                from blood.serve.encoding_bridge import DeepSeekCodec

                codec = DeepSeekCodec(download_all(Path(a.tokenizer)) if a.tokenizer else download_all())
            ids, _ = gen.read_prompt(a, codec)
        ref_tokens = gen.read_reference(ref_spec)
        if a.limit is not None:
            ref_tokens = ref_tokens[: a.limit]
        if not ref_tokens:
            raise ValueError("reference token list is empty")
        report["prompt_tokens"] = len(ids)
        report["prompt_ids_sha256"] = gen.digest(ids)
        report["reference_tokens"] = len(ref_tokens)
        report["reference_ids_sha256"] = gen.digest(ref_tokens)

    room = len(ids) + len(ref_tokens) + gen.SPARE
    with gen.ending(), contextlib.ExitStack() as closing:
        model, layout, _drafter, open_moe, make_state = load(a, report, closing, room)
        state = make_state(room)

        if a.load_state:
            with report.phase("load_state"):
                kept = open_state(a.load_state, ids)
                report["state_loaded"] = str(a.load_state)
                report["state_made_with"] = gen.made_with(kept, a.load_state, report)
                first_logits = restore_state(kept, state)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        else:
            with report.phase("prefill"):
                first_logits, _ = gen.prompted(prefill, report)(model, layout, state, ids)
                kept = snapshot_state(state, first_logits, ids, dense=report.get("dense"), weights=report.get("weights"), model=report.get("model"))

        with report.phase("open_experts"):
            open_moe()

        if torch.cuda.is_available():
            gen.reserve()

        logits_by_k: dict[int, torch.Tensor] = {}
        vs_reference: dict[str, dict] = {}
        for idx, k in enumerate(a.k_list):
            if idx > 0:
                with report.phase(f"restore_for_k{k}"):
                    first_logits = restore_state(kept, state)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
            with report.phase(f"teacher_force_k{k}"):
                logits_k, step_s = teacher_force(model, state, first_logits, ref_tokens, k=k)
                metrics = score_logits(logits_k, ref_tokens)
                logits_by_k[k] = logits_k
                vs_reference[str(k)] = dict(k=k, step_s=step_s, metrics=metrics)

        report["vs_reference"] = vs_reference

        base_k = a.k_list[0]
        base_logits = logits_by_k[base_k]
        k_comparisons = {}
        for k in a.k_list[1:]:
            k_comparisons[f"K={base_k} vs K={k}"] = compare_logits(
                base_logits,
                logits_by_k[k],
                label_a=f"K={base_k}",
                label_b=f"K={k}",
                prompt_tokens=len(ids),
                k_b=k,
            )
        report["k_comparisons"] = k_comparisons

        if a.save_logits:
            out_path = Path(a.save_logits)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            part = out_path.with_name(out_path.name + ".part")
            torch.save(
                dict(
                    case=case,
                    dense=report.get("dense"),
                    model=report.get("model"),
                    k=base_k,
                    prompt_digest=report["prompt_ids_sha256"],
                    ref_digest=report["reference_ids_sha256"],
                    logits=base_logits,
                ),
                part,
            )
            os.replace(part, out_path)
            report["saved_logits"] = str(out_path)

        if a.baseline_logits:
            base_blob = torch.load(a.baseline_logits, map_location="cpu", weights_only=True)
            if base_blob.get("prompt_digest") != report["prompt_ids_sha256"]:
                raise ValueError("baseline logits prompt_digest does not match current prompt")
            if base_blob.get("ref_digest") != report["reference_ids_sha256"]:
                raise ValueError("baseline logits ref_digest does not match current reference tokens")
            label_a = a.baseline_label or f"{base_blob.get('dense', 'baseline')}(K={base_blob.get('k', '?')})"
            label_b = f"{report.get('dense', 'current')}(K={base_k})"
            report["vs_baseline_logits"] = compare_logits(
                base_blob["logits"],
                base_logits,
                label_a=label_a,
                label_b=label_b,
                prompt_tokens=len(ids),
                k_b=base_k,
            )

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            report["vram_in_use_at_end_bytes"] = total - free

    report.save()
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
