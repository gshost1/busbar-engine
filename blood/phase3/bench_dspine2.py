#!/usr/bin/env python3
"""Synthetic benchmark & Genoa 231 GB/s projection for DSpine2-b8 optimizations.

SYNTHETIC FIXTURE ONLY: uses a deterministic synthetic DSpine2-b8 checkpoint
(H=256, ff=256, V=4096, core=256, refine=64, 3 stages, 16 experts) so it runs in
seconds on a 6-core AVX2 host. Reports:
  - Bytes read per draft before (BF16 + full head) vs after (fast4_r3 + short head + early stop)
  - Timing per phase (us/draft) on this host
  - Drafted token agreement vs BF16 and short-head top-1 / top-K recall
  - Projected 36-core AMD Genoa time at 231 GB/s using exact DeepSeek-V4.1-Flash-1214
    DSpine2-b8 tensor dimensions (marked as a projection).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_PHASE3 = Path(__file__).resolve().parent
if str(_PHASE3) not in sys.path:
    sys.path.insert(0, str(_PHASE3))

import dspine2_ref as R
from convert_dspine2 import convert_checkpoint


def _bf16(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, "<f4").view("<u4") >> 16).astype("<u2")


def _write_main_gguf(path: Path, embd: np.ndarray, lm_head: np.ndarray) -> None:
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + text("general.alignment") + struct.pack("<II", 4, 32)
    body = b""
    for name, a in [("token_embd.weight", embd), ("output.weight", lm_head)]:
        body += b"\0" * (-len(body) % 32)
        head += text(name) + struct.pack("<IQQIQ", 2, a.shape[1], a.shape[0], 30, len(body))
        body += _bf16(a).tobytes()
    path.write_bytes(head + b"\0" * (-len(head) % 32) + body)


def build_synthetic_fixture(work: Path, hidden: int = 512, ff: int = 256, vocab: int = 4096,
                            core: int = 256, refine: int = 64, head_dim: int = 64) -> tuple[Path, Path, Path]:
    st_dir = work / "st"
    shutil.rmtree(st_dir, ignore_errors=True)
    cfg = R.make_tiny_safetensors(
        st_dir,
        seed=17,
        hidden=hidden,
        ff=ff,
        stages=3,
        n_experts=16,
        top_k=3,
        n_heads=8,
        head_dim=head_dim,
        block_size=8,
        vocab=vocab,
        core_vocab=core,
        refine_k=refine,
    )
    draft_gguf = work / "synth_dspine2.gguf"
    convert_checkpoint(st_dir, draft_gguf, verbose=False)

    rng = np.random.default_rng(19)
    embd = rng.normal(0.0, 0.05, (vocab, hidden)).astype(np.float32)
    lm_head = rng.normal(0.0, 0.04, (vocab, hidden)).astype(np.float32)
    # Synthetic peaked output head: ~2% of tokens have higher norm (mimicking real trained LLM logit spread).
    hot = rng.choice(vocab, size=max(refine, vocab // 50), replace=False)
    lm_head[hot] *= 4.0
    main_gguf = work / "synth_main.gguf"
    _write_main_gguf(main_gguf, embd, lm_head)

    states_path = work / "synth_states.bin"
    ratio, top, none_u32 = 2, 14, 0xFFFFFFFF
    with open(states_path, "wb") as f:
        for p in range(cfg.sliding_window):
            aux = rng.normal(0.0, 1.0, (4, hidden)).astype(np.float32)
            hid = rng.normal(0.0, 1.0, (hidden,)).astype(np.float32)
            win = rng.normal(0.0, 1.0, (cfg.num_stages, head_dim)).astype("<f2")
            both = np.full((2, top), none_u32, "<u4")
            done = (p + 1) // ratio
            if done > 0:
                k = min(top, done)
                both[0, :k] = np.arange(k, dtype="<u4")
                both[1, :k] = np.arange(k, dtype="<u4")
            row = rng.normal(0.0, 1.0, (head_dim,)).astype("<f2")
            f.write(_bf16(aux).tobytes() + _bf16(hid).tobytes() + win.tobytes() + both.tobytes() + row.tobytes())
    return main_gguf, draft_gguf, states_path


def run_arm(dspine_bin: str, main_gguf: Path, draft_gguf: Path, states_path: Path,
            rounds: int, threads: int, env_extra: dict[str, str]) -> tuple[list[list[int]], dict[str, str]]:
    env = {**os.environ, "BLOOD_THREADS": str(threads), **env_extra}
    out = subprocess.check_output(
        [dspine_bin, "bench", str(main_gguf), str(draft_gguf), str(states_path), str(rounds), "2", "14"],
        env=env,
        text=True,
    )
    toks: list[list[int]] = []
    metrics: dict[str, str] = {}
    for line in out.splitlines():
        if line.startswith("draft "):
            toks.append([int(x) for x in line.split()[2:]])
        elif line.startswith("dspine_phases "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    metrics[k] = v
    return toks, metrics


def print_genoa_projection() -> None:
    """Exact byte-count & projected 36-core AMD Genoa time at 231 GB/s (PROJECTION)."""
    n, ff, stages, B, V = 5120, 2304, 3, 8, 129280
    heads, head, rank, groups, out_rank = 64, 512, 1280, 8, 1024
    hw, ow, gw = heads * head, groups * out_rank, (heads * head) // groups
    core, trans, spine, aux_rank, slot_rank, tail, refine = 8192, 512, 512, 1024, 512, 5120, 1024

    bf16 = lambda r, c: 2 * r * c
    f4 = lambda r, c: (r // 16) * (c // 32) * 272     # experts.fast_size(BITS4, r, c)
    r3 = lambda r, c: (r // 16) * (c // 32) * 208     # experts.fast_size(BITS3, r, c)
    file4 = lambda r, c: (r * c // 32) * 17

    p_catchup_b = bf16(aux_rank, 4 * n) + bf16(aux_rank, n) + bf16(n, aux_rank) + stages * bf16(head, n)
    p_catchup_f = f4(aux_rank, 4 * n) + f4(aux_rank, n) + f4(n, aux_rank) + stages * f4(head, n)

    p_block_b = bf16(n, 2 * n) + bf16((B - 1) * slot_rank, 2 * n) + (B - 1) * bf16(n, slot_rank)
    p_block_f = f4(n, 2 * n) + f4((B - 1) * slot_rank, 2 * n) + (B - 1) * f4(n, slot_rank)

    p_attn_b = stages * (bf16(rank, n) + bf16(head, n) + bf16(24, 4 * n) + bf16(hw, rank) + groups * bf16(out_rank, gw) + bf16(n, ow))
    p_attn_f = stages * (f4(rank, n) + f4(head, n) + bf16(24, 4 * n) + f4(hw, rank) + groups * f4(out_rank, gw) + f4(n, ow))

    p_hop_b = 2 * (bf16(trans, n) + bf16(trans, n) + bf16(n, trans) + 3 * bf16(spine, n) + bf16(n, spine) + bf16(core, n))
    p_hop_f = 2 * (f4(trans, n) + f4(trans, n) + f4(n, trans) + 3 * f4(spine, n) + f4(n, spine) + f4(core, n))

    p_moe_sh_b = stages * (bf16(24, 4 * n) + bf16(128, n) + 3 * bf16(ff, n))
    p_moe_sh_f = stages * (bf16(24, 4 * n) + bf16(128, n) + 3 * f4(ff, n))

    # ~16 distinct routed experts per stage (out of 128, top-3 x 8 slots)
    p_moe_r_b = stages * 16 * 3 * file4(ff, n)
    p_moe_r_f = stages * 16 * 3 * r3(ff, n)

    p_head_b = bf16(V, n)
    quick_signs = (V // 64) * (192 * ((n + 23) // 24) + 768)
    # Short head: 1-bit signs (84.5 MB) + ~15% 2nd-bit strips (12.7 MB) + ~12k exact rows across 8 slots (~122.9 MB)
    p_head_f = quick_signs + int(0.15 * quick_signs) + 12000 * 2 * n

    p_walk_b = (2 + 7 * 3) * bf16(tail, n) + 7 * bf16(refine, n)
    p_walk_f8 = (2 + 7 * 3) * f4(tail, n) + 7 * bf16(refine, n)
    p_walk_f3 = (2 + 3 * 3) * f4(tail, n) + 3 * bf16(refine, n)  # early stop at ~4 tokens (3 tail steps) on chat

    phases = [
        ("catch_up (aux+swa)", p_catchup_b, p_catchup_f, p_catchup_f),
        ("block_of (slot init)", p_block_b, p_block_f, p_block_f),
        ("attention (3 stages)", p_attn_b, p_attn_f, p_attn_f),
        ("hop (2 hops + core_out)", p_hop_b, p_hop_f, p_hop_f),
        ("moe shared+router (3st)", p_moe_sh_b, p_moe_sh_f, p_moe_sh_f),
        ("moe routed (~16e/st)", p_moe_r_b, p_moe_r_f, p_moe_r_f),
        ("candidates (head)", p_head_b, p_head_f, p_head_f),
        ("walk (tail+rescore)", p_walk_b, p_walk_f8, p_walk_f3),
    ]
    bw = 231e9  # 231 GB/s
    print("\n=== PROJECTION: Real DeepSeek-V4.1-Flash-1214 DSpine2-b8 on 36c AMD Genoa @ 231 GB/s ===")
    print(f"{'Phase':<26} {'BF16 MB':>9} {'F4+Short MB':>12} {'Early(4t) MB':>13} {'BF16 ms':>9} {'F4+S ms':>9} {'Early ms':>9}")
    tb = tf = te = 0
    for name, b, f, e in phases:
        tb += b; tf += f; te += e
        print(f"{name:<26} {b/1e6:9.1f} {f/1e6:12.1f} {e/1e6:13.1f} {1e3*b/bw:9.2f} {1e3*f/bw:9.2f} {1e3*e/bw:9.2f}")
    print("-" * 92)
    print(f"{'TOTAL (BW floor)':<26} {tb/1e6:9.1f} {tf/1e6:12.1f} {te/1e6:13.1f} {1e3*tb/bw:9.2f} {1e3*tf/bw:9.2f} {1e3*te/bw:9.2f}")
    # Include realistic ~1.4x compute/barrier overhead factor (observed ~2.3x in AVX2 BF16, drops to ~1.35-1.5x with VNNI/VBMI + fewer barriers)
    print(f"{'Projected (+40% ovhd)':<26} {'':>9} {'':>12} {'':>13} {'50-59ms*':>9} {1.4*1e3*tf/bw:9.2f} {1.4*1e3*te/bw:9.2f}")
    print("* BF16 live measured on 36c Genoa was 50.2-59.6 ms (compute-bound in AVX2 row_bf + full BF16 head).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dspine_bin", help="path to built dspine binary")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--work", type=str, default="")
    args = ap.parse_args()

    tmp = Path(args.work) if args.work else Path(tempfile.mkdtemp(prefix="dspine-bench-"))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        main_gguf, draft_gguf, states_path = build_synthetic_fixture(tmp)
        arms = [
            ("bf16_full", {"BLOOD_DSPINE_QUANT": "bf16", "BLOOD_DSPINE_EXPERTS": "exact", "BLOOD_HEAD": "full"}),
            ("fast4_full", {"BLOOD_DSPINE_QUANT": "fast4", "BLOOD_HEAD": "full"}),
            ("fast4_r3_full", {"BLOOD_DSPINE_QUANT": "fast4_r3", "BLOOD_HEAD": "full"}),
            ("fast4_r3_check", {"BLOOD_DSPINE_QUANT": "fast4_r3", "BLOOD_HEAD": "check"}),
            ("fast4_r3_short", {"BLOOD_DSPINE_QUANT": "fast4_r3", "BLOOD_HEAD": "short"}),
            ("fast4_r3_short_mc", {"BLOOD_DSPINE_QUANT": "fast4_r3", "BLOOD_HEAD": "short", "BLOOD_DSPINE_MIN_CONF": "0.35"}),
        ]
        print(f"=== SYNTHETIC FIXTURE BENCHMARK (H=512, ff=256, V=4096, core=256, refine=64, {args.threads} threads, {args.rounds} rounds) ===")
        ref_toks = None
        print(f"{'Arm':<18} {'Bytes/dr':>10} {'Total us':>9} {'Attn':>7} {'Hop':>7} {'MoE':>7} {'Head':>7} {'Walk':>7} {'AvgTok':>7} {'Agree/BF16':>11} {'HeadRecall':>14}")
        for name, env_extra in arms:
            toks, m = run_arm(args.dspine_bin, main_gguf, draft_gguf, states_path, args.rounds, args.threads, env_extra)
            if ref_toks is None:
                ref_toks = toks
            agree = sum(a == b for r1, r2 in zip(ref_toks, toks) for a, b in zip(r1, r2))
            total_t = sum(len(r) for r in toks)
            recall = m.get("topk_recall", "-")
            avg_t = int(m.get("avg_toks_x100", "0")) / 100.0
            print(
                f"{name:<18} {int(m['bytes_per_draft']):10d} {int(m['total_us']):9d} "
                f"{int(m['attn_us']):7d} {int(m['hop_us']):7d} {int(m['moe_us']):7d} "
                f"{int(m['head_us']):7d} {int(m['walk_us']):7d} {avg_t:7.2f} "
                f"{agree:>4d}/{total_t:<6d} {recall:>14}"
            )
        print_genoa_projection()
    finally:
        if not args.work:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
