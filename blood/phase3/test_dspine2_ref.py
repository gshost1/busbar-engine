#!/usr/bin/env python3
"""Unit & GGUF parity tests for the tiny DSpine2-b8 NumPy reference."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from blood.phase3.convert_dspine2 import convert_checkpoint
from blood.phase3.dspine2_ref import (
    DSpine2Config,
    DSpine2Reference,
    make_tiny_safetensors,
    make_tiny_target_view,
    read_target_inputs_bin,
    union_l32_l36_indices,
    write_target_inputs_bin,
)


class TestDSpine2Reference(unittest.TestCase):
    def test_safetensors_to_gguf_forward_parity(self) -> None:
        """End-to-end tiny Safetensors -> convert_dspine2 -> GGUF parity + 8/8 draft token match."""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            st_dir = tmp / "tiny_st"
            gguf_path = tmp / "tiny_dspine2.gguf"

            cfg = make_tiny_safetensors(st_dir, seed=42)
            summary = convert_checkpoint(st_dir, gguf_path, verbose=False)
            self.assertGreater(summary["total_bytes"], 0)
            self.assertTrue(gguf_path.is_file())

            ref_st = DSpine2Reference.from_safetensors(st_dir)
            ref_gguf = DSpine2Reference.from_gguf(gguf_path)

            tv = make_tiny_target_view(cfg, seed=101)
            out_st = ref_st.forward(tv)
            out_gguf = ref_gguf.forward(tv)

            # Shapes & finiteness
            self.assertEqual(out_st.draft_token_ids.shape, (8,))
            self.assertEqual(out_gguf.draft_token_ids.shape, (8,))
            self.assertEqual(out_st.tail_scores.shape, (8, 16))
            self.assertEqual(out_st.pass1_logits.shape, (8, 128))
            self.assertEqual(len(out_st.stage_hiddens), 3)
            self.assertTrue(np.all(np.isfinite(out_gguf.h_base)))
            self.assertTrue(np.all(np.isfinite(out_gguf.tail_scores)))
            self.assertTrue(np.all((out_gguf.confidence > 0.0) & (out_gguf.confidence <= 1.0)))

            # Strict value parity across every hidden state & tail logits
            self.assertLessEqual(
                float(np.max(np.abs(out_st.fused_anchor_hidden - out_gguf.fused_anchor_hidden))),
                1e-4,
            )
            for s, (hs_st, hs_gg) in enumerate(zip(out_st.stage_hiddens, out_gguf.stage_hiddens)):
                diff = float(np.max(np.abs(hs_st - hs_gg)))
                self.assertLessEqual(diff, 1e-4, f"Stage {s} hidden max_abs_diff={diff}")

            h_base_diff = float(np.max(np.abs(out_st.h_base - out_gguf.h_base)))
            p1_diff = float(np.max(np.abs(out_st.pass1_logits - out_gguf.pass1_logits)))
            tail_diff = float(np.max(np.abs(out_st.tail_scores - out_gguf.tail_scores)))
            self.assertLessEqual(h_base_diff, 1e-4, f"h_base max_abs_diff={h_base_diff}")
            self.assertLessEqual(p1_diff, 1e-4, f"pass1_logits max_abs_diff={p1_diff}")
            self.assertLessEqual(tail_diff, 1e-4, f"tail_scores max_abs_diff={tail_diff}")

            # 8/8 exact draft token ID & candidate shortlist match
            np.testing.assert_array_equal(out_st.draft_token_ids, out_gguf.draft_token_ids)
            np.testing.assert_array_equal(out_st.tail_cand_ids, out_gguf.tail_cand_ids)

    def test_mask_token_comes_from_the_checkpoint(self) -> None:
        """The slots behind the anchor start from the checkpoint's mask token, which is not the last one."""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            cfg = make_tiny_safetensors(tmp / "st", seed=42)
            convert_checkpoint(tmp / "st", tmp / "m.gguf", verbose=False)
            ref = DSpine2Reference.from_gguf(tmp / "m.gguf")
            self.assertEqual((cfg.mask_token_id, cfg.vocab_size), (123, 128))
            self.assertEqual(ref.cfg.mask_token_id, 123)
            self.assertEqual(DSpine2Reference.from_safetensors(tmp / "st").cfg.mask_token_id, 123)

            # The last token instead has to show, or no parity test would notice it.
            tv = make_tiny_target_view(cfg, seed=101)
            right = ref.forward(tv)
            ref.cfg = dataclasses.replace(ref.cfg, mask_token_id=cfg.vocab_size - 1)
            wrong = ref.forward(tv)
            self.assertGreater(float(np.abs(right.h_base[1:] - wrong.h_base[1:]).max()), 1e-2)
            self.assertNotEqual(right.draft_token_ids.tolist(), wrong.draft_token_ids.tolist())

            kvs = {"dspine2.vocab_size": 128}
            with self.assertRaisesRegex(ValueError, "without dspine2.mask_token_id"):
                DSpine2Config.from_gguf_kvs(kvs)
            with self.assertRaisesRegex(ValueError, "outside"):
                DSpine2Config.from_gguf_kvs({**kvs, "dspine2.mask_token_id": 128})

    def test_determinism_and_target_inputs_bin_roundtrip(self) -> None:
        """Repeated runs with the same seed and binary TargetView round-trip are bit-identical."""
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            st1, st2 = tmp / "st1", tmp / "st2"
            g1, g2 = tmp / "m1.gguf", tmp / "m2.gguf"
            inp_bin = tmp / "inputs.bin"

            cfg1 = make_tiny_safetensors(st1, seed=77)
            cfg2 = make_tiny_safetensors(st2, seed=77)
            self.assertEqual(cfg1, cfg2)
            convert_checkpoint(st1, g1, verbose=False)
            convert_checkpoint(st2, g2, verbose=False)
            self.assertEqual(g1.read_bytes(), g2.read_bytes())

            tv = make_tiny_target_view(cfg1, seed=202)
            write_target_inputs_bin(inp_bin, tv)
            tv_rt = read_target_inputs_bin(inp_bin)

            out1 = DSpine2Reference.from_gguf(g1).forward(tv)
            out2 = DSpine2Reference.from_gguf(g2).forward(tv_rt)
            np.testing.assert_array_equal(out1.draft_token_ids, out2.draft_token_ids)
            np.testing.assert_array_equal(out1.h_base, out2.h_base)
            np.testing.assert_array_equal(out1.tail_scores, out2.tail_scores)

    def test_union_l32_l36_order_preserving(self) -> None:
        """Verify Q1 order-preserving union: L36 verbatim + first novel L32 + -1 padding."""
        l36 = np.array([10, 5, 20, -1], dtype=np.int32)
        l32 = np.array([20, 99, -1, 5, 42, 7], dtype=np.int32)
        # Keep all 4 of L36, then take first 2 novel from L32 in input order: [99, 42]
        got = union_l32_l36_indices(l36, l32, target_k=6)
        np.testing.assert_array_equal(got, np.array([10, 5, 20, -1, 99, 42], dtype=np.int32))

        # When fewer novel slots exist than target_k - base_k, pad with -1
        got_pad = union_l32_l36_indices(l36, l32, target_k=8)
        np.testing.assert_array_equal(got_pad, np.array([10, 5, 20, -1, 99, 42, 7, -1], dtype=np.int32))

    def test_cli_emit_fixture_smoke(self) -> None:
        """CLI `--emit-fixture` writes GGUF, target inputs bin, and golden JSON in < 2s."""
        with tempfile.TemporaryDirectory() as tmp_s:
            out_dir = Path(tmp_s) / "fixture"
            t0 = time.monotonic()
            proc = subprocess.run(
                [sys.executable, "blood/phase3/dspine2_ref.py", "--emit-fixture", str(out_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            elapsed = time.monotonic() - t0
            self.assertIn("Emitted DSpine2 tiny fixture", proc.stdout)
            self.assertLess(elapsed, 2.0, f"--emit-fixture took too long: {elapsed:.2f}s")

            gguf_path = out_dir / "tiny_dspine2.gguf"
            inp_path = out_dir / "tiny_target_inputs.bin"
            golden_path = out_dir / "tiny_golden.json"
            self.assertTrue(gguf_path.is_file())
            self.assertTrue(inp_path.is_file())
            self.assertTrue(golden_path.is_file())

            golden = json.loads(golden_path.read_text(encoding="utf-8"))
            self.assertEqual(len(golden["draft_token_ids"]), 8)
            self.assertEqual(len(golden["stage_hidden_l2"]), 3)
            self.assertEqual(len(golden["tail_scores"]), 8)

            # Re-run from emitted files and verify exact golden match
            ref = DSpine2Reference.from_gguf(gguf_path)
            tv = read_target_inputs_bin(inp_path)
            out = ref.forward(tv)
            self.assertEqual([int(x) for x in out.draft_token_ids], golden["draft_token_ids"])
            np.testing.assert_allclose(out.tail_scores, np.array(golden["tail_scores"], dtype=np.float32), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
