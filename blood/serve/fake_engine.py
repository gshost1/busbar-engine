#!/usr/bin/env python3
"""Synthetic fake engine speaking the Blood `layer relay ... --serve 1` line protocol.

Used ONLY for synthetic unit/integration tests and local API verification without a real model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional


EOS_ID = 1
THINK_START_ID = 128821
THINK_END_ID = 128822


def parse_kv(line: str) -> tuple[str, Dict[str, str]]:
    parts = line.strip().split()
    if not parts:
        return "", {}
    verb = parts[0]
    kv: Dict[str, str] = {}
    for item in parts[1:]:
        if "=" in item:
            k, v = item.split("=", 1)
            kv[k] = v
    return verb, kv


def common_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class FakeEngine:
    def __init__(
        self,
        tokenizer_path: Path,
        max_pos: int = 409600,
        chats: int = 2,
        trace_file: Optional[Path] = None,
        token_delay_s: float = 0.002,
    ) -> None:
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.max_pos = max_pos
        self.chats = chats
        self.vocab_size = self.tokenizer.get_vocab_size(with_added_tokens=True)
        self.trace_file = trace_file
        self.token_delay_s = token_delay_s
        self.slots: List[List[int]] = [[] for _ in range(chats)]
        self._cancel_lock = threading.Lock()
        self._cancelled: set[int] = set()
        self._write_lock = threading.Lock()
        self._busy: dict[int, int] = {}

    def _trace(self, record: Dict[str, object]) -> None:
        if self.trace_file is None:
            return
        with self.trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def _emit(self, line: str) -> None:
        with self._write_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def _encode_text(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _choose_output_tokens(self, prompt_tokens: List[int]) -> tuple[List[int], float, float]:
        """Choose synthetic output tokens, prefill delay, and per-token delay based on prompt markers."""
        prompt_text = self.tokenizer.decode(prompt_tokens, skip_special_tokens=False)
        in_thinking = len(prompt_tokens) > 0 and prompt_tokens[-1] == THINK_START_ID

        if "__FAKE_CRASH__" in prompt_text:
            self._trace({"event": "crash_triggered"})
            os._exit(2)

        prefill_delay = 0.0
        tok_delay = self.token_delay_s

        if "__FAKE_SLOW_PREFILL__" in prompt_text:
            prefill_delay = 1.2
        if "__FAKE_SLOW_STREAM__" in prompt_text:
            tok_delay = 0.15

        if "__FAKE_UTF8_SPLIT__" in prompt_text:
            # Multi-byte emoji and CJK characters whose UTF-8 bytes span multiple BPE tokens
            answer_ids = self._encode_text("UTF8 test: 🌍🚀 世界你好! Done.")
            if in_thinking:
                reason_ids = self._encode_text("Checking 🌍 encoding.")
                return reason_ids + [THINK_END_ID] + answer_ids + [EOS_ID], prefill_delay, tok_delay
            return answer_ids + [EOS_ID], prefill_delay, tok_delay

        if "__FAKE_STOP_SPLIT__" in prompt_text:
            # Emit text containing "ALPHA_STOP_HERE" split across tokens
            answer_ids = self._encode_text("Before ") + self._encode_text("AL") + self._encode_text("PHA_") + self._encode_text("STOP_") + self._encode_text("HERE after")
            if in_thinking:
                reason_ids = self._encode_text("Thinking briefly.")
                return reason_ids + [THINK_END_ID] + answer_ids + [EOS_ID], prefill_delay, tok_delay
            return answer_ids + [EOS_ID], prefill_delay, tok_delay

        if "__FAKE_TOOL_CALL__" in prompt_text:
            dsml_text = (
                "\n\n<｜DSML｜ calls>\n"
                '<｜DSML｜ invoke name="get_weather">\n'
                '<｜DSML｜ parameter name="city" string="true">Tokyo</｜DSML｜ parameter>\n'
                '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
                "</｜DSML｜ invoke>\n"
                "</｜DSML｜ calls>"
            )
            answer_ids = self._encode_text("Let me check the weather.") + self._encode_text(dsml_text)
            if in_thinking:
                reason_ids = self._encode_text("I should call get_weather for Tokyo.")
                return reason_ids + [THINK_END_ID] + answer_ids + [EOS_ID], prefill_delay, tok_delay
            return answer_ids + [EOS_ID], prefill_delay, tok_delay

        if "__FAKE_LONG_STREAM__" in prompt_text:
            answer_ids = self._encode_text(" ".join(f"word{i}" for i in range(60)))
            if in_thinking:
                reason_ids = self._encode_text(" ".join(f"step{i}" for i in range(30)))
                return reason_ids + [THINK_END_ID] + answer_ids + [EOS_ID], prefill_delay, tok_delay
            return answer_ids + [EOS_ID], prefill_delay, tok_delay

        fact = re.search(r"The lighthouse code is (ORCHID-\d+)", prompt_text)
        answer_ids = self._encode_text(fact[1] if fact else "Synthetic reply: 4.")
        if in_thinking:
            reason_ids = self._encode_text("2 + 2 equals 4.")
            return reason_ids + [THINK_END_ID] + answer_ids + [EOS_ID], prefill_delay, tok_delay
        return answer_ids + [EOS_ID], prefill_delay, tok_delay

    def _run_worker(self, run_id: int, chat: int, tokens: List[int], steps: int, stop_ids: set[int]) -> None:
        t0 = time.monotonic()
        reused = common_prefix_len(self.slots[chat], tokens)
        self._trace(
            {
                "cmd": "run",
                "id": run_id,
                "chat": chat,
                "prompt": len(tokens),
                "reused": reused,
                "steps": steps,
            }
        )

        if len(tokens) > self.max_pos:
            del self._busy[chat]
            self._emit(f"err id={run_id} msg=prompt exceeds max_pos={self.max_pos}")
            return

        out_tokens, prefill_delay, tok_delay = self._choose_output_tokens(tokens)

        # Simulate prefill delay in small increments so cancel is responsive
        if prefill_delay > 0:
            deadline = time.monotonic() + prefill_delay
            while time.monotonic() < deadline:
                with self._cancel_lock:
                    if run_id in self._cancelled:
                        prompt_us = int((time.monotonic() - t0) * 1_000_000)
                        del self._busy[chat]
                        self._emit(
                            f"done id={run_id} reason=cancelled prompt={len(tokens)} reused={reused} "
                            f"tokens=0 prompt_us={prompt_us} gen_us=0"
                        )
                        return
                time.sleep(0.02)

        prompt_us = int((time.monotonic() - t0) * 1_000_000)
        self._emit(f"start id={run_id} chat={chat} prompt={len(tokens)} reused={reused}")

        t_gen = time.monotonic()
        generated: List[int] = []
        reason = "stop"
        for tid in out_tokens:
            with self._cancel_lock:
                if run_id in self._cancelled:
                    reason = "cancelled"
                    break
            if len(generated) >= steps:
                reason = "length"
                break
            if tok_delay > 0:
                time.sleep(tok_delay)
            with self._cancel_lock:
                if run_id in self._cancelled:
                    reason = "cancelled"
                    break
            generated.append(tid)
            self._emit(f"tok id={run_id} t={tid}")
            if tid in stop_ids:
                reason = "stop"
                break

        self.slots[chat] = list(tokens) + list(generated)
        gen_us = int((time.monotonic() - t_gen) * 1_000_000)
        del self._busy[chat]
        self._emit(
            f"done id={run_id} reason={reason} prompt={len(tokens)} reused={reused} "
            f"tokens={len(generated)} prompt_us={prompt_us} gen_us={gen_us}"
        )

    def serve(self) -> int:
        self._emit(f"ready max_pos={self.max_pos} chats={self.chats} vocab={self.vocab_size}")
        for raw_line in sys.stdin:
            verb, kv = parse_kv(raw_line)
            if not verb:
                continue
            if verb == "quit":
                self._trace({"cmd": "quit"})
                break
            if verb == "cancel":
                run_id = int(kv["id"])
                self._trace({"cmd": "cancel", "id": run_id})
                with self._cancel_lock:
                    self._cancelled.add(run_id)
                continue
            if verb == "run":
                run_id = int(kv["id"])
                chat = int(kv["chat"])
                toks = [int(x) for x in kv["tokens"].split(",") if x]
                steps = int(kv.get("steps", "64"))
                stop_ids = {int(x) for x in kv.get("stop", "1").split(",") if x}
                if chat not in range(self.chats) or chat in self._busy:
                    self._emit(f"err id={run_id} msg=chat {chat} is busy or invalid")
                    continue
                self._busy[chat] = run_id
                th = threading.Thread(
                    target=self._run_worker,
                    args=(run_id, chat, toks, steps, stop_ids),
                    daemon=True,
                )
                th.start()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    # The packed guest exercises the real plan and single-chat anchor paths
    # before launching the HTTP server. Neither requires a tokenizer.
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["plan"]:
        print(json.dumps({"stages": [{"memory": {"peak": 1024}}]}))
        return 0
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--max-pos", type=int, default=409600)
    parser.add_argument("--chats", type=int, default=2)
    if args[:1] == ["relay"]:
        parser.add_argument("model")
        for key in ("layers", "listen", "next"):
            parser.add_argument("--" + key, required=True)
        parser.add_argument("--serve", choices=["1"])
        parser.add_argument("--check", type=int, choices=range(16), default=0)
        parser.add_argument("--phases", choices=["0", "1", "2"])
        parser.add_argument("--markov-table", choices=["off", "strip", "full"])
        parser.add_argument("--spark-quant", choices=["bf16", "fast4", "fast4_r3"])
        draft = parser.add_mutually_exclusive_group()
        draft.add_argument("--spark-file")
        draft.add_argument("--dspine-file")
        for key in ("prefill session back timeout connect-timeout ready-timeout step-timeout offset steps batch "
                    "flight lookup lookup-min depth values stop trap-at spark spark-min together chunk wire "
                    "memory delay head dense experts wide schedule barrier check-all sharing mix engram-bits "
                    "engram-cache copies runs window phase2-dump tokens prompt guess cancel").split():
            parser.add_argument("--" + key)
        parsed = parser.parse_args(args[1:])
        if parsed.layers != "0-40" or parsed.listen != parsed.next:
            parser.error("single-stage relay requires all layers and matching endpoints")
        if not 1 <= parsed.chats <= 4096 or (parsed.check and parsed.chats > 8):
            parser.error("invalid chat count")
        if parsed.serve and any((parsed.runs, parsed.window, parsed.phase2_dump, parsed.tokens,
                                 parsed.prompt, parsed.guess, parsed.cancel)):
            parser.error("incompatible with --serve")
        if not parsed.serve and not parsed.runs:
            parser.error("missing --serve")
    else:
        parser.add_argument("--tokenizer", type=Path, default=Path(".tokenizer/tokenizer.json"))
        parser.add_argument("--trace-file", type=Path, default=None)
        parser.add_argument("--token-delay-ms", type=float, default=2.0)
        parsed = parser.parse_args(args)
    if "--runs" in args:
        row = dict(word.split("=", 1) for word in Path(parsed.runs).read_text().split())
        n = int(row["prompt"]) if "prompt" in row else len(row["tokens"].split(","))
        count = int(row["steps"])
        print("run:", row["label"])
        print("tokens:", *range(3, count + 3))
        print(f"report: prompt_tokens={n} prompt_us=10000 tokens={count} gen_us=80000 end_us=90000")
        print(f"total: prompt_tokens={n} tokens={count} wall_us=90000")
        return 0
    args = parsed
    engine = FakeEngine(
        tokenizer_path=getattr(args, "tokenizer", Path(".tokenizer/tokenizer.json")),
        max_pos=args.max_pos,
        chats=args.chats,
        trace_file=getattr(args, "trace_file", None),
        token_delay_s=getattr(args, "token_delay_ms", 2.0) / 1000.0,
    )
    return engine.serve()


if __name__ == "__main__":
    raise SystemExit(main())
