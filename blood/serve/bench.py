#!/usr/bin/env python3
"""Multi-turn streaming benchmark client for blood.serve.

Sends real multi-turn chats through /v1/chat/completions and reports TTFT,
reasoning tok/s, answer tok/s, and cached tokens on turn 2 per chat and in total.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .auth import load_key_file


@dataclass
class TurnMetrics:
    chat_idx: int
    turn_idx: int
    ttft_s: float
    wall_s: float
    reasoning_s: float
    answer_s: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    answer_tokens: int
    assistant_text: str
    prefill_s: float
    decode_s: float
    end_s: float
    generated: int
    finish_reason: str = ""
    token_times: List[float] = field(default_factory=list)
    prefix_sha256: Optional[str] = None


DEFAULT_TURN_PROMPTS = [
    (
        "Write a concise Python function to merge two sorted lists without using sorted(), "
        "and briefly explain its time complexity."
    ),
    (
        "Now extend that function to merge k sorted lists using heapq, and state the new time complexity."
    ),
]


async def require_disk_load(log: Path, depth: int) -> None:
    """The engine emits its load diagnostic before start (the first role chunk).
    Give the separate stderr reader time to flush, then disconnect on a miss.
    """
    expected = f"prefix store: loaded chat=0 tokens={depth - 1}"
    for _ in range(20):
        current = log.read_text().rsplit("start chats=", 1)[-1]
        if expected in current.splitlines():
            return
        await asyncio.sleep(0.1)
    raise RuntimeError("prefix load missing at stream start")


async def run_turn(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    model: str,
    messages: List[Dict[str, Any]],
    *,
    chat_idx: int,
    turn_idx: int,
    max_tokens: int,
    reasoning_effort: str,
    disk_probe=None,
) -> TurnMetrics:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }

    t_start = time.monotonic()
    t_first_tok: Optional[float] = None
    t_first_reason: Optional[float] = None
    t_last_reason: Optional[float] = None
    t_first_answer: Optional[float] = None
    t_last_answer: Optional[float] = None

    content_chunks: List[str] = []
    token_times: List[float] = []
    finish_reason: str = ""
    usage: Dict[str, Any] = {}
    timings = {}
    prefix_sha256: Optional[str] = None
    done = False

    async with client.stream("POST", url, headers=headers, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.aiter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                done = True
                break
            chunk = json.loads(data_str)
            if "error" in chunk:
                raise RuntimeError("stream error")
            if disk_probe is not None:
                await require_disk_load(*disk_probe)
                disk_probe = None
            if chunk.get("usage"):
                timings = chunk.get("timings", {})
                usage = chunk["usage"]
                prefix_sha256 = chunk.get("prefix_sha256")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            fr = choices[0].get("finish_reason")
            if fr is not None:
                finish_reason = str(fr)
            delta = choices[0].get("delta") or {}
            now = time.monotonic()
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            got_tok = False
            if rc:
                if t_first_tok is None:
                    t_first_tok = now
                else:
                    got_tok = True
                if t_first_reason is None:
                    t_first_reason = now
                t_last_reason = now
            if ct:
                if t_first_tok is None:
                    t_first_tok = now
                else:
                    got_tok = True
                if t_first_answer is None:
                    t_first_answer = now
                t_last_answer = now
                content_chunks.append(ct)
            if got_tok:
                token_times.append(now)

    if not done or not usage or t_first_tok is None:
        raise ValueError("incomplete stream")
    t_end = time.monotonic()
    ttft_s = (t_first_tok - t_start) if t_first_tok is not None else (t_end - t_start)
    wall_s = t_end - t_start

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    answer_tokens = max(0, completion_tokens - reasoning_tokens)

    if t_first_reason is not None and t_last_reason is not None:
        reasoning_end = t_first_answer if t_first_answer is not None else t_last_reason
        reasoning_s = max(1e-6, reasoning_end - t_first_reason)
    else:
        reasoning_s = 0.0

    if t_first_answer is not None and t_last_answer is not None:
        answer_s = max(1e-6, t_end - t_first_answer)
    else:
        answer_s = 0.0

    if "reasoning_us" in timings:
        reasoning_s = timings["reasoning_us"] / 1e6
        answer_s = timings["answer_us"] / 1e6
        answer_tokens = timings["answer_tokens"]

    return TurnMetrics(
        chat_idx=chat_idx,
        turn_idx=turn_idx,
        ttft_s=ttft_s,
        wall_s=wall_s,
        reasoning_s=reasoning_s,
        answer_s=answer_s,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        answer_tokens=answer_tokens,
        assistant_text="".join(content_chunks),
        prefill_s=timings.get("prompt_us", 0) / 1e6 or ttft_s,
        decode_s=timings.get("gen_us", 0) / 1e6 or wall_s - ttft_s,
        end_s=t_end,
        generated=timings.get("generated_tokens", completion_tokens),
        finish_reason=finish_reason,
        token_times=token_times,
        prefix_sha256=prefix_sha256,
    )


def session_prompt(chat_idx):
    return f"Session #{chat_idx}. You are a concise assistant."


async def run_chat(
    client: httpx.AsyncClient,
    base_url: str,
    headers: Dict[str, str],
    model: str,
    chat_idx: int,
    turns: List[str],
    max_tokens: int,
    reasoning_effort: str,
    disk_probe=None,
) -> List[TurnMetrics]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": session_prompt(chat_idx)}
    ]
    results: List[TurnMetrics] = []
    for t_idx, user_text in enumerate(turns, start=1):
        messages.append({"role": "user", "content": user_text})
        m = await run_turn(
            client,
            url,
            headers,
            model,
            messages,
            chat_idx=chat_idx,
            turn_idx=t_idx,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            disk_probe=disk_probe,
        )
        results.append(m)
        messages.append({"role": "assistant", "content": m.assistant_text or "OK."})
    return results


CASES = {
    "chat": ["Explain why the sky is blue in two sentences."],
    "code": DEFAULT_TURN_PROMPTS[:1],
    "math": ["How many integers from 1 to 1000 are divisible by 3 or 7? Show your work."],
    "cache": DEFAULT_TURN_PROMPTS,
    "batch": ["Describe three ways to improve the reliability of a train service."],
}


def needle_prompt(depth, effort, codec=None):
    """Count the full templated prompt with the same pinned codec as the server."""
    from .encoding_bridge import DeepSeekCodec

    codec = codec or DeepSeekCodec()
    rng = random.Random(depth)
    fact = f"ORCHID-{rng.randrange(100000, 1000000)}"

    def record(i):
        place = rng.choice(("river", "hill", "depot", "station", "harbor"))
        return f"Record {i}: {place} {rng.randrange(1000)} received {rng.randrange(1000)} crates.\n"

    # Trim only the filler, never the question or the planted fact.
    filler = "".join(record(i) for i in range(depth // 10 + 1))
    ids = codec.tokenizer.encode(filler, add_special_tokens=False).ids
    count = depth - 110
    padding = 0
    for _ in range(6):
        if count < 2 or count > len(ids):
            raise ValueError("invalid needle depth")
        mid = count // 2
        text = (codec.tokenizer.decode(ids[:mid]) + f"\nThe lighthouse code is {fact}.\n"
                + codec.tokenizer.decode(ids[mid:count])
                + " x" * padding + "\nWhat is the lighthouse code? Reply only with the code.")
        messages = [{"role": "system", "content": session_prompt(0)}, {"role": "user", "content": text}]
        actual = len(codec.encode_chat(messages, reasoning_effort=effort)[1])
        if actual == depth:
            return text, fact
        padding += depth - actual
    raise ValueError("needle depth mismatch")


def phase4_metrics(turns):
    # Relay includes the first generated token in prompt_us. gen_us covers
    # subsequent tokens. Report both the union window (overall_tok_s) and
    # the overlap window where every chat is decoding (all_decode_tok_s).
    prefill = sum(m.prefill_s for m in turns)
    decode = max(m.end_s for m in turns) - min(m.end_s - m.decode_s for m in turns)
    generated = sum(max(0, m.generated - 1) for m in turns)
    if decode <= 0 or not generated:
        raise ValueError("missing decode timing")

    overall_tok_s = generated / decode
    all_start = max(m.end_s - m.decode_s for m in turns)
    all_end = min(m.end_s for m in turns)
    all_decode_s = max(0.0, all_end - all_start)
    if all_decode_s > 0:
        overlap_tokens = 0.0
        for m in turns:
            gen_decode = max(0, m.generated - 1)
            times = getattr(m, "token_times", None) or []
            if len(times) >= 2:
                in_win = sum(1 for t in times if all_start <= t <= all_end)
                overlap_tokens += gen_decode * (in_win / len(times))
            elif m.decode_s > 0:
                overlap_tokens += gen_decode * (all_decode_s / m.decode_s)
        all_decode_tok_s = overlap_tokens / all_decode_s
    else:
        all_decode_tok_s = 0.0

    truncated = any(getattr(m, "finish_reason", "") == "length" for m in turns)
    finish_reason = "length" if truncated else (getattr(turns[0], "finish_reason", "") if turns else "")

    def rate(tokens, seconds):
        return tokens / seconds if seconds else 0.0

    return dict(
        prompt_tokens=sum(m.prompt_tokens for m in turns),
        cached_tokens=sum(m.cached_tokens for m in turns),
        prefill_tok_s=rate(sum(m.prompt_tokens - m.cached_tokens for m in turns), prefill),
        decode_tok_s=generated / sum(m.decode_s for m in turns),
        total_tok_s=all_decode_tok_s if all_decode_tok_s > 0 else overall_tok_s,
        all_decode_tok_s=all_decode_tok_s,
        all_decode_window_s=all_decode_s,
        overall_tok_s=overall_tok_s,
        decode_window_s=decode,
        prefill_s=max(m.prefill_s for m in turns),
        ttft_s=max(m.ttft_s for m in turns),
        reasoning_tok_s=rate(sum(m.reasoning_tokens for m in turns), sum(m.reasoning_s for m in turns)),
        answer_tok_s=rate(sum(m.answer_tokens for m in turns), sum(m.answer_s for m in turns)),
        finish_reason=finish_reason,
        truncated=truncated,
    )


async def run_bench(
    *,
    base_url: str,
    key_file: Path,
    model: str,
    chats: int,
    max_tokens: int,
    reasoning_effort: str,
    turns: List[str],
    case=None,
    tokens=0,
    require_store_log=None,
    prefix_proof: bool = False,
) -> Dict[str, Any]:
    if prefix_proof and case != "needle":
        raise ValueError("prefix proof requires the needle case")
    if case == "needle":
        text, fact = needle_prompt(tokens, reasoning_effort)
        turns = [text]
    elif case:
        turns = CASES[case]
    if case and case != "batch":
        chats = 1
    api_key = load_key_file(key_file)
    headers = {"Authorization": f"Bearer {api_key}"}
    if prefix_proof:
        headers["X-Blood-Prefix-Proof"] = "1"

    t0 = time.monotonic()
    timeout = httpx.Timeout(connect=30.0, read=None if case else 600.0, write=300.0, pool=60.0)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        per_chat = await asyncio.gather(
            *[
                run_chat(client, base_url, headers, model, i,
                         [f"Route {chats}-{i} has {i + 2} stations. {turns[0]}"] if case == "batch" else turns,
                         max_tokens, reasoning_effort,
                         disk_probe=(require_store_log, tokens) if require_store_log else None)
                for i in range(chats)
            ]
        )
    total_wall = max(1e-6, time.monotonic() - t0)

    if case:
        metrics = phase4_metrics([chat[-1] for chat in per_chat])
        if case == "needle":
            metrics["needle_found"] = None if metrics["truncated"] else (fact in per_chat[0][-1].assistant_text)
            digest = per_chat[0][-1].prefix_sha256
            if prefix_proof and digest is not None:
                metrics["prefix_sha256"] = digest
        return metrics

    all_turns = [m for chat_res in per_chat for m in chat_res]
    total_prompt = sum(m.prompt_tokens for m in all_turns)
    total_comp = sum(m.completion_tokens for m in all_turns)
    total_reason = sum(m.reasoning_tokens for m in all_turns)
    total_answer = sum(m.answer_tokens for m in all_turns)
    total_reason_s = sum(m.reasoning_s for m in all_turns)
    total_answer_s = sum(m.answer_s for m in all_turns)
    turn2_cached = sum(m.cached_tokens for m in all_turns if m.turn_idx == 2)
    turn2_prompt = sum(m.prompt_tokens for m in all_turns if m.turn_idx == 2)

    report = {
        "chats": chats,
        "turns_per_chat": len(turns),
        "total_wall_s": round(total_wall, 4),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "total_reasoning_tokens": total_reason,
        "total_answer_tokens": total_answer,
        "total_reasoning_tok_s": round(total_reason / total_reason_s, 2) if total_reason_s > 0 else 0.0,
        "total_answer_tok_s": round(total_answer / total_answer_s, 2) if total_answer_s > 0 else 0.0,
        "aggregate_completion_tok_s": round(total_comp / total_wall, 2),
        "turn2_cached_tokens": turn2_cached,
        "turn2_prompt_tokens": turn2_prompt,
        "per_chat": [
            {
                "chat": c_idx,
                "turns": [
                    {
                        "turn": m.turn_idx,
                        "ttft_s": round(m.ttft_s, 4),
                        "wall_s": round(m.wall_s, 4),
                        "reasoning_tok_s": round(m.reasoning_tokens / m.reasoning_s, 2) if m.reasoning_s > 0 else 0.0,
                        "answer_tok_s": round(m.answer_tokens / m.answer_s, 2) if m.answer_s > 0 else 0.0,
                        "prompt_tokens": m.prompt_tokens,
                        "cached_tokens": m.cached_tokens,
                        "completion_tokens": m.completion_tokens,
                        "reasoning_tokens": m.reasoning_tokens,
                        "answer_tokens": m.answer_tokens,
                    }
                    for m in chat_res
                ],
            }
            for c_idx, chat_res in enumerate(per_chat)
        ],
    }
    return report


def format_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(
        f"Benchmark: {report['chats']} chat(s) x {report['turns_per_chat']} turn(s), "
        f"wall={report['total_wall_s']:.3f}s"
    )
    for chat in report["per_chat"]:
        lines.append(f"  Chat {chat['chat']}:")
        for t in chat["turns"]:
            lines.append(
                f"    Turn {t['turn']}: TTFT={t['ttft_s']*1000:.1f}ms  "
                f"reason={t['reasoning_tok_s']:.1f} tok/s ({t['reasoning_tokens']}t)  "
                f"answer={t['answer_tok_s']:.1f} tok/s ({t['answer_tokens']}t)  "
                f"prompt={t['prompt_tokens']}t  cached={t['cached_tokens']}t"
            )
    lines.append(
        f"  TOTAL: comp={report['total_completion_tokens']}t  "
        f"agg={report['aggregate_completion_tok_s']:.1f} tok/s  "
        f"reason={report['total_reasoning_tok_s']:.1f} tok/s  "
        f"answer={report['total_answer_tok_s']:.1f} tok/s  "
        f"turn2_cached={report['turn2_cached_tokens']}/{report['turn2_prompt_tokens']}t"
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark blood.serve with multi-turn chats")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash-1214")
    parser.add_argument("--chats", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-effort", "--thinking", default="max")
    parser.add_argument("--case", choices=[*CASES, "needle"])
    parser.add_argument("--tokens", type=int, default=32000)
    parser.add_argument("--require-store-log", type=Path,
                        help="abort local needle replay at stream start without a matching disk load")
    parser.add_argument("--prefix-proof", action="store_true",
                        help="report a digest of the first 8 generated token IDs (local needle case only)")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)
    if args.prefix_proof and args.case != "needle":
        parser.error("--prefix-proof requires --case needle")

    max_tokens = args.max_tokens
    if max_tokens is None:
        if args.case == "needle":
            max_tokens = 4096
        elif args.case in ("chat", "code", "math", "cache"):
            max_tokens = 2048
        else:
            max_tokens = 256

    report = asyncio.run(
        run_bench(
            base_url=args.base_url,
            key_file=args.key_file,
            model=args.model,
            chats=args.chats,
            max_tokens=max_tokens,
            reasoning_effort=args.reasoning_effort,
            turns=DEFAULT_TURN_PROMPTS,
            case=args.case, tokens=args.tokens, require_store_log=args.require_store_log,
            prefix_proof=args.prefix_proof,
        )
    )
    if args.json or args.case:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
