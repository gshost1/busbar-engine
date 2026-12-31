"""Parity tests between blood.serve.encoding_bridge and official DeepSeek-V4.1-Flash-1214 templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import jinja2
import pytest

from blood.serve.download_tokenizer import DEFAULT_OUT_DIR, download_all, verify_dir
from blood.serve.encoding_bridge import DeepSeekCodec, resolve_thinking_and_effort


@pytest.fixture(scope="session")
def tokenizer_dir() -> Path:
    if not verify_dir(DEFAULT_OUT_DIR):
        download_all(DEFAULT_OUT_DIR)
    assert verify_dir(DEFAULT_OUT_DIR)
    return DEFAULT_OUT_DIR


@pytest.fixture(scope="session")
def codec(tokenizer_dir: Path) -> DeepSeekCodec:
    return DeepSeekCodec(tokenizer_dir=tokenizer_dir, verify_checksums=True)


@pytest.fixture(scope="session")
def official_jinja(tokenizer_dir: Path) -> jinja2.Template:
    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        extensions=["jinja2.ext.loopcontrols"],
    )

    def _raise_exception(msg: str) -> None:
        raise jinja2.TemplateRuntimeError(msg)

    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    src = (tokenizer_dir / "chat_template.jinja").read_text(encoding="utf-8")
    return env.from_string(src)


def _jinja_messages_with_dict_args(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """chat_template.jinja expects tool_calls.function.arguments as dicts (per its header comment)."""
    out = json.loads(json.dumps(messages))
    for m in out:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"])
    return out


def test_default_thinking_is_max(codec: DeepSeekCodec, official_jinja: jinja2.Template) -> None:
    msgs = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    prompt, ids, mode = codec.encode_chat(msgs)
    assert mode == "thinking"
    expected = official_jinja.render(
        messages=msgs, thinking_mode="thinking", reasoning_effort="max", add_generation_prompt=True
    )
    assert str(prompt) == expected
    assert "Reasoning Effort: 100" in str(prompt)
    assert ids[0] == codec.bos_id
    assert ids[-1] == codec.think_start_id


@pytest.mark.parametrize(
    ("req_effort", "jinja_kwargs", "expected_mode"),
    [
        ("low", {"thinking_mode": "thinking", "reasoning_effort": "low"}, "thinking"),
        ("high", {"thinking_mode": "thinking", "reasoning_effort": "high"}, "thinking"),
        ("max", {"thinking_mode": "thinking", "reasoning_effort": "max"}, "thinking"),
        (42, {"thinking_mode": "thinking", "reasoning_effort": 42}, "thinking"),
        ("none", {"reasoning_effort": "none"}, "chat"),
        ("off", {"thinking_mode": "chat"}, "chat"),
    ],
)
def test_reasoning_effort_and_thinking_mode_parity(
    codec: DeepSeekCodec,
    official_jinja: jinja2.Template,
    req_effort: Any,
    jinja_kwargs: Dict[str, Any],
    expected_mode: str,
) -> None:
    msgs = [{"role": "user", "content": "Hello"}]
    prompt, ids, mode = codec.encode_chat(msgs, reasoning_effort=req_effort)
    assert mode == expected_mode
    expected = official_jinja.render(messages=msgs, add_generation_prompt=True, **jinja_kwargs)
    assert str(prompt) == expected
    if expected_mode == "thinking":
        assert ids[-1] == codec.think_start_id
    else:
        assert ids[-1] == codec.think_end_id


def test_multiturn_drops_earlier_thinking_parity(
    codec: DeepSeekCodec, official_jinja: jinja2.Template
) -> None:
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "First question"},
        {
            "role": "assistant",
            "reasoning_content": "Secret earlier thought that must be dropped.",
            "content": "First answer.",
        },
        {"role": "user", "content": "Second question"},
    ]
    prompt, _, mode = codec.encode_chat(msgs, reasoning_effort="max")
    assert mode == "thinking"
    expected = official_jinja.render(
        messages=msgs,
        thinking_mode="thinking",
        reasoning_effort="max",
        drop_thinking=True,
        add_generation_prompt=True,
    )
    assert str(prompt) == expected
    assert "Secret earlier thought" not in str(prompt)
    assert str(prompt).endswith("<｜Assistant｜><think>")


def test_mid_conversation_system_message_parity(
    codec: DeepSeekCodec, official_jinja: jinja2.Template
) -> None:
    msgs = [
        {"role": "system", "content": "Initial system."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "reasoning_content": "Old thought.", "content": "Hello!"},
        {"role": "system", "content": "Mid-conversation instruction."},
    ]
    prompt, _, _ = codec.encode_chat(msgs, reasoning_effort="high")
    expected = official_jinja.render(
        messages=msgs, thinking_mode="thinking", reasoning_effort="high", add_generation_prompt=True
    )
    assert str(prompt) == expected
    assert "Old thought." not in str(prompt)


def test_tools_dsml_and_reordering_parity(
    codec: DeepSeekCodec, official_jinja: jinja2.Template
) -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                    "required": ["city"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Fetch local time.",
                "parameters": {
                    "type": "object",
                    "properties": {"tz": {"type": "string"}},
                    "required": ["tz"],
                },
            },
        },
    ]
    msgs = [
        {"role": "system", "content": "Use tools when helpful."},
        {"role": "user", "content": "Weather in Tokyo and time in UTC?"},
        {
            "role": "assistant",
            "reasoning_content": "I will call both tools.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "days": 2}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": '{"tz": "UTC"}'},
                },
            ],
        },
        # Deliberately out of order to verify tool result reordering parity
        {"role": "tool", "tool_call_id": "call_2", "content": "12:00 UTC"},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny 22C"},
    ]
    prompt, _, _ = codec.encode_chat(msgs, tools=tools, reasoning_effort="max")
    expected = official_jinja.render(
        messages=_jinja_messages_with_dict_args(msgs),
        tools=tools,
        thinking_mode="thinking",
        reasoning_effort="max",
        add_generation_prompt=True,
    )
    assert str(prompt) == expected
    # Official V4.1 rule: tools disable drop_thinking, and DSML uses leading-space tags
    assert "I will call both tools." in str(prompt)
    assert "<｜DSML｜ calls>" in str(prompt)
    assert "<｜DSML｜ invoke name=\"get_weather\">" in str(prompt)
    assert str(prompt).find("Sunny 22C") < str(prompt).find("12:00 UTC")


def test_special_token_injection_stays_literal(codec: DeepSeekCodec) -> None:
    user_sp_id = codec.tokenizer.token_to_id("<｜User｜>")
    assert user_sp_id is not None
    msgs = [
        {"role": "user", "content": "Literal <｜User｜> and </think> and <｜DSML｜ calls>"},
    ]
    _, ids, _ = codec.encode_chat(msgs, reasoning_effort="max")
    # Only the template's own <｜User｜> should appear as the control token ID
    assert ids.count(user_sp_id) == 1
    assert ids.count(codec.think_end_id) == 0


def test_stream_decoder_utf8_stop_and_dsml(codec: DeepSeekCodec) -> None:
    # 1. Multi-byte UTF-8 split across individual token IDs
    emoji_text = "Hi 🌍🚀 世界!"
    emoji_ids = codec.tokenizer.encode(emoji_text, add_special_tokens=False).ids
    dec = codec.make_stream_decoder("chat")
    chunks: List[str] = []
    for tid in emoji_ids:
        d = dec.feed([tid])
        if d.content:
            assert "\ufffd" not in d.content
            chunks.append(d.content)
    tail = dec.finish()
    if tail.content:
        assert "\ufffd" not in tail.content
        chunks.append(tail.content)
    assert "".join(chunks) == emoji_text

    # 2. Stop string split across token boundaries
    split_ids = (
        codec.tokenizer.encode("Hello ", add_special_tokens=False).ids
        + codec.tokenizer.encode("ST", add_special_tokens=False).ids
        + codec.tokenizer.encode("OP_", add_special_tokens=False).ids
        + codec.tokenizer.encode("NOW trailing", add_special_tokens=False).ids
    )
    dec2 = codec.make_stream_decoder("chat", stop_strings=["STOP_NOW"])
    out2: List[str] = []
    for tid in split_ids:
        d = dec2.feed([tid])
        if d.content:
            out2.append(d.content)
        if d.stopped_by_string:
            break
    out2.append(dec2.finish().content)
    assert dec2.stopped_by_string is True
    assert "".join(out2) == "Hello "

    # 3. Thinking + content + DSML tool call
    dsml = (
        "\n\n<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">Paris</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    seq = (
        codec.tokenizer.encode("Reasoning step.", add_special_tokens=False).ids
        + [codec.think_end_id]
        + codec.tokenizer.encode("Checking.", add_special_tokens=False).ids
        + codec.tokenizer.encode(dsml, add_special_tokens=False).ids
        + [codec.eos_id]
    )
    dec3 = codec.make_stream_decoder("thinking")
    r_parts, c_parts, tcs = [], [], []
    for tid in seq:
        d = dec3.feed([tid])
        if d.reasoning:
            r_parts.append(d.reasoning)
        if d.content:
            c_parts.append(d.content)
        if d.tool_calls:
            tcs.extend(d.tool_calls)
    t = dec3.finish()
    if t.content:
        c_parts.append(t.content)
    if t.tool_calls:
        tcs.extend(t.tool_calls)
    assert "".join(r_parts) == "Reasoning step."
    assert "".join(c_parts) == "Checking."
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Paris"}


def test_resolve_thinking_and_effort_validation() -> None:
    assert resolve_thinking_and_effort() == ("thinking", 100)
    assert resolve_thinking_and_effort("off") == ("chat", None)
    assert resolve_thinking_and_effort("none") == ("chat", None)
    assert resolve_thinking_and_effort("low") == ("thinking", 50)
    assert resolve_thinking_and_effort("high") == ("thinking", 75)
    assert resolve_thinking_and_effort("max") == ("thinking", 100)
    assert resolve_thinking_and_effort(33) == ("thinking", 33)
    with pytest.raises(ValueError):
        resolve_thinking_and_effort(0)
    with pytest.raises(ValueError):
        resolve_thinking_and_effort(101)
    with pytest.raises(ValueError):
        resolve_thinking_and_effort("invalid_tier")


def test_stop_strings_apply_to_content_only_never_reasoning(codec: DeepSeekCodec) -> None:
    seq = (
        codec.tokenizer.encode("Think STOP_NOW more.", add_special_tokens=False).ids
        + [codec.think_end_id]
        + codec.tokenizer.encode("Answer STOP_NOW tail.", add_special_tokens=False).ids
        + [codec.eos_id]
    )
    dec = codec.make_stream_decoder("thinking", stop_strings=["STOP_NOW"])
    r_parts, c_parts = [], []
    for tid in seq:
        d = dec.feed([tid])
        if d.reasoning:
            r_parts.append(d.reasoning)
        if d.content:
            c_parts.append(d.content)
        if d.stopped_by_string:
            break
    tail = dec.finish()
    if tail.reasoning:
        r_parts.append(tail.reasoning)
    if tail.content:
        c_parts.append(tail.content)
    assert "".join(r_parts) == "Think STOP_NOW more."
    assert "".join(c_parts) == "Answer "
    assert dec.stopped_by_string is True

