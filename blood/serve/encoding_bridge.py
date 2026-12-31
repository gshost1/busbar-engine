"""Bridge between OpenAI Chat Completions requests and official DeepSeek-V4.1 encoding."""

from __future__ import annotations

import copy
import importlib.util
import json
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tokenizers import Tokenizer

from .download_tokenizer import DEFAULT_OUT_DIR, verify_dir

# Known DeepSeek-V4.1-Flash-1214 control token IDs (also looked up dynamically from tokenizer.json)
DEFAULT_BOS_ID = 0
DEFAULT_EOS_ID = 1
DEFAULT_THINK_START_ID = 128821
DEFAULT_THINK_END_ID = 128822
DEFAULT_DSML_ID = 128825
DEFAULT_ASSISTANT_ID = 128804

EFFORT_ALIASES: Dict[str, Tuple[str, Optional[int]]] = {
    "off": ("chat", None),
    "none": ("chat", None),
    "minimal": ("thinking", 50),
    "low": ("thinking", 50),
    "medium": ("thinking", 75),
    "high": ("thinking", 75),
    "xhigh": ("thinking", 75),
    "max": ("thinking", 100),
}


class _TokenizerAdapter:
    """Expose a tokenizers.Tokenizer as backend_tokenizer for official encoding.tokenize_prompt."""

    def __init__(self, backend: Tokenizer) -> None:
        self.backend_tokenizer = backend


def _load_encoding_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("deepseek_v41_official_encoding", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official encoding module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_thinking_and_effort(
    reasoning_effort: Any = None,
    thinking_mode: Optional[str] = None,
    thinking: Optional[bool] = None,
    enable_thinking: Optional[bool] = None,
    default_effort: str = "max",
) -> Tuple[str, Optional[int]]:
    """Resolve OpenAI / DeepSeek thinking parameters into (thinking_mode, numeric_effort).

    Server default is thinking_mode="thinking" with reasoning_effort="max" (100).
    Explicit "off" or "none" (or thinking=False / enable_thinking=False / thinking_mode="chat")
    disables thinking ("chat" mode).
    """
    resolved_mode: Optional[str] = None
    if thinking_mode is not None:
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError(f"Invalid thinking_mode {thinking_mode!r}; expected 'chat' or 'thinking'")
        resolved_mode = thinking_mode
    elif thinking is not None:
        resolved_mode = "thinking" if bool(thinking) else "chat"
    elif enable_thinking is not None:
        resolved_mode = "thinking" if bool(enable_thinking) else "chat"

    if reasoning_effort is None:
        if resolved_mode == "chat":
            return "chat", None
        reasoning_effort = default_effort

    if isinstance(reasoning_effort, bool):
        raise ValueError("reasoning_effort must be a string alias or integer in [1, 100], not bool")

    if isinstance(reasoning_effort, int):
        if not (1 <= reasoning_effort <= 100):
            raise ValueError(f"Invalid reasoning_effort {reasoning_effort}; expected integer in [1, 100]")
        mode = resolved_mode or "thinking"
        return mode, (reasoning_effort if mode == "thinking" else None)

    if isinstance(reasoning_effort, str):
        key = reasoning_effort.strip().lower()
        if key not in EFFORT_ALIASES:
            raise ValueError(
                f"Invalid reasoning_effort {reasoning_effort!r}; expected int 1-100 or one of {sorted(EFFORT_ALIASES)}"
            )
        alias_mode, budget = EFFORT_ALIASES[key]
        mode = resolved_mode or alias_mode
        if mode == "chat":
            return "chat", None
        # If thinking_mode="thinking" was explicitly forced alongside "none"/"off", fall back to 75 (matching chat_template.jinja)
        return "thinking", (budget if budget is not None else 75)

    raise ValueError(f"Invalid reasoning_effort type: {type(reasoning_effort).__name__}")


def _extract_text_content(content: Any) -> str:
    """Normalize OpenAI message content (None, str, or list of content parts) to str."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text", "")))
                else:
                    raise ValueError(f"Unsupported content block type {itype!r} (text-only server)")
            else:
                raise ValueError(f"Unsupported content part: {type(item).__name__}")
        return "\n".join(parts) if len(parts) > 1 else (parts[0] if parts else "")
    raise ValueError(f"Unsupported message content type: {type(content).__name__}")


def normalize_openai_messages(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Adapt OpenAI Chat Completions messages into the shape expected by official encoding.py."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    out: List[Dict[str, Any]] = []
    for raw in messages:
        if not isinstance(raw, dict):
            raise ValueError("Each message must be an object")
        msg = copy.deepcopy(raw)
        role = msg.get("role")
        if role == "developer":
            msg["role"] = "system"
            role = "system"

        if role not in ("system", "user", "assistant", "tool", "latest_reminder"):
            raise ValueError(f"Unsupported message role: {role!r}")

        if "content" in msg and not msg.get("content_blocks"):
            msg["content"] = _extract_text_content(msg["content"])

        if role == "assistant":
            if msg.get("reasoning_content") is None and msg.get("thinking") is not None:
                msg["reasoning_content"] = msg["thinking"]
            # Ensure tool_calls arguments are JSON strings as expected by encoding.py
            if msg.get("tool_calls"):
                norm_tcs = []
                for tc in msg["tool_calls"]:
                    tc_copy = copy.deepcopy(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict) and not isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                    norm_tcs.append(tc_copy)
                msg["tool_calls"] = norm_tcs

        out.append(msg)

    # Top-level tools / response_format attach to leading system message (or a new empty one),
    # matching chat_template.jinja lines 119-125.
    if tools or response_format:
        if out[0].get("role") == "system":
            if tools and not out[0].get("tools"):
                out[0]["tools"] = copy.deepcopy(tools)
            if response_format and not out[0].get("response_format"):
                out[0]["response_format"] = copy.deepcopy(response_format)
        else:
            sys_msg: Dict[str, Any] = {"role": "system", "content": ""}
            if tools:
                sys_msg["tools"] = copy.deepcopy(tools)
            if response_format:
                sys_msg["response_format"] = copy.deepcopy(response_format)
            out.insert(0, sys_msg)

    return out


class DeepSeekCodec:
    """Tokenizer and official V4.1 prompt encoder/decoder."""

    def __init__(self, tokenizer_dir: Path = DEFAULT_OUT_DIR, verify_checksums: bool = True) -> None:
        self.tokenizer_dir = Path(tokenizer_dir)
        if verify_checksums and not verify_dir(self.tokenizer_dir):
            raise RuntimeError(
                f"Pinned tokenizer/encoding files missing or checksum mismatch in {self.tokenizer_dir}. "
                f"Run: python3 -m blood.serve.download_tokenizer --out {self.tokenizer_dir}"
            )
        self.encoding = _load_encoding_module(self.tokenizer_dir / "encoding.py")
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_dir / "tokenizer.json"))
        self._adapter = _TokenizerAdapter(self.tokenizer)

        self.bos_id = self._token_id("<｜begin▁of▁sentence｜>", DEFAULT_BOS_ID)
        self.eos_id = self._token_id("<｜end▁of▁sentence｜>", DEFAULT_EOS_ID)
        self.think_start_id = self._token_id("<think>", DEFAULT_THINK_START_ID)
        self.think_end_id = self._token_id("</think>", DEFAULT_THINK_END_ID)
        self.dsml_id = self._token_id("｜DSML｜", DEFAULT_DSML_ID)
        self.assistant_id = self._token_id("<｜Assistant｜>", DEFAULT_ASSISTANT_ID)
        self.vocab_size = self.tokenizer.get_vocab_size(with_added_tokens=True)

    def _token_id(self, text: str, fallback: int) -> int:
        tid = self.tokenizer.token_to_id(text)
        return tid if tid is not None else fallback

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        reasoning_effort: Any = None,
        thinking_mode: Optional[str] = None,
        thinking: Optional[bool] = None,
        enable_thinking: Optional[bool] = None,
        drop_thinking: bool = True,
        default_effort: str = "max",
    ) -> Tuple[Any, List[int], str]:
        """Encode OpenAI messages into (intact _Prompt, token_ids, thinking_mode)."""
        mode, effort = resolve_thinking_and_effort(
            reasoning_effort=reasoning_effort,
            thinking_mode=thinking_mode,
            thinking=thinking,
            enable_thinking=enable_thinking,
            default_effort=default_effort,
        )
        norm_msgs = normalize_openai_messages(messages, tools=tools, response_format=response_format)
        prompt = self.encoding.encode_messages(
            norm_msgs,
            thinking_mode=mode,
            drop_thinking=drop_thinking,
            reasoning_effort=effort,
        )
        token_ids = self.encoding.tokenize_prompt(prompt, self._adapter)
        return prompt, token_ids, mode

    def parse_dsml_tool_calls(self, raw_dsml_block: str) -> Optional[List[Dict[str, Any]]]:
        """Parse a '<｜DSML｜ calls>...</｜DSML｜ calls>' block into OpenAI tool_calls."""
        prefix = f"<{self.encoding.dsml_token}{self.encoding.tool_calls_block_name}"
        idx = raw_dsml_block.find(prefix)
        if idx < 0:
            return None
        try:
            _, _, calls = self.encoding.parse_tool_calls(idx + len(prefix), raw_dsml_block)
            openai_calls = self.encoding.tool_calls_to_openai_format(calls)
            result: List[Dict[str, Any]] = []
            for call in openai_calls:
                # The parser splits "space::name"; the client knows, and sends back, the whole name.
                space = call.get("namespace")
                result.append(
                    {
                        "id": f"call_{secrets.token_hex(12)}",
                        "type": call.get("type", "function"),
                        "function": {
                            "name": call["function"]["name"] if space is None
                            else f"{space}::{call['function']['name']}",
                            "arguments": call["function"]["arguments"],
                        },
                    }
                )
            return result
        except Exception:
            return None

    def answer_ids(self, message: Dict[str, Any], thinking_mode: str) -> List[int]:
        """The ids the template writes for an answer in a later turn, from behind <think> to the end of sentence."""
        turn = {"role": "user", "content": ""}
        _, ids, _ = self.encode_chat([turn, message, turn], thinking_mode=thinking_mode, drop_thinking=False)
        start = ids.index(self.assistant_id) + 2
        return ids[start:ids.index(self.eos_id, start) + 1]

    def _cut_ids(self, generated: List[int], text: str) -> Optional[List[int]]:
        """Ids of `text`, a beginning of what `generated` says, with as many of the generated ones as fit in it."""
        def say(count):
            return self.tokenizer.decode(generated[:count], skip_special_tokens=False)

        low, high = 0, len(generated)
        while low < high:
            mid = (low + high + 1) // 2
            if len(say(mid)) <= len(text):
                low = mid
            else:
                high = mid - 1
        # Up to three more ids can end within a character.
        for count in range(low, max(-1, low - 5), -1):
            said = say(count)
            if text.startswith(said) and not said.endswith("\ufffd"):
                rest = self.encoding.tokenize_prompt(self.encoding._Prompt(text[len(said):]), self._adapter)
                return generated[:count] + rest
        return None

    def answer_pair(self, decoder: "StreamDecoder") -> Optional[Tuple[List[int], List[int]]]:
        """For a finished answer: what the template writes for the message the client got, and what to put there."""
        message = decoder.message()
        thinking = decoder.thinking_mode == "thinking"
        generated = list(decoder.fed)
        if generated and generated[-1] == self.eos_id:
            generated.pop()
        if decoder.stopped_by_string:
            # The client never got the stop string, so the model must not see it either.
            start = generated.index(self.think_end_id) + 1 if thinking else 0
            content = self._cut_ids(generated[start:], message["content"])
            if content is None:
                return None
            generated[start:] = content
        elif thinking and decoder.phase == "reasoning":
            generated.append(self.think_end_id)  # cut off while thinking
        generated.append(self.eos_id)
        try:
            return self.answer_ids(message, decoder.thinking_mode), generated
        except (ValueError, TypeError, KeyError, AssertionError):
            return None  # the template refuses this text; so it will in the next turn

    def make_stream_decoder(
        self,
        thinking_mode: str,
        stop_strings: Sequence[str] = (),
    ) -> "StreamDecoder":
        return StreamDecoder(self, thinking_mode=thinking_mode, stop_strings=stop_strings)


@dataclass
class StreamDelta:
    """Incremental decoded output from one or more generated tokens."""

    reasoning: str = ""
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    stopped_by_string: bool = False


class StreamDecoder:
    """UTF-8-safe incremental detokenizer with thinking, DSML tool-call, and stop-string support."""

    def __init__(
        self,
        codec: DeepSeekCodec,
        thinking_mode: str,
        stop_strings: Sequence[str] = (),
    ) -> None:
        self.codec = codec
        self.thinking_mode = thinking_mode
        self.fed: List[int] = []  # the ids behind all that was given out, end of sentence included
        self._given: List[StreamDelta] = []
        self.phase = "reasoning" if thinking_mode == "thinking" else "content"
        self.stop_strings = [s for s in stop_strings if s]
        self._stop_holdback = max((len(s) for s in self.stop_strings), default=0) - 1
        if self._stop_holdback < 0:
            self._stop_holdback = 0

        self._dsml_prefix_nl = f"\n\n<{codec.encoding.dsml_token}{codec.encoding.tool_calls_block_name}"
        self._dsml_prefix_bare = f"<{codec.encoding.dsml_token}{codec.encoding.tool_calls_block_name}"
        self._dsml_end = f"</{codec.encoding.dsml_token}{codec.encoding.tool_calls_block_name}>"
        self._dsml_holdback = len(self._dsml_prefix_nl)

        self._utf8_buf: List[int] = []
        self._pending_reasoning = ""
        self._pending_content = ""
        self._tool_buf = ""

        self.stopped_by_string = False
        self.has_tool_calls = False
        self.reasoning_tokens = 0
        self.completion_tokens = 0

    def _give(self, delta: StreamDelta) -> StreamDelta:
        if delta.reasoning or delta.content or delta.tool_calls:
            self._given.append(delta)
        return delta

    def message(self) -> Dict[str, Any]:
        """The answer so far as a client puts it together."""
        content = "".join(d.content for d in self._given)
        calls = [call for d in self._given for call in d.tool_calls]
        message: Dict[str, Any] = {"role": "assistant", "content": content if content or not calls else None}
        reasoning = "".join(d.reasoning for d in self._given)
        if reasoning:
            message["reasoning_content"] = reasoning
        if calls:
            message["tool_calls"] = calls
        return message

    def _decode_utf8_safe(self, token_id: int) -> str:
        """Decode token_id without splitting multi-byte UTF-8 sequences across chunks."""
        self._utf8_buf.append(token_id)
        text = self.codec.tokenizer.decode(self._utf8_buf, skip_special_tokens=False)
        if text.endswith("\ufffd") and len(self._utf8_buf) < 6:
            return ""
        self._utf8_buf.clear()
        return text

    def _flush_utf8(self) -> str:
        if not self._utf8_buf:
            return ""
        text = self.codec.tokenizer.decode(self._utf8_buf, skip_special_tokens=False)
        self._utf8_buf.clear()
        return text

    def _check_stop(self, text: str) -> Tuple[str, bool]:
        """If any stop string appears in text, return (text_before_earliest_stop, True)."""
        if not self.stop_strings:
            return text, False
        best_idx = -1
        for s in self.stop_strings:
            pos = text.find(s)
            if pos >= 0 and (best_idx < 0 or pos < best_idx):
                best_idx = pos
        if best_idx >= 0:
            return text[:best_idx], True
        return text, False

    def feed(self, token_ids: Sequence[int]) -> StreamDelta:
        """Feed one or more generated token IDs and return safe incremental deltas."""
        out_reasoning: List[str] = []
        out_content: List[str] = []
        out_tools: List[Dict[str, Any]] = []

        for tid in token_ids:
            if self.stopped_by_string:
                break
            self.completion_tokens += 1
            self.fed.append(tid)
            if tid == self.codec.eos_id:
                continue

            if self.phase == "reasoning":
                if tid == self.codec.think_end_id:
                    flushed = self._flush_utf8()
                    if flushed:
                        out_reasoning.append(flushed)
                    if self._pending_reasoning:
                        out_reasoning.append(self._pending_reasoning)
                        self._pending_reasoning = ""
                    self.phase = "content"
                    continue

                self.reasoning_tokens += 1
                piece = self._decode_utf8_safe(tid)
                if piece:
                    out_reasoning.append(piece)

            elif self.phase == "content":
                piece = self._decode_utf8_safe(tid)
                if not piece:
                    continue
                self._pending_content += piece

                # Check stop strings first (before DSML detection, in case stop string occurs earlier)
                stop_before, stop_matched = self._check_stop(self._pending_content)

                dsml_idx = self._pending_content.find(self._dsml_prefix_nl)
                dsml_prefix_len = len(self._dsml_prefix_nl)
                if dsml_idx < 0:
                    dsml_idx = self._pending_content.find(self._dsml_prefix_bare)
                    dsml_prefix_len = len(self._dsml_prefix_bare)

                if stop_matched and (dsml_idx < 0 or len(stop_before) <= dsml_idx):
                    if stop_before:
                        out_content.append(stop_before)
                    self._pending_content = ""
                    self.stopped_by_string = True
                    break

                if dsml_idx >= 0:
                    if dsml_idx > 0:
                        out_content.append(self._pending_content[:dsml_idx])
                    # Keep starting at '<｜DSML｜ calls'
                    start_tag = self._pending_content.find(self._dsml_prefix_bare, dsml_idx)
                    self._tool_buf = self._pending_content[start_tag:]
                    self._pending_content = ""
                    self.phase = "tool_calls"
                    if self._dsml_end in self._tool_buf:
                        parsed = self.codec.parse_dsml_tool_calls(self._tool_buf)
                        if parsed:
                            out_tools.extend(parsed)
                            self.has_tool_calls = True
                            self._tool_buf = ""
                    continue

                hold = max(self._stop_holdback, self._dsml_holdback)
                if len(self._pending_content) > hold:
                    cut = len(self._pending_content) - hold
                    out_content.append(self._pending_content[:cut])
                    self._pending_content = self._pending_content[cut:]

            elif self.phase == "tool_calls":
                piece = self._decode_utf8_safe(tid)
                if piece:
                    self._tool_buf += piece
                    if self._dsml_end in self._tool_buf:
                        parsed = self.codec.parse_dsml_tool_calls(self._tool_buf)
                        if parsed:
                            out_tools.extend(parsed)
                            self.has_tool_calls = True
                            self._tool_buf = ""

        return self._give(StreamDelta(
            reasoning="".join(out_reasoning),
            content="".join(out_content),
            tool_calls=out_tools,
            stopped_by_string=self.stopped_by_string,
        ))

    def finish(self) -> StreamDelta:
        """Flush any remaining buffered UTF-8 bytes, pending text, or tool calls at end of stream."""
        out_reasoning: List[str] = []
        out_content: List[str] = []
        out_tools: List[Dict[str, Any]] = []

        if self.stopped_by_string:
            return StreamDelta(stopped_by_string=True)

        tail = self._flush_utf8()
        if self.phase == "reasoning":
            self._pending_reasoning += tail
            if self._pending_reasoning:
                out_reasoning.append(self._pending_reasoning)
                self._pending_reasoning = ""

        elif self.phase == "content":
            self._pending_content += tail
            if self._pending_content:
                before, matched = self._check_stop(self._pending_content)
                if matched:
                    if before:
                        out_content.append(before)
                    self.stopped_by_string = True
                    self._pending_content = ""
                else:
                    dsml_idx = self._pending_content.find(self._dsml_prefix_nl)
                    if dsml_idx < 0:
                        dsml_idx = self._pending_content.find(self._dsml_prefix_bare)
                    if dsml_idx >= 0:
                        if dsml_idx > 0:
                            out_content.append(self._pending_content[:dsml_idx])
                        start_tag = self._pending_content.find(self._dsml_prefix_bare, dsml_idx)
                        parsed = self.codec.parse_dsml_tool_calls(self._pending_content[start_tag:])
                        if parsed:
                            out_tools.extend(parsed)
                            self.has_tool_calls = True
                        else:
                            out_content.append(self._pending_content[dsml_idx:])
                    else:
                        out_content.append(self._pending_content)
                    self._pending_content = ""

        elif self.phase == "tool_calls":
            self._tool_buf += tail
            if self._tool_buf:
                parsed = self.codec.parse_dsml_tool_calls(self._tool_buf)
                if parsed:
                    out_tools.extend(parsed)
                    self.has_tool_calls = True
                else:
                    out_content.append(self._tool_buf)
                self._tool_buf = ""

        return self._give(StreamDelta(
            reasoning="".join(out_reasoning),
            content="".join(out_content),
            tool_calls=out_tools,
            stopped_by_string=self.stopped_by_string,
        ))
