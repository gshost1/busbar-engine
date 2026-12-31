"""OpenAI-compatible HTTP server for Blood DeepSeek-V4.1-Flash-1214."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import multiprocessing
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from functools import lru_cache
import secrets
import time
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

import h11
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from uvicorn.protocols.http.h11_impl import H11Protocol

from .auth import load_key_file, verify_bearer
from .download_tokenizer import DEFAULT_OUT_DIR
from .encoding_bridge import DeepSeekCodec, StreamDelta
from .engine import ActiveRun, EngineConfig, EngineManager, EngineUnavailableError, QueueFullError, RunEvent
from .prefix import AnswerMemory

logger = logging.getLogger("blood.serve")

DEFAULT_MODEL_ID = "deepseek-v4.1-flash-1214"
DEFAULT_CONTEXT_WINDOW = 409600
DEFAULT_MAX_TOKENS = 8192
PREFIX_PROOF_HEADER = "x-blood-prefix-proof"
PREFIX_PROOF_TOKENS = 8
DISCONNECT_POLL_S = 0.25


@dataclass
class ServerConfig:
    engine_command: List[str]
    key_file: Path
    tokenizer_dir: Path = DEFAULT_OUT_DIR
    model_id: str = DEFAULT_MODEL_ID
    context_window: int = DEFAULT_CONTEXT_WINDOW
    default_reasoning_effort: str = "max"
    host: str = "127.0.0.1"
    port: int = 8000
    max_body_bytes: int = 16 * 1024 * 1024
    max_concurrency: int = 64
    max_queue_size: int = 16
    header_timeout_s: float = 15.0
    body_timeout_s: float = 60.0
    keepalive_s: float = 10.0
    ready_timeout_s: float = 600.0
    max_restarts: int = 5
    restart_window_s: float = 60.0
    restart_backoff_base_s: float = 0.5
    verify_tokenizer_checksums: bool = True


@lru_cache(maxsize=1)
def _worker_codec(path, verify):
    return DeepSeekCodec(tokenizer_dir=path, verify_checksums=verify)


def _encode_large(path, verify, messages, options):
    # The native tokenizer can hold the GIL for seconds. Only pass ordinary
    # IDs and mode back across the process boundary, never the template object.
    _, tokens, mode = _worker_codec(path, verify).encode_chat(messages, **options)
    return tokens, mode


def _openai_error(
    status_code: int,
    message: str,
    err_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": param,
                "code": code,
            }
        },
    )


def _format_sse(payload: Dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n").encode("utf-8")


def _check_no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        obj.encode("utf-8")
    elif isinstance(obj, list):
        for item in obj:
            _check_no_surrogates(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                k.encode("utf-8")
            _check_no_surrogates(v)


def _validate_tools(tools: Any) -> Optional[JSONResponse]:
    if not isinstance(tools, list):
        return _openai_error(400, "tools must be a list.", param="tools")
    for idx, item in enumerate(tools):
        if not isinstance(item, dict):
            return _openai_error(400, f"tools[{idx}] must be an object.", param="tools")
        fn = item.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            return _openai_error(
                400,
                f"tools[{idx}].function must be an object with a non-empty string 'name'.",
                param="tools",
            )
    return None


async def _read_json_body(request: Request, max_bytes: int) -> tuple[Optional[Dict[str, Any]], Optional[JSONResponse]]:
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > max_bytes:
                return None, _openai_error(
                    413,
                    f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
                    err_type="invalid_request_error",
                    code="request_too_large",
                )
        except ValueError:
            return None, _openai_error(400, "Invalid Content-Length header.")

    chunks: List[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None, _openai_error(
                413,
                f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
                err_type="invalid_request_error",
                code="request_too_large",
            )
        chunks.append(chunk)

    request.state.body_bytes = total
    raw = b"".join(chunks)
    try:
        data = await asyncio.to_thread(json.loads, raw)
    except Exception:
        return None, _openai_error(400, "Request body must be valid UTF-8 JSON.")
    if not isinstance(data, dict):
        return None, _openai_error(400, "Request body must be a JSON object.")
    if b"\\u" in raw or b"\\U" in raw:
        try:
            await asyncio.to_thread(_check_no_surrogates, data)
        except RecursionError:
            return None, _openai_error(400, "Request body is nested too deeply.")
        except UnicodeEncodeError:
            return None, _openai_error(400, "Request body contains invalid Unicode surrogate characters.")
    return data, None


def _parse_stop_strings(raw_stop: Any) -> List[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        if len(raw_stop) > 16:
            raise ValueError("Too many stop strings (max 16)")
        result: List[str] = []
        for s in raw_stop:
            if not isinstance(s, str):
                raise ValueError("Each stop entry must be a string")
            if s:
                result.append(s)
        return result
    raise ValueError("stop must be a string or list of strings")


def _usage_dict(
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    reasoning_tokens: int,
) -> Dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
        "completion_tokens_details": {
            "reasoning_tokens": reasoning_tokens,
        },
    }


def _prefix_proof_requested(request: Request) -> bool:
    """Benchmark opt-in, honored only for a loopback peer (callers authenticate first)."""
    return (
        request.headers.get(PREFIX_PROOF_HEADER) == "1"
        and request.client is not None
        and request.client.host in ("127.0.0.1", "::1")
    )


def _prefix_sha256(tokens: Sequence[int]) -> Optional[str]:
    """Digest the first generated token IDs, or None when the run is too short to compare."""
    if len(tokens) < PREFIX_PROOF_TOKENS:
        return None
    return hashlib.sha256(",".join(map(str, tokens[:PREFIX_PROOF_TOKENS])).encode("ascii")).hexdigest()


def _map_finish_reason(engine_reason: str, stopped_by_string: bool, has_tool_calls: bool) -> str:
    if has_tool_calls and engine_reason in ("stop", ""):
        return "tool_calls"
    if stopped_by_string or engine_reason == "stop":
        return "stop"
    if engine_reason == "length":
        return "length"
    return "stop"


class _Answer:
    """What one run has said so far: the parsed message, its token counts and the engine's clock."""

    def __init__(self, codec: DeepSeekCodec, thinking_mode: str, stop_strings: Sequence[str],
                 prompt_tokens: List[int]) -> None:
        self.codec = codec
        self.prompt_tokens = prompt_tokens
        self.decoder = codec.make_stream_decoder(thinking_mode=thinking_mode, stop_strings=stop_strings)
        self.cached_tokens = 0
        self.engine_reason = "stop"
        self.timings: Dict[str, int] = {}
        self._first_token_at: Optional[float] = None
        self._reasoning_end: Optional[float] = None

    def feed(self, ev: RunEvent) -> StreamDelta:
        if self._first_token_at is None:
            self._first_token_at = ev.received
        if self.decoder.phase == "reasoning" and self.codec.think_end_id in ev.tokens:
            self._reasoning_end = ev.received
        return self.decoder.feed(ev.tokens)

    def done(self, ev: RunEvent) -> None:
        self.cached_tokens = ev.reused
        self.engine_reason = ev.reason
        self.timings = dict(prompt_us=ev.prompt_us, gen_us=ev.gen_us, generated_tokens=ev.total_tokens)
        # Split engine generation time at the reasoning boundary,
        # before the DSML/UTF-8 decoder buffers any visible answer.
        first = self._first_token_at
        if first is not None and ev.gen_us and ev.received > first:
            boundary = self._reasoning_end or (ev.received if self.decoder.reasoning_tokens else first)
            reasoning_us = round(ev.gen_us * (boundary - first) / (ev.received - first))
            self.timings.update(reasoning_us=reasoning_us, answer_us=ev.gen_us - reasoning_us,
                                answer_tokens=self.decoder.completion_tokens - self.decoder.reasoning_tokens
                                - int(self._reasoning_end is not None))

    async def stop(self, engine: EngineManager, run: ActiveRun) -> None:
        """End a run whose text reached a stop string, and take the clock of its `done` if that comes in time."""
        await engine.cancel_run(run)
        while not run.queue.empty():
            ev = run.queue.get_nowait()
            if ev is not None and ev.kind == "done":
                self.done(ev)
        self.engine_reason = "stop"

    async def remember(self, answers: AnswerMemory) -> None:
        """Keep the ids of a whole answer, before the client can ask the next question."""
        if self.engine_reason not in ("stop", "length"):
            return

        def work() -> None:
            pair = self.codec.answer_pair(self.decoder)
            if pair is not None:
                answers.remember(self.prompt_tokens, *pair)

        try:
            await asyncio.to_thread(work)
        except Exception as exc:  # only costs the next turn some prefill
            logger.warning("answer ids not kept: %s", type(exc).__name__)

    def usage(self) -> Dict[str, Any]:
        return {
            "timings": self.timings,
            "usage": _usage_dict(
                prompt_tokens=len(self.prompt_tokens),
                completion_tokens=self.decoder.completion_tokens,
                cached_tokens=self.cached_tokens,
                reasoning_tokens=self.decoder.reasoning_tokens,
            ),
        }

    def finish_reason(self) -> str:
        return _map_finish_reason(
            self.engine_reason,
            stopped_by_string=self.decoder.stopped_by_string,
            has_tool_calls=self.decoder.has_tool_calls,
        )


async def _abandon(engine: EngineManager, start_task: "asyncio.Task[ActiveRun]") -> None:
    """Leave the slot queue, or cancel the run that was just submitted."""
    start_task.cancel()
    try:
        run = await start_task
    except (asyncio.CancelledError, EngineUnavailableError):
        return
    await engine.cancel_run(run)


def create_app(config: ServerConfig) -> Starlette:
    """Build the Starlette ASGI application. Validates key file permissions immediately."""
    expected_key = load_key_file(config.key_file)
    codec = DeepSeekCodec(
        tokenizer_dir=config.tokenizer_dir,
        verify_checksums=config.verify_tokenizer_checksums,
    )
    engine = EngineManager(
        EngineConfig(
            command=config.engine_command,
            max_queue_size=config.max_queue_size,
            ready_timeout_s=config.ready_timeout_s,
            max_restarts=config.max_restarts,
            restart_window_s=config.restart_window_s,
            restart_backoff_base_s=config.restart_backoff_base_s,
        )
    )
    concurrency_sem = asyncio.Semaphore(config.max_concurrency)
    answers = AnswerMemory()

    def _new_pool() -> ProcessPoolExecutor:
        return ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))

    encoding_pool = _new_pool()

    async def _encode(messages: Any, options: Dict[str, Any], large: bool) -> tuple[List[int], str]:
        nonlocal encoding_pool
        if large:
            pool = encoding_pool
            try:
                return await asyncio.get_running_loop().run_in_executor(
                    pool, _encode_large, config.tokenizer_dir,
                    config.verify_tokenizer_checksums, messages, options)
            except BrokenExecutor:
                # A dead worker breaks its pool for good. Encode here, and give the next request a new one.
                logger.error("encoding worker died; starting another")
                if encoding_pool is pool:
                    encoding_pool = _new_pool()
        _, tokens, mode = await asyncio.to_thread(codec.encode_chat, messages, **options)
        return tokens, mode

    def _effective_context_limit() -> int:
        if engine.max_pos > 0:
            return min(config.context_window, engine.max_pos)
        return config.context_window

    def _check_auth(request: Request) -> Optional[JSONResponse]:
        if not verify_bearer(request.headers.get("authorization"), expected_key):
            return _openai_error(
                401,
                "Invalid or missing API key.",
                err_type="authentication_error",
                code="invalid_api_key",
            )
        return None

    async def health(request: Request) -> Response:
        stats = engine.stats()
        if engine.is_ready:
            return JSONResponse({"status": "ok", **stats}, status_code=200)
        return JSONResponse({"status": "unavailable", **stats}, status_code=503)

    async def list_models(request: Request) -> Response:
        auth_err = _check_auth(request)
        if auth_err is not None:
            return auth_err
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": config.model_id,
                        "object": "model",
                        "created": 1734134400,
                        "owned_by": "deepseek",
                        "context_window": _effective_context_limit(),
                        "max_model_len": _effective_context_limit(),
                    }
                ],
            }
        )

    async def chat_completions(request: Request) -> Response:
        auth_err = _check_auth(request)
        if auth_err is not None:
            return auth_err

        if concurrency_sem.locked():
            return _openai_error(
                503,
                "Server concurrency limit reached; please retry shortly.",
                err_type="server_error",
                code="server_overloaded",
            )

        try:
            body, body_err = await asyncio.wait_for(_read_json_body(request, config.max_body_bytes), config.body_timeout_s)
        except asyncio.TimeoutError:
            return _openai_error(408, f"The request body took more than {config.body_timeout_s:g} s.", code="request_timeout")
        if body_err is not None:
            return body_err
        assert body is not None

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error(400, "messages must be a non-empty list.", param="messages")

        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options") or {}
        if not isinstance(stream_options, dict):
            return _openai_error(400, "stream_options must be an object.", param="stream_options")
        include_usage = bool(stream_options.get("include_usage", False))

        raw_mct = body.get("max_completion_tokens")
        if raw_mct is not None:
            if not isinstance(raw_mct, int) or isinstance(raw_mct, bool) or raw_mct < 1:
                return _openai_error(
                    400, "max_completion_tokens must be a positive integer.", param="max_completion_tokens"
                )
        raw_mt = body.get("max_tokens")
        if raw_mt is not None:
            if not isinstance(raw_mt, int) or isinstance(raw_mt, bool) or raw_mt < 1:
                return _openai_error(400, "max_tokens must be a positive integer.", param="max_tokens")
        max_tokens = raw_mct if raw_mct is not None else (raw_mt if raw_mt is not None else DEFAULT_MAX_TOKENS)

        n = body.get("n")
        if n is not None:
            if not isinstance(n, int) or isinstance(n, bool) or n != 1:
                return _openai_error(400, "Only n=1 is supported.", param="n")

        temperature = body.get("temperature")
        if temperature is not None:
            if (
                not isinstance(temperature, (int, float))
                or isinstance(temperature, bool)
                or not 0 <= temperature <= 2
            ):
                return _openai_error(400, "temperature must be a finite number in [0, 2].", param="temperature")
            temperature = float(temperature)

        top_p = body.get("top_p")
        if top_p is not None:
            if (
                not isinstance(top_p, (int, float))
                or isinstance(top_p, bool)
                or not 0 < top_p <= 1
            ):
                return _openai_error(400, "top_p must be a finite number in (0, 1].", param="top_p")
            top_p = float(top_p)

        seed = body.get("seed")
        if seed is not None:
            if not isinstance(seed, int) or isinstance(seed, bool) or not (0 <= seed <= (1 << 63) - 1):
                return _openai_error(400, "seed must be an integer in [0, 2^63-1].", param="seed")

        try:
            stop_strings = _parse_stop_strings(body.get("stop"))
        except ValueError as exc:
            return _openai_error(400, str(exc), param="stop")

        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        if tool_choice is not None:
            if tool_choice == "none":
                tools = None
            elif tool_choice == "auto":
                pass
            elif tool_choice == "required" or isinstance(tool_choice, dict):
                return _openai_error(
                    400,
                    "Forced tool_choice ('required' or specific function) is not supported; use 'auto' or 'none'.",
                    param="tool_choice",
                )
            else:
                return _openai_error(
                    400,
                    "Invalid tool_choice; expected 'auto' or 'none'.",
                    param="tool_choice",
                )
        if tools is not None:
            tools_err = _validate_tools(tools)
            if tools_err is not None:
                return tools_err

        response_format = body.get("response_format")
        if response_format is not None and not isinstance(response_format, dict):
            return _openai_error(400, "response_format must be an object.", param="response_format")

        async def prepare():
            try:
                options = dict(
                    tools=tools,
                    response_format=response_format,
                    reasoning_effort=body.get("reasoning_effort"),
                    thinking_mode=body.get("thinking_mode"),
                    thinking=body.get("thinking"),
                    enable_thinking=body.get("enable_thinking"),
                    drop_thinking=bool(body.get("drop_thinking", True)),
                    default_effort=config.default_reasoning_effort,
                )
                prompt_tokens, thinking_mode = await _encode(
                    messages, options, large=request.state.body_bytes >= 65536)
                if len(prompt_tokens) > 8192:
                    prompt_tokens = await asyncio.to_thread(
                        answers.restore, prompt_tokens, codec.assistant_id, codec.eos_id)
                else:
                    prompt_tokens = answers.restore(prompt_tokens, codec.assistant_id, codec.eos_id)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                UnicodeEncodeError,
                AssertionError,
                NotImplementedError,
                RecursionError,
            ) as exc:
                return _openai_error(400, str(exc), param="messages")

            ctx_limit = _effective_context_limit()
            if len(prompt_tokens) >= ctx_limit:
                return _openai_error(
                    400,
                    f"This model's maximum context length is {ctx_limit} tokens. "
                    f"However, your messages resulted in {len(prompt_tokens)} tokens. "
                    f"Please reduce the length of the messages.",
                    err_type="invalid_request_error",
                    param="messages",
                    code="context_length_exceeded",
                )

            steps = min(max_tokens, ctx_limit - len(prompt_tokens))
            completion_id = f"chatcmpl-{secrets.token_hex(12)}"
            created = int(time.time())
            model_name = config.model_id

            if not engine.is_ready:
                return _openai_error(
                    503,
                    f"Engine is currently {engine.state}; please retry shortly.",
                    err_type="server_error",
                    code="engine_unavailable",
                )

            if stream:
                return StreamingResponse(
                    _stream_completion(
                        request=request,
                        concurrency_sem=concurrency_sem,
                        engine=engine,
                        answer=_Answer(codec, thinking_mode, stop_strings, prompt_tokens),
                        answers=answers,
                        steps=steps,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed,
                        completion_id=completion_id,
                        created=created,
                        model_name=model_name,
                        include_usage=include_usage,
                        prefix_proof=include_usage and _prefix_proof_requested(request),
                        keepalive_s=config.keepalive_s,
                    ),
                    media_type="text/event-stream; charset=utf-8",
                    headers={
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                        "X-Accel-Buffering": "no",
                    },
                )

            return prompt_tokens, thinking_mode, steps, completion_id, created, model_name

        if stream:
            # Retain HTTP validation errors for ordinary requests. If encoding
            # takes longer than one heartbeat, continue validation inside SSE.
            pending = asyncio.create_task(prepare())
            interval = min(config.keepalive_s, 15.0)
            if (await asyncio.wait([pending], timeout=interval))[0]:
                return pending.result()

            async def warming():
                try:
                    while not pending.done():
                        yield b": keep-alive\n\n"
                        await asyncio.wait([pending], timeout=interval)
                    response = pending.result()
                    if isinstance(response, JSONResponse):
                        yield _format_sse(json.loads(response.body))
                        yield b"data: [DONE]\n\n"
                    else:
                        async with aclosing(response.body_iterator) as frames:
                            async for frame in frames:
                                yield frame
                finally:
                    pending.cancel()

            return StreamingResponse(warming(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        prepared = await prepare()
        if isinstance(prepared, Response):
            return prepared
        prompt_tokens, thinking_mode, steps, completion_id, created, model_name = prepared
        # Non-streaming completion
        async with concurrency_sem:
            start_task = asyncio.create_task(
                engine.start_run(
                    prompt_tokens,
                    steps=steps,
                    stop_ids=[codec.eos_id],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
            )
            try:
                # A client that is gone must not keep its place in the queue.
                while not (await asyncio.wait([start_task], timeout=DISCONNECT_POLL_S))[0]:
                    if await request.is_disconnected():
                        await _abandon(engine, start_task)
                        return Response(status_code=499)
                run = start_task.result()
            except asyncio.CancelledError:
                await _abandon(engine, start_task)
                raise
            except QueueFullError as exc:
                return _openai_error(503, str(exc), err_type="server_error", code="server_overloaded")
            except EngineUnavailableError as exc:
                return _openai_error(503, str(exc), err_type="server_error", code="engine_unavailable")

            answer = _Answer(codec, thinking_mode, stop_strings, prompt_tokens)
            disconnect_task = asyncio.create_task(_watch_disconnect(request, engine, run))

            try:
                while True:
                    ev = await run.queue.get()
                    if ev is None:
                        break
                    if ev.kind == "start":
                        answer.cached_tokens = ev.reused
                    elif ev.kind == "tok":
                        if answer.feed(ev).stopped_by_string:
                            await answer.stop(engine, run)
                            break
                    elif ev.kind == "done":
                        answer.done(ev)
                        break
                    elif ev.kind == "err":
                        return _openai_error(
                            503,
                            ev.msg or "Engine error during generation.",
                            err_type="server_error",
                            code="engine_unavailable",
                        )

                answer.decoder.finish()
            finally:
                disconnect_task.cancel()
                if not run.done_event.is_set():
                    await engine.cancel_run(run)

            await answer.remember(answers)
            return JSONResponse(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": answer.decoder.message(),
                            "finish_reason": answer.finish_reason(),
                        }
                    ],
                    **answer.usage(),
                }
            )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            await engine.start()
            yield
        finally:
            await engine.stop()
            await asyncio.to_thread(encoding_pool.shutdown, cancel_futures=True)

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.codec = codec
    app.state.config = config
    return app


async def _watch_disconnect(request: Request, engine: EngineManager, run: ActiveRun) -> None:
    """Wait for ASGI http.disconnect and immediately cancel the active engine run."""
    try:
        while not run.done_event.is_set():
            if await request.is_disconnected():
                await engine.cancel_run(run)
                return
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        return


async def _stream_completion(
    *,
    request: Request,
    concurrency_sem: asyncio.Semaphore,
    engine: EngineManager,
    answer: _Answer,
    answers: AnswerMemory,
    steps: int,
    temperature: Optional[float],
    top_p: Optional[float],
    seed: Optional[int],
    completion_id: str,
    created: int,
    model_name: str,
    include_usage: bool,
    prefix_proof: bool,
    keepalive_s: float,
) -> AsyncIterator[bytes]:
    async with concurrency_sem:
        run: Optional[ActiveRun] = None
        interval = min(keepalive_s, 15.0)
        disconnect_task: Optional[asyncio.Task[None]] = None
        try:
            start_task = asyncio.create_task(
                engine.start_run(
                    answer.prompt_tokens,
                    steps=steps,
                    stop_ids=[answer.codec.eos_id],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                )
            )
            # Emit SSE keep-alives even while waiting in the slot queue
            beat = time.monotonic()
            while not (await asyncio.wait([start_task], timeout=min(interval, DISCONNECT_POLL_S)))[0]:
                if await request.is_disconnected():
                    await _abandon(engine, start_task)
                    return
                if time.monotonic() - beat >= interval:
                    beat = time.monotonic()
                    yield b": keep-alive\n\n"
            run = start_task.result()
        except (asyncio.CancelledError, GeneratorExit):
            await _abandon(engine, start_task)
            raise
        except EngineUnavailableError as exc:
            err_chunk = {
                "error": {
                    "message": str(exc),
                    "type": "server_error",
                    "code": "server_overloaded" if isinstance(exc, QueueFullError) else "engine_unavailable",
                }
            }
            yield _format_sse(err_chunk)
            yield b"data: [DONE]\n\n"
            return

        proof_tokens: List[int] = []
        sent_role = False
        tool_call_index = 0
        disconnect_task = asyncio.create_task(_watch_disconnect(request, engine, run))

        def _make_chunk(delta_obj: Dict[str, Any], finish_reason: Optional[str] = None, **more: Any) -> bytes:
            return _format_sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta_obj,
                            "finish_reason": finish_reason,
                        }
                    ],
                    **more,
                }
            )

        def _emit_delta(delta: StreamDelta) -> List[bytes]:
            nonlocal sent_role, tool_call_index
            out: List[bytes] = []
            if delta.reasoning:
                d: Dict[str, Any] = {"reasoning_content": delta.reasoning}
                if not sent_role:
                    d["role"] = "assistant"
                    sent_role = True
                out.append(_make_chunk(d))
            if delta.content:
                d = {"content": delta.content}
                if not sent_role:
                    d["role"] = "assistant"
                    sent_role = True
                out.append(_make_chunk(d))
            if delta.tool_calls:
                tc_deltas = []
                for tc in delta.tool_calls:
                    tc_deltas.append(
                        {
                            "index": tool_call_index,
                            "id": tc["id"],
                            "type": tc["type"],
                            "function": tc["function"],
                        }
                    )
                    tool_call_index += 1
                d = {"tool_calls": tc_deltas}
                if not sent_role:
                    d["role"] = "assistant"
                    sent_role = True
                out.append(_make_chunk(d))
            return out

        try:
            while True:
                if await request.is_disconnected():
                    await engine.cancel_run(run)
                    return

                try:
                    ev = await asyncio.wait_for(run.queue.get(), timeout=interval)
                except asyncio.TimeoutError:
                    yield b": keep-alive\n\n"
                    continue

                if ev is None:
                    break

                if ev.kind == "start":
                    answer.cached_tokens = ev.reused
                    if not sent_role:
                        sent_role = True
                        yield _make_chunk({"role": "assistant"})

                elif ev.kind == "tok":
                    if prefix_proof and len(proof_tokens) < PREFIX_PROOF_TOKENS:
                        proof_tokens.extend(ev.tokens)
                    delta = answer.feed(ev)
                    for frame in _emit_delta(delta):
                        yield frame
                    if delta.stopped_by_string:
                        await answer.stop(engine, run)
                        break

                elif ev.kind == "done":
                    answer.done(ev)
                    break

                elif ev.kind == "err":
                    yield _format_sse(
                        {
                            "error": {
                                "message": ev.msg or "Engine error during generation.",
                                "type": "server_error",
                                "code": "engine_unavailable",
                            }
                        }
                    )
                    yield b"data: [DONE]\n\n"
                    return

            tail = answer.decoder.finish()
            for frame in _emit_delta(tail):
                yield frame

            if not sent_role:
                sent_role = True
                yield _make_chunk({"role": "assistant"})

            await answer.remember(answers)
            # Without a usage chunk of its own, the last chunk tells the counts, as DeepSeek's API does.
            yield _make_chunk({}, finish_reason=answer.finish_reason(), **({} if include_usage else answer.usage()))

            if include_usage:
                usage_chunk: Dict[str, Any] = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    **answer.usage(),
                }
                proof = _prefix_sha256(proof_tokens) if prefix_proof else None
                if proof is not None:
                    usage_chunk["prefix_sha256"] = proof
                yield _format_sse(usage_chunk)

            yield b"data: [DONE]\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            if run is not None and not run.done_event.is_set():
                await engine.cancel_run(run)
            raise
        finally:
            if disconnect_task is not None:
                disconnect_task.cancel()
            if run is not None and not run.done_event.is_set():
                await engine.cancel_run(run)


def make_header_timeout_protocol(header_timeout_s: float) -> type[H11Protocol]:
    """Create a Uvicorn H11Protocol subclass that closes connections failing to send headers in time."""

    class HeaderTimeoutH11Protocol(H11Protocol):
        _header_timer: Optional[asyncio.TimerHandle] = None

        def connection_made(self, transport: asyncio.BaseTransport) -> None:  # type: ignore[override]
            super().connection_made(transport)
            self._start_header_timer()

        def _start_header_timer(self) -> None:
            if self._header_timer is None:
                self._header_timer = self.loop.call_later(header_timeout_s, self._on_header_timeout)

        def _cancel_header_timer(self) -> None:
            if self._header_timer is not None:
                self._header_timer.cancel()
                self._header_timer = None

        def _on_header_timeout(self) -> None:
            self._header_timer = None
            if self.transport is not None and not self.transport.is_closing():
                self.transport.close()

        def handle_events(self) -> None:
            super().handle_events()
            if self.cycle is not None and not self.cycle.response_complete:
                self._cancel_header_timer()  # a complete request head is being served

        def data_received(self, data: bytes) -> None:
            super().data_received(data)
            # Each byte puts off uvicorn's keep-alive timeout. So also bound the time for a later request head, and
            # for the rest of a body whose request is already answered (such as 401).
            if self.cycle is not None and self.cycle.response_complete and not self.transport.is_closing():
                if self.conn.their_state is h11.IDLE and not self.conn.trailing_data[0]:
                    self._cancel_header_timer()
                else:
                    self._start_header_timer()

        def connection_lost(self, exc: Optional[Exception]) -> None:
            self._cancel_header_timer()
            super().connection_lost(exc)

    return HeaderTimeoutH11Protocol


def run_server(config: ServerConfig) -> None:
    """Run the Uvicorn server with safe logging (never logs keys or prompts) and header timeouts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = create_app(config)
    protocol_cls = make_header_timeout_protocol(config.header_timeout_s)
    uv_config = uvicorn.Config(
        app=app,
        host=config.host,
        port=config.port,
        http=protocol_cls,  # type: ignore[arg-type]
        limit_concurrency=config.max_concurrency + config.max_queue_size,
        timeout_keep_alive=15,
        access_log=False,
        log_level="info",
    )
    server = uvicorn.Server(uv_config)
    server.run()
