"""Subprocess manager and prefix-aware slot scheduler for the Blood --serve 1 engine."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence

from .prefix import Boundaries, packed, shared, system_end

logger = logging.getLogger("blood.serve.engine")


class EngineError(RuntimeError):
    """Base error from the Blood engine process."""


class EngineUnavailableError(EngineError):
    """Engine is not ready, crashed, or overloaded (maps to HTTP 503)."""


class QueueFullError(EngineUnavailableError):
    """Bounded wait queue is full (maps to HTTP 503)."""


@dataclass
class EngineConfig:
    command: List[str]
    max_queue_size: int = 16
    ready_timeout_s: float = 600.0
    cancel_timeout_s: float = 5.0
    stuck_cancel_timeout_s: float = 120.0
    max_malformed_lines: int = 3
    max_restarts: int = 5
    restart_window_s: float = 60.0
    restart_backoff_base_s: float = 0.5


@dataclass
class SlotState:
    index: int
    busy: bool = False
    tokens: Sequence[int] = field(default_factory=list)  # packed once a run is over
    last_used: float = 0.0
    prompt_length: int = 0


@dataclass
class RunEvent:
    kind: str  # "start" | "tok" | "done" | "err"
    run_id: int
    chat: int = -1
    tokens: List[int] = field(default_factory=list)
    prompt: int = 0
    reused: int = 0
    total_tokens: int = 0
    reason: str = ""
    prompt_us: int = 0
    gen_us: int = 0
    msg: str = ""
    received: float = field(default_factory=time.monotonic)


@dataclass
class ActiveRun:
    run_id: int
    slot_index: int
    prompt_tokens: List[int]
    queue: asyncio.Queue[Optional[RunEvent]] = field(default_factory=asyncio.Queue)
    generated_tokens: List[int] = field(default_factory=list)
    cancelled: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    _cancel_task: Optional[asyncio.Task[None]] = field(default=None, repr=False)
    _stuck_task: Optional[asyncio.Task[None]] = field(default=None, repr=False)


def parse_kv_line(line: str) -> tuple[str, Dict[str, str]]:
    """Parse an engine protocol line: 'verb key=val key2=val2 ...' (msg=... takes the rest)."""
    line = line.strip()
    if not line:
        return "", {}
    parts = line.split(" ", 1)
    verb = parts[0]
    if len(parts) == 1:
        return verb, {}
    rest = parts[1].strip()
    kv: Dict[str, str] = {}
    if verb == "err":
        # err id=ID msg=free form message...
        tokens = rest.split(" ")
        for i, tok in enumerate(tokens):
            if tok.startswith("msg="):
                kv["msg"] = " ".join(tokens[i:])[4:]
                break
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        return verb, kv

    for tok in rest.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return verb, kv


class EngineManager:
    """Owns the engine child process, chat slot table, bounded queue, and bounded restarts."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._stderr_task: Optional[asyncio.Task[None]] = None
        self._restart_task: Optional[asyncio.Task[None]] = None
        self._write_lock = asyncio.Lock()
        self._selection_lock = asyncio.Lock()

        self.max_pos: int = 0
        self.num_chats: int = 0
        self.vocab_size: int = 0
        self.state: str = "starting"  # "starting" | "ready" | "restarting" | "down" | "stopped"

        self._slots: List[SlotState] = []
        self._active: Dict[int, ActiveRun] = {}
        self._waiters: Deque[tuple[List[int], asyncio.Future[int]]] = deque()
        self._boundaries = Boundaries()
        self._next_run_id: int = 1
        self._ready_event = asyncio.Event()
        self._restart_times: Deque[float] = deque()
        self._stopping = False

    @property
    def is_ready(self) -> bool:
        return self.state == "ready" and self._proc is not None and self._proc.returncode is None

    def stats(self) -> Dict[str, int | str]:
        return {
            "engine": self.state,
            "slots": len(self._slots),
            "busy_slots": sum(1 for s in self._slots if s.busy),
            "queued": len(self._waiters),
            "max_pos": self.max_pos,
        }

    async def start(self) -> None:
        """Start the engine subprocess and wait for the ready handshake."""
        self._stopping = False
        await self._spawn_and_handshake()

    async def stop(self) -> None:
        """Gracefully shut down the engine subprocess."""
        self._stopping = True
        self.state = "stopped"
        if self._restart_task and not self._restart_task.done():
            self._restart_task.cancel()
        self._fail_all_waiters_and_active("Engine shutting down")
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                await asyncio.wait_for(self._send_line("quit"), timeout=2)
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
        for task in (self._reader_task, self._stderr_task):
            if task and not task.done():
                task.cancel()
        self._proc = None

    async def _spawn_and_handshake(self) -> None:
        self._ready_event.clear()
        self.state = "starting"
        # Use a large stdout line limit (8 MiB) in case a line is ever long.
        proc = await asyncio.create_subprocess_exec(
            *self.config.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=8 * 1024 * 1024,
        )
        self._proc = proc
        self._stderr_task = asyncio.create_task(self._drain_stderr(proc))
        self._reader_task = asyncio.create_task(self._read_stdout(proc))

        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=self.config.ready_timeout_s)
        except asyncio.TimeoutError as exc:
            self.state = "down"
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            raise EngineUnavailableError(
                f"Engine did not emit 'ready' within {self.config.ready_timeout_s}s"
            ) from exc

        if not self.is_ready:
            raise EngineUnavailableError("Engine exited before becoming ready")

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        try:
            while True:
                try:
                    line = await proc.stderr.readline()
                except ValueError:
                    continue  # over the line limit and dropped; an unread pipe would stop the engine
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.warning("engine stderr: %s", text[:500])
        except asyncio.CancelledError:
            return

    def _attribute_malformed_line(self, line: str) -> Optional[ActiveRun]:
        try:
            _, kv = parse_kv_line(line)
            if "id" in kv:
                return self._active.get(int(kv["id"]))
        except Exception:
            pass
        return None

    async def _read_stdout(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        malformed = 0
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    self._handle_line(line)
                except Exception as exc:
                    malformed += 1
                    logger.error(
                        "malformed engine line (%d/%d): %s",
                        malformed,
                        self.config.max_malformed_lines,
                        exc,
                    )
                    run = self._attribute_malformed_line(line)
                    if run is not None and malformed < self.config.max_malformed_lines:
                        self._complete_run(
                            run,
                            RunEvent(kind="err", run_id=run.run_id, msg="Malformed engine output"),
                        )
                        continue
                    logger.error("killing engine after unattributable or repeated malformed output")
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    break
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error("engine stdout reader error: %s", exc)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        finally:
            await proc.wait()
            if not self._stopping and self._proc is proc:
                logger.error("engine process exited unexpectedly with code %s", proc.returncode)
                if self.state == "starting":
                    self.state = "down"
                    self._ready_event.set()
                elif self.state == "ready":
                    self._on_engine_crash()

    def _handle_line(self, line: str) -> None:
        verb, kv = parse_kv_line(line)
        if verb == "ready":
            self.max_pos = int(kv.get("max_pos", "0"))
            self.num_chats = max(1, int(kv.get("chats", "1")))
            self.vocab_size = int(kv.get("vocab", "0"))
            self._slots = [SlotState(index=i) for i in range(self.num_chats)]
            self.state = "ready"
            self._ready_event.set()
            logger.info(
                "engine ready: max_pos=%d chats=%d vocab=%d",
                self.max_pos,
                self.num_chats,
                self.vocab_size,
            )
            return

        if "id" not in kv:
            logger.debug("ignoring engine line without id: %s", verb)
            return

        run_id = int(kv["id"])
        run = self._active.get(run_id)
        if run is None:
            return

        if verb == "start":
            ev = RunEvent(
                kind="start",
                run_id=run_id,
                chat=int(kv.get("chat", str(run.slot_index))),
                prompt=int(kv.get("prompt", str(len(run.prompt_tokens)))),
                reused=int(kv.get("reused", "0")),
            )
            run.queue.put_nowait(ev)

        elif verb == "tok":
            t_raw = kv.get("t", "")
            toks = [int(x) for x in t_raw.split(",") if x]
            run.generated_tokens.extend(toks)
            run.queue.put_nowait(RunEvent(kind="tok", run_id=run_id, tokens=toks))

        elif verb == "done":
            reason = kv.get("reason", "stop")
            ev = RunEvent(
                kind="done",
                run_id=run_id,
                reason=reason,
                prompt=int(kv.get("prompt", str(len(run.prompt_tokens)))),
                reused=int(kv.get("reused", "0")),
                total_tokens=int(kv.get("tokens", str(len(run.generated_tokens)))),
                prompt_us=int(kv.get("prompt_us", "0")),
                gen_us=int(kv.get("gen_us", "0")),
            )
            self._complete_run(run, ev)

        elif verb == "err":
            ev = RunEvent(
                kind="err",
                run_id=run_id,
                msg=kv.get("msg", "engine error"),
            )
            self._complete_run(run, ev)

    def _complete_run(self, run: ActiveRun, final_event: RunEvent) -> None:
        self._active.pop(run.run_id, None)
        if 0 <= run.slot_index < len(self._slots):
            slot = self._slots[run.slot_index]
            if final_event.kind == "done" and final_event.reason in ("stop", "length", "cancelled"):
                slot.tokens = packed(run.prompt_tokens + run.generated_tokens)
                slot.prompt_length = len(run.prompt_tokens)
            else:
                slot.tokens = []
            slot.busy = False
            slot.last_used = time.monotonic()
            self._dispatch_next_waiter()
        run.queue.put_nowait(final_event)
        run.queue.put_nowait(None)
        run.done_event.set()

    def _fail_all_waiters_and_active(self, message: str) -> None:
        while self._waiters:
            _, fut = self._waiters.popleft()
            if not fut.done():
                fut.set_exception(EngineUnavailableError(message))
        for run_id, run in list(self._active.items()):
            self._active.pop(run_id, None)
            run.queue.put_nowait(RunEvent(kind="err", run_id=run_id, msg=message))
            run.queue.put_nowait(None)
            run.done_event.set()
        for slot in self._slots:
            slot.busy = False
            slot.tokens = []

    def _on_engine_crash(self) -> None:
        self._ready_event.set()
        self._fail_all_waiters_and_active("Engine process crashed")
        now = time.monotonic()
        # Loading a large model must not reset the crash budget.
        window = self.config.restart_window_s + self.config.ready_timeout_s * self.config.max_restarts
        while self._restart_times and now - self._restart_times[0] > window:
            self._restart_times.popleft()

        if len(self._restart_times) >= self.config.max_restarts:
            self.state = "down"
            logger.error(
                "engine exceeded max_restarts=%d within %.1fs; staying down",
                self.config.max_restarts,
                window,
            )
            return

        self._restart_times.append(now)
        attempt = len(self._restart_times)
        delay = self.config.restart_backoff_base_s * (2 ** (attempt - 1))
        self.state = "restarting"
        self._restart_task = asyncio.create_task(self._restart_after_delay(delay, attempt))

    async def _restart_after_delay(self, delay: float, attempt: int) -> None:
        try:
            logger.warning("restarting engine in %.2fs (attempt %d/%d)", delay, attempt, self.config.max_restarts)
            await asyncio.sleep(delay)
            if self._stopping:
                return
            await self._spawn_and_handshake()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error("engine restart attempt %d failed: %s", attempt, exc)
            if not self._stopping:
                self._on_engine_crash()

    def _pick_idle_slot(self, prompt_tokens: Sequence[int]) -> Optional[int]:
        """Credit reusable chat tokens and charge for the suffix evicted."""
        idle = [s for s in self._slots if not s.busy]
        if len(idle) <= 1:
            return idle[0].index if idle else None

        # The pinned DeepSeek template puts the effort and system text
        # before <｜User｜>. That shared header has no chat affinity.
        header = system_end(prompt_tokens)
        prompt = packed(prompt_tokens)

        def value(slot):
            kept = shared(packed(slot.tokens), prompt)
            lost = len(slot.tokens) - kept
            # Continuing a turn can replace its final <think> with </think>
            # and omit all hidden reasoning. That suffix is not reusable.
            if slot.prompt_length and kept >= slot.prompt_length - 1:
                lost = 0
            return (max(0, kept - header) - lost, -slot.last_used, -slot.index)

        return max(idle, key=value).index

    def _dispatch_next_waiter(self) -> None:
        while self._waiters:
            prompt_tokens, fut = self._waiters[0]
            if fut.done():
                self._waiters.popleft()
                continue
            slot_idx = next((s.index for s in self._slots if not s.busy), None)
            if slot_idx is None:
                return
            self._waiters.popleft()
            self._slots[slot_idx].busy = True
            fut.set_result(slot_idx)

    async def _acquire_slot(self, prompt_tokens: List[int]) -> int:
        if not self.is_ready:
            raise EngineUnavailableError(f"Engine is {self.state}")
        async with self._selection_lock:
            slots = self._slots
            if len(prompt_tokens) > 8192 and len(slots) > 1:
                slot_idx = await asyncio.to_thread(self._pick_idle_slot, prompt_tokens)
            else:
                slot_idx = self._pick_idle_slot(prompt_tokens)
            if not self.is_ready or slots is not self._slots:
                raise EngineUnavailableError("Engine restarted")
            if slot_idx is None or slots[slot_idx].busy:
                # An engine completion may have released a slot while the
                # comparison ran in a worker. Never enqueue behind an idle slot.
                slot_idx = next((s.index for s in slots if not s.busy), None)
            if slot_idx is not None:
                slots[slot_idx].busy = True
                return slot_idx

        if len(self._waiters) >= self.config.max_queue_size:
            raise QueueFullError("Server busy: request queue is full")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[int] = loop.create_future()
        entry = (prompt_tokens, fut)
        self._waiters.append(entry)
        try:
            return await fut
        except asyncio.CancelledError:
            try:
                self._waiters.remove(entry)
            except ValueError:
                pass
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                # Slot was granted just as we were cancelled; release it immediately.
                granted = fut.result()
                self._slots[granted].busy = False
                self._dispatch_next_waiter()
            raise

    async def _send_line(self, line: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise EngineUnavailableError("Engine process is not running")
        async with self._write_lock:
            try:
                data = (line + "\n").encode("ascii")
                for offset in range(0, len(data), 65536):
                    proc.stdin.write(data[offset:offset + 65536])
                    await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise EngineUnavailableError(f"Engine stdin write failed: {exc}") from exc

    async def start_run(
        self,
        prompt_tokens: List[int],
        *,
        steps: int,
        stop_ids: Sequence[int],
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> ActiveRun:
        """Acquire a chat slot (queuing if needed) and dispatch a 'run' command."""
        def serialize():
            # Only an engine with a prefix store knows what to do with these (prefix.py).
            places = self._boundaries.of(prompt_tokens) if "--store" in self.config.command else []
            return ",".join(str(t) for t in prompt_tokens), ",".join(str(p) for p in places)

        tok_csv, save_csv = await asyncio.to_thread(serialize) if len(prompt_tokens) > 8192 else serialize()
        slot_idx = await self._acquire_slot(prompt_tokens)
        run_id = self._next_run_id
        self._next_run_id += 1
        run = ActiveRun(run_id=run_id, slot_index=slot_idx, prompt_tokens=prompt_tokens)
        self._active[run_id] = run

        stop_csv = ",".join(str(s) for s in stop_ids) if stop_ids else "1"
        parts = [
            "run",
            f"id={run_id}",
            f"chat={slot_idx}",
            f"tokens={tok_csv}",
            f"steps={steps}",
            f"stop={stop_csv}",
        ]
        if temperature is not None:
            parts.append(f"temp={temperature}")
        if top_p is not None:
            parts.append(f"top_p={top_p}")
        if seed is not None:
            parts.append(f"seed={seed}")
        if save_csv:
            parts.append(f"save={save_csv}")

        try:
            # Never cancel a partially buffered command or recycle its slot.
            write = asyncio.create_task(self._send_line(" ".join(parts)))
            await asyncio.shield(write)
        except asyncio.CancelledError:
            async def abort():
                try:
                    await write
                    await self.cancel_run(run)
                except EngineUnavailableError:
                    if run_id in self._active:
                        self._complete_run(run, RunEvent(kind="err", run_id=run_id))
            asyncio.create_task(abort())
            raise
        except Exception:
            self._active.pop(run_id, None)
            if 0 <= slot_idx < len(self._slots):
                self._slots[slot_idx].busy = False
                self._dispatch_next_waiter()
            raise
        return run

    async def _send_cancel_and_watch(self, run: ActiveRun) -> None:
        if run.done_event.is_set() or run.cancelled:
            return
        try:
            await self._send_line(f"cancel id={run.run_id}")
        except EngineUnavailableError:
            return
        run.cancelled = True
        if run._stuck_task is None or run._stuck_task.done():
            run._stuck_task = asyncio.create_task(self._watch_cancel_stuck(run, self._proc))

    async def _watch_cancel_stuck(
        self,
        run: ActiveRun,
        proc: Optional[asyncio.subprocess.Process],
    ) -> None:
        try:
            await asyncio.wait_for(run.done_event.wait(), timeout=self.config.stuck_cancel_timeout_s)
        except asyncio.TimeoutError:
            if (
                not self._stopping
                and proc is not None
                and self._proc is proc
                and run.run_id in self._active
                and not run.done_event.is_set()
            ):
                logger.error(
                    "engine stuck after cancel on run id=%d for %.1fs; killing engine",
                    run.run_id,
                    self.config.stuck_cancel_timeout_s,
                )
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        except asyncio.CancelledError:
            return

    async def cancel_run(self, run: ActiveRun) -> None:
        """Send 'cancel id=ID' from a shielded task and keep the slot busy until done/err."""
        if run.done_event.is_set():
            return
        if not run.cancelled:
            if run._cancel_task is None or run._cancel_task.done():
                run._cancel_task = asyncio.create_task(self._send_cancel_and_watch(run))
            await asyncio.shield(run._cancel_task)
        if run.done_event.is_set():
            return
        try:
            await asyncio.wait_for(run.done_event.wait(), timeout=self.config.cancel_timeout_s)
        except asyncio.TimeoutError:
            logger.warning("still waiting for cancel ack on run id=%d; keeping slot busy", run.run_id)
