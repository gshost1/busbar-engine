"""Single-slot hybrid child for blood.serve.engine.EngineManager."""
import os
import sys


def protocol():
    # Redirect the descriptor before even importing torch or the native libraries.
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    return lambda line: print(line, file=out, flush=True)


if __name__ == "__main__":
    emit = protocol()

import contextlib
import copy
import json
import math
import queue
import re
import threading
import traceback
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from blood.colab.hybrid import generate as gen


class Cancelled(Exception):
    pass


def number(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 19 or int(value) >= 2**63:
        raise ValueError("invalid integer")
    return int(value)


def parse(line, context, vocab):
    verb, *fields = line.split()
    args = {}
    for field in fields:
        key, value = field.split("=", 1)
        if key in args:
            raise ValueError("duplicate field")
        args[key] = value
    if verb == "quit" and not args:
        return verb, 0, {}
    ident = number(args.pop("id"))
    if verb == "cancel" and not args:
        return verb, ident, {}
    if verb != "run" or number(args.pop("chat")) != 0:
        raise ValueError("invalid command or chat")

    def csv(key, bound):
        ids = [number(v) for v in args.pop(key).split(",")]
        if max(ids) >= bound:
            raise ValueError("out of range")
        return ids

    ids, steps, stop = csv("tokens", vocab), number(args.pop("steps")), csv("stop", vocab)
    if "save" in args:  # Optional boundary hints. This engine has no external prefix store.
        csv("save", len(ids) + 1)
    def decimal(value):
        if not value.isascii() or "_" in value:
            raise ValueError("invalid decimal")
        return float(value)

    temp, top_p = decimal(args.pop("temp", "0")), decimal(args.pop("top_p", "1"))
    seed = number(args.pop("seed")) if "seed" in args else None
    if args or not 0 <= temp <= 2 or not 0 < top_p <= 1 or not steps or len(ids) + steps > context:
        raise ValueError("invalid request")
    return verb, ident, dict(ids=ids, steps=steps, stop=stop, temp=temp, top_p=top_p, seed=seed)


class Sample:
    """Use one uniform per emitted token, independent of how many guesses were rejected."""

    def __init__(self, temp, top_p, seed):
        self.temp, self.top_p, self.rng = temp, top_p, np.random.default_rng(seed)

    def __call__(self, logits, guesses=()):
        # checked() has drained the cold worker. Host sampling needs no new CUDA kernels.
        rows = logits.reshape(-1, logits.shape[-1]).cpu().float().numpy()
        choices = []
        for k, row in enumerate(rows):
            order = np.argsort(-row, kind="stable") if self.top_p < 1 else None
            x = (row[order] if order is not None else row).astype(np.float64)
            with np.errstate(over="ignore"):
                cdf = np.exp((x - x.max()) / self.temp).cumsum()
            if not math.isfinite(cdf[-1]):
                raise ArithmeticError("invalid logits")
            end = min(len(x) - 1, cdf.searchsorted(self.top_p * cdf[-1]))
            i = cdf.searchsorted(self.rng.random() * cdf[end], side="right")
            token = int(i if order is None else order[i])
            choices.append((token, 0., 0.))
            if k >= len(guesses) or token != guesses[k]:
                break
        return choices


@contextlib.contextmanager
def interrupted(engram, cancel):
    """Ends the disk reads of a prefill as soon as cancel is set. On a slow disk one layer waits for minutes, and prefill() only asks
    between layers, while the server kills an engine that does not answer a cancel in time."""
    over = threading.Event()

    def watch():
        while not over.wait(.2):
            if cancel.is_set():
                with contextlib.suppress(RuntimeError):         # a job was added meanwhile: the next round has it
                    for job in list(engram.jobs):
                        job.stopped[0] = 1
    thread = threading.Thread(target=watch, daemon=True)
    if hasattr(engram, "jobs"):
        thread.start()
    try:
        yield
    except RuntimeError as exc:
        if cancel.is_set() and str(exc.__cause__ or exc) == "the reads were stopped":
            raise Cancelled from None
        raise
    finally:
        over.set()
        if thread.ident:
            thread.join()


def use_steps(prompt, reused, limit):
    """Compare 6.4 ms per new token with a suffix prefill. The worker stays open."""
    new = prompt - reused
    return new <= (limit if limit is not None else (5 + new/6500)/.0064)


def paused_layout(layout, moe):
    """No steps until prefill has returned all loans. Leave the cold rows pinned.

    moe_rest drains the worker and drops any deferred burst. Wait for both copy
    streams, then publish their rows as Follower.close does, without folding the
    spares or changing the live tables. Only Feed needs a different slot map.
    """
    follow = moe.follow
    if follow is None:
        moe.synchronize()
        return layout
    follow._idle()
    follow._landed()
    if follow._round(0):
        raise RuntimeError("hot set still moving")
    if follow.alias is not None:  # synthetic: rows never move
        return layout
    hot, cold = follow.state.table
    if ((hot < 0) & (cold < 0)).any():
        raise RuntimeError("missing expert in paused hot set")
    live = copy.copy(layout)
    live.cold = [(*rows.unbind(), *extra.unbind()) for rows, extra in zip(layout.cold, follow.spare, strict=True)]
    live.slot = lambda l, e: ("hot", int(hot[l, e])) if hot[l, e] >= 0 else ("cold", int(cold[l, e]))
    return live


@dataclass
class Snapshot:
    length: int
    high: int
    low: int
    buffers: list


class Chat:
    """Only rings wrap. Earlier comp/index rows stay valid as long as the prefix does."""

    def __init__(self, state, drafter):
        self.state, self.d = state, drafter
        self.kept, self.free = [], []
        self.anchor = 0

    def rings(self):
        for key in gen.RINGS:
            yield from getattr(self.state, key)
        if self.d is not None:
            yield from (self.d.own, self.d.fused, self.d.index)

    def save(self, prompt=False):
        s, d = self.state, self.d
        if prompt:
            self.anchor = s.length
        elif s.length - (self.kept[-1].length if self.kept else 0) < 96:
            return
        if self.kept and self.kept[-1].length == s.length:
            return
        if len(self.kept) >= 12:
            self.free.append(self.kept.pop(int(self.kept[0].length == self.anchor)).buffers)
        # All copies (including restores and reuse of a slot) are ordered on the
        # model stream. Keep the pool alive through the final stream synchronize.
        buffers = self.free.pop() if self.free else [
            torch.empty_like(t, device="cpu", pin_memory=t.is_cuda) for t in self.rings()]
        self.kept.append(Snapshot(s.length, s._high, d.low if d else 0, buffers))
        for host, t in zip(buffers, self.rings(), strict=True):
            host.copy_(t, non_blocking=True)

    def plan(self, ids):
        s, d = self.state, self.d
        common = next((i for i, (a, b) in enumerate(zip(s.tokens, ids)) if a != b),
                      min(s.length, len(ids) - 1))
        common = min(common, len(ids) - 1)
        # Even a saved prompt may rewind slightly, e.g. a missing reasoning marker.
        def usable(high, low):
            return high - common <= s.KEEP and (not d or low <= max(0, common - d.cfg.sliding_window))
        if usable(s._high, d.low if d else 0):
            return common, None
        for snap in reversed(self.kept):
            if snap.length <= common or usable(snap.high, snap.low):
                return min(common, snap.length), snap
        return 0, None

    def restore(self, length=0, snap=None):
        s, d = self.state, self.d
        if not length:
            s.reset()
            if d:
                d.length = d.low = 0
        else:
            if snap:
                for host, t in zip(snap.buffers, self.rings(), strict=True):
                    t.copy_(host, non_blocking=True)
                s._high = snap.high
                if d:
                    d.length, d.low = snap.length, snap.low
            s.rewind(length)
            if d:
                d.rewind(length)
        while self.kept and self.kept[-1].length > length:
            self.free.append(self.kept.pop().buffers)
        if self.anchor > length:
            self.anchor = 0


class Engine:
    def __init__(self, model, layout, drafter, experts, state, policy, context, prefill, limit=None):
        self.model, self.layout, self.experts = model, layout, experts
        self.chat, self.policy, self.context = Chat(state, drafter), policy, context
        self.prefill, self.limit = prefill, limit
        self.vocab = state.cfg.vocab

    @torch.inference_mode(False)
    def open(self):
        moe = self.experts()
        moe.trace = False
        gen.reserve()

    def step(self, ids):
        s, d = self.chat.state, self.chat.d
        logits, view = self.model.step(s, ids)
        self.model.moe.synchronize()
        if d:
            d.observe(view)
        if self.model.moe.follow is not None:
            self.model.moe.follow.read()
        return logits[-1]

    @torch.inference_mode()
    def warm(self):
        measured = getattr(getattr(self.model, "engram", None), "disk", None)
        if measured:
            self.policy.read_ms = 1000 / measured["rate"]
        self.open()
        self.step([0])
        gen.calibrate(self.model, self.chat.state, self.chat.d, 0, self.policy)
        self.chat.save(prompt=True)
        self.chat.restore(1, self.chat.kept[-1])
        self.chat.restore()

    def full(self, ids, check, cancel):
        layout = paused_layout(self.layout, self.model.moe)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            with interrupted(getattr(self.model, "engram", None), cancel):
                logits, view = self.prefill(self.model, layout, self.chat.state, ids, lambda info: check())
            if self.chat.d:
                self.chat.d.observe(view, self.chat.state.length, reserve=self.chat.state.KEEP)
            return logits
        except Exception as exc:
            # A progress callback's traceback can otherwise keep whole layers
            # alive while reserving memory for the next step.
            traceback.clear_frames(exc.__traceback__)
            raise
        finally:
            # A later prefill must see the new hot set, never a stale staging copy.
            gen.close_prefill(self.model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            gen.reserve()

    @torch.inference_mode()
    def run(self, ident, cancel, send, *, ids, steps, stop, temp, top_p, seed):
        start = perf_counter()
        chat, m = self.chat, self.model
        disk = getattr(m, "engram", None)
        waited = gen.waited(disk)
        reused, snap = chat.plan(ids)
        stepping = use_steps(len(ids), reused, self.limit)
        run = gen.Run(stop, steps)
        sample = Sample(temp, top_p, seed) if temp else None
        prefix = f"prompt={len(ids)} reused={reused}"
        first, reason = None, "error"

        def check():
            if cancel.is_set():
                raise Cancelled

        def stream(n):
            send(f"tok id={ident} t=" + ",".join(map(str, run.ids[-n:])))

        def after(n):
            stream(n)
            chat.save()
            if cancel.is_set():
                run.done = True

        try:
            check()
            chat.restore(reused, snap)
            if stepping:
                if hasattr(disk, "ahead"):
                    disk.ahead(ids[reused:], chat.state.history())
                for at in range(reused, len(ids), gen.SPARE):
                    check()
                    logits = self.step(ids[at:at + gen.SPARE])
                    if chat.state.length < len(ids):
                        chat.save()
            else:
                logits = self.full(ids[reused:], check, cancel)
            check()
            run.add((sample or gen.best)(logits))
            first = perf_counter()
            send(f"start id={ident} chat=0 {prefix}")
            stream(1)
            chat.save(prompt=True)
            if not cancel.is_set():
                gen.decode(m, chat.state, chat.d, self.policy, run, sample=sample, after=after)
            # decode leaves the last emitted token pending. Commit it even on cancel.
            self.step(run.ids[-1:])
            reason = "cancelled" if cancel.is_set() else "stop" if run.ids[-1] in run.eos else "length"
        except Cancelled:
            # Between two steps the state is whole. A prefill leaves some layers ahead of others: back to the last copy.
            if not stepping:
                chat.restore(*((chat.kept[-1].length, chat.kept[-1]) if chat.kept else ()))
            reason = "cancelled"
        except Exception:
            chat.restore()
            raise
        finally:
            end = perf_counter()
            prompt_s, gen_s = (first or end) - start, end - (first or end)
            made = max(0, len(run.ids) - 1)
            print(json.dumps(dict(prompt=len(ids), reused=reused, computed=len(ids)-reused,
                                  how="steps" if stepping else "prefill", ttft_s=prompt_s if first else None,
                                  disk_wait_s=(gen.waited(disk)-waited)/1000, tokens=len(run.ids),
                                  decode_tok_s=made/gen_s if gen_s else None,
                                  tokens_a_pass=made/len(run.passes) if run.passes else None, reason=reason)), file=sys.stderr, flush=True)
        send(f"done id={ident} reason={reason} {prefix} tokens={len(run.ids)} "
             f"prompt_us={int(prompt_s*1e6)} gen_us={int(gen_s*1e6)}")


def serve(engine, send, source=sys.stdin):
    work = queue.SimpleQueue()
    active = {}
    lock = threading.Lock()
    write_lock = threading.Lock()

    def write(line):
        with write_lock:
            send(line)

    def read():
        try:
            for line in source:
                try:
                    verb, ident, args = parse(line, engine.context, engine.vocab)
                except (KeyError, ValueError, OverflowError):
                    match = re.search(r"(?:^|\s)id=([0-9]{1,19})(?:\s|$)", line)
                    write(f"err id={match[1] if match else 0} msg=invalid request")
                    continue
                if verb == "quit":
                    break
                with lock:
                    if verb == "cancel":
                        if ident in active:
                            active[ident].set()
                    elif active:
                        write(f"err id={ident} msg=chat busy")
                    else:
                        active[ident] = threading.Event()
                        work.put((ident, active[ident], args))
        finally:
            with lock:
                for event in active.values():
                    event.set()
            work.put(None)

    def reply(line):
        if line.startswith(("done ", "err ")):
            with lock:
                active.clear()
                write(line)
        else:
            write(line)

    write(f"ready max_pos={engine.context} chats=1 vocab={engine.vocab}")
    threading.Thread(target=read, daemon=True).start()
    while (job := work.get()) is not None:
        ident, cancel, args = job
        try:
            engine.run(ident, cancel, reply, **args)
        except Exception:
            # The cold worker keeps its error, and weights that were lent may not be back. No other turn: the server starts a new engine.
            # No err line either: the server would send the next turn to a process that is ending. The end itself fails this one.
            print(f"run {ident} failed, the engine ends", file=sys.stderr, flush=True)
            raise


def main(argv=None):
    from blood.colab.hybrid.prefill import prefill
    a = gen.arguments(argv, serving=True)
    room = a.context + gen.SPARE
    with gen.ending(), contextlib.ExitStack() as closing:
        model, layout, d, experts, make = gen.load(a, gen.Report(None), closing, room)
        state = make(room)
        gen.ready(model, layout)
        policy = gen.Policy(None if a.draft == "auto" else int(a.draft))
        engine = Engine(model, layout, d, experts, state, policy, a.context, prefill, a.step_limit)
        try:
            engine.warm()
            serve(engine, emit)
        finally:
            torch.cuda.synchronize()  # before releasing any pinned snapshot buffers


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)         # all is closed; the thread that reads stdin would hold up a normal exit
