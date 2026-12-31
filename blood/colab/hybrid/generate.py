"""Greedy decoding with drafts: the drafter guesses n tokens, one step of the main model checks them all.

A token is only ever the main model's own first choice, so the output is that of plain greedy decoding whatever is guessed,
as far as the logits of a step do not depend on how many tokens it has. On a GPU they do in their last bits, so the margin between
the two best tokens is kept for every position, and --reference reports the one at the first difference.

    python3 -m blood.colab.hybrid.generate --needle 200000 --max-tokens 1024 --draft auto --thinking max --json run.json

time_to_first_token_s is that of an engine that is ready to serve. time_to_first_token_fresh_s has on top what a new process pays once
behind the load: "set up prefill", if the prompt goes through prefill(), and "open experts", whenever that happens. Reports without it
had the set-up in time_to_first_token_s, but not the experts: compare those with the fresh time less the phase "open experts".
"""
import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from blood.colab.hybrid.propose import Stop, Times

MOST = 8                # guesses in a draft; a step takes one token more
SPARE = MOST + 1        # positions behind the last token that a step may touch
STEPPED = 96            # tokens of a prompt up to which steps are faster than prefill(): 0.42 s for 0.61 at 60, 0.89 for 0.72 at 138
READ_MS = 0.35          # an Engram row that is not in RAM: 2,400 to 3,300 reads a second
DSPINE_GB = 7.6         # drafter.Weights 7.12, rows of core tokens 0.08, the rest for the memory its graphs hold


class Policy:
    """How many tokens a pass checks beside the one that is due. fixed: always that many. most: never more.

    Else a draft goes on as long as the drafter's own confidence makes the next guess worth its time, see propose.py. Over four forced
    answers, two runs each, that gave 3 % more tokens a second than the best number by the average chance of each position, and 3 %
    more than always 3 or 4. The same run twice differs by up to 10 %."""

    def __init__(self, fixed=None, most=MOST):
        if fixed is not None and not 0 <= fixed <= MOST:
            raise ValueError(f"a draft has 0 to {MOST} guesses")
        self.fixed, self.most, self.stop, self.times = fixed, most, Stop(), None
        self.step_ms, self.draft_ms = {}, {0: 0.0}      # {K: ms}, {n: ms} of the calibration
        self.reads, self.read_ms = 0.0, READ_MS         # rows from the disk per token of a step, and the wait for one

    def time(self, n, step_ms, draft_ms, share):
        for times, k, ms in ((self.step_ms, n + 1, step_ms), (self.draft_ms, n, draft_ms)):
            times[k] = times[k] + share*(ms - times[k]) if k in times else ms

    def choose(self, room=MOST):
        """How many to ask the drafter for. room: more guesses than this cannot be used."""
        room = max(0, min(room, self.most))
        return self.stop.length(room) if self.fixed is None else min(self.fixed, room)

    def cut(self, sure, reads=None, beside=0.0):
        """How many of the guesses to check. sure: the drafter's confidence in each. reads[k]: rows from the disk for token k of the step,
        the first of them no guess. beside: ms of the pass that are spent already."""
        if self.fixed is not None:
            return len(sure)
        if self.times is None:
            self.times = Times({k: self.step_ms.get(k, 0.0) for k in range(1, MOST + 2)})
        return self.stop.cut(sure, lambda k: self.times.step(k + 1), [self.read_ms*x for x in reads[1:]] if reads else (), beside)

    def learn(self, n, kept, step_ms, stood=0.0, beside=0.0, reads=None):
        """A pass that checked n guesses and gave kept tokens. stood: ms of the step's that it waited for the disk, with reads: the rows."""
        if reads is not None:
            self.reads += 0.05*(reads/(n + 1) - self.reads)
            if reads >= 8:
                self.read_ms += 0.1*(stood/reads - self.read_ms)
        if self.times:
            self.times.learn(n + 1, step_ms - stood)
            self.stop.learn(kept, step_ms + beside)

    def report(self):
        return dict(fixed=self.fixed, engram_reads_a_token=round(self.reads, 2), engram_read_ms=round(self.read_ms, 4),
                    step_ms_by_K={k: round(self.times.step(k) if self.times else ms, 3) for k, ms in sorted(self.step_ms.items())},
                    draft_ms_by_n={n: round(ms, 3) for n, ms in sorted(self.draft_ms.items())})


def best(logits, watch=None):
    """[(first token, its lead over the second, over token watch[k])] of logits [K, vocab], with one wait for the device."""
    if logits.dim() == 1:
        logits = logits[None]
    top = logits.topk(2, -1)
    # The first token by argmax: topk may put equal ones in another order for another K.
    first = logits.argmax(-1, keepdim=True)
    lead = logits.gather(1, first)
    want = first if watch is None else torch.tensor(watch, device=logits.device)[:, None]
    out = torch.cat([first.double(), (lead - top.values[:, 1:]).double(), (lead - logits.gather(1, want)).double()], 1).tolist()
    if any(x != x for row in out for x in row):
        raise ArithmeticError("the logits are not numbers")
    return [(int(a), b, c) for a, b, c in out]


class Run:
    """The tokens of one answer and what was measured on the way."""

    def __init__(self, eos=(), limit=1024, reference=None):
        self.eos, self.limit, self.reference = set(eos), limit, reference
        self.ids, self.margins, self.passes, self.difference, self.done = [], [], [], None, limit < 1
        self.confidence = []        # of a pass: the drafter's for each guess it made, checked or cut off

    def watch(self, count):
        """The reference's tokens for the next `count` positions, or None if there is nothing left to compare."""
        at = len(self.ids)
        if self.reference is None or self.difference or at >= len(self.reference):
            return None
        return [self.reference[min(at + k, len(self.reference) - 1)] for k in range(count)]

    def add(self, choices):
        """Takes tokens up to the end of the answer. Returns how many."""
        for k, (token, margin, behind) in enumerate(choices):
            if self.done:
                return k
            at = len(self.ids)
            if self.reference is not None and not self.difference and at < len(self.reference) and token != self.reference[at]:
                self.difference = dict(index=at, ours=token, theirs=self.reference[at], margin=behind, margin_to_second=margin)
            self.ids.append(token)
            self.margins.append(margin)
            self.done = token in self.eos or len(self.ids) >= self.limit
        return len(choices)

    def compared(self):
        if self.reference is None:
            return None
        n = min(len(self.ids), len(self.reference))
        return dict(compared=n, equal=self.difference is None, first_difference=self.difference)


def ms(since):
    return (time.perf_counter() - since)*1e3


def waited(engram):
    """ms that steps have stood still for the disk so far."""
    return engram.stats()["waited"]*1e3 if engram is not None and hasattr(engram, "stats") else 0.0


def missing(engram, ids, history):
    """Rows the disk has to bring for each of ids behind history, or None if the Engram cannot tell."""
    if not hasattr(engram, "missing"):
        return None
    upto = [0, *engram.missing(ids, history)]           # [k] is the sum for ids[:k + 1]
    return [int(b - a) for a, b in zip(upto, upto[1:])]


def reserve(size=256 << 20):
    """Gives torch's allocator memory for the steps, after every empty_cache(). To ask the driver for more in the middle of a step can
    hang it as in checked(). That has not been seen; the report counts such calls."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        held = [torch.empty(1 << 20, dtype=torch.uint8, device="cuda") for _ in range(64)]      # small ones have segments of their own
        held.append(torch.empty(size, dtype=torch.uint8, device="cuda"))
        del held


def driver_calls():
    """How often torch has asked the driver for memory."""
    return torch.cuda.memory_stats().get("num_device_alloc", 0) if torch.cuda.is_available() else 0


def checked(model, logits, watch=None, before=None, select=None):
    """best() of a step. Its read blocks in the driver, which the cold worker needs for the copies of the last layers: from 8 tokens on
    that hung until the worker's timeout. So the worker ends first, then before() queues its own work, and then comes the read."""
    moe = getattr(model, "moe", None)
    if hasattr(moe, "synchronize"):
        moe.synchronize()
    if before:
        before()
    out = best(logits, watch) if select is None else select(logits)
    if getattr(moe, "follow", None) is not None:
        moe.follow.read()                   # the hot set's copies may go now: queued before the read they held it up by 3 ms
    return out


def calibrate(model, state, drafter, token, policy, repeats=2):
    """Times a draft and a step for every n, and takes the tokens back. The first round is a warm-up and is not counted: graphs are
    recorded in it, and the hot set gets to know the chat. Else the lengths timed first would look slow, and never be tried again."""
    base, kinds = state.length, [policy.fixed] if policy.fixed is not None else range(MOST, -1, -1)
    if drafter is None:
        kinds = [0]
    for k in range(repeats + 1):
        for n in kinds:
            t = time.perf_counter()
            guesses = drafter.draft(state, token, n) if n else []
            draft_ms = ms(t)
            if not k:
                reserve()                       # the drafter has recorded a graph and emptied the cache
            t = time.perf_counter()
            checked(model, model.step(state, [token, *guesses])[0])
            step_ms = ms(t)
            state.rewind(base)
            if k:                               # its Engram rows are in RAM by now
                policy.time(n, step_ms, draft_ms, 1/k)


@torch.inference_mode()
def decode(model, state, drafter, policy, run, *, sample=None, after=None):
    """Goes on from run.ids[-1], which is chosen and has not been run, until the run is done."""
    engram, end = getattr(model, "engram", None), None
    while not run.done:
        base, token = state.length, run.ids[-1]
        n = policy.choose(run.limit - len(run.ids) - 1) if drafter is not None else 0
        t = time.perf_counter()
        gap = (t - end)*1e3 if end else 0.0         # the host's own work between a step and the draft, and between that and the next step
        if n and hasattr(engram, "ahead"):
            engram.ahead([token], state.history())  # the disk works while the drafter does
        # With a fixed number the last draft is cut and not made shorter: another length would be recorded first, in the timed part.
        guesses = drafter.draft(state, token, policy.fixed or n)[:n] if n else []
        draft_ms, end = ms(t), time.perf_counter()
        reads = missing(engram, [token, *guesses], state.history()) if hasattr(engram, "missing") else None
        sure = drafter.confidence[:n] if n else []
        run.confidence.append([round(float(x), 4) for x in sure])
        n = policy.cut(sure, reads, draft_ms + gap) if drafter is not None else 0
        guesses, reads = guesses[:n], reads and reads[:n + 1]
        stood, t = waited(engram), time.perf_counter()
        gap += (t - end)*1e3
        logits, view = model.step(state, [token, *guesses])
        # The drafter takes the states of all tokens, right or not: so that is queued while the GPU is still busy with the step.
        choices = checked(model, logits, run.watch(n + 1), drafter and (lambda: drafter.observe(view)),
                          (lambda rows: sample(rows, guesses)) if sample else None)
        end = time.perf_counter()
        step_ms, stood = (end - t)*1e3, waited(engram) - stood
        right = next((k for k in range(n) if guesses[k] != choices[k][0]), n)
        kept = run.add(choices[:right + 1])
        # Token k of the step has been run and stays if it is part of the answer: all before the last one of it.
        state.rewind(base + kept)
        if drafter is not None:
            drafter.rewind(base + kept)
        # The disk has its own place in the rate, if the reads of a guess are known.
        policy.learn(n, kept, step_ms, stood if reads else 0.0, draft_ms + gap, sum(reads) if reads else None)
        run.passes.append((n, right, kept, step_ms, draft_ms, stood, gap))
        if after:
            after(kept)


def digest(ids):
    return hashlib.sha256(b"".join(int(i).to_bytes(4, "little") for i in ids)).hexdigest()


def summary(run, seconds):
    """seconds: of decode() alone, so without the first token, which the prefill gives."""
    passes, made = run.passes, max(0, len(run.ids) - 1)
    out = dict(tokens=len(run.ids), token_ids=run.ids, token_ids_sha256=digest(run.ids), margins=[round(x, 4) for x in run.margins],
               decode_s=seconds, decode_tok_s=made/seconds if made and seconds else None, passes=len(passes),
               tokens_a_pass=made/len(passes) if passes else None, reference=run.compared())
    if passes:
        by = {}
        for n, _, _, step_ms, *_ in passes:
            by.setdefault(n + 1, []).append(step_ms)
        drafts = [p[4] for p in passes if p[0]]
        median = lambda x: sorted(x)[len(x)//2]
        out |= dict(step_ms_median_by_K={k: round(median(v), 3) for k, v in sorted(by.items())},
                    passes_by_K={k: len(v) for k, v in sorted(by.items())}, step_ms_total=sum(p[3] for p in passes),
                    draft_ms_median=median(drafts) if drafts else None, draft_ms_total=sum(drafts),
                    guesses=sum(p[0] for p in passes), guesses_right=sum(p[1] for p in passes),
                    engram_wait_ms_total=sum(p[5] for p in passes), engram_wait_ms_median=median([p[5] for p in passes]),
                    host_ms_between_passes_median=round(median([p[6] for p in passes]), 3), host_ms_between_passes_total=sum(p[6] for p in passes),
                    step_ms_without_disk_mean_by_K={k: round(sum(p[3] - p[5] for p in passes if p[0] + 1 == k)/len(by[k]), 3) for k in sorted(by)},
                    tokens_mean_by_K={k: round(sum(p[2] for p in passes if p[0] + 1 == k)/len(by[k]), 3) for k in sorted(by)},
                    tok_s_without_disk=made*1e3/max(seconds*1e3 - sum(p[5] for p in passes), 1e-9), confidence=run.confidence,
                    each_pass=[[*p[:3], *(round(x, 2) for x in p[3:])] for p in passes])
    return out


def ram():
    """Bytes of host RAM that are available, None where the system does not say."""
    try:
        return next(int(x.split()[1])*1024 for x in open("/proc/meminfo") if x.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return None


class Report(dict):
    """What is known so far, on disk after every phase."""

    def __init__(self, path, **known):
        super().__init__(**known, phases=[])
        self.path = path and Path(path)

    @contextlib.contextmanager
    def phase(self, name):
        t = time.perf_counter()
        try:
            yield
        except BaseException as e:
            self["error"] = f"{name}: {type(e).__name__}: {e}"
            raise
        finally:
            self["phases"].append(dict(name=name, seconds=time.perf_counter() - t, ram_available_bytes=ram()))
            self.save()

    def save(self):
        if self.path:
            part = self.path.with_name(self.path.name + ".part")
            part.write_text(json.dumps(self, indent=1))
            os.replace(part, self.path)


def disk(model, before=None):
    """What the Engram has read and waited for, since `before`."""
    engram = getattr(model, "engram", None)
    if not hasattr(engram, "stats"):
        return None
    now = {k: v for k, v in engram.stats().items() if k != "reads_a_second"}
    return now if before is None else {k: now[k] - before[k] for k in now}


def waits(moe):
    """Sums of what experts.py's Moe(trace=True) has recorded a layer: ns of the CPU side, ms of the GPU's waits."""
    if moe is None or not getattr(moe, "trace", False):
        return None
    moe.synchronize()
    stats, moe.stats = moe.stats, []
    cpu, cpu_wait, gpu_wait = (sum(s[i] for s in stats) for i in (1, 2, 3))
    return dict(layers=len(stats), cpu_experts_ms=cpu/1e6, cpu_waits_for_gpu_ms=cpu_wait/1e6, gpu_waits_for_cpu_ms=gpu_wait)


def answer(model, layout, state, drafter, ids, prefill, *, policy=None, limit=1024, eos=(), reference=None, report=None, moe=None,
           repeats=2):
    """A whole answer to the prompt ids. Returns the Run; the report has the times.
    moe: a Moe, or a function that makes the model's, called behind the prefill, which does not go through it."""
    report = Report(None) if report is None else report
    policy, run = policy or Policy(), Run(eos, limit, reference)
    if not ids:
        raise ValueError("the prompt is empty")
    report["prompt_tokens"], report["prompt_ids_sha256"] = len(ids), digest(ids)
    measured = getattr(getattr(model, "engram", None), "disk", None)
    if measured:
        policy.read_ms, report["engram_disk"] = 1e3/measured["rate"], measured
    if callable(moe) and getattr(prefill, "through_experts", False):
        with report.phase("open experts"):
            moe = moe()
    with report.phase("prefill"):
        t, before = time.perf_counter(), disk(model)
        logits, view = prefill(model, layout, state, ids)
        first = best(logits, run.watch(1))
        seconds = time.perf_counter() - t
        run.add(first)
        report["first_token"] = run.ids[:1]
        if "state_loaded" not in report:
            report |= dict(time_to_first_token_s=seconds - report.get("state_save_s", 0.0), prefill_engram=disk(model, before))
            report["prefill_tok_s"] = len(ids)/report["time_to_first_token_s"]
        if state.length != len(ids):
            raise RuntimeError(f"the prefill left {state.length} positions of {len(ids)}")
    if callable(moe):
        with report.phase("open experts"):
            moe = moe()
    if "time_to_first_token_s" in report:
        report["time_to_first_token_fresh_s"] = report["time_to_first_token_s"] + sum(
            p["seconds"] for p in report["phases"] if p["name"] in ("set up prefill", "open experts"))
    if not run.done:
        with report.phase("calibrate"):
            if drafter is not None:
                drafter.observe(view, len(ids))
            del view, logits
            calibrate(model, state, drafter, run.ids[0], policy, repeats)
            waits(moe)
            report["calibration"] = policy.report()
    with report.phase("decode"):
        before, calls, t = disk(model), driver_calls(), time.perf_counter()
        try:
            decode(model, state, drafter, policy, run)
        finally:
            seconds = time.perf_counter() - t
            report |= dict(summary(run, seconds), decode_engram=disk(model, before), driver_allocations_in_decode=driver_calls() - calls)
        report |= dict(waits=waits(moe), policy=policy.report(), ended="limit" if run.ids and run.ids[-1] not in run.eos else "eos")
        if getattr(moe, "follow", None) is not None:
            report["hot_set_counts"] = moe.follow.counts()      # since the experts were opened
    return run


def read_reference(name):
    """Token ids of FILE or FILE:KEY: a JSON list, or an object with one under KEY or a usual name, or numbers in a text."""
    path, _, key = name.partition(":")
    text = Path(path).read_text()
    try:
        found = json.loads(text)
    except ValueError:
        return [int(x) for x in text.replace(",", " ").split()]
    if isinstance(found, dict):
        for k in [key] if key else ["token_ids", "tokens", "ids"]:
            if isinstance(found.get(k), list):
                return [int(x) for x in found[k]]
        raise ValueError(f"no list of tokens in {path}; it has {', '.join(found)}")
    return [int(x) for x in found]


def read_prompt(a, codec):
    """(ids, the needle's fact or None)."""
    from blood.serve.bench import needle_prompt, session_prompt
    effort, fact = a.thinking, None
    if a.proof:
        from blood.colab.hybrid.reference import prompt_ids
        return prompt_ids(a.proof, codec), None
    if a.needle:
        text, fact = needle_prompt(a.needle, effort, codec)
    else:
        text = Path(a.prompt).read_text()
        with contextlib.suppress(ValueError):
            ids = json.loads(text)
            if isinstance(ids, list) and ids and all(type(i) is int for i in ids):
                return ids, None
    messages = [dict(role="system", content=session_prompt(0)), dict(role="user", content=text)]
    return codec.encode_chat(messages, reasoning_effort=effort)[1], fact


def attach(a, report):
    """The holder's weights: to write if that is possible, which a hot set that follows the chat needs."""
    import inspect
    from blood.colab.hybrid import holder, prefill
    layout, why = None, "--hot-set fixed"
    if a.hot_set == "follow":
        why = "this holder.py has no attach(writer=True)"
        if "writer" in inspect.signature(holder.attach).parameters:
            try:
                layout = holder.attach(a.holder, writer=True)
            except (RuntimeError, OSError, EOFError, ValueError) as e:
                why = f"{type(e).__name__}: {e}"
    if layout is None:
        layout = holder.attach(a.holder)
        report["holder_read_only"] = why
    report["recovered_layers"] = prefill.recover(layout)    # before anyone reads a weight
    return layout


def close_prefill(model):
    """Return all loans and release the staging copy before the hot set moves again."""
    kept = getattr(model, "prefill_state", None)
    if kept:
        kept[2].close()
        model.prefill_state = None


def load(a, report, closing=None, tokens=0):
    """(model, layout, drafter, a function that opens the experts behind the prefill, a function that makes a State).
    closing: a contextlib.ExitStack that gets all that has to be closed. tokens: the most a State will hold."""
    from blood.colab import mode_b_bench, stage
    from blood.colab.hybrid.drafter import Drafter, Weights
    from blood.colab.hybrid import engram as disk_rows
    from blood.colab.hybrid.experts import Moe
    from blood.colab.hybrid.model import Config, Model, State
    from blood.serve.download_tokenizer import DEFAULT_OUT_DIR
    closing = contextlib.ExitStack() if closing is None else closing
    meta = json.loads((stage.REPO/"bench/deepseek1214/plan-inputs/index/metadata.json").read_text())
    with report.phase("load"):
        layout = attach(a, report) if a.holder else stage.load(stage._plan_from_args(a, strict=True), "cuda")
        packed = any(kind == "PAIR4" for kind, *_ in layout.dense.values())
        # Only stage.load leaves the times of its downloads.
        report |= dict(hot_experts_a_layer=layout.meta["H"], weights="real" if (layout.stats or {}).get("phases") else "synthetic",
                       dense="pair4" if packed else "bf16", model=a.model)
        if packed and a.model == "plain":
            raise ValueError("--model plain cannot take PAIR4 matrices")
    drafter = weights = None
    if a.draft != "0":
        with report.phase("load drafter"):
            weights = Weights.attach(a.drafter_holder) if a.drafter_holder else Weights.from_hub("cuda")
    with report.phase("build"):
        cfg = Config.load(meta)
        text = Path(a.tokenizer or DEFAULT_OUT_DIR)/"tokenizer.json"
        kv = disk_rows.token_map(meta, text) if text.is_file() else disk_rows.with_token_map(meta)
        engram = disk_rows.Engram(cfg, a.engram or layout.engram_path, kv, ram=int(a.engram_ram*2**30), shared=a.engram_store or None)
        closing.callback(engram.close)
        fast = None
        if a.model == "fast":
            from blood.colab.hybrid.fast import FastKernels
            from blood.colab.hybrid.fastmodel import FastModel
            fast = FastKernels("cuda", max_k=SPARE)
            model = FastModel(cfg, layout.dense, None, engram, dense_format=report["dense"], max_k=SPARE, max_index_rows=max(tokens, 1), fk=fast)
        else:
            model = Model(cfg, layout.dense, None, engram)
        if weights:
            drafter = Drafter(weights, SimpleNamespace(dense=layout.dense, cfg=cfg), "cuda", fast=fast)
            report["drafter_weights_bytes"], report["drafter_bytes"] = weights.bytes(), drafter.bytes()

    closing.callback(close_prefill, model)

    def close_experts():
        if model.moe is not None:
            model.moe.close()       # also stops the Follower before prefill borrows hot weights
            model.moe = None
    closing.callback(close_experts)  # retain only the current team across repeated prefills

    def experts():
        close_prefill(model)    # the copy beside the experts' RAM ended a run at 210,000 tokens; behind a hot set that moves it is stale
        follow, why = None, report.get("holder_read_only", "--hot-set fixed")
        if a.hot_set == "follow" and "holder_read_only" not in report:
            from blood.colab.hybrid.hotset import Follower, prior_of
            try:
                follow = Follower(layout, prior=prior_of(*mode_b_bench.load_rank()))
            except ValueError as e:
                why = str(e)
        cold = mode_b_bench.Cold(a.threads)
        model.moe = moe = Moe(layout, cold, trace=True, fast=fast, fast_shared=fast is not None, follow=follow)
        following = getattr(moe, "follow", None) is not None
        report["hot_set"] = "follows the chat" if following else f"fixed: {why if follow is None else moe.fallback}"
        report["overflow"] = dict(experts=getattr(moe, "over", None), fallback=getattr(moe, "fallback", None))
        return moe
    return model, layout, drafter, experts, lambda cap: State(cfg, cap, "cuda")


def arguments(argv=None, *, serving=False):
    from blood.colab import stage
    p = argparse.ArgumentParser(description="Single-chat hybrid engine" if serving else __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", choices=("auto", *map(str, range(MOST + 1))), default="auto")
    if serving:
        p.add_argument("--context", type=int, default=210000)
        p.add_argument("--step-limit", type=int, help="always step up to this many uncached prompt tokens, prefill above")
    else:
        what = p.add_mutually_exclusive_group(required=True)
        what.add_argument("--prompt", metavar="FILE", help="a text for the user's turn, or a JSON list of token ids for the whole prompt")
        what.add_argument("--needle", type=int, metavar="TOKENS")
        what.add_argument("--proof", choices=("short", "long_210000"), help="a prompt of the CPU engine's proof, see reference.py")
        p.add_argument("--max-tokens", type=int, default=1024)
        p.add_argument("--thinking", default="max")
        p.add_argument("--json", metavar="OUT", default="generate.json")
        p.add_argument("--reference", metavar="FILE[:KEY]", help="token ids of the CPU engine to compare with")
        p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--engram", metavar="FILE", help="the packed Engram, if it is staged already")
    p.add_argument("--engram-store", metavar="FILE", default="/dev/shm/engram", help="its rows in RAM, kept for the next run; '' for none that stays")
    p.add_argument("--engram-ram", type=float, default=2, metavar="GiB", help="what the store may take, if it is not there yet")
    p.add_argument("--holder", metavar="DIR", help="take the weights from a running holder.py: nothing is loaded and no plan is made")
    p.add_argument("--drafter-holder", metavar="DIR", help="take the drafter's from a running `drafter.py hold`")
    p.add_argument("--tokenizer", metavar="DIR", help="where the tokenizer is, or goes")
    p.add_argument("--model", choices=("fast", "plain"), default="fast", help="fastmodel.py, or model.py and torch's kernels")
    p.add_argument("--hot-set", choices=("follow", "fixed"), default="follow", help="follow the chat where the weights permit it")
    if not serving:
        p.add_argument("--prefill-log", metavar="FILE", help="a line of JSON for every layer of the prompt")
        p.add_argument("--step-prompt", type=int, metavar="TOKENS", default=STEPPED, help="a prompt up to this long goes through steps of the decode; 0: none")
        how = p.add_mutually_exclusive_group()
        how.add_argument("--save-state", metavar="FILE", help="keep what a decode needs behind the prefill")
        how.add_argument("--load-state", metavar="FILE", help="take that instead of a prefill; the prompt has to be the same")
    p.add_argument("--threads", type=int, help="threads for the cold experts")
    stage._add_plan_args(p)
    p.set_defaults(dspine2_gb=DSPINE_GB)
    a = p.parse_args(argv)
    if a.engram:
        a.engram_mode = "skip"
    if serving:
        if a.context < 1 or (a.step_limit is not None and a.step_limit < 0):
            p.error("expected a positive --context and a nonnegative --step-limit")
        return a
    if a.max_tokens < 1:
        p.error("--max-tokens has to be at least 1")
    if a.save_state and not Path(a.save_state).resolve().parent.is_dir():       # not after minutes of prefill
        p.error(f"--save-state: no directory for {a.save_state}")
    return a


@contextlib.contextmanager
def ending():
    """SIGTERM, SIGINT and SIGHUP as an exception, so that lent weights go back and the experts are closed. The first one only:
    a second must not end the closing."""
    names = [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]

    def stop(number, _):
        for s in names:
            signal.signal(s, signal.SIG_IGN)
        raise SystemExit(128 + number)
    before = {s: signal.getsignal(s) for s in names}
    try:
        for s in names:
            if before[s] is not signal.SIG_IGN:         # nohup
                signal.signal(s, stop)
        yield
    finally:
        for s in names:
            signal.signal(s, before[s])


def prompted(prefill, report, log=None):
    """prefill with its times in the report: the disk is what it stood still for, the GPU the rest."""
    def run(model, layout, state, ids):
        last = {}

        def progress(info):
            last.update(info)
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps(info) + "\n")
        t = time.perf_counter()
        out = prefill(model, layout, state, ids, progress)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            kept = getattr(model, "prefill_state", None)
            if kept:
                report["prefill_cold_bytes"] = kept[2].feed.bytes       # of cold experts, over the bus
            report["prefill_peak_vram_torch_bytes"] = torch.cuda.max_memory_reserved()
            torch.cuda.empty_cache()                    # the graphs of the drafter have their own
        if last:
            seconds, stood = time.perf_counter() - t, last["spent"].get("waiting for the Engram disk", 0.0)
            report.update(prefill_s=seconds, prefill_disk_s=stood, prefill_gpu_s=seconds - stood, prefill_spent=last["spent"],
                          prefill_parts=last["parts"])
        return out
    return run


STATE = 1               # the format of a state's file
RINGS = ("raw", "st_kv", "st_gate")     # by position modulo their length, whatever the State's room is
ROWS = ("comp", "index")                # row i is of tokens i*ratio.., so a State with more room has the same ones


def save_state(path, state, logits, view, ids, **made):
    """All that a decode needs behind the prefill of ids: the State, the last logits and what the drafter observes."""
    if state.length != len(ids) or state.tokens != list(ids):
        raise ValueError(f"the State has {state.length} tokens and not the prompt's {len(ids)}")
    host = lambda t: t.detach().to("cpu", copy=True)        # a copy, or the file would have all of the storage behind a slice
    rows = [len(ids)//state.cfg.compress_ratios[l] for l in state.cfg.kv_source_layers]
    kept = dict(format=STATE, ids=torch.tensor(ids, dtype=torch.int32), digest=digest(ids), made=made, logits=host(logits),
                view={k: host(getattr(view, k)) for k in ("aux", "hidden", "index")})
    kept |= {k: [host(t) for t in getattr(state, k)] for k in RINGS}
    kept |= {k: [host(t[:n]) for t, n in zip(getattr(state, k), rows)] for k in ROWS}
    part = Path(f"{path}.part")
    try:
        torch.save(kept, part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def open_state(path, ids):
    """The file of save_state(), if it is of this prompt. Its tensors are read when they are used."""
    kept = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if kept.get("format") != STATE:
        raise ValueError(f"{path} has format {kept.get('format')}, not {STATE}")
    if kept["digest"] != digest(ids) or digest(kept["ids"].tolist()) != kept["digest"]:
        raise ValueError(f"{path} is of another prompt: {len(kept['ids'])} tokens, {kept['digest'][:12]}, and not {len(ids)}, {digest(ids)[:12]}")
    return kept


def made_with(kept, path, report):
    """What the file says of its engine, "unknown" where an older one says nothing. Refuses other weights than those of the report."""
    made = {k: kept["made"].get(k) or "unknown" for k in ("dense", "weights")}
    for k, there in made.items():
        here = report.get(k)
        if here and there not in ("unknown", here):
            raise ValueError(f"{path} was made with {k} {there}, and this engine has {here}")
    return {**kept["made"], **made}


def matched(kept, state):
    """[(tensor of the State, that of the file)], if all of them fit: a row too few would be read as zeros."""
    rows, pairs = [len(kept["ids"])//state.cfg.compress_ratios[l] for l in state.cfg.kv_source_layers], []
    for k in RINGS + ROWS:
        there = getattr(state, k)
        for into, out, n in zip(there, kept[k], rows if k in ROWS else map(len, there), strict=True):
            if into.dtype != out.dtype or into.shape[1:] != out.shape[1:] or len(out) != n or len(into) < n:
                raise ValueError(f"{k} of the file is {tuple(out.shape)} {out.dtype}, the State's {tuple(into.shape)} {into.dtype}, for {n} rows")
            pairs.append((into, out))
    return pairs


def restore(kept, state):
    """Fills an empty State. Returns what prefill() returns."""
    from blood.colab.hybrid.model import View
    if state.length:
        raise ValueError("the State has tokens")
    for into, out in matched(kept, state):          # all of them before the first is written
        into[:len(out)].copy_(out)
    state.tokens = kept["ids"].tolist()
    state.length = state._high = len(state.tokens)
    to = lambda t: t.to(state.device)
    return to(kept["logits"]), View(**{k: to(v) for k, v in kept["view"].items()})


def ready(model, layout):
    """What a process pays once before its first prefill: two compilations of kernels and pinned memory. prefill() keeps it."""
    from blood.colab.hybrid.prefill import Prefill
    with torch.inference_mode(False):
        model.prefill_state = layout, {}, Prefill(model, layout)


def stepped(report):
    """In the place of prefill for a short prompt: steps like those of the decode, with the cold experts on the CPU. prefill() brings every
    cold expert it needs over the bus, which takes seconds however short the prompt is. answer() opens the experts before it."""
    @torch.inference_mode()
    def run(model, layout, state, ids):
        if state.length:
            raise ValueError("the State has tokens")
        engram, views, t = getattr(model, "engram", None), [], time.perf_counter()
        stood = waited(engram)
        if hasattr(engram, "ahead"):
            engram.ahead(ids, [])                       # one look at the disk for all steps
        for at in range(0, len(ids), SPARE):
            logits, view = model.step(state, ids[at:at + SPARE])
            views.append(view)
        moe = getattr(model, "moe", None)
        if hasattr(moe, "synchronize"):
            moe.synchronize()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds, stood = time.perf_counter() - t, (waited(engram) - stood)/1e3
        report.update(prefill_s=seconds, prefill_disk_s=stood, prefill_gpu_s=seconds - stood, prefill_steps=len(views))
        joined = {k: torch.cat([getattr(v, k) for v in views]) for k in ("aux", "hidden", "index") if hasattr(views[0], k)}
        return logits[-1], type(views[0])(**joined)
    run.through_experts = True
    return run


def saved(prefill, path, report):
    """prefill, and its result in a file."""
    def run(model, layout, state, ids):
        out = prefill(model, layout, state, ids)
        t = time.perf_counter()
        save_state(path, state, *out, ids, dense=report.get("dense"), weights=report.get("weights"), model=report.get("model"))
        report.update(state_saved=str(path), state_bytes=Path(path).stat().st_size, state_save_s=time.perf_counter() - t)
        return out
    run.through_experts = getattr(prefill, "through_experts", False)
    return run


def loaded(kept, path, report):
    """In the place of prefill: its result from a file."""
    made = made_with(kept, path, report)

    def run(model, layout, state, ids):
        t = time.perf_counter()
        out = restore(kept, state)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        report.update(state_loaded=str(path), state_made_with=made, state_load_s=time.perf_counter() - t)
        return out
    return run


def main(argv=None, load=load, codec=None):
    from blood.colab.hybrid.prefill import prefill
    a = arguments(argv)
    report = Report(a.json, arguments=dict(vars(a)))
    with report.phase("prompt"):            # and all else that can be wrong with the request, before the weights
        if codec is None:
            from blood.serve.download_tokenizer import download_all
            from blood.serve.encoding_bridge import DeepSeekCodec
            codec = DeepSeekCodec(download_all(Path(a.tokenizer)) if a.tokenizer else download_all())
        ids, fact = read_prompt(a, codec)
        planted = None if fact else re.search(r"The lighthouse code is (ORCHID-\d+)", codec.tokenizer.decode(ids))
        fact = planted[1] if planted else fact
        reference = read_reference(a.reference) if a.reference else None
        kept = open_state(a.load_state, ids) if a.load_state else None
    room = len(ids) + a.max_tokens + SPARE
    with ending(), contextlib.ExitStack() as closing:
        model, layout, drafter, moe, state = load(a, report, closing, room)
        place, steps = state(room), len(ids) <= a.step_prompt
        first = loaded(kept, a.load_state, report) if kept else stepped(report) if steps else prompted(prefill, report, a.prefill_log)
        if layout is not None and not kept and not steps:
            with report.phase("set up prefill"):        # once a process, so it is no part of the time to the first token
                ready(model, layout)
        if a.save_state:
            first = saved(first, a.save_state, report)
        try:
            run = answer(model, layout, place, drafter, ids, first,
                         policy=Policy(None if a.draft == "auto" else int(a.draft)), limit=a.max_tokens,
                         eos=() if a.ignore_eos else (codec.eos_id,), reference=reference, report=report, moe=moe)
        finally:
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                report |= dict(peak_vram_torch_bytes=torch.cuda.max_memory_reserved(), vram_in_use_at_end_bytes=total - free)
            report.save()
    report["text"] = codec.tokenizer.decode(run.ids, skip_special_tokens=False)
    if fact:
        report["needle_found"] = fact in report["text"]
    report.save()
    keys = ("model", "dense", "hot_experts_a_layer", "hot_set", "weights", "prompt_tokens", "prefill_disk_s", "prefill_gpu_s", "time_to_first_token_s", "time_to_first_token_fresh_s", "prefill_tok_s", "tokens", "decode_tok_s", "tokens_a_pass", "step_ms_median_by_K",
            "draft_ms_median", "peak_vram_torch_bytes", "token_ids_sha256", "needle_found", "decode_engram",
            "reference")
    print(json.dumps({k: report[k] for k in keys if k in report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
