"""Matched decode comparisons from one saved prompt. Examples:

python -m blood.colab.hybrid.bench --load-state long.pt --force a.json --force b.json --rules auto 4 --repeats 2
python -m blood.colab.hybrid.bench --load-state @needle --record --free 4 --rules auto auto:4

A forced file is a list of token IDs, a generate report, or FILE:KEY. @NNN
reads a session report. --load-state @long selects the session's saved
long_210000 state from its generate reports. --record first makes an untimed-for-ranking answer
and saves its IDs in the report for replay across builds. Each repeat reverses
the preceding rule order. Rates exclude prompt restore, first token and calibration.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from blood.colab.hybrid import generate as gen


def policy(rule):
    if rule == "auto":
        return gen.Policy()
    if rule.startswith("auto:"):
        most = int(rule.removeprefix("auto:"))
        if not 1 <= most <= gen.MOST:
            raise ValueError("invalid auto cap")
        return gen.Policy(most=most)
    return gen.Policy(int(rule))


def schedule(rules, repeats):
    for i in range(repeats):
        for rule in rules[::-1] if i % 2 else rules:
            yield i+1, rule


def long_state():
    """Use only a logged, still present long_210000 state. Never substitute the needle."""
    paths = {}
    for item in sorted(Path(os.environ["HFJOB_ROOT"]).glob("[0-9][0-9][0-9].json")):
        report = json.loads(item.read_text())
        if report.get("arguments", {}).get("proof") != "long_210000":
            continue
        path = report.get("state_saved") or report.get("state_loaded")
        if path and Path(path).is_absolute() and Path(path).is_file():
            paths[path] = report["prompt_ids_sha256"]
    if len(paths) != 1:
        raise ValueError(f"expected one saved long_210000; found {list(paths)}. Pass --load-state PATH")
    return next(iter(paths.items()))


def session_path(name):
    if name == "@needle":
        return os.environ["HFJOB_STATE"]
    if name.startswith("@"):
        number, sep, key = name[1:].partition(":")
        if not number.isdigit():
            raise ValueError("expected @NNN")
        return str(Path(os.environ["HFJOB_ROOT"])/f"{int(number):03d}.json") + sep + key
    return name


def tokens(name):
    ids = json.loads(name) if name.startswith("[") else gen.read_reference(session_path(name))
    if len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("expected at least two nonnegative token IDs")
    return ids


def totals(rows):
    count = sum(r["decoded"] for r in rows)
    seconds = sum(r["seconds"] for r in rows)
    rates = [r["tok_s"] for r in rows]
    return dict(cases=len(rows), decoded=count, seconds=seconds, tok_s=count/seconds,
                min_tok_s=min(rates), max_tok_s=max(rates))


def membership(follow):
    follow.reset()
    return hashlib.sha256((follow.state.vram >= 0).tobytes()).hexdigest()


@contextlib.contextmanager
def route_counts(moe, counts):
    """Follow has native counters. Only fixed needs to read the completed host plans."""
    if moe is None or moe.follow:
        yield
        return
    from blood.colab.hybrid.experts import PAIRS, mb
    collect = moe._collect
    counts.update(uses=0, hot_uses=0, cold=0, sent=0)

    def record(slot):
        busy = slot.busy
        collect(slot)
        if busy:
            counts["uses"] += slot.job.k * mb.TOP
            counts["hot_uses"] += int(slot.plan[7*PAIRS])
            counts["cold"] += slot.job.unique
            counts["sent"] += slot.job.sent

    with patch.object(moe, "_collect", record):
        yield


def measure(model, state, drafter, rule, first, limit, forced=None, expected_hot=None):
    """Use decode's acceptance, rewind and learning unchanged. Replace only
    the token column after checked() has synchronized and read real logits."""
    run = gen.Run(limit=limit)
    run.add([(first if forced is None else forced[0], 0., 0.)])
    p = policy(rule)
    disk = getattr(getattr(model, "engram", None), "disk", None)
    if disk:
        p.read_ms = 1000/disk["rate"]
    if p.fixed == 0:
        drafter = None
    moe = getattr(model, "moe", None)
    follow = getattr(moe, "follow", None)
    if follow is not None and membership(follow) != expected_hot:
        raise RuntimeError("different hot membership before calibration")
    gen.calibrate(model, state, drafter, run.ids[0], p)
    gen.waits(moe)
    if moe is not None:
        moe.sent.clear()
    if follow is not None and membership(follow) != expected_hot:
        raise RuntimeError("different hot membership before timed decode")
    original = gen.checked

    def choose(*args):
        choices = original(*args)
        at = len(run.ids)
        return [(forced[at+i], margin, gap) for i, (_, margin, gap) in enumerate(choices)]

    # This process has a single decode thread. Restore checked even on error.
    counts = {}
    choices = patch.object(gen, "checked", choose) if forced is not None else contextlib.nullcontext()
    with choices, route_counts(moe, counts):
        start = time.perf_counter()
        gen.decode(model, state, drafter, p, run)
        seconds = time.perf_counter()-start
        if moe is not None:
            moe.synchronize()
    if follow:
        counts = follow.counts()
    waits = gen.waits(moe)
    if forced is not None and run.ids != forced:
        raise AssertionError("forced decode diverged")
    count = len(run.ids)-1
    passes = len(run.passes)
    step, draft, host = (sum(row[i] for row in run.passes)/passes for i in (3, 4, 6))
    total = seconds*1000/passes
    summary = gen.summary(run, seconds)
    fields = {k: summary[k] for k in ("tokens", "decode_s", "decode_tok_s", "step_ms_median_by_K",
              "draft_ms_median", "passes_by_K", "guesses", "guesses_right", "step_ms_total",
              "draft_ms_total", "host_ms_between_passes_total", "engram_wait_ms_total")}
    return dict(**fields, rule=rule, decoded=count, seconds=seconds, tok_s=count/seconds, passes=passes,
                hot_sha256=expected_hot, hot_set_counts=counts, waits=waits,
                gpu_waits_for_cpu_ms=waits["gpu_waits_for_cpu_ms"] if waits else None,
                tokens_a_pass=count/passes, ms_a_pass=dict(total=total, step=step, draft=draft,
                host=host, other=total-step-draft-host), token_ids_sha256=gen.digest(run.ids)), run.ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-state", default="@needle")
    parser.add_argument("--hot-set", choices=("follow", "fixed"), default="follow")
    parser.add_argument("--holder", default=os.getenv("HFJOB_HOLDER"))
    parser.add_argument("--drafter-holder", default=os.getenv("HFJOB_DRAFTER"))
    parser.add_argument("--json", default=os.getenv("HFJOB_REPORT", "bench.json"))
    parser.add_argument("--threads", type=int, default=max(1, int(os.getenv("HFJOB_CPUS", "23"))-2))
    parser.add_argument("--rules", nargs="+", default=["auto"], help="auto, auto:N (cap), or a fixed length")
    parser.add_argument("--force", action="append", default=[])
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--repeats", type=int, default=2, help="repeats per forced text per rule")
    parser.add_argument("--free", type=int, default=0, help="free runs per rule")
    parser.add_argument("--max-tokens", type=int, default=1024, help="length for free runs and recording")
    a = parser.parse_args(argv)
    if not a.holder:
        parser.error("specify the holder")
    if a.max_tokens < 2 or a.repeats < 1 or a.free < 0 or not (a.force or a.record or a.free):
        parser.error("need --force, --record or --free N and positive run lengths")
    for rule in a.rules:
        policy(rule)
    cases = [(f"forced_{i}", tokens(name)) for i, name in enumerate(a.force, 1)]
    path, expected = long_state() if a.load_state == "@long" else (session_path(a.load_state), None)
    ids = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["ids"].tolist()
    kept = gen.open_state(path, ids)
    if expected and kept["digest"] != expected:
        parser.error("saved state has changed since the long_210000 run")
    if any(max(text) >= kept["logits"].shape[-1] for _, text in cases):
        parser.error("forced token outside the vocabulary")
    room = len(ids) + max([a.max_tokens] + [len(text) for _, text in cases]) + gen.SPARE
    # The saved prompt itself is authoritative. load() only needs engine options.
    opts = gen.arguments(["--proof", "long_210000", "--holder", a.holder, *(["--drafter-holder", a.drafter_holder] if a.drafter_holder else []),
                          "--hot-set", a.hot_set, "--threads", str(a.threads)])
    report = gen.Report(a.json, prompt_tokens=len(ids), prompt_sha256=kept["digest"], results=[], answers={},
                        state_path=path, arguments=vars(a))
    with gen.ending(), contextlib.ExitStack() as stack:
        model, layout, drafter, experts, make = gen.load(opts, report, stack, room)
        report["state_made_with"] = gen.made_with(kept, path, report)
        state = make(room)
        moe = experts()
        follow = getattr(moe, "follow", None)
        if a.hot_set == "follow" and follow is None:
            raise RuntimeError(f"follow required: {report.get('hot_set')}")
        if follow:
            hot = membership(follow)
        else:
            mask = np.zeros(np.shape(layout.rank), dtype=bool)
            np.put_along_axis(mask, np.asarray(layout.rank)[:, :layout.meta["H"]], True, axis=1)
            hot = hashlib.sha256(mask.tobytes()).hexdigest()
        report["hot_sha256"] = hot
        report["rank_sha256"] = gen.digest([int(x) for layer in layout.rank for x in layer])

        def one(rule, forced):
            # Keep storage addresses stable for the recorded CUDA graphs.
            state.length = state._high = 0
            logits, view = gen.restore(kept, state)
            drafter.low = drafter.length = 0
            drafter.observe(view, len(ids))
            first = gen.best(logits)[0][0]
            return measure(model, state, drafter, rule, first, len(forced) if forced else a.max_tokens, forced, hot)

        if a.record:
            _, text = one("auto", None)
            report["token_ids"] = text
            cases.append(("recorded", text))
            report.save()
        if a.free:
            cases.append(("free", None))
        rows = report["results"]
        for name, text in cases:
            for repeat, rule in schedule(a.rules, a.free if text is None else a.repeats):
                row, answer = one(rule, text)
                row.update(case=name, repeat=repeat, prompt_tokens=len(ids), hot_set=a.hot_set,
                           hot_experts_a_layer=layout.meta["H"], draft=rule)
                counts, ms = row["hot_set_counts"], row["ms_a_pass"]
                if counts.get("uses"):
                    wait = row["gpu_waits_for_cpu_ms"]/row["passes"]
                    print(f"bench {name} #{repeat} draft={rule} {row['decode_tok_s']:.2f} tok/s "
                          f"{row['tokens_a_pass']:.3f} tok/pass {ms['total']:.3f} ms/pass "
                          f"step={ms['step']:.3f} draft_ms={ms['draft']:.3f} host={ms['host']:.3f} "
                          f"other={ms['other']:.3f} hot={counts['hot_uses']}/{counts['uses']} "
                          f"cold={counts['cold']} sent={counts['sent']} gpu_waits_for_cpu_ms/pass={wait:.3f}", flush=True)
                rows.append(row)
                report["answers"][row["token_ids_sha256"]] = answer
                print(json.dumps(row), flush=True)
                report.save()
        report["total"] = totals(rows)
        report["by_rule"] = {rule: totals([r for r in rows if r["rule"] == rule]) for rule in a.rules}
        report["by_mode"] = {mode: {rule: totals([r for r in group if r["rule"] == rule]) for rule in a.rules}
                             for mode, group in (("free", [r for r in rows if r["case"] == "free"]),
                                                 ("forced", [r for r in rows if r["case"] != "free"])) if group}
        report.save()
        print(json.dumps({k: report[k] for k in ("total", "by_rule", "by_mode")}), flush=True)


if __name__ == "__main__":
    main()
