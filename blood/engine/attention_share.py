#!/usr/bin/env python3
"""Alternates attention_share.blood.in binaries: one lane's share of the attention of a 36-lane pass. No model weights.

  attention_share.py [--dir DIR] [TAG ...] [--cpus auto|0,1,2/3,4,5] [--rounds 15] [--k 1,9] [--lanes 36]

DIR (default: that of this file) holds one static binary per tag (default: base new). As many CPUs as lanes run the pass itself. With fewer, one L3
group of them runs the six groups in turn. JSON lines on stdout, tables on stderr. Exits with 1 if versions disagree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

# Layers of the model that each timed one stands for: the first after new compressed rows, one that reuses them, ...
INDEX = {2: 3, 20: 1, 24: 2, 28: 2}
ATTENTION = {2: 3, 3: 15, 20: 1, 24: 2, 28: 2, 21: 8, 25: 7}
GROUPS = 6


def cpu_groups():
    """The first thread of each core this process may use, by L3."""
    allowed = os.sched_getaffinity(0)
    found = {}
    for cpu in sorted(allowed):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        first = int((base / "topology/thread_siblings_list").read_text().replace("-", ",").split(",")[0])
        if first != cpu:
            continue
        found.setdefault((base / "cache/index3/shared_cpu_list").read_text().strip(), []).append(cpu)
    return list(found.values())


def pick(groups, lanes):
    """A core for every lane, spread over the L3 groups as wide_cpus.py does it, or else a sixth of the lanes in one group."""
    if sum(map(len, groups)) >= lanes:
        use, left = [[] for _ in groups], lanes
        for i in range(max(map(len, groups))):
            for group, taken in zip(groups, use):
                if i < len(group) and left:
                    taken.append(group[i])
                    left -= 1
        return "/".join(",".join(map(str, g)) for g in use if g)
    for group in groups:
        if len(group) >= lanes // GROUPS:
            return ",".join(map(str, group[:lanes // GROUPS]))
    sys.exit(f"needs {lanes} cores, or {lanes // GROUPS} that share an L3")


def check(folder, tags):
    """The files of SHA256SUMS, if there is one, and the instructions that the binaries need."""
    if (folder / "SHA256SUMS").exists():
        sums = dict(line.split()[::-1] for line in (folder / "SHA256SUMS").read_text().splitlines())
        for tag in tags:
            if hashlib.sha256((folder / tag).read_bytes()).hexdigest() != sums.get(tag):
                sys.exit(f"{tag} does not match SHA256SUMS")
    flags = Path("/proc/cpuinfo").read_text().split()
    missing = {"avx512_vnni", "avx512_bf16"} - set(flags)
    if missing or not {"avx512vbmi", "avx512_vbmi"} & set(flags):
        sys.exit(f"needs AVX-512 VNNI, VBMI and BF16; missing {missing or 'VBMI'}")


def estimate(rows, name, weights):
    return sum(n * rows[layer][name] for layer, n in weights.items()) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("tags", nargs="*", default=["base", "new"])
    parser.add_argument("--cpus", default="auto")
    parser.add_argument("--lanes", type=int, default=36, help="other than 36: with as many --cpus")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--k", default="1,9")
    args = parser.parse_args()
    tags = args.tags or ["base", "new"]
    check(args.dir, tags)
    cpus = pick(cpu_groups(), args.lanes) if args.cpus == "auto" else args.cpus
    whole = len(cpus.replace("/", ",").split(",")) == args.lanes
    sizes = [int(k) for k in args.k.split(",")]
    print(json.dumps({"synthetic": True, "cpus": cpus, "lanes": args.lanes, "whole_team": whole, "rounds": args.rounds, "tags": tags}), flush=True)
    passes = {(tag, k): [] for tag in tags for k in sizes}
    seen, bad = {}, 0
    began = time.time()
    for turn in range(args.rounds):
        for tag in (tags if turn % 2 == 0 else tags[::-1]):
            out = subprocess.run([args.dir / tag, cpus, str(args.lanes), "1", args.k], env={"BLOOD_THREADS": str(args.lanes)}, check=True,
                                 capture_output=True, text=True, timeout=300).stdout
            got = {k: {} for k in sizes}
            for line in out.splitlines():
                row = json.loads(line)
                if row["round"] == 0:
                    continue                        # the first pass touches its memory for the first time
                row.update(version=tag, turn=turn)
                print(json.dumps(row), flush=True)
                got[row["k"]][row["layer"]] = row
                if not tag.startswith("int8"):      # INT8 may choose other rows
                    key = row["k"], row["layer"]
                    if seen.setdefault(key, (row["rows"], row["bits"])) != (row["rows"], row["bits"]):
                        bad += 1
            for k in sizes:
                assert set(got[k]) == set(ATTENTION), (tag, k, sorted(got[k]))
                one = {}
                for kind in ("", "_mean"):
                    one["index" + kind] = estimate(got[k], f"index{kind}_ns", INDEX)
                    one["attention" + kind] = estimate(got[k], f"attention{kind}_ns", ATTENTION)
                    one["mix" + kind] = 80 * statistics.mean(r[f"mix{kind}_ns"] for r in got[k].values()) / 1e6
                one["both"] = one["index"] + one["attention"]
                one["both_mean"] = one["index_mean"] + one["attention_mean"]
                passes[tag, k].append(one)
                print(json.dumps({"synthetic": True, "version": tag, "turn": turn, "k": k, "pass_ms": {n: round(v, 4) for n, v in one.items()}}),
                      flush=True)
    print(f"synthetic, 38 layers, ms per pass: median [range] of {args.rounds} turns; slowest lane of each phase, and (mean lane)", file=sys.stderr)
    for k in sizes:
        for tag in tags:
            text = []
            for name in ("index", "attention", "both", "mix"):
                v, mean = ([p[n] for p in passes[tag, k]] for n in (name, name + "_mean"))
                text.append(f"{name} {statistics.median(v):6.2f} [{min(v):.2f}..{max(v):.2f}] ({statistics.median(mean):.2f})")
            print(f"K={k} {tag:11}", "  ".join(text), file=sys.stderr)
    print(json.dumps({"parity": bad == 0, "seconds": round(time.time() - began, 1)}), flush=True)
    print("PASS same rows, attention and mix in all exact versions" if bad == 0 else f"FAIL {bad} results differ", file=sys.stderr)
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
