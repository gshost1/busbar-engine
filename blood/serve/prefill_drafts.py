"""Synthetic --serve copy tests. See prefill_test.sh for fixture setup."""
import contextlib
import os
from pathlib import Path
import random
import socket
import subprocess
import sys


@contextlib.contextmanager
def engine(binary, model, layers, file, step):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    spice = "dspine" if layers == 40 else "spark"
    cmd = [binary, "relay", model, "--layers", f"0-{layers}", "--listen", port,
           "--next", port, "--serve", "1", "--check", "8" if layers == 40 else "5",
           "--check-all", "1", "--values", "1", "--prefill", str(step),
           "--max-pos", "1024", f"--{spice}-file", file]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, BLOOD_THREADS="2"), text=True) as proc:
        try:
            assert proc.stdout.readline().startswith("ready ")
            yield proc
        finally:
            proc.stdin.close()
            proc.wait(timeout=15)


def run(proc, label, tokens, steps):
    print(f"run id={label} chat=0 steps={steps} tokens=" + ",".join(map(str, tokens)),
          file=proc.stdin, flush=True)
    made = []
    for line in proc.stdout:
        verb, *pairs = line.split()
        assert verb in ("start", "tok", "done"), line
        data = dict(pair.split("=", 1) for pair in pairs)
        assert data["id"] == label
        if verb == "tok":
            made.extend(int(t) for t in data["t"].split(","))
        if verb == "done":
            assert len(made) == steps == int(data["tokens"])
            return made, data
    raise AssertionError(f"relay died on {label}")


def compare(binary, model, layers, file):
    rng = random.Random(37)
    prompt = [rng.randrange(1024) for _ in range(376)]
    # Restore a cut at 376-256 after several long steps, then the end
    # snapshot, and finally resume after a one-token answer (last_states).
    for length, cut, steps in [(376, 120, 72), (240, 240, 72), (240, 240, 1)]:
        follow = prompt[:cut-4] + [(prompt[cut-4] + 1) % 1024]
        with engine(binary, model, layers, file, 120) as live:
            run(live, "first", prompt[:length], steps)
            tokens, result = run(live, "resume", follow, 24)
        with engine(binary, model, layers, file, 0) as fresh:
            expected, ref = run(fresh, "fresh", follow, 24)
        keys = ("draft_hash", "spark_guessed", "spark_hits", "spark_misses", "drafts")
        assert int(result["reused"]) == cut-4, result
        assert tokens == expected and int(result["spark_guessed"]) > 0
        assert int(result["draft_hash"]) != 0
        assert all(result[k] == ref[k] for k in keys), (result, ref)
        print("synthetic", file, "steps", steps, "reused", result["reused"],
              {k: result[k] for k in keys}, "matches fresh", flush=True)


if __name__ == "__main__":
    compare(sys.argv[1], Path(os.environ["FIXTURES"]) / "ds1214-short.gguf", 10, sys.argv[2])
    if os.getenv("DSPINE"):
        compare(sys.argv[1], os.environ["DSPINE_MODEL"], 40, os.environ["DSPINE"])
