"""One ephemeral Linux RTX PRO 6000 job. No Hub credentials or submission code.

python -m blood.colab.hybrid.hfjob --dry-run   # offline, CPU, needs pytest
python -m blood.colab.hybrid.hfjob --run       # inside the allocated container
"""
import argparse
import contextlib
import functools
import json
import math
import os
from pathlib import Path
import shutil
import tarfile
import threading
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

GB = 10**9
MODULE = "blood.colab.hybrid.hfjob"
CHUNK = 320 << 20  # keep all 3 downloads together below 3,000 requests
CACHE = 8 << 30
ENGRAM = dict(ram=CACHE)     # it measures the job's own disk
CASES = {
    "needle": None,
    "short": None,
    "code": "Write a Python LRU cache with O(1) get and put. Include tests for eviction and updating a key.",
    "reasoning": "Prove that among 101 integers chosen from 1 through 200, two must exist with one dividing the other.",
    "copy": "Copy the following lines exactly, in order, without commentary.\n" +
            "\n".join(f"{i:03d} harbor {i*79 % 997:03d} river {i*31 % 991:03d}" for i in range(32)),
}


def log(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def pin():
    from blood.colab import stage
    cpus = sorted(os.sched_getaffinity(0))
    quota = min(len(cpus), stage._usable_cpus())
    nodes, physical = {}, set()
    for cpu in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        siblings = root / "topology/thread_siblings_list"
        key = siblings.read_text() if siblings.exists() else str(cpu)
        if key in physical:
            continue
        physical.add(key)
        node = next(root.glob("node[0-9]*"), Path("unknown")).name
        nodes.setdefault(node, []).append(cpu)
    groups = sorted(nodes.values(), key=len, reverse=True)
    chosen = [c for group in groups for c in group][:quota]
    os.sched_setaffinity(0, chosen)
    return len(chosen)


def plan(free, ram, disk, cpus, root):
    from blood.colab import stage
    from blood.colab.hybrid.fast import QUANT_TARGETS
    from blood.fleet import fetch
    # fetch.chunk_size uses four chunks for the large shard. The Engram
    # subprocess sets this same value before calling the verified packer.
    fetch.CHUNK = CHUNK // 4
    streams = min(16, max(1, 2*cpus//3))
    options = dict(vram_bytes=free, ram_bytes=ram, disk_bytes=disk,
                   dspine2_reserve_bytes=7_600_000_000, vram_workspace_bytes=5*GB,
                   workers=streams, max_inflight=streams, chunk_bytes=CHUNK,
                   engram_workers=streams, engram_dir=root)
    sp = stage.plan(**options, engram_mode="parallel")
    target = sum(t["size"] for ts in sp.inspected["dense_by_part"].values() for t in ts
                 if t["name"].split(".", 2)[-1] in QUANT_TARGETS)
    saved = target * 47 // 64
    # Loading keeps 5 GB of VRAM free. A 210,184-token chat left 4.0 GB of them at H=138, and an expert more a layer
    # takes 0.575 GB: 5 more bring it to the 143 that the Colab G4 runs with.
    h = min(sp.experts-1, sp.H + saved // (sp.layers * sp.expert_bytes) + 5)
    if sp.H < 6 or sp.ram_peak + target + CACHE > ram:
        raise MemoryError("insufficient room for conversion and engine")
    requests = sum(len(s["ranges"]) for s in sp.shards) + sum(
        (f["size"] + (32 << 20) - 1) // (32 << 20) for f in fetch.DSPINE_FILES)
    log("plan", cpus=cpus, streams_each=streams, H_load=sp.H, H=h,
        weights=sp.network_weights_bytes, engram=sp.network_engram_bytes, packed=sp.disk_engram_packed,
        requests=requests, vram_limit=free, ram_stage=sp.ram_peak, disk_peak=sp.disk_peak,
        resident_gpu=sp.vram_dense-saved+h*sp.layers*sp.expert_bytes,
        resident_cold=(sp.experts-h)*sp.layers*sp.expert_bytes)
    return sp, h


def load_holder(args, fd, plan=plan):
    import torch
    from blood.colab import stage
    from blood.colab.hybrid import holder
    ram, disk = map(int, os.environ["HFJOB_ROOM"].split())     # from before the Engram child began to fill them
    sp, h = plan(torch.cuda.mem_get_info()[0], ram, disk, args.cpus, args.root)
    # Engram has its own process so it can verify while we repack and start
    # the drafter. Its budget has already been included above.
    from dataclasses import replace
    weights = replace(sp, engram_mode="skip", ram_peak=sp.ram_peak-sp.ram_engram_inflight)
    rows = holder._Cold(fd, sp.layers, sp.experts)
    layout = stage.load(weights, device="cuda", cold_alloc=rows, pack_threads=max(1, args.cpus//3))
    log("staged", **layout.stats)
    layout.engram_path = args.root / (sp.source["files"][sp.engram_part]["name"] + ".engram8")
    holder._convert(layout, "pair4", False)
    import numpy as np
    full = torch.from_numpy(np.ndarray((sp.layers, sp.experts, sp.expert_bytes), np.uint8, rows.buf))
    holder._resize(layout, full, h)
    torch.cuda.empty_cache()
    log("pair4", H=h, free_vram=torch.cuda.mem_get_info()[0])
    return layout


def pack_engram(root, cpus):
    from blood.colab import stage
    from blood.fleet import fetch
    fetch.CHUNK = CHUNK // 4
    job = stage._engram_job(stage.default_source(), root, min(16, max(1, 2*cpus//3)), 10*GB)
    result = stage._run_engram(job)
    with open(result["path"], "rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    log("engram_verified", **result)


def arguments(root, case, cpus):
    out = ["--holder", str(root/"holder"), "--drafter-holder", str(root/"draft"),
           "--json", str(root/f"{case}.json"), "--threads", str(max(1, cpus-2)),
           "--max-tokens", "512", "--draft", "auto"]
    if case == "needle":
        return out + ["--needle", "200000", "--ignore-eos", "--thinking", "max"]
    if case == "short":
        return out + ["--proof", "short"]
    path = root/f"{case}.txt"
    path.write_text(CASES[case])
    return out + ["--prompt", str(path)]


def keeps_loans():
    """Weights lent by a prefill survive its engine only as files in shared memory."""
    from blood.colab.hybrid import prefill
    return shutil.disk_usage(prefill.SHM).free >= 14 << 30


def engine(root, case, cpus, extra=None):
    from blood.colab.hybrid import generate, engram, prefill
    # This interpreter serves exactly one request. Without room for the loans
    # the job stops at the first engine failure, so small /dev/shm containers can lend via anonymous RAM.
    if os.environ.get("HFJOB_LOANS") == "anonymous":
        class LocalLoan(prefill.Loan):
            def open(self):
                pass  # Loan.room uses anonymous host pages with fd=None
        prefill.Loan = LocalLoan
        log("anonymous_loan")
    engram.Engram = functools.partial(engram.Engram, **ENGRAM)
    if extra is None:
        args = arguments(root, case, cpus)
        if case == "needle" and os.getenv("HFJOB_STATE"):
            if "--save-state" in Path(generate.__file__).read_text():
                args += ["--save-state", os.environ["HFJOB_STATE"]]
                log("state_target", path=os.environ["HFJOB_STATE"])
            else:
                log("state_unavailable", reason="start with generate.py supporting --save-state")
    else:
        args = [*extra, "--holder", str(root/"holder"), "--drafter-holder", str(root/"draft"),
                "--json", str(root/f"{case}.json")]
        if "--threads" not in extra:
            args += ["--threads", str(max(1, cpus-2))]
    generate.main(args)
    report = json.loads((root/f"{case}.json").read_text())
    log("result", case=case, **report)


def stop(p):
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def pushed():
    root = Path(os.environ["HFJOB_ROOT"])
    spec = json.loads(Path("job.json").read_text())
    args = spec["args"]
    for i, arg in enumerate(args[:-1]):
        if arg == "--load-state" and args[i+1] == "@needle":
            args[i+1] = os.environ["HFJOB_STATE"]
    engine(root, os.environ["HFJOB_NUMBER"], int(os.environ["HFJOB_CPUS"]), args)


def execute(root, folder, number, spec, cpus, deadline):
    prefix = f"[job {number}]"
    env = dict(os.environ, HFJOB_ROOT=str(root), HFJOB_NUMBER=number, HFJOB_CPUS=str(cpus),
               HFJOB_HOLDER=str(root/"holder"), HFJOB_DRAFTER=str(root/"draft"),
               HFJOB_REPORT=str(root/f"{number}.json"))
    if "module" in spec:
        command = ["-m", spec["module"], *spec.get("argv", [])]
    else:
        command = ["-c", f"from {MODULE} import pushed; pushed()"]
    timeout = float(spec.get("timeout", 600))
    if not (math.isfinite(timeout) and timeout > 0):        # json reads NaN, which no wait reaches
        raise ValueError("timeout must be a finite number above 0")
    timeout = min(timeout, deadline-time.monotonic())
    if timeout <= 0:
        raise ValueError("no time left")
    p = subprocess.Popen([sys.executable, "-u", *command], env=env, cwd=folder, start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def output():
        for line in p.stdout:
            print(prefix, line.rstrip(), flush=True)

    reader = threading.Thread(target=output, daemon=True)
    reader.start()
    try:
        try:
            code = p.wait(timeout)
        except subprocess.TimeoutExpired:
            print(prefix, "timeout", flush=True)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(3)
            code = 124
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        reader.join(3)
    report = Path(env["HFJOB_REPORT"])
    if report.exists():
        print(prefix, "report", " ".join(report.read_text().splitlines()), flush=True)
    print(prefix, "exit", code, flush=True)
    return code


def session(root, jobs, cpus, deadline, kept):
    seen = set()
    log("session", remaining=round(deadline-time.monotonic()), state=os.getenv("HFJOB_STATE"),
        holders="fixed for this session; holder changes require a new start")
    while time.monotonic() < deadline:
        try:
            files = sorted(jobs.iterdir())
        except OSError as e:
            log("mount_error", reason=str(e))
            files = []
        if jobs/"stop" in files:
            log("stop")
            return
        for path in files:
            number = path.name[:3]
            if not number.isdigit() or path.name != number+".tar.gz" or number in seen:
                continue
            folder = root/number
            try:
                folder.mkdir()
                with tarfile.open(path, "r:gz") as tar:
                    tar.extractall(folder, filter="data")
                spec = json.loads((folder/"job.json").read_text())
            except (OSError, tarfile.TarError, ValueError, EOFError) as e:
                log("invalid_kit", job=number, reason=str(e))
                shutil.rmtree(folder, ignore_errors=True)
                continue
            seen.add(number)
            if not isinstance(spec, dict) and spec != "stop":
                log("invalid_kit", job=number, reason="expected a job object")
                continue
            if spec == "stop" or spec.get("stop"):
                log("stop")
                return
            holder = Path("blood/colab/hybrid/holder.py")
            if (folder/holder).exists() and (folder/holder).read_bytes() != holder.read_bytes():
                log("holder_difference", job=number, reason="server stays fixed; server changes require a new session")
            if spec.get("requires_holder_change"):
                log("rejected", job=number, reason="holder changes require a new session")
                continue
            tok = Path("blood/serve/.tokenizer").absolute()
            try:
                if tok.exists() and (folder/"blood/serve").is_dir():
                    (folder/"blood/serve/.tokenizer").symlink_to(tok)
                code = execute(root, folder, number, spec, cpus, deadline)
            except (OSError, KeyError, TypeError, ValueError) as e:
                log("job_error", job=number, reason=str(e))
                code = 1
            if code and not kept:
                raise RuntimeError(f"{number} failed with anonymous loans; cannot safely reuse weights")
            break  # refresh the stop marker before starting another job
        else:
            time.sleep(min(2, max(0, deadline-time.monotonic())))


def preflight():
    """What the cases need besides the weights fails here, in seconds, not after the weights are loaded."""
    from blood.colab import mode_b_bench
    from blood.colab.hybrid import drafter, engram_cache, experts, fastmodel, generate, hotset, prefill, reference  # noqa: F401
    from blood.serve.download_tokenizer import download_all
    from blood.serve.encoding_bridge import DeepSeekCodec
    if not shutil.which("gcc"):
        raise RuntimeError("no C compiler")
    if not engram_cache.library():
        raise RuntimeError("the Engram reader does not compile")
    mode_b_bench.Cold(1)
    codec = DeepSeekCodec(download_all())
    with tempfile.TemporaryDirectory() as room:
        return {case: len(generate.read_prompt(generate.arguments(arguments(Path(room), case, 1)), codec)[0]) for case in CASES}


def within(p, seconds):
    """Its exit code. A case that hangs is killed, as it may not hear SIGTERM either: one once took 14 paid minutes."""
    try:
        return p.wait(seconds)
    except subprocess.TimeoutExpired:
        log("timeout", seconds=seconds)
        p.kill()
        return p.wait()


def forward(role, stream):
    for line in stream:         # an unread pipe would stop a holder that has more to say
        print(role, line, end="", flush=True)


def run(root, cpus, deadline):
    from blood.colab import stage
    start = time.monotonic()
    ram, disk = min(stage.available_ram(), 256*GB), shutil.disk_usage(root).free
    log("preflight", ram=ram, disk=disk, shm=shutil.disk_usage("/dev/shm").free, prompt_tokens=preflight())
    if disk < 220*GB or ram < 210*GB:
        raise MemoryError("need 220 GB free local disk and 210 GB available host RAM")
    os.environ["HFJOB_ROOM"] = f"{ram} {disk}"
    children = {}
    with contextlib.ExitStack() as stack:
        def launch(role, *args):
            p = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "--worker", role, "--root", str(root), *args],
                                 stdout=subprocess.PIPE if role in ("holder", "draft") else None, text=True)
            stack.callback(stop, p)
            children[role] = p
            return p

        def ready(role):
            p = children[role]
            for line in p.stdout:
                print(role, line, end="", flush=True)
                if line.strip() == "ready":
                    log("ready", role=role, elapsed=time.monotonic()-start)
                    threading.Thread(target=forward, args=(role, p.stdout), daemon=True).start()
                    return
                if children["engram"].poll() not in (None, 0):
                    raise RuntimeError("Engram failed")
            raise RuntimeError(f"{role} exited {p.wait()} before ready")

        launch("engram")
        launch("holder")
        ready("holder")
        launch("draft")
        ready("draft")
        if children["engram"].wait():
            raise RuntimeError("Engram verification failed")
        os.environ["HFJOB_ENGRAM"] = str(next(root.glob("*.engram8")))
        failed, kept = [], keeps_loans()
        os.environ["HFJOB_LOANS"] = "shared" if kept else "anonymous"
        if deadline and shutil.disk_usage("/dev/shm").free >= (15 if kept else 1) << 30:
            state = stack.enter_context(tempfile.TemporaryDirectory(dir="/dev/shm"))
            os.environ["HFJOB_STATE"] = str(Path(state)/"needle.pt")
        for case in CASES:      # a case that fails costs none of the others, if its lent weights come back
            log("start", case=case, elapsed=time.monotonic()-start)
            if within(launch("engine", "--case", case), 300):
                failed.append(case)
                if not kept:
                    raise RuntimeError(f"{case} failed and may have kept weights")
            log("failed" if case in failed else "finished", case=case, elapsed=time.monotonic()-start)
        if deadline:
            session(root, Path("/kit/jobs"), cpus, deadline, kept)
        if failed:
            raise RuntimeError(f"failed: {', '.join(failed)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--worker", choices=("holder", "draft", "engram", "engine"))
    p.add_argument("--session", type=int, metavar="MINUTES")
    p.add_argument("--root", type=Path)
    p.add_argument("--case", choices=CASES)
    a = p.parse_args()
    deadline = None
    if a.session is not None:
        if not a.run or a.session <= 0:
            p.error("--session requires --run and positive minutes")
        deadline = time.monotonic() + 60*a.session

        def expired(*_):
            log("deadline")
            raise SystemExit(0)

        signal.signal(signal.SIGALRM, expired)
        signal.alarm(60*a.session)
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", OMP_WAIT_POLICY="PASSIVE")
    if a.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cpus = pin()
    if a.preflight:
        return log("preflight", prompt_tokens=preflight())
    if a.worker == "engram":
        return pack_engram(a.root, cpus)
    if a.worker == "holder":
        from blood.colab.hybrid import holder
        signal.signal(signal.SIGTERM, holder._stop)
        return holder.serve(SimpleNamespace(command="serve", path=a.root/"holder", root=a.root,
                                            spares=6, cpus=cpus), loader=load_holder)
    if a.worker == "draft":
        from blood.colab.hybrid.drafter import hold
        return hold(a.root/"draft")
    if a.worker == "engine":
        return engine(a.root, a.case, cpus)
    with tempfile.TemporaryDirectory(prefix="proof-", dir=a.root) as path:
        root = Path(path).absolute()
        if a.dry_run:
            from blood.colab.hybrid.test_hfjob import dry_run
            return dry_run(root, cpus)
        run(root, cpus, deadline)


if __name__ == "__main__":
    main()
