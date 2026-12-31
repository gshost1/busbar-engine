"""Quick Mode-B admission probe. All GB and MB are decimal."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
GB = 10**9
SECONDS = 15    # the budget the deadlines below are written for; --seconds scales them all
FLAGS = "avx512f avx512bw avx512vl avx512_vnni avx512vbmi avx512_bf16".split()


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def cgroups(controller, root):
    """(is it v2, directory) of the groups of this process that can limit it, up to the top one."""
    # The top groups as well: a sandbox may show them and not say which one it is in.
    for line in [*read(root / "proc/self/cgroup").splitlines(), "0::/", f"0:{controller}:/"]:
        _, controllers, path = line.split(":", 2)
        if controllers and controller not in controllers.split(","):
            continue
        top = root / "sys/fs/cgroup" / (controller if controllers else "")
        own = Path(path.lstrip("/"))
        for group in (own, *own.parents):
            yield not controllers, top / group


def available_ram(root=Path("/")):
    """MemAvailable, or less if a memory cgroup leaves less. Like the kernel's number it counts page cache as free."""
    found = re.search(r"^MemAvailable:\s+(\d+) kB", read(root / "proc/meminfo"), re.M)
    available = int(found[1])*1024 if found else 0
    for v2, group in cgroups("memory", root):
        limit, usage, prefix = ("memory.max", "memory.current", "") if v2 else (
            "memory.limit_in_bytes", "memory.usage_in_bytes", "total_")
        limit = read(group / limit)
        if limit.isdigit():
            cache = re.findall(rf"^{prefix}(?:in)?active_file (\d+)", read(group / "memory.stat"), re.M)
            available = min(available, max(0, int(limit) - int(read(group / usage) or 0) + sum(map(int, cache))))
    return available


def host(root=Path("/"), affinity=None, disk="."):
    proc = root / "proc"
    cg = root / "sys/fs/cgroup"
    if affinity is None:
        affinity = os.sched_getaffinity(0)
    cpus = []
    for block in read(proc / "cpuinfo").split("\n\n"):
        cpu = dict(tuple(s.strip() for s in line.split(":", 1))
                   for line in block.splitlines() if ":" in line)
        if int(cpu.get("processor", -1)) in affinity:
            cpus.append(cpu)
    cores = {(c.get("physical id"), c.get("core id", c["processor"])) for c in cpus}
    flags = set.intersection(*(set(c.get("flags", "").split()) for c in cpus)) if cpus else set()
    quota = read(cg / "cpu.max").split() or [
        read(cg / "cpu/cpu.cfs_quota_us"), read(cg / "cpu/cpu.cfs_period_us")]
    limit = read(cg / "memory.max") or read(cg / "memory/memory.limit_in_bytes")
    limit = int(limit) if limit.isdigit() and int(limit) < 2**60 else None
    mem = {k.rstrip(":"): int(v)*1024 for k, v, *_ in
           map(str.split, read(proc / "meminfo").splitlines())}
    return dict(cpu=cpus[0].get("model name") if cpus else None,
                cores=len(cores) or len(affinity), threads=len(affinity),
                quota_cpus=int(quota[0])/int(quota[1]) if quota[0].isdigit() else None,
                flags={f: f in flags for f in FLAGS},
                numa=read(root / "sys/devices/system/node/online") or None,
                ram_total=mem.get("MemTotal"), ram_available=mem.get("MemAvailable"),
                cgroup_limit=limit, usable_ram=available_ram(root),
                disk_free=shutil.disk_usage(disk).free,
                shm_free=shutil.disk_usage("/dev/shm").free if Path("/dev/shm").exists() else None,
                memlock_bytes=resource.getrlimit(resource.RLIMIT_MEMLOCK))


def run(args, deadline, **kwargs):
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True, **kwargs) as child:
        try:
            out, err = child.communicate(timeout=max(0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.communicate()
            raise TimeoutError(f"{args[0]} timed out")
        if child.returncode == -signal.SIGALRM:
            raise TimeoutError("CUDA measurement timed out")
        if child.returncode:
            raise RuntimeError(err[-500:] or out[-500:] or f"{args[0]} exited {child.returncode}")
        return out


def gpu(deadline):
    fields = ("name,memory.total,memory.free,driver_version,pcie.link.gen.current,"
              "pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max")
    values = run(["nvidia-smi", "-i", "0", "--query-gpu="+fields,
                  "--format=csv,noheader,nounits"], deadline).strip().split(",")
    if len(values) != 8:
        raise RuntimeError(values[0])
    name, total, free, driver, *links = map(str.strip, values)
    return dict(name=name, total=int(total)*2**20, free=int(free)*2**20, driver=driver,
                **dict(zip(("gen", "max_gen", "width", "max_width"),
                           (int(v) if v.isdigit() else None for v in links))))


def stream(machine, deadline, scale=1):
    size = min(2*GB, machine["usable_ram"]//2//64*64)
    if size < 64*2**20:
        raise MemoryError("insufficient available RAM for streaming probe")
    quota = machine["quota_cpus"]
    allowed = min(machine["threads"], math.ceil(quota or machine["threads"]))
    counts = sorted({machine["cores"], machine["threads"], allowed})
    with tempfile.TemporaryDirectory() as tmp:
        binary = str(Path(tmp) / "read")
        run([os.getenv("CC", "gcc"), "-O3", "-march=native", "-fopenmp",
             str(HERE / "membw.c"), "-o", binary], min(deadline, time.monotonic()+4*scale))
        out = run([binary, str(size), *map(str, counts)], deadline,
                  env=dict(os.environ, OMP_WAIT_POLICY="PASSIVE", OMP_PROC_BIND="spread",
                           OMP_PLACES="threads"))
    rows = [json.loads(line) for line in out.splitlines()]
    for row in rows:
        row.update(best_GBs=max(row["passes_GBs"]), median_GBs=statistics.median(row["passes_GBs"]))
    # Under CFS throttling short bursts across all CPUs can greatly inflate
    # the median. Retain both sweeps, but project from quota-sized runs.
    return dict(bytes=size, sweep=rows,
                selected_GBs=max(r["median_GBs"] for r in rows if r["threads"] <= allowed))


def attempt(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def cuda_worker(directory, part, scale=1):
    import fcntl
    import torch
    cuda = torch.cuda
    small = 4*5120*4
    big = 64*2**20

    def save(name, value):
        path = directory / name
        path.with_suffix(".tmp").write_text(json.dumps(value))
        path.with_suffix(".tmp").replace(path)

    def buffer(size, device):
        return torch.zeros(size, dtype=torch.uint8, device=device, pin_memory=device == "cpu")

    def roundtrip():
        host_x = buffer(small, "cpu")
        dev_x = buffer(small, "cuda")
        event = cuda.Event()
        samples = []
        for layer in range(48):
            if layer == 8:
                start = time.perf_counter_ns()
            before = time.perf_counter_ns()
            host_x.copy_(dev_x, non_blocking=True)
            event.record()
            event.synchronize()  # CPU can consume the result before it sends it back.
            dev_x.copy_(host_x, non_blocking=True)
            event.record()
            event.synchronize()
            if layer >= 8:
                samples.append((time.perf_counter_ns()-before)/1000)
        return dict(bytes=small, total_40_ms=(time.perf_counter_ns()-start)/1e6,
                    p50_us=statistics.median(samples), p99_us=max(samples), layers_us=samples)

    def transfers(size):
        up, down = cuda.Stream(), cuda.Stream()
        src, dst = buffer(size, "cpu"), buffer(size, "cpu")
        a, b = buffer(size, "cuda"), buffer(size, "cuda")
        cuda.synchronize()

        def batch(direction, n):
            start = time.perf_counter()
            for _ in range(n):
                if direction != "D2H":
                    with cuda.stream(up):
                        a.copy_(src, non_blocking=True)
                if direction != "H2D":
                    with cuda.stream(down):
                        dst.copy_(b, non_blocking=True)
            cuda.synchronize()
            return n*size*(2 if direction == "duplex" else 1)/(time.perf_counter()-start)/GB

        rates = {}
        for direction in ("H2D", "D2H", "duplex"):
            batch(direction, 4)
            rates[direction+"_GBs"] = batch(direction, 32 if size == big else 512)
        if size == big:
            with ThreadPoolExecutor(1) as pool:
                end = time.monotonic()+scale
                link = pool.submit(attempt, gpu, end)
                while not link.done() and time.monotonic() < end:
                    batch("duplex", 4)
                save("loaded", link.result())
        return dict(bytes=size, **rates)

    # Import concurrently, serialize actual measurements. A stuck driver
    # call kills only this child and releases the lock for the next probe.
    with (directory/"device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        signal.alarm(math.ceil((4 if part == "big" else 3)*scale))
        if part == "sync":
            save(part, attempt(roundtrip))
        else:
            save(part, attempt(transfers, small if part == "small" else big))
        signal.alarm(0)


def cuda_parts(deadline, scale=1):
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(3) as pool:
        cmd = [sys.executable, str(HERE/"canary.py"), "--cuda-worker", tmp]
        jobs = {k: pool.submit(attempt, run, cmd+[k, str(scale)], deadline)
                for k in ("sync", "small", "big")}
        jobs["loaded"] = jobs["big"]
        results = {}
        for key, job in jobs.items():
            status = job.result()
            data = read(Path(tmp)/key)
            if data:
                results[key] = json.loads(data)
            elif isinstance(status, dict):
                results[key] = status
            else:
                results[key] = {"error": "missing measurement"}
        return results


def host_part(deadline):
    return json.loads(run([sys.executable, str(HERE/"canary.py"), "--host-worker"], deadline))


def probe(seconds=SECONDS):
    """Deadlines, not durations: a part that is done earlier ends earlier."""
    start, scale = time.monotonic(), seconds/SECONDS
    with ThreadPoolExecutor(3) as pool:
        card = pool.submit(attempt, gpu, start+2*scale)
        machine = attempt(host_part, start+2*scale)
        memory = pool.submit(attempt, stream, machine, start+10*scale, scale)
        report = dict(host=machine, gpu=card.result())
        if "error" not in report["gpu"]:
            report.update(attempt(cuda_parts, start+13.5*scale, scale))
        report["stream"] = memory.result()
    report.update(seconds=seconds, elapsed_s=time.monotonic()-start)
    return report


# From our CPU engine's measurements. Charge *all* non-attention
# K=1 time to the six routed experts. This includes shared weights,
# barriers etc., so it is a conservative proxy, not an isolated timer.
EFF = (40*6*14.38)/(231*(49-16.8))
HELD = [(0, 0), (64, .564), (96, .675), (110, .715), (128, .758),
        (142, .789), (384, 1)]


def coverage(h):
    rank = json.loads((HERE/"expert_rank.json").read_text())
    hits = sum(sum(counts[i] for i in order[:h])
               for counts, order in zip(rank["counts"], rank["order"]))
    training = hits/(rank["tokens"]*40*6)
    for (x, a), (y, b) in zip(HELD, HELD[1:]):
        if h <= y:
            return a+(h-x)*(b-a)/(y-x), training


def estimate(hot, cold_GBs, gpu_ms, sync_ms, expert_MB=14.38):
    # Independent routed slots are a proxy. The capture has no joint histogram.
    probabilities = [math.comb(6, k)*(1-hot)**k*hot**(6-k) for k in range(7)]
    cold = [k*expert_MB/cold_GBs for k in range(7)]
    overlap = sum(p*max(gpu_ms, t) for p, t in zip(probabilities, cold))
    return dict(hot=hot, cold_GBs=cold_GBs, gpu_ms_layer=gpu_ms, sync_ms_layer=sync_ms,
                cold_probabilities=probabilities, cpu_ms_layer=sum(p*t for p,t in zip(probabilities, cold)),
                overlap_ms_layer=overlap, tok_s=1000/(40*(overlap+sync_ms)))


def timed_out(report):
    """The parts that ran into a deadline. Nothing was measured there."""
    return [part for part in ("host", "gpu", "stream", "sync", "small", "big", "loaded")
            if str(report.get(part, {}).get("error", "")).startswith("TimeoutError")]


def stage_plan(report, dense=None, kv=None):
    """stage.plan for the probed machine: the one source for H, cold RAM and what fits. dense: GB of a dense
    half other than the pinned one, a what-if that stage cannot load."""
    try:
        from blood.colab import stage
    except ModuleNotFoundError as exc:
        if exc.name != "blood":
            raise
        sys.path.insert(0, str(HERE.parents[1]))    # run by path
        from blood.colab import stage
    limits = dict(vram_bytes=report["gpu"]["free"], ram_bytes=report["host"]["usable_ram"],
                  disk_bytes=report["host"]["disk_free"], kv_reserve_bytes=stage.DEFAULT_KV_RESERVE if kv is None else round(kv*GB), engram_mode="after", strict=False)
    plan = stage.plan(**limits)
    if dense is not None:
        limits["vram_bytes"] = max(0, limits["vram_bytes"]+plan.vram_dense-round(dense*GB))
        plan = stage.plan(**limits)
    return plan


def measured_ms(bench, h, card):
    """Fail closed on stale, incomplete, CPU, tiny or inconsistent benchmark files."""
    if bench.get("cuda_measured") is not True:
        raise ValueError("cuda_measured must be true (not measured on a GPU)")
    if not bench.get("device") or (card.get("name") and bench["device"] != card["name"]):
        raise ValueError("missing or mismatched GPU device")
    for key, value in dict(n=5120, ff=2304, layers=40, expert_bytes=14376960).items():
        if bench.get(key) != value:
            raise ValueError(f"missing or mismatched {key}, expected {value}")
    target = dict(H=h, K=1, cover="heldout")
    if bench.get("contract_row") != target or bench.get("H", h) != h:
        raise ValueError(f"expected contract_row {target}")
    parity = bench.get("parity")
    if not parity or not all(v.get("ok") is True and v.get("torch_ordered_bits_equal") is True
                             and v.get("kernel_bits_equal", True) is True for v in parity.values()):
        raise ValueError("missing or failed expert parity")
    checks = bench.get("step_parity", [])
    if not any(c.get("H") == h for c in checks):
        raise ValueError("missing step parity at planned H")
    for check in checks:
        digests = check.get("digests", {})
        if (check.get("ok") is not True or set(digests) != {"all_hot", "mixed", "planned"}
                or not digests["planned"] or len(set(digests.values())) != 1):
            raise ValueError("failed step parity")
    if bench.get("label") not in ("synthetic", "real weights, sampled routing"):
        raise ValueError("missing or unknown benchmark label")
    if bench["label"] == "synthetic" and "same_bits_for_every_H" not in bench:
        raise ValueError("missing cross-H parity")
    if bench.get("same_bits_for_every_H", True) is not True:
        raise ValueError("failed cross-H parity")
    rows = [r for r in bench.get("results", []) if all(r.get(k) == v for k, v in target.items())]
    if len(rows) != 1:
        raise ValueError("missing or duplicate planned heldout K=1 row")
    row = rows[0]
    if type(bench.get("provisional")) is not bool or row.get("provisional") is not bench["provisional"]:
        raise ValueError("missing or inconsistent provisional status")
    if bench["provisional"] and bench["label"] != "synthetic":
        raise ValueError("only synthetic pools can be provisional")
    if bench["label"] == "synthetic":
        real_bytes = (384-h)*40*14376960
        if row.get("real_cold_bytes") != real_bytes or bench.get("distinct_experts", 0)*14376960 != bench.get("distinct_bytes"):
            raise ValueError("missing or inconsistent synthetic pool size")
        if bench["provisional"]:
            if not row.get("pool_bytes") or row["pool_bytes"] != bench["distinct_bytes"]:
                raise ValueError("missing or inconsistent pool_bytes")
        elif bench["distinct_experts"] != 40*384 or row.get("pool_bytes") is not None:
            raise ValueError("synthetic pool must be provisional")
    if row.get("hot_kernel") not in ("kernel", "torch"):
        raise ValueError("missing or invalid hot kernel")
    if row.get("hot_kernel") == "kernel" and not all(v.get("kernel_bits_equal") is True for v in parity.values()):
        raise ValueError("missing kernel parity")
    blocks = row.get("untraced_blocks_ms", [])
    if len(blocks) != 3 or not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in blocks):
        raise ValueError("need three positive finite untraced CUDA blocks")
    median = statistics.median(blocks)
    if median != row.get("step_ms") or median != bench.get("measured_step_ms"):
        raise ValueError("measured step disagrees with untraced median")
    return median


def omitted_work(card):
    """Per token at 210k. Bandwidth fractions and fixed times are assumptions."""
    name = card.get("name", "").upper()
    # A generic H100 name does not identify the form factor. Use PCIe in that case.
    bandwidth = (3350 if "SXM" in name and "PCIE" not in name else 2000) if "H100" in name else 1597
    rows = [
        ("output head", 129280*5120*2, .65, 0, "pinned output.weight BF16"),
        ("compressed attention", 40*512*512*2, .25, 0, "assume 512 selected per layer"),
        ("indexer", 40*210000*128*2 + 87_031_808, .4, 0,
         "engine/layer/layer.blood Shared.comp + pinned indexer weights, assume full scan per layer"),
        ("compressor", 36_708_352, .4, 0, "pinned attn_compressor weights, assume read each token"),
        ("Engram reads", 629_309_440, .5, .5, "pinned engram_kv and gate, assume 0.5 ms cached lookup"),
        ("RoPE and sinks", 0, 1, .2, "assumption"),
        ("Sinkhorn", 0, 1, .4, "assumption"),
        ("sampling", 0, 1, .1, "assumption"),
    ]
    return bandwidth, [dict(work=work, bytes=size, assumed_fraction=fraction, assumed_fixed_ms=fixed,
                            source=source, ms=size/(bandwidth*1e6*fraction)+fixed)
                       for work, size, fraction, fixed, source in rows]


def probe_times(hot, cold, gpu, sync, size, omitted):
    # Engine.dense: BF16 products from dense_shapes, F32 norms, two window passes.
    before = 2*(2*24*4*5120 + 1280*5120 + 512*5120 + 64*512*1280
                + 8*1024*4096 + 5120*8192 + 384*5120 + 2*128*512) + 4*(2*5120 + 1280 + 512)
    after = 3*5120*2304*2 + 6*hot*size*1e6
    serial = gpu*before/(before+after)
    row = estimate(hot, cold, gpu-serial, sync, size)
    ms = 40*(serial + sync + row["overlap_ms_layer"]) + omitted
    return dict(row, pre_router_bytes=before, post_router_bytes=after, pre_router_ms_layer=serial,
                token_ms=ms, tok_s=1000/ms)


def project(report, bar=20.56, gpu_ms=.40, dense=None, kv=None, bench=None, omitted_ms=None):
    measured = bench is not None
    bench = {k: v for k, v in (bench or {}).items() if v is not None}
    timing = {k: bench[k] for k in ("cold_GBs", "gpu_ms_layer", "sync_ms_layer") if k in bench}
    about = {k: bench[k] for k in ("label", "device", "cuda_measured", "contract_row", "modelled_to_measured") if k in bench}
    inputs = dict(layers=40, routed=6, experts_per_layer=384,
                  packed_bits=3.25, packed_GB=220.8, native_bits=4.25, native_GB=288.8, bar_tok_s=bar,
                  calibration="CPU engine, conservative 240*14.38/(231*(49-16.8))",
                  efficiency=EFF, gpu_ms_layer=gpu_ms, bench=dict(timing, **about),
                  held_out=HELD, distribution="binomial(6, 1-hot)")
    result = dict(basis="measured" if measured else "probe", inputs=inputs, verdict="NO-GO", reasons=[], warnings=[])
    reasons, warnings = result["reasons"], result["warnings"]
    machine, card, late = report["host"], report["gpu"], timed_out(report)
    if not all(math.isfinite(x) and x >= 0 for x in (dense or 0, kv or 0)):
        raise ValueError("invalid VRAM reserve")
    if late:
        # Never a verdict on the hardware: a slow first `import torch` looks the same as a slow card.
        late = (f"timed out, not measured: {', '.join(late)}. This says nothing about the hardware. "
                f"Run again with --seconds {math.ceil(4*report.get('seconds', SECONDS))}")
        warnings.append(late)
    if "error" in machine:
        return dict(result, verdict="ERROR", reasons=[late or "host probe failed"])
    if "error" in card:
        inputs.update(disk_free_GB=machine["disk_free"]/GB, usable_ram_GB=machine["usable_ram"]/GB)
        reasons.append(late or "GPU unavailable")
        if not any(reason in card["error"] for reason in
                   ("FileNotFoundError", "No devices were found", "No devices found")):
            result["verdict"] = "ERROR"
        return result
    bandwidth, table = omitted_work(card)
    inputs.update(card_GBs=bandwidth, omitted_work=table, omitted_override=omitted_ms is not None)
    if omitted_ms is None:
        omitted_ms = sum(row["ms"] for row in table)
    if not math.isfinite(omitted_ms) or omitted_ms < 0:
        raise ValueError("invalid omitted_ms")
    result["omitted_ms"] = omitted_ms
    plan = stage_plan(report, dense, kv)
    h = plan.H
    reserves = dict(dense=plan.vram_dense/GB if dense is None else dense, kv=plan.kv_reserve/GB, bind=plan.vram_bind/GB,
                    dspine2=plan.dspine2_reserve/GB, workspace=plan.vram_workspace/GB)
    inputs.update(context_positions=plan.context_positions, hot_per_layer=h, expert_MB=plan.expert_bytes/1e6, reserve_GB=reserves,
                  hot_budget_GB=card["free"]/GB-sum(reserves.values()), cold_ram_GB=plan.ram_cold_experts/GB,
                  ram_peak_GB=plan.ram_peak/GB, ram_workspace_GB=plan.ram_workspace/GB,
                  engram_GB=plan.disk_engram_packed/GB, disk_reserve_GB=plan.disk_reserve/GB,
                  shortfall_GB={k: v/GB for k, v in plan.shortfalls.items()})
    if "disk" in plan.shortfalls:
        reasons.append("disk for packed Engram")
    if "vram" in plan.shortfalls or not h:
        reasons.append("VRAM after reserves")
    if "ram" in plan.shortfalls:
        reasons.append("RAM for cold experts")
    hot, train = coverage(h)
    inputs.update(expected_hot=hot, in_sample=train)
    stream = max((s["median_GBs"] for s in report["stream"].get("sweep", [])), default=0)
    stream = report["stream"].get("selected_GBs", stream)
    cold = timing.get("cold_GBs", stream*EFF)
    sync = timing.get("sync_ms_layer", report.get("sync", {}).get("total_40_ms", 0)/40)
    gpu_ms = timing.get("gpu_ms_layer", gpu_ms)
    inputs.update(stream_GBs=stream, effective_cold_GBs=cold, effective_gpu_ms_layer=gpu_ms,
                  sync_ms_layer=sync)
    if measured:
        try:
            ms = measured_ms(bench, h, card)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return dict(result, verdict="ERROR", reasons=reasons+[str(exc)])
        if bench["provisional"]:
            inputs.update(pool_bytes=bench["distinct_bytes"], real_cold_bytes=plan.ram_cold_experts)
        result.update(measured_step_ms=ms, provisional=bench["provisional"],
                      expected=dict(token_ms=ms+omitted_ms, tok_s=1000/(ms+omitted_ms)), informational_model_ms=bench.get("modelled_step_ms"))
        if not math.isfinite(bar) or bar <= 0:
            raise ValueError("invalid throughput bar")
        if result["expected"]["tok_s"] <= bar:
            reasons.append("measured step plus omitted work meets or exceeds token budget")
        return dict(result, verdict="NO-GO" if reasons else "GO")
    if not all(math.isfinite(x) and x > 0 for x in (cold, sync, gpu_ms, bar)):
        return dict(result, verdict="ERROR", reasons=reasons+[late or "missing or invalid timing inputs"])
    size = inputs["expert_MB"]
    result["pessimistic"] = probe_times(max(0, hot-.05), cold*.75, gpu_ms*1.5, sync*1.5, size, omitted_ms)
    e = result["expected"] = probe_times(hot, cold, gpu_ms, sync, size, omitted_ms)
    result["optimistic"] = probe_times(max(train, hot), cold*1.25, gpu_ms*.75, sync*.75, size, omitted_ms)
    if e["tok_s"] <= bar:
        reasons.append("probe including serial pre-router and omitted work meets or exceeds token budget")
    if not reasons:
        result["verdict"] = "GO"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--bar", type=float, default=20.56)
    parser.add_argument("--seconds", type=float, default=SECONDS,
                        help="budget of the probe; more helps when the first import of torch is slow")
    parser.add_argument("--gpu-ms-layer", type=float, default=.40,
                        help="assumed dense, attention and hot experts together, ms per layer")
    parser.add_argument("--dense-gb", type=float, help="the pinned tensors by default; 5.5 asks what 4-bit would give")
    parser.add_argument("--kv-gb", type=float)
    parser.add_argument("--omitted-ms", type=float, help="override omitted work in ms per token")
    parser.add_argument("--bench", type=Path, help="mode_b_bench JSON with heldout CUDA measurements at planned H")
    parser.add_argument("--report", type=Path, help="JSON of an earlier run: project again without probing")
    args = parser.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be positive")
    report = json.loads(args.report.read_text()) if args.report else probe(args.seconds)
    try:
        bench = json.loads(args.bench.read_text()) if args.bench else None
        if args.bench and not isinstance(bench, dict):
            raise ValueError("unrecognized bench schema")
        decision = project(report, args.bar, args.gpu_ms_layer, args.dense_gb, args.kv_gb, bench, args.omitted_ms)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as exc:
        decision = dict(verdict="ERROR", reasons=[str(exc)], warnings=[])
    report["projection"] = decision
    data = json.dumps(report, indent=2)
    label = decision["verdict"]
    if label == "GO" and decision["basis"] == "probe":
        label = "GO (probe only)"
    if decision.get("provisional"):
        label += " (provisional)"
    print(label, ", ".join(decision["reasons"]), flush=True)
    if "omitted_ms" in decision:
        print(f"omitted_ms={decision['omitted_ms']:.3f} per token")
    for warning in decision["warnings"]:
        print("WARNING:", warning)
    if "expected" in decision:
        print("tok/s", *(f"{key}={decision[key]['tok_s']:.2f}"
                          for key in ("pessimistic", "expected", "optimistic") if key in decision))
    print(data)
    if args.json:
        args.json.write_text(data+"\n")
    return {"GO": 0, "NO-GO": 2, "ERROR": 1}[decision["verdict"]]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--host-worker"]:
        print(json.dumps(host()))
    elif sys.argv[1:2] == ["--cuda-worker"]:
        cuda_worker(Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]))
    else:
        sys.exit(main())
