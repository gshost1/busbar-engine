"""Print a --wide CPU list for Linux, respecting the current affinity mask."""
import argparse
from collections import defaultdict
from pathlib import Path
import os


def spread(groups, count):
    """Select one physical core per L3 per round, skipping exhausted groups."""
    available = sum(map(len, groups))
    if not 1 <= count <= available:
        raise ValueError(f"requested {count} cores, available 1..{available}")
    selected = [[] for _ in groups]
    for index in range(max(map(len, groups))):
        for group, result in zip(groups, selected):
            if index < len(group):
                result.append(group[index])
                count -= 1
                if count == 0:
                    return [g for g in selected if g]


def layout(allowed, root=Path("/sys/devices/system/cpu"), count=None):
    groups = defaultdict(list)
    cores = set()
    for cpu in sorted(allowed):
        path = root / f"cpu{cpu}"
        siblings = (path / "topology/thread_siblings_list").read_text().strip()
        if siblings in cores:
            continue
        cores.add(siblings)
        caches = [p for p in (path / "cache").glob("index*")
                  if (p / "level").read_text().strip() == "3"]
        if len(caches) != 1:
            raise RuntimeError(f"expected one L3 for CPU {cpu}, found {len(caches)}")
        socket = int((path / "topology/physical_package_id").read_text())
        shared = (caches[0] / "shared_cpu_list").read_text().strip()
        groups[socket, shared].append(cpu)
    ordered = [group for _, group in sorted(groups.items())]
    if count is not None:
        ordered = spread(ordered, count)
    return "/".join(",".join(map(str, group)) for group in ordered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, help="physical cores across L3 groups, matching BLOOD_THREADS")
    args = parser.parse_args()
    try:
        print(layout(os.sched_getaffinity(0), count=args.cores))
    except ValueError as error:
        parser.error(str(error))
