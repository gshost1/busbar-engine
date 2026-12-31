"""Loads the weights once and keeps them, so that engines can start and stop in seconds.

python -m blood.colab.stage engram --engram-dir DIR              # first, once: the packed Engram on NVMe
python -m blood.colab.hybrid.hold --path HOLDER --engram-dir DIR  # then this. It prints "ready" and stays

The weights are streamed from the Hub, checked, repacked and never written to disk. 143 hot experts a layer is what
an RTX PRO 6000 (96 GB) has room for beside a chat of 210,000 tokens. holder.py is what engines attach to.
"""
import argparse
import os
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace

from blood.colab import stage
from blood.colab.hybrid import hfjob, holder

HOT = 143
SAVED = 21      # hot experts a layer that fit once the dense matrices went from BF16 to 4 bits: 122 -> 143


def plan(free, ram, disk, cpus, root, h=None):
    """Like hfjob.plan, with the Engram on the disk already."""
    stage.fleet_fetch.CHUNK = hfjob.CHUNK // 4
    sp = stage.plan(vram_bytes=free, ram_bytes=ram, disk_bytes=disk, dspine2_reserve_bytes=7_600_000_000,
                    vram_workspace_bytes=5*hfjob.GB, workers=16, max_inflight=16, chunk_bytes=hfjob.CHUNK,
                    engram_mode="skip", engram_dir=root)
    h = h or min(HOT, sp.H + SAVED)
    hfjob.log("plan", cpus=cpus, H_load=sp.H, H=h, weights=sp.network_weights_bytes, ram_stage=sp.ram_peak)
    return sp, h


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", type=Path, required=True, help="directory for the socket that engines attach to")
    p.add_argument("--engram-dir", type=Path, required=True, help="where `stage engram` put the packed file")
    p.add_argument("--H", type=int, help=f"hot experts a layer, by default as many as fit, at most {HOT}")
    a = p.parse_args(argv)
    src = stage.default_source()
    name = src["files"][stage._inspect_source(src)["engram_tensor"]["part"]]["name"] + ".engram8"
    if not (a.engram_dir/name).is_file():
        p.error(f"no {name} in {a.engram_dir}: run `python -m blood.colab.stage engram --engram-dir {a.engram_dir}` first")
    os.umask(0o077)
    root = a.engram_dir.absolute()
    os.environ["HFJOB_ROOM"] = f"{int(stage.available_ram())} {shutil.disk_usage(root).free}"
    signal.signal(signal.SIGTERM, holder._stop)
    holder.serve(SimpleNamespace(command="serve", path=a.path, root=root, spares=6, cpus=max(1, os.cpu_count()//2)),
                 loader=lambda args, fd: hfjob.load_holder(args, fd, lambda *room: plan(*room, h=a.H)))


if __name__ == "__main__":
    main()
