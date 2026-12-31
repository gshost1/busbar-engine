#!/usr/bin/env python3
"""Download and verify pinned DeepSeek-V4.1-Flash-1214 tokenizer and encoding files."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict

HF_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HF_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"

# Remote path -> (local filename, expected SHA-256)
PINNED_FILES: Dict[str, tuple[str, str]] = {
    "tokenizer.json": (
        "tokenizer.json",
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    ),
    "tokenizer_config.json": (
        "tokenizer_config.json",
        "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    ),
    "chat_template.jinja": (
        "chat_template.jinja",
        "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910",
    ),
    "encoding/encoding.py": (
        "encoding.py",
        "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f",
    ),
}

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / ".tokenizer"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_dir(out_dir: Path) -> bool:
    """Return True if all pinned files exist in out_dir with matching SHA-256."""
    for _, (local_name, expected_sha) in PINNED_FILES.items():
        p = out_dir / local_name
        if not p.is_file():
            return False
        if sha256_file(p) != expected_sha:
            return False
    return True


def download_all(out_dir: Path = DEFAULT_OUT_DIR, force: bool = False) -> Path:
    """Download all pinned files from Hugging Face and verify their SHA-256 digests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"

    for remote_path, (local_name, expected_sha) in PINNED_FILES.items():
        dest = out_dir / local_name
        if not force and dest.is_file():
            actual = sha256_file(dest)
            if actual == expected_sha:
                continue
            print(
                f"Checksum mismatch for existing {dest} (got {actual}, expected {expected_sha}); re-downloading.",
                file=sys.stderr,
            )

        url = f"{base_url}/{remote_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "blood-serve/1.0"})
        fd, tmp_name = tempfile.mkstemp(prefix=f".{local_name}.", dir=str(out_dir))
        tmp_path = Path(tmp_name)
        try:
            h = hashlib.sha256()
            with os.fdopen(fd, "wb") as out_f:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        out_f.write(chunk)
            actual = h.hexdigest()
            if actual != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {url}: got {actual}, expected {expected_sha}"
                )
            os.replace(tmp_path, dest)
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Download pinned {HF_REPO}@{HF_REVISION} tokenizer and encoding files."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist with valid checksums.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing files without downloading.",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        if verify_dir(args.out):
            print(f"OK: all pinned files verified in {args.out}")
            return 0
        print(f"FAIL: missing or invalid pinned files in {args.out}", file=sys.stderr)
        return 1

    download_all(args.out, force=args.force)
    print(f"Verified {len(PINNED_FILES)} pinned files in {args.out} ({HF_REPO}@{HF_REVISION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
