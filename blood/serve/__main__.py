"""CLI entrypoint for blood.serve: keygen, download, serve."""

from __future__ import annotations

import argparse
import shlex
import socket
import sys
from pathlib import Path
from typing import List, Optional

from .auth import KeyFileError, generate_key_file
from .download_tokenizer import DEFAULT_OUT_DIR, download_all
from .server import DEFAULT_CONTEXT_WINDOW, DEFAULT_MODEL_ID, ServerConfig, run_server


def relay_command(binary: str, model: str, extra: List[str]) -> List[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    return [binary, "relay", model, "--layers", "0-40", "--listen", port,
            "--next", port, *extra, "--serve", "1"]


def hybrid_command(holder: str, extra: List[str]) -> List[str]:
    return [sys.executable, "-m", "blood.colab.hybrid.serve", "--holder", holder, *extra]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m blood.serve")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_keygen = sub.add_parser("keygen", help="Generate a new random Bearer key file (mode 0600, never printed)")
    p_keygen.add_argument("key_file", type=Path, help="Path outside git to write the key file")

    p_dl = sub.add_parser("download", help="Download and verify pinned DeepSeek-V4.1-Flash-1214 tokenizer files")
    p_dl.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_dl.add_argument("--force", action="store_true")

    p_serve = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP server")
    p_serve.add_argument("--key-file", type=Path, required=True, help="Path to mode-0600 Bearer key file")
    p_serve.add_argument("--engine-bin", type=str, default=None, help="Path to Blood `layer` binary")
    p_serve.add_argument("--model-path", type=str, default=None, help="Path to model directory/weights")
    p_serve.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        help="Extra argument passed to `layer relay MODEL ... --serve 1` (repeatable)",
    )
    p_serve.add_argument(
        "--engine-cmd",
        type=str,
        default=None,
        help="Override full engine command string (e.g. for fake_engine.py)",
    )
    p_serve.add_argument(
        "--hybrid-holder",
        type=str,
        default=None,
        metavar="DIR",
        help="Run the hybrid GPU engine (python -m blood.colab.hybrid.serve) on this holder directory",
    )
    p_serve.add_argument(
        "--hybrid-arg",
        action="append",
        default=[],
        help="Extra argument for the hybrid engine, as --hybrid-arg=--name --hybrid-arg=value (repeatable)",
    )
    p_serve.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_serve.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p_serve.add_argument("--context-window", type=int, default=DEFAULT_CONTEXT_WINDOW)
    p_serve.add_argument("--default-reasoning-effort", type=str, default="max")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--max-body-bytes", type=int, default=16 * 1024 * 1024)
    p_serve.add_argument("--max-concurrency", type=int, default=64)
    p_serve.add_argument("--max-queue-size", type=int, default=16)
    p_serve.add_argument("--header-timeout", type=float, default=15.0)
    p_serve.add_argument("--keepalive", type=float, default=10.0)
    p_serve.add_argument("--ready-timeout", type=float, default=600.0,
                         help="Seconds the engine may take to load (the hybrid engine takes 60 to 180)")
    p_serve.add_argument("--max-restarts", type=int, default=5)

    args = parser.parse_args(argv)

    if args.cmd == "keygen":
        try:
            generate_key_file(args.key_file)
        except KeyFileError as exc:
            parser.error(str(exc))
        print(f"Wrote API key to {args.key_file} (mode 0600)")
        return 0

    if args.cmd == "download":
        download_all(args.out, force=args.force)
        print(f"Verified pinned tokenizer files in {args.out}")
        return 0

    if args.cmd == "serve":
        if args.hybrid_arg and args.hybrid_holder is None:
            parser.error("--hybrid-arg needs --hybrid-holder")
        if args.hybrid_holder is not None:
            if args.engine_cmd or args.engine_bin or args.model_path or args.engine_arg:
                parser.error("--hybrid-holder cannot be combined with another engine")
            engine_cmd = hybrid_command(args.hybrid_holder, args.hybrid_arg)
        elif args.engine_cmd:
            engine_cmd = shlex.split(args.engine_cmd)
        else:
            if not args.engine_bin or not args.model_path:
                parser.error("One of --hybrid-holder, --engine-cmd, or both --engine-bin and --model-path is required")
            engine_cmd = relay_command(args.engine_bin, args.model_path, args.engine_arg)

        cfg = ServerConfig(
            engine_command=engine_cmd,
            key_file=args.key_file,
            tokenizer_dir=args.tokenizer_dir,
            model_id=args.model_id,
            context_window=args.context_window,
            default_reasoning_effort=args.default_reasoning_effort,
            host=args.host,
            port=args.port,
            max_body_bytes=args.max_body_bytes,
            max_concurrency=args.max_concurrency,
            max_queue_size=args.max_queue_size,
            header_timeout_s=args.header_timeout,
            keepalive_s=args.keepalive,
            ready_timeout_s=args.ready_timeout,
            max_restarts=args.max_restarts,
        )
        try:
            run_server(cfg)
        except KeyFileError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
