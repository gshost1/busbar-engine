#!/usr/bin/env bash
set -euo pipefail

# Start the Blood DeepSeek-V4.1-Flash-1214 OpenAI-compatible HTTP server on a VM.
# Usage:
#   blood/serve/run.sh <engine_bin> <model_path> <key_file> [extra engine args...]
# Environment overrides:
#   HOST=127.0.0.1 PORT=8000 PYTHON=python3 TOKENIZER_DIR=... CONTEXT_WINDOW=409600

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <engine_bin> <model_path> <key_file> [extra engine args...]" >&2
    exit 2
fi

ENGINE_BIN="$1"
MODEL_PATH="$2"
KEY_FILE="$3"
shift 3
# A bare '-' means stdin to GNU stat. Keep option-like names literal for the CLI too.
case "$KEY_FILE" in -*) KEY_FILE="./$KEY_FILE" ;; esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$SCRIPT_DIR/.tokenizer}"
CONTEXT_WINDOW="${CONTEXT_WINDOW:-409600}"

if [ ! -x "$ENGINE_BIN" ]; then
    echo "ERROR: engine binary not found or not executable: $ENGINE_BIN" >&2
    exit 2
fi

if [ ! -e "$MODEL_PATH" ]; then
    echo "ERROR: model path does not exist: $MODEL_PATH" >&2
    exit 2
fi

if [ -L "$KEY_FILE" ]; then
    echo "ERROR: key file must not be a symlink: $KEY_FILE" >&2
    exit 2
fi
if [ ! -f "$KEY_FILE" ]; then
    echo "ERROR: key file does not exist: $KEY_FILE (create with: $PYTHON -m blood.serve keygen $KEY_FILE)" >&2
    exit 2
fi

# BSD stat's %Lp omits special bits. Include %Mp so 4600 cannot pass as 600.
if ! MODE="$(stat -c '%a' -- "$KEY_FILE" 2>/dev/null)"; then
    if ! MODE="$(stat -f '%Mp%Lp' -- "$KEY_FILE")"; then
        echo "ERROR: cannot verify key file mode: $KEY_FILE" >&2
        exit 2
    fi
    MODE="${MODE#0}"
fi
if [ "$MODE" != "600" ]; then
    echo "ERROR: key file $KEY_FILE has mode $MODE; mode 600 is required" >&2
    exit 2
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if ! "$PYTHON" -m blood.serve.download_tokenizer --out "$TOKENIZER_DIR" --verify-only >/dev/null 2>&1; then
    "$PYTHON" -m blood.serve.download_tokenizer --out "$TOKENIZER_DIR"
fi

ENGINE_ARGS=()
for arg in "$@"; do
    ENGINE_ARGS+=("--engine-arg=$arg")
done

exec "$PYTHON" -m blood.serve serve \
    --engine-bin "$ENGINE_BIN" \
    --model-path "$MODEL_PATH" \
    --key-file "$KEY_FILE" \
    --tokenizer-dir "$TOKENIZER_DIR" \
    --context-window "$CONTEXT_WINDOW" \
    --ready-timeout "${READY_TIMEOUT:-600}" \
    --max-restarts "${MAX_RESTARTS:-1}" \
    --host "$HOST" \
    --port "$PORT" \
    ${ENGINE_ARGS[@]+"${ENGINE_ARGS[@]}"}
