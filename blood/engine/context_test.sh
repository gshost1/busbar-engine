#!/bin/bash
# Synthetic projected keys/queries, real indexer and attention. Run build, check or bench separately.
set -euo pipefail
trap 'echo "FAIL synthetic context test" >&2' ERR
cd "$(dirname "$0")"
export BLOOD_WIDE=$(realpath "${BLOOD_WIDE:-../.local/wide}")
export LAYER_BUILD=$(realpath -m "${LAYER_BUILD:-../.local/context-build}")
bin=$LAYER_BUILD/context
part=${1:-all}
case "$part" in all|build|check|bench) ;; *) exit 2;; esac
if [[ $part == all || $part == build ]]; then
    mkdir -p "$LAYER_BUILD"
    tmp=$(mktemp -d ../context.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    cp -r layer layer.sh kernel.blood experts*.blood experts_perm.blood.in "$tmp/"
    python3 context_test.py inject "$tmp/layer/layer.blood"
    LAYER_ENTRY=ds.layer.main LAYER_OUT="$bin" timeout 1800 flock -n -E 75 -o /tmp/blood-build.lock "$tmp/layer.sh" model
fi
if [[ $part == all || $part == check ]]; then
    for lanes in 1 3; do
        BLOOD_THREADS=$lanes "$bin" check | tee "$bin.$lanes" | grep -v "^rope "
    done
    python3 context_test.py check "$bin.1" "$bin.3"
fi
if [[ $part == all || $part == bench ]]; then
    BLOOD_THREADS=3 "$bin" bench | tee "$bin.bench"
    python3 context_test.py report "$bin.bench"
fi
