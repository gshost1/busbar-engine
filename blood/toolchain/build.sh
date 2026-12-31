#!/bin/bash
# Needs clang >=16 and git. Keep the bootstrap std separate until the new
# compiler knows the additional intrinsic IDs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pin=427981f4d5a53da52eaa1f70b75170bd23c2de46
export BLOOD_JOBS=2
unset BLOOD_STD_STORE BLOOD_DB
dest=${1:-"$here/../.local/wide"}
mkdir -p "$dest"
dest=$(realpath "$dest")
cd "$dest"
mkdir bootstrap
(
    cd bootstrap
    archive=blood-0.0.25-linux-x86_64.tar.gz
    curl -fsSLO "https://github.com/anomalyco/blood/releases/download/v0.0.25/$archive"
    echo "0c5e90877eda2a174500dbe02f37b35b0c5e771a7e60919b3eb42cb517fd7e84  $archive" | sha256sum -c -
    tar xf "$archive"
)
git clone --depth 1 --branch v0.0.25 https://github.com/anomalyco/blood "$dest/src"
cd "$dest/src"
[[ $(git rev-parse HEAD) == "$pin" ]]
git apply "$here"/0001-*.patch "$here"/0002-*.patch "$here"/0005-*.patch
# Omit unrelated apps and benchmarks from the compiler workspace.
echo 'Workspace { members: ["std", "compiler", "pkg/verify", "pkg/diff", "pkg/binfmt", "pkg/core"] }' >workspace.blood
"$dest/bootstrap/blood" load --stage-only .
"$dest/bootstrap/blood" build --dev blood.drive.main -o "$dest/blood"
git apply "$here"/0003-*.patch
mkdir "$dest/sysroot"
cp -r std package.blood "$dest/sysroot/"
cd "$dest/sysroot"
echo 'Workspace { members: ["std"] }' >workspace.blood
"$dest/blood" build --std-store "$dest/std-store"
