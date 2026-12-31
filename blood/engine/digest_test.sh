#!/bin/bash
# digest_of of layer/layer.blood by itself, against stubs of the types it reads: after a short head only one logit
# of a slot is written, so what lies in the others must not reach the digest. No model, no engine.
#   digest_test.sh [BLOOD [ARG..]]     default: ../.local/wide/blood; ARG: for `blood test`, like --engine vm on a host without clang
set -euo pipefail
cd "$(dirname "$0")"
blood=$(realpath "${1:-../.local/wide/blood}"); shift || true
work=$(mktemp -d "${TMPDIR:-/tmp}/digest.XXXXXX"); trap 'rm -rf "$work"' EXIT
echo 'Package { name: "ds", entry: "ds.main" }' >"$work/package.blood"
cat >"$work/main.blood" <<'BLOOD'
namespace ds;
pub const HC: u64 = 4
pub struct Hp { n: u64, vocab: u64 }
pub struct Model { hp: Hp }
pub fn main() {}
BLOOD
cat >"$work/layer.blood" <<'BLOOD'
namespace ds.layer;
pub struct Shared { f: Vec<std.sync.Atomic<u32>>, vocab: u64 }
pub struct Lane { x: Vec<f32>, pre: Vec<f32> }

BLOOD
sed -n '/^\/\/\/ Digest of token t at vocab slot k/,/^}/p' layer/layer.blood >>"$work/layer.blood"
grep -q '^pub fn digest_of(' "$work/layer.blood"
cat >>"$work/layer.blood" <<'BLOOD'

test "a short digest sees the one logit of its slot, a full one all of them" {
    let m = ds.Model { hp: ds.Hp { n: 2, vocab: 8 } }
    // The logits of three slots start at 5.
    let sh = Shared { f: [std.sync.Atomic.new<u32>(0) for i in 0..29], vocab: 5 }
    let ln = Lane { x: Vec.filled<f32>(3*ds.HC*2, 1.0), pre: Vec.filled<f32>(3*ds.HC, 1.0) }
    let slot: u64 = 5 + 2*8
    sh.f[slot].store(7, .Relaxed)
    let short = digest_of(m, sh, ln, 1, 2, false)
    let full = digest_of(m, sh, ln, 1, 2, true)
    for r in 1..8 { sh.f[slot + r].store(9, .Relaxed) }
    assert digest_of(m, sh, ln, 1, 2, false) == short
    assert digest_of(m, sh, ln, 1, 2, true) != full
    sh.f[slot].store(8, .Relaxed)
    assert digest_of(m, sh, ln, 1, 2, false) != short
}
BLOOD
cd "$work"
"$blood" check
"$blood" test "$@"
