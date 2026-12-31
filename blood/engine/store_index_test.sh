#!/bin/bash
# The list of parts in layer/store.blood by itself: opening the directory, and what is left after parts go. No model, no engine:
# store.blood is checked whole, against stubs of the few types it takes from the rest of the package.
#   store_index_test.sh [BLOOD [ARG..]]     default: ../.local/wide/blood; ARG: for `blood test`, like --engine vm on a host without clang
set -euo pipefail
cd "$(dirname "$0")"
blood=$(realpath "${1:-../.local/wide/blood}"); shift || true
work=$(mktemp -d "${TMPDIR:-/tmp}/store-index.XXXXXX"); trap 'rm -rf "$work"' EXIT
cp layer/store.blood "$work/"
echo 'Package { ffi: Ffi { symbols: ["sched_setaffinity","sched_getcpu"] }, name: "ds", entry: "ds.main" }' >"$work/package.blood"
cat >"$work/main.blood" <<'BLOOD'
namespace ds;
pub struct Hyper { layers: u64, head: u64, idx_head: u64 }
pub struct Wire { ratio: u64, kv_src: i64 }
pub struct Model { hp: Hyper, wiring: Vec<Wire>, layers: Vec<Wire> }
pub fn main() {}
BLOOD
cat >"$work/num.blood" <<'BLOOD'
namespace ds.num;
pub const X86: bool = false
pub const ZEN: bool = false
BLOOD
cat >"$work/layer.blood" <<'BLOOD'
namespace ds.layer;
pub struct Shared { lanes: u64, comp: Vec<std.sync.Atomic<u16>>, raw_cap: u64, keep: u64, slot: Vec<u64> }
pub fn Shared.row(sh: Shared, chat: u64, source: u64, row: u64) -> u64 { chat + source + row }
pub struct Held { raw: Vec<u16>, st_kv: Vec<f32>, st_sc: Vec<f32> }
pub fn Held.new() -> Held { Held { raw: [], st_kv: [], st_sc: [] } }
BLOOD
cat >"$work/spark.blood" <<'BLOOD'
namespace ds.spark;
pub struct Held { full: bool, state: Vec<u16>, win: Vec<u16>, index: Vec<u32>, low: u64, seen: u64, base: u64 }
pub fn Held.new() -> Held { Held { full: false, state: [], win: [], index: [], low: 0, seen: 0, base: 0 } }
BLOOD
cat >>"$work/store.blood" <<'BLOOD'

// ---- tests ----

priv fn part(name: str, lo: u64, toks: [u32]) -> Head {
    let h = Head.new()
    h.name = name.clone(); h.lo = lo; h.hi = lo + toks.len(); h.high = h.hi; h.toks = toks.to_vec(); h.bytes = 10
    h
}

/// a(1 2 3) with b(4 5) and c(6 7) on it, d(8) on b, and e(9) alone.
priv fn tree() -> Index {
    let ix = Index.none()
    ix.limit = 1000
    ix.add(part("a", 0, [1, 2, 3]), NONE, 1)
    ix.add(part("b", 3, [4, 5]), 0, 2)
    ix.add(part("c", 3, [6, 7]), 0, 3)
    ix.add(part("d", 5, [8]), 1, 4)
    ix.add(part("e", 0, [9]), NONE, 5)
    ix
}

/// A parent is there, comes first, and counts the parts on it. Serials differ.
priv fn sound(ix: Index) {
    let kids = Vec.filled<u64>(ix.parts.len(), 0)
    for i in 0..ix.parts.len() {
        let p = ix.parts[i]
        assert ix.place(p.serial) == i
        if p.parent != NONE { assert p.parent < i; kids[p.parent] += 1 }
    }
    for i in 0..kids.len() { assert kids[i] == ix.parts[i].kids }
}

test "cut takes the parts that stand on it, and all of what they held" {
    let ix = tree()
    assert ix.cut(1) == ["b", "d"]
    sound(ix)
    assert ix.parts.len() == 3 && ix.total() == 30
    assert ix.parts[0].name == "a" && ix.parts[1].name == "c" && ix.parts[2].name == "e"
    assert ix.text(1, 5) == [1, 2, 3, 6, 7]
    assert ix.stored([1, 2, 3, 6, 7]) == 5 && ix.stored([1, 2, 3, 4, 5, 8]) == 3
    assert ix.cut(0) == ["a", "c"]
    sound(ix)
    assert ix.parts.len() == 1 && ix.stored([9]) == 1
}

test "a serial finds its part after others moved it, and nothing once it is gone" {
    let ix = tree()
    let a = ix.parts[0].serial
    let c = ix.parts[2].serial
    let e = ix.parts[4].serial
    let _ = ix.cut(0)
    assert ix.place(a) == NONE && ix.place(c) == NONE && ix.place(NONE) == NONE
    assert ix.parts[ix.place(e)].name == "e"
    // The same text again: another part, which someone who still holds the old serial must not touch.
    ix.add(part("a", 0, [1, 2, 3]), NONE, 6)
    assert ix.place(a) == NONE
    sound(ix)
}

test "replacing the end of a text for ever leaves one part" {
    let ix = Index.none()
    let old = NONE
    for i in 0..1000u64 {
        ix.add(part("p$i", 0, [i.to_u32()]), NONE, i)
        let last = ix.place(old)
        if last != NONE { assert ix.cut(last).len() == 1 }
        old = ix.parts[ix.parts.len() - 1].serial
        assert ix.parts.len() == 1
    }
    sound(ix)
}

test "room drops the least used, never what the new part stands on" {
    let ix = tree()
    ix.limit = 50
    let b = ix.parts[1].serial
    // c is the oldest that may go, then d, then e; a and b stay.
    match ix.room(25, b) { .Some(v) => { assert v == ["c$END", "d$END", "e$END"] }, .None => { assert false } }
    sound(ix)
    assert ix.parts.len() == 2 && ix.parts[ix.place(b)].name == "b"
    assert ix.room(45, b) is .None
}

test "open: a private directory only, and off after any error" {
    provide { std.sys.Host } {
        std.test.with_temp_dir("index", { base => {
            let id = Vec.filled<u8>(32, 7)
            let dir = "$base/new"
            let ix = Index.none()
            assert ix.open(dir, 100, 10, id) == ""
            assert ix.on()
            assert std.sys.Fs.stat(dir)?.mode & 511 == 448
            // The first has the lock until the process ends.
            let two = Index.none()
            assert two.open(dir, 100, 10, id) == "another process uses $dir" && !two.on()
            for mode in [493u32, 504, 320] {
                let d = "$base/m$mode"
                std.sys.Fs.create_dir_mode(d, mode)?
                let no = Index.none()
                assert no.open(d, 100, 10, id) == "$d has to be of mode 0700, as it holds texts" && !no.on()
            }
            std.sys.write_text("$base/file", "x")?
            let no = Index.none()
            assert no.open("$base/file", 100, 10, id) == "$base/file is no directory" && !no.on()
            // Root's, unless root runs this.
            if std.os.current_euid() != .Some(0) { assert no.open("/usr", 100, 10, id) == "/usr belongs to another user" && !no.on() }
        } })?
    }
}

/// The files of an open directory, but no listing.
priv layer std.sys.Fs.NoList: std.sys.Fs needs { std.sys.Fs } { fn list(dir: str) -> Vec<std.sys.DirEntry> fails { std.sys.IoError } { fail std.sys.io_of(std.os.EIO, dir) } .. }

test "open: a directory that cannot be listed leaves it off, and unlocked" {
    provide { std.sys.Host } {
        std.test.with_temp_dir("index", { base => {
            let id = Vec.filled<u8>(32, 7)
            let dir = "$base/new"
            let ix = Index.none()
            provide { std.sys.Fs.NoList } { assert ix.open(dir, 100, 10, id) == "cannot read $dir" }
            assert !ix.on() && ix.limit == 0
            assert ix.open(dir, 100, 10, id) == "" && ix.on()
        } })?
    }
}
BLOOD
cd "$work"
"$blood" check
"$blood" test "$@"
