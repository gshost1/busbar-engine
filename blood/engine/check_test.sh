#!/bin/bash
# Exercise the real check policy with a synthetic clock, without a model or network.
set -euo pipefail
cd "$(dirname "$0")"
wide=$(realpath "${BLOOD_WIDE:-../.local/wide}")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp layer/check.blood "$work/"
cd "$work"
echo 'Package { name: "ds", entry: "ds.check.main" }' >package.blood
cat >>check.blood <<'BLOOD'

priv fn simulate(window: u64, core: u64, confidence: f64, chats: u64, accurate: bool) -> u64 needs { std.sys.Stdio } {
    let p = Pace.new()
    let t = Trust.new()
    let states = window
    let drafts: u64 = 0
    let accepted: u64 = 0
    let checked: u64 = 0
    // Warm up the fitted pass line independently of the drafter.
    for i in 0..50 {
        let n: u64 = 1 + i%5
        p.add(n, 30141000 + n*18649000)
    }
    for i in 0..310 {
        let count: u64 = 0
        let hits: u64 = 0
        if t.drafts() {
            drafts += 1
            let catchup = states*640000
            p.drafted(core + catchup, catchup, states)
            let sure = Vec.filled<f64>(8, confidence)
            let (best, worth) = p.best(t.of_spark(sure), chats, true)
            t.gave(worth)
            count = best
            // Three blocks with three hits each, then a miss on the first token.
            checked += count
            if accurate && drafts%4 != 0 { hits = std.num.min(count, 3u64) }
            let hoped = 0.0
            let chance = 1.0
            for k in 0..count {
                chance *= confidence
                hoped += chance
            }
            if count > 0 { t.spark(hits, hoped) }
            states = 0
        }
        accepted += hits
        states += hits + 1
        p.add(count + 1, 30141000 + (count + 1)*18649000)
    }
    std.sys.Stdio.eprintln("synthetic window=$window core_ns=$core chats=$chats drafts=$drafts/310 accepted=$accepted checked=$checked fixed_us=${p.draft.to_u64()} state_us=${p.state.to_u64()}")
    drafts
}

pub fn main() -> u8 {
    provide { std.sys.Host } {
        let warm = simulate(1, 25000000, 0.75, 1, true)
        let cold = simulate(128, 25000000, 0.75, 1, true)
        let costly = simulate(128, 200000000, 0.75, 1, true)
        let poor = simulate(128, 25000000, 0.1, 1, false)
        let misses = simulate(128, 25000000, 0.75, 1, false)
        let shared = simulate(128, 25000000, 0.75, 4, true)
        if warm < 250 || cold < 250 || costly > 30 || poor > 30 || misses > 30 || shared > 30 { return 1 }
        return 0
    }
}
BLOOD
"$wide/blood" build --release -o "$work/check"
"$work/check"
