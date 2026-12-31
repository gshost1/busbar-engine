#!/usr/bin/env python3
"""Time simulator of the relay ring with a drafter in stage 0 (relay.blood), to choose its defaults.

Every stage is one server that takes messages in order. A step costs its stage time, a cancelled one
nothing; a stage that has begun a step ends it. The machines share memory bandwidth, so everything that
runs slows down with the number of stages at work: --slow is the factor when all of them are, in
between it grows evenly from 1 for one stage. So a wasted guess also costs the steps beside it. Stage 0 also runs the drafter, only when no step waits
there, and cannot interrupt it. The last stage's result travels one hop back to stage 0.

Guesses: a draft made behind the real token at p proposes p+1 .. p+n. Each position has its own
chance of being guessed (Beta, mean --first right behind the real token, --later further on), and one
throw per position decides all drafts of it: a draft from nearer is right wherever one from further
away was. --later is solved for --mean, the accepted guesses of a block of --block. The drafter's
confidence is that chance, so a threshold (spark-min) works as well here as it possibly can.

Policies, when a real token arrives:
  roll     draft again behind it, keep guesses on their way, add what goes past them
  replace  the same, but where the new draft disagrees, cancel the guesses on their way
  block    draft only when no guess is on its way
A draft ends before the first guess whose confidence is below min; with "product", before the first
whose product with those of the guesses in front of it, also ones on their way, is below min.
"""
import argparse, heapq, multiprocessing, random, statistics


def solve(first, mean, block):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        r = (lo + hi)/2
        if first*sum(r**k for k in range(block)) < mean: lo = r
        else: hi = r
    return r


class World:
    """What the text is like: the same for every policy."""
    def __init__(self, a, seed, tokens):
        g = random.Random(seed)
        later = solve(a.first, a.mean, a.block)
        self.p = []
        for _ in range(tokens + 64):
            # Same quantile of two Betas would need scipy; scale one draw instead, mean kept.
            q = g.betavariate(a.spread*later, a.spread*(1 - later))
            near = 1 - (1 - q)*(1 - a.first)/(1 - later)
            self.p.append((max(near, 0.0), q, g.random()))

    def guess(self, at, near):
        p = self.p[at][0 if near else 1]
        return self.p[at][2] < p, p


def simulate(a, stages, n, policy, least, world, tokens, draft_ms, product, slow):
    S = len(stages)
    events, order = [], 0
    work, done, active = [], 0.0, 0          # work ends when done, ms of undisturbed work, gets there
    queue = [[] for _ in range(S)]           # (epoch, pos) waiting in front of each stage
    busy = [False]*S
    epoch, cancelled = 0, [0]*S              # each stage knows of cancelled epochs a little later
    toks = [True]                            # toks[p]: is the token at p right; toks[0..good] are real
    good, sent = 0, 0
    wish, drafting, sent_at = None, None, {}
    out = dict(drafts=0, hits=0, misses=0, delay=0.0, trips=[], wasted=0)
    now = 0.0

    def at(t, what, *more):
        nonlocal order
        order += 1
        heapq.heappush(events, (t, order, what, more))

    def begin(ms, what, *more):
        nonlocal order, active
        order += 1
        active += 1
        heapq.heappush(work, (done + ms, order, what, more))

    def push(stage, e, p):
        queue[stage].append((e, p))
        kick(stage)

    def kick(i):
        nonlocal wish, drafting
        while not busy[i] and queue[i]:
            e, p = queue[i].pop(0)
            if e < cancelled[i]: continue    # passed on empty: no time, and nobody waits for it here
            busy[i] = True
            begin(stages[i], 'done', i, e, p)
        if i == 0 and not busy[0] and wish is not None:
            busy[0], drafting, wish = True, now, None
            out['drafts'] += 1
            begin(draft_ms, 'drafted', good)

    def send():
        nonlocal sent
        while sent < len(toks):
            sent_at[(epoch, sent)] = now
            push(0, epoch, sent)
            sent += 1

    def back(to):
        nonlocal epoch, sent
        out['wasted'] += sent - to
        epoch += 1
        sent = to
        del toks[to:]
        for i in range(S): at(now + i*a.hop, 'cancel', i, epoch)

    def want():
        nonlocal wish
        if n and (policy != 'block' or len(toks) == good + 1): wish = True

    asked = -1                               # since when a real token waits for the drafter
    want()
    send()
    while good < tokens:
        pace = 1 + (slow - 1)*max(active - 1, 0)/(S - 1)
        if work and (not events or now + (work[0][0] - done)*pace <= events[0][0]):
            to, _, what, m = heapq.heappop(work)
            now += (to - done)*pace
            done = to
            active -= 1
            if what == 'drafted' and asked >= 0: out['delay'] += now - asked
            if what == 'drafted': asked = -1
        else:
            t, _, what, m = heapq.heappop(events)
            done += (t - now)/pace
            now = t
        if what == 'cancel':
            cancelled[m[0]] = max(cancelled[m[0]], m[1])
        elif what == 'arrive':
            push(*m)
        elif what == 'done':
            i, e, p = m
            busy[i] = False
            if e >= cancelled[i]: at(now + a.hop, 'arrive', i + 1, e, p) if i + 1 < S else at(now + a.hop, 'result', e, p)
            kick(i)
        elif what == 'result':
            e, p = m
            if e != epoch: continue
            out['trips'].append(now - sent_at[(e, p)])
            good = p + 1
            if len(toks) > good and toks[good]:
                out['hits'] += 1
            else:
                if len(toks) > good:
                    out['misses'] += 1
                    back(good)
                toks.append(True)
                if drafting is not None: asked = now
            want()
            send()
            kick(0)
        elif what == 'drafted':
            busy[0], drafting = False, None
            base, right, sure = m[0], True, 1.0
            for k in range(1, n + 1):
                hit, p = world.guess(base + k, k == 1)
                right = right and hit                  # behind a wrong guess all are wrong, and are sent all the same
                sure = sure*p if product else p
                if base + k <= good:
                    if not right: break                # already known to be wrong
                    sure = 1.0
                    continue
                if sure < least: break
                if base + k < len(toks):
                    if toks[base + k] == right: continue
                    if policy != 'replace' or not right: break
                    back(base + k)
                toks.append(right)
            send()
            kick(0)
    trip = statistics.mean(out['trips'])
    return dict(rate=1000*tokens/now, per=tokens*trip/now, trip=trip, delay=out['delay']/tokens, drafts=out['drafts']/tokens,
                wasted=out['wasted']/tokens, hits=out['hits'], misses=out['misses'])


def job(x):
    a, stages, n, policy, least, seed, draft, product, slow = x
    return simulate(a, stages, n, policy, least, World(a, seed, a.tokens), a.tokens, draft, product, slow)


def main():
    f = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    f.add_argument('--hop', type=float, default=1.0, help='ms per hop')
    f.add_argument('--draft', type=float, default=10.0, help='ms per draft')
    f.add_argument('--first', type=float, default=0.82)
    f.add_argument('--mean', type=float, default=2.5)
    f.add_argument('--block', type=int, default=5)
    f.add_argument('--spread', type=float, default=1.0, help='Beta a + b: small means most tokens are either easy or hopeless')
    f.add_argument('--tokens', type=int, default=3000)
    f.add_argument('--seeds', type=int, default=4)
    f.add_argument('--slow', type=float, action='append', help='factor with all stages at work; may be repeated')
    f.add_argument('--stages', action='append', help='ms per stage, as 15x14 or 15x5,35x9; may be repeated')
    a = f.parse_args()
    print('chance behind the real token %.2f, further on %.2f; hop %g ms, draft %g ms' % (a.first, solve(a.first, a.mean, a.block), a.hop, a.draft))
    B = a.block
    arms = [('no guesses', 0, 'roll', 0, a.draft, False)]
    for policy in 'roll', 'replace', 'block':
        for n in range(1, B + 1): arms.append(('%s spark=%d' % (policy, n), n, policy, 0, a.draft, False))
    for product in False, True:
        for least in .1, .2, .3, .4, .5, .7: arms.append(('roll spark=%d %s=%g' % (B, 'product' if product else 'min', least), B, 'roll', least, a.draft, product))
    for d in 5, 20, 40, 80: arms.append(('roll spark=%d draft %d ms' % (B, d), B, 'roll', 0, d, False))
    with multiprocessing.Pool(4) as pool:
        for text in a.stages or ['15x14', '15x5,35x9']:
            stages = [float(x.split('x')[0]) for x in text.split(',') for _ in range(int(x.split('x')[1]))]
            for slow in a.slow or [1.0, 2.0]:
                print('\nstages %s ms, slowdown up to %g' % (text, slow))
                rows = pool.map(job, [(a, stages, n, policy, least, s, d, product, slow) for _, n, policy, least, d, product in arms for s in range(a.seeds)], 4)
                for i, arm in enumerate(arms):
                    rs = rows[i*a.seeds:(i + 1)*a.seeds]
                    m = {k: statistics.mean(r[k] for r in rs) for k in rs[0]}
                    err = statistics.stdev(r['rate'] for r in rs)/a.seeds**.5 if a.seeds > 1 else 0
                    print('  %-26s %6.2f +-%4.2f tok/s  %4.2f tokens per trip of %3.0f ms  %4.2f drafts, %4.2f wasted steps, %4.2f ms late per token'
                          % (arm[0], m['rate'], err, m['per'], m['trip'], m['drafts'], m['wasted'], m['delay']))


if __name__ == '__main__':
    main()
