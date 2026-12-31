"""Use a private build to time the production sections between projections."""
import sys
from pathlib import Path

def inject(path):
    src = path.read_text()
    body = src[src.index('pub fn layer_of('):]
    prefix = body[body.index('    let hp = m.hp'):body.index('    ln.timing.mark(2)')]
    index = body[body.index('    // A scoring layer:'):body.index('    // Meeting 3:')]
    attention = body[body.index('    // Meeting 3:'):body.index('    ln.timing.mark(7)')]
    probe = Path('context_test.blood.in').read_text()
    for tag, code in [('PREFIX', prefix), ('INDEX', index), ('ATTENTION', attention)]:
        probe = probe.replace('//' + tag, code)
    path.write_text(src + '\n' + probe)

if sys.argv[1] == 'inject':
    inject(Path(sys.argv[2]))

def reference(pos, layer):
    import heapq
    n = (pos + 1) // (2 if layer == 2 else 1)
    scores = [(i * 7919) % 409601 for i in range(n)]
    scores[17] = 500000
    block_sum = 0
    if layer != 2:
        best = [max(scores[i:i+8]) for i in range(0, n, 8)]
        best[-1] = float('inf')
        blocks = sorted(heapq.nlargest(2048, range(len(best)), key=best.__getitem__))
        if layer == 20:
            block_sum = sum(i*b for i,b in enumerate(blocks, 1))
        else:
            keep = set(blocks)
            scores = [500000 if i == 17 else 409601-s if i//8 in keep else -1 for i,s in enumerate(scores)]
    rows = sorted(heapq.nlargest(512, range(n), key=scores.__getitem__))
    assert 17 in rows
    return sum(i*r for i,r in enumerate(rows, 1)), block_sum, 99173

def verify(path):
    import math
    rows = {}
    err = []
    for line in path.read_text().splitlines():
        tag, *values = line.split()
        if tag == 'sample':
            p, nt, li, _, _, *out = map(int, values)
            assert nt == 1
            rows[p, li] = tuple(out)
        if tag == 'rope':
            p, j, c, s = map(float, values)
            def corrected(rot):
                return 32*math.log(65536/(rot*2*math.pi))/math.log(160000)
            lo, hi = math.floor(corrected(32)), math.ceil(corrected(1))
            ramp = max(0, min(1, (j-lo)/(hi-lo)))
            angle = p * 160000**(-j/32) * (1-ramp+ramp/16)
            err.append(abs(complex(c,s) - complex(math.cos(angle), math.sin(angle))))
    assert len(err) == 160 and max(err) < 0.05, max(err)
    print(f'synthetic YaRN max phasor error {max(err):.6g}')
    return rows

if sys.argv[1] == 'check':
    a, b = map(verify, map(Path, sys.argv[2:]))
    assert a == b
    for p in [65535,65536,131072,200000,409599]:
        for li in [2,20,24]:
            want = reference(p, li)
            assert a[p, li] == want, (p, li, a[p, li], want)
    print('PASS synthetic 15 selections, dense tied-score parity, candidate blocks, planted row 17, 64 heads, token 99173, 1 vs 3 lanes')

def needles(path):
    """Make relay --runs input offline from the official tokenizer.json vocabulary."""
    import json
    import random
    import re
    tokenizer = json.loads(path.read_text())
    vocab = tokenizer['model']['vocab']
    special = {t['content']: t['id'] for t in tokenizer['added_tokens']}

    def ids(text):
        # Pick vocabulary pieces directly. No tokenizer library or model code needed.
        pieces = re.findall(r' ?[A-Za-z]+|[0-9]{1,3}|.', text, re.S)
        assert ''.join(pieces) == text
        result = []
        for piece in pieces:
            key = piece.replace(' ', 'Ġ').replace('\n', 'Ċ')
            if key in vocab:
                result.append(vocab[key])
            else:
                result.extend(vocab[c] for c in key)
        return result

    for length, answer in [(210000, '731946'), (390000, '582307')]:
        rng = random.Random(length)
        prefix = [special['<｜begin▁of▁sentence｜>'], special['<｜User｜>']]
        prefix += ids('Read this archive of parcel records.\n')
        tail = ids('\nWhat is the six digit code of parcel CEDAR LAMP? Reply with the digits only.')
        tail += [special['<｜Assistant｜>'], special['</think>']]
        planted = False
        while len(prefix) < length - len(tail):
            if not planted and len(prefix) >= 2048:
                record = f'Parcel CEDAR LAMP has code {answer}.\n'
                planted = True
            else:
                code = rng.randrange(100000, 1000000)
                if str(code) == answer:
                    continue
                label = ''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ', k=7))
                record = f'Parcel {label} has code {code}.\n'
            prefix.extend(ids(record))
        tokens = prefix[:length-len(tail)] + tail
        assert len(tokens) == length and planted
        print(f'label=needle{length} steps=16 stop=1 tokens=' + ','.join(map(str, tokens)))

if sys.argv[1] == 'needles':
    needles(Path(sys.argv[2]))

if sys.argv[1] == 'report':
    from statistics import median
    timings = {}
    for name in sys.argv[2:]:
        for line in Path(name).read_text().splitlines():
            if line.startswith('sample '):
                pos, nt, li, index, att, *_ = map(int, line.split()[1:])
                timings.setdefault((pos+1, nt, li), []).append((index, att))
    print('synthetic ms/token, 3 lanes. Estimate covers only 8 indexers and 38 compressed attention layers')
    print('context batch idx2 idx20 idx24 att/layer estimated_ms/t estimated_tok/s')
    for length in (4096, 65536, 200000, 400000):
        for nt in sorted({key[1] for key in timings}):
            rows = [timings[length, nt, li] for li in (2,20,24)]
            index = [median(i for i,a in r)/1e6 for r in rows]
            att = [median(a for i,a in r)/1e6 for r in rows]
            total = 3*index[0] + index[1] + 4*index[2] + 18*att[0] + 4*att[1] + 16*att[2]
            print(length, nt, *(round(x, 2) for x in index + [median(att),total,1000/total]))
    print('PASS synthetic benchmark')
