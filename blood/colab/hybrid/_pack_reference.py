"""Pack the graph or Blood trace of make_reference.sh into a common layout."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from .reference import read_dump

POSITIONS = [287, 319, 321, 351, 381]


def graph(directory):
    for path in sorted(directory.glob('decode*.bin'), key=lambda p: int(p.stem[6:])):
        yield {r.name: r.data for r in read_dump(path)}


def blood(path):
    nodes = defaultdict(list)
    call = 0
    for line in path.open():
        if not line.startswith('call '):
            continue
        _, index, key, data = line.split(maxsplit=3)
        if int(index[:-1]) != call:
            yield unpack(nodes)
            nodes.clear()
            call += 1
        name, nth = key.split('#')
        if nth == '0' and not name.startswith('hc_mixes'):
            nodes[name].append(data)
    yield unpack(nodes)


def unpack(nodes):
    for name, lines in nodes.items():
        ints = name.startswith(('moe.experts', 'engram_ids', 'comp_top_k_sorted'))
        x = np.fromstring(' '.join(lines), sep=' ', dtype=np.int64 if ints else np.uint32)
        yield name, x if ints else x.view(np.float32)


def pack(src, dest):
    with (src/'tokens.txt' if src.is_dir() else src).open() as trace:
        lines = [s for s in trace if s.startswith(('prompt:', 'tokens:'))]

    def ids(label):
        return np.fromstring(next(s for s in lines if s.startswith(label)).split(':')[1], sep=' ', dtype=np.int32)

    prompt, tokens = ids('prompt:'), ids('tokens:')
    np.testing.assert_array_equal(prompt, (np.arange(320)*7919 + 13) % 1024)
    if len(tokens) != 64:
        raise ValueError(f'{src}: expected 64 greedy tokens')
    pos, logits, samples = 0, [], defaultdict(list)
    for call in graph(src) if src.is_dir() else blood(src):
        nodes = dict(call)
        rows = nodes.pop('result_output').reshape(-1, 1024)
        pos += len(rows)
        logits.append(rows)
        if pos - 1 in POSITIONS:
            for name, x in nodes.items():
                base = name.split('-')[0]
                if base in ('comp_latent', 'hc_out', 'result_norm'):
                    row = x.reshape(-1, 64)[-1]
                else:
                    row = x.reshape(len(rows), -1)[-1]
                if base in ('q', 'attn_derope', 'engram_out', 'hc_attn_post', 'l_out', 'moe.routed'):
                    row = row.reshape(-1, 64)
                samples[name].append(row)
    logits = np.concatenate(logits)
    if logits.shape != (383, 1024) or not np.isfinite(logits).all():
        raise ValueError(f'{src}: invalid logits {logits.shape}')
    np.testing.assert_array_equal(logits[319:].argmax(1), tokens)
    expected = 203 if src.is_dir() else 181
    if len(samples) != expected or any(len(v) != len(POSITIONS) for v in samples.values()):
        raise ValueError(f'{src}: expected {expected} nodes at each checkpoint, got {len(samples)}')
    arrays = {k: np.stack(v) for k, v in samples.items()}
    np.savez_compressed(dest, prompt=prompt, tokens=tokens, logits=logits, positions=POSITIONS, **arrays)
    print(dest, len(arrays), 'nodes, logits', logits.shape, 'greedy', tokens.size, 'bytes', dest.stat().st_size)


def instrument(root):
    """Turn a scratch copy of the gen comparison probes into a trace writer."""
    path = root / 'run.blood'
    src = path.read_text()
    selected = ' || '.join(f'pos + nt == {p+1}' for p in POSITIONS)
    src = src.replace('if use_dump { lns[i].pr = ds.dump.Probe.index(dump) }',
                      'if use_dump { lns[i].pr = ds.dump.Probe.index(dump); lns[i].pr.on = ' + selected + ' }')
    src = src.replace('else if whole && pos + nt == toks.len() {', '''else if whole {
                        lns[i].pr.on = true
                        for t in 0..(nt - 1) { next = ds.layer.head(m, parts[i].sh, mut lns[i], dump, t) }''')
    path.write_text(src)

    # Bypass the independent scalar cross-check. Keep the actual expert output,
    # including routed3 quantization, instead of recording the scalar version.
    path = root / 'layer.blood'
    src = path.read_text()
    i = src.index('        // The same tokens one value at a time')
    j = src.index('        ds.dump.f32s(mut ln.pr, dump, "moe.out-$g", 0, w.y', i)
    path.write_text(src[:i] + src[j:])

    # Retain the BBDUMP2 index to size the padded score rows. Export the bits
    # through the existing report lines, in bounded chunks to limit copying.
    path = root / 'dump.blood'
    src = path.read_text()
    for fn, value in [('compare', 'got[i].to_bits()'), ('ints', 'got[i]')]:
        i = src.index('    if !p.on { return }', src.index('fn '+fn+'('))
        j = src.index('\n}', i)
        src = src[:i] + '''    if !p.on || n == 0 { return }
    let at: u64 = 0
    while at < n {
        let line = "$name#$nth"
        let end = std.num.min(n, at + 64)
        for i in at..end { line = "$line ${''' + value + '''}" }
        p.lines.push(line)
        at = end
    }''' + src[j:]
    path.write_text(src)


if __name__ == '__main__':
    if sys.argv[1] == 'instrument':
        instrument(Path(sys.argv[2]))
    else:
        pack(*map(Path, sys.argv[1:]))
