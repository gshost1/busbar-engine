"""Plan adapter and pinned source metadata. Part numbers are one-based."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

INDEX = Path(__file__).resolve().parents[2] / 'bench/deepseek1214/plan-inputs/index'
GIB = 1 << 30


def index():
    headers = json.loads((INDEX/'headers.json').read_text())
    raw = (INDEX/'manifest.tsv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != headers['manifest']:
        raise ValueError('bad source manifest')
    files = {}
    tensors = []
    for line in raw.decode().splitlines():
        row = line.split('\t')
        if row[0] == 'file':
            _, i, path, size, sha, etag, offset = row
            files[int(i)+1] = dict(name=Path(path).name, size=int(size), sha=sha, etag=etag,
                                   header=min(int(offset), int(size)), header_sha=headers['sha256'][int(i)])
        if row[0] == 'tensor':
            tensors.append(row)
    return files, tensors


def parse(path):
    doc = json.loads(path.read_text())
    files, _ = index()
    for part in doc['parts']:
        f = files[part['part']]
        if any(part[k] != f[v] for k,v in [('file','name'),('size','size'),('header','header')]):
            raise ValueError('relay headers disagree with pinned index')
    rows = []
    for i, stage in enumerate(doc['stages']):
        ranges = [[r['part'], r['from'], r['to']] for r in stage['ranges']]
        if i != stage['stage'] or sum(b-a for _,a,b in ranges) != stage['disk']:
            raise ValueError('stage numbering or disk accounting mismatch')
        rows.append(dict(layers=[stage['first'], stage['end']], ranges=ranges,
                         disk_bytes=stage['disk'], memory_bytes=stage['memory']['peak']))
    return rows


def merge(ranges):
    result = []
    for a, b in sorted(ranges):
        if result and result[-1][1] >= a:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def required(first, end, files, tensors):
    spans = defaultdict(list)
    spans[1] = []
    meta = json.loads((INDEX/'metadata.json').read_text())
    layers = meta['deepseek41.ple.layers']
    offsets = meta['deepseek41.ple.head_offsets']
    width = len(offsets)//len(layers)
    for _, name, _, _, number, at, size, group, layer, _ in tensors:
        # Text inference uses exp_probs_b.bias. The separate vision bias is never read.
        if name.endswith(".exp_probs_b_vl.bias"):
            continue
        part, a, n = int(number)+1, int(at), int(size)
        if group == 'engram':
            for j, owner in enumerate(layers):
                if first <= owner < end:
                    span = [512*k for k in offsets] + [n]
                    spans[part].append([a+span[j*width], a+span[(j+1)*width]])
        elif ((layer != '-' and first <= int(layer) < end)
              or (first == 0 and name == 'token_embd.weight')
              or (end == 40 and name in ('output.weight', 'output_norm.weight'))):
            spans[part].append([a, a+n])
    return [[p, a, b] for p in sorted(spans)
            for a, b in merge([[0, files[p]['header']], *spans[p]])]


def layout(rows):
    files, tensors = index()
    stages = []
    expected = 0
    for i, row in enumerate(rows):
        first, end = row['layers']
        if first != expected or not first < end <= 40 or row['memory_bytes'] > 32*GIB:
            raise ValueError(f'stage {i}: invalid layers or too much memory')
        expected = end
        spans = defaultdict(list)
        for part, a, b in row['ranges']:
            if not (0 <= a < b <= files[part]['size']):
                raise ValueError('invalid range')
            spans[part].append([a,b])
        groups = {p: merge(v) for p, v in spans.items()}
        for p, a, b in required(first, end, files, tensors):
            if not any(x <= a and y >= b for x, y in groups.get(p, [])):
                raise ValueError(f'stage {i}: missing part {p} bytes {a}-{b}')
        for p, spans in groups.items():
            if spans[0][0] or spans[0][1] < files[p]['header']:
                raise ValueError('missing GGUF header')
        total = sum(b-a for v in groups.values() for a,b in v)
        stages.append(dict(layers=f'{first}-{end}', model='/mnt/weights/'+files[1]['name'],
                           gib=2+math.ceil(1.1*max(total, row['disk_bytes'])/GIB), total=total,
                           files=[dict(files[p], ranges=r) for p,r in sorted(groups.items())]))
    if expected != 40 or len(stages) != 14:
        raise ValueError('expected 14 stages covering 40 layers')
    return stages


def spark_overlay(stage, peak):
    files, tensors = index()
    output, = [r for r in tensors if r[1] == 'output.weight']
    if output[2:5] != ['BF16', '5120,129280', '8'] or int(output[6]) != 2*5120*129280:
        raise ValueError('unexpected output.weight')
    start, size = map(int,output[5:7])
    part, = [f for f in stage['files'] if f['name'] == files[9]['name']]
    if start + size > part['size'] or any(a < start+size and b > start for a,b in part['ranges']):
        raise ValueError('unexpected part 9 layout')
    return dict(part=part, output=[start,start+size], peak=peak,
                links=[f['name'] for f in stage['files'] if f != part])
