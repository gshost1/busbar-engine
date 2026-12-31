"""NumPy readers for the short fixture and ds1214_dump. Shapes are in C order.

read_gguf(path) returns (metadata, weights) with float32 arrays keyed by GGUF name.
read_dump(path) yields records in evaluation order, including duplicate names.
Both preserve declared singleton axes. GGUF fixture matrices can have shape
[1,1,out,in]. Use reshape with the expected dimensions for the target layer.

NPZ schema on wip/phase6/reference-data, under blood/colab/hybrid/references:
graph{1,32}, exact{1,32}, routed3-b{1,32} use the graph, Blood exact and Blood
fast,routed3 respectively. The suffix is the prompt chunk size. Each continues
its own greedy sequence. Compare across presets on the common prefix only
when measuring local numerical error.

prompt [320] input ids, tokens [64] greedy continuation, logits [383,1024]
next-token scores after prompt + tokens[:-1], positions [5] zero-based indices
into those rows. All remaining arrays have a leading axis of 5 (positions),
followed by the shapes below. Names with -L have a zero-based layer suffix.
All ten layers unless qualified. Graph-only entries are marked *.

engram_ids-L [24] hash row indices, engram_rows-L* [768] gathered embeddings,
engram_kv-L [320] four keys and a value, engram_dot-L / engram_gate-L [4]
scaled match and gate, engram_out-L [4,64] updated streams (L=1,2).
hc_attn_pre-L / attn_norm-L [64] mixed attention input before / after RMSNorm.
qr_norm-L [32] normalized query latent, q-L [4,64] rotated query heads,
kv-L [64] rotated local key/value, comp_latent-L [64] newest compressed
latent before rotation (L=2,6). All sampled positions close a ratio-2 row.
idx_score-L [256 for L=2, 512 for L=6,8] padded index scores,
comp_top_k_sorted-L [8] chosen row ids (L=2,6,8), cand_block_score-6 [128]
padded block scores. attn_derope-L [4,64] inverse-rotated heads,
attn_out-L [64] projected attention, hc_attn_post-L [4,64] updated streams.
hc_ffn_pre-L / ffn_norm-L [64] mixed FFN input before / after RMSNorm.
moe.x-L [64] rounded expert input, moe.logits-L [384] router logits,
moe.experts-L / moe.weights-L [6] selected ids / coefficients in routing order,
moe.routed-L* [6,64] individual outputs, moe.shared-L* [64] shared output,
moe.out-L [64] combined expert result, l_out-L [4,64] final layer streams.
hc_out / result_norm [64] head input before / after final RMSNorm.
"""
from collections import namedtuple
from pathlib import Path
import struct

import numpy as np


class _Reader:
    def __init__(self, path, magic):
        self.data = memoryview(Path(path).read_bytes())
        if self.take(len(magic)) != magic:
            raise ValueError(f"{path}: expected {magic!r}")

    def take(self, n):
        if n > len(self.data):
            raise ValueError("truncated record")
        value, self.data = self.data[:n], self.data[n:]
        return value

    def number(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self, fmt="I"):
        return bytes(self.take(self.number(fmt))).decode()

    def value(self, kind):
        if kind == 8:
            return self.string("Q")
        if kind == 9:
            item = self.number("I")
            return [self.value(item) for _ in range(self.number("Q"))]
        return self.number("BbHhIif?xxQqd"[kind])


def _bf16(data):
    return (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)


def _mxfp4(data):
    blocks = np.frombuffer(data, np.uint8).reshape(-1, 17)
    scale = blocks[:, :1].astype(np.int16)
    codes = blocks[:, 1:]
    codes = np.concatenate((codes & 15, codes >> 4), axis=1)
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    values = np.concatenate((table, -table))[codes]
    return np.where(scale == 255, np.nan, np.ldexp(values, scale - 127))


def read_gguf(path):
    """Eagerly decode a GGUF v3 fixture (not the full checkpoint)."""
    r = _Reader(path, b"GGUF\x03\0\0\0")
    count = r.number("Q")
    meta = {r.string("Q"): r.value(r.number("I")) for _ in range(r.number("Q"))}
    entries = {}
    for _ in range(count):
        name = r.string("Q")
        shape = tuple(r.number("Q") for _ in range(r.number("I")))[::-1]
        entries[name] = shape, r.number("I"), r.number("Q")
    r.take((len(r.data) - Path(path).stat().st_size) % meta.get("general.alignment", 32))
    weights = {}
    for name, (shape, kind, offset) in entries.items():
        n = int(np.prod(shape))
        if kind == 0:
            x = np.frombuffer(r.data, "<f4", n, offset)
        elif kind == 30:
            x = _bf16(r.data[offset:offset + 2*n])
        elif kind == 39 and n % 32 == 0:
            x = _mxfp4(r.data[offset:offset + 17*(n//32)])
        else:
            raise ValueError(f"{name}: unsupported GGML type {kind} or shape {shape}")
        weights[name] = x.reshape(shape)
    return meta, weights


Record = namedtuple("Record", "name op kind sources params data")


def read_dump(path):
    """Keep all four axes (ne3, ne2, ne1, ne0). Empty payloads give data=None."""
    r = _Reader(path, b"BBDUMP2\n")
    types = dict(f32="<f4", f16="<f2", i32="<i4", i64="<i8", u16="<u2")
    while r.data:
        name, op, kind = r.string(), r.string(), r.string()
        sources = tuple(r.string() for _ in range(r.number("I")))
        params = bytes(r.take(64))
        shape = struct.unpack("<4q", r.take(32))[::-1]
        raw = r.take(r.number("Q"))
        data = None
        if raw:
            x = _bf16(raw) if kind == "bf16" else np.frombuffer(raw, types[kind])
            data = x.reshape(shape)
        yield Record(name, op, kind, sources, params, data)


def prompt_ids(name, codec=None):
    """Rebuild a greedy proof input of the CPU engine with reasoning effort max (100).

    Install blood/serve requirements and run python -m blood.serve download.
    Both were sent as the needle case of blood.serve.bench, including session_prompt(0).
    """
    from blood.colab.hybrid import proof_prompts as proof
    from blood.serve.bench import needle_prompt, session_prompt
    from blood.serve.encoding_bridge import DeepSeekCodec

    codec = codec or DeepSeekCodec()
    if name == "short":
        text = proof.ENGRAM_PROMPT
    elif name == "long_210000":
        text, _ = needle_prompt(proof.NEEDLE, "max", codec)
        if not text.endswith(proof.ASKED):
            raise ValueError("the needle question of blood.serve.bench changed")
        text = text.removesuffix(proof.ASKED) + proof.QUESTION
    else:
        raise ValueError(name)
    messages = [dict(role="system", content=session_prompt(0)), dict(role="user", content=text)]
    return codec.encode_chat(messages, reasoning_effort="max")[1]


def metrics(ref, got, tolerance, positions=None, logits=False):
    """Absolute relative error with a 1e-8 floor. Identical masked infinities match."""
    a, b = np.atleast_1d(ref).astype(float), np.atleast_1d(got).astype(float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} != {b.shape}")
    with np.errstate(invalid="ignore"):
        rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-8)
    rel[a == b] = 0
    rel[~np.isfinite(rel)] = np.inf
    bad = np.flatnonzero((rel > tolerance).reshape(len(a), -1).any(1))
    first = None
    if bad.size:
        first = int(bad[0] if positions is None else positions[bad[0]])
    top1 = np.mean(a.argmax(-1) == b.argmax(-1)) if a.ndim > 1 else np.mean(a == b)
    result = dict(max_rel=rel.max(), mean_rel=rel.mean(), first=first, top1=top1)
    if logits:
        def logprob(x):
            z = x - x.max(axis=-1, keepdims=True)
            return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        p, q = logprob(a), logprob(b)
        with np.errstate(invalid="ignore"):
            terms = np.where(np.isneginf(p), 0, np.exp(p) * (p - q))
        result["kl"] = terms.sum(-1).mean()
    return result


def compare(a, b, tolerance=1e-3):
    """Report A as the reference. KL is mean D_KL(A || B) in nats per row."""
    with np.load(a) as ref, np.load(b) as got:
        if "positions" in ref and "positions" in got:
            np.testing.assert_array_equal(ref["positions"], got["positions"])
        for key in sorted(set(ref) | set(got)):
            if key not in ref or key not in got:
                print(key, "missing in", a if key not in ref else b)
                continue
            x, y = ref[key], got[key]
            positions = None
            if key not in ("prompt", "tokens", "positions", "logits") and "positions" in ref:
                if x.ndim and len(x) == len(ref["positions"]):
                    positions = ref["positions"]
            if x.shape != y.shape:
                raise ValueError(f"{key}: {x.shape} != {y.shape}")
            scores = metrics(x, y, tolerance, positions, key == "logits" or key.startswith("moe.logits-"))
            print(key, *(f"{k}={v:.8g}" if v is not None else f"{k}=-" for k, v in scores.items()))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=compare.__doc__)
    parser.add_argument("command", choices=["compare"])
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()
    compare(args.reference, args.candidate, args.tol)
