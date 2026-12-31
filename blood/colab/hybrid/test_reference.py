import contextlib
import hashlib
import io
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from . import reference as ref


class ReferenceTest(unittest.TestCase):
    def test_compare(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root)/"a.npz", Path(root)/"b.npz"
            np.savez(a, positions=[31, 63], node=[[1., -np.inf], [2., 0]], logits=[[1., 0.], [0., 1.]])
            np.savez(b, positions=[31, 63], node=[[1., -np.inf], [3., 0]], logits=[[0., 1.], [0., 1.]])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ref.compare(a, b)
            self.assertIn("node max_rel=0.5 mean_rel=0.125 first=63 top1=1", out.getvalue())
            self.assertIn("first=0 top1=0.5 kl=0.23105858", out.getvalue())

    def test_dump(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"decode0.bin"
            header = b"".join(struct.pack("<I", len(s))+s for s in (b"x", b"moe", b"bf16"))
            record = header + bytes(4+64) + struct.pack("<4qQHH", 2, 1, 1, 1, 4, 0x3f80, 0xc000)
            path.write_bytes(b"BBDUMP2\n"+record*2)
            x, y = ref.read_dump(path)
            self.assertEqual(x.name, y.name)
            np.testing.assert_array_equal(x.data, [[[[1., -2.]]]])

    def test_gguf(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"fixture.gguf"
            data = struct.pack("<4sIQQ", b"GGUF", 3, 3, 0)
            for i, (kind, n) in enumerate([(0, 1), (30, 1), (39, 32)]):
                data += struct.pack("<QcIQIQ", 1, bytes([97+i]), 1, n, kind, i*32)
            path.write_bytes(data + bytes(-len(data)%32) + struct.pack("<f28xH30x", 3., 0x4000)
                             + bytes([128]) + bytes([0xf1])*16)
            _, w = ref.read_gguf(path)
            np.testing.assert_array_equal(w["a"], [3.])
            np.testing.assert_array_equal(w["b"], [2.])
            np.testing.assert_array_equal(w["c"], [1.]*16 + [-12.]*16)

    @unittest.skipUnless((Path(__file__).resolve().parents[2]/"serve/.tokenizer/tokenizer.json").exists(),
                         "run python -m blood.serve.download_tokenizer for Phase 5 prompt tests")
    def test_prompt_ids(self):
        for name, n, digest in [
            ("short", 59, "cad02ea3a0a9ad94aa57ab5796af4666ec0492d9a96fd096c0c4aa31864fda73"),
            ("long_210000", 210184, "576051fee58284e1b99276dcbba60257149a466ddf52b3973380d30c60a23921"),
        ]:
            with self.subTest(name=name):
                ids = np.asarray(ref.prompt_ids(name), dtype="<i4")
                self.assertEqual(len(ids), n)
                self.assertEqual(hashlib.sha256(ids.tobytes()).hexdigest(), digest)
