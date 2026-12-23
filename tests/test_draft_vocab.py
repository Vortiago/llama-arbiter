"""The draft-vocabulary trim: tools/slot-token-counts.py counts the tokens of
saved slot files, tools/gguf-add-d2t.py writes a copy of an MTP GGUF with a
d2t tensor and a draft head cut from output.weight, and
tools/gguf-d2t-shard.py writes only these two tensors, as a shard.
"""
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent / "tools"
PTQ1_0 = 143          # 28 bytes per block of 128
I32 = 26


def gguf_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, n_embd, n_vocab, extra_kv=()):
    """A tiny qwen35 GGUF: one F32 layer tensor and a PTQ1_0 output.weight
    whose row r is filled with the byte r % 256."""
    kvs = [("general.architecture", 8, "qwen35"), ("qwen35.block_count", 4, 2),
           ("qwen35.nextn_predict_layers", 4, 1), *extra_kv]
    row_bytes = n_embd // 128 * 28
    tensors = [("blk.0.ffn_up.weight", [n_embd, 3], 0, b"\x01" * (4 * n_embd * 3)),
               ("output.weight", [n_embd, n_vocab], PTQ1_0,
                b"".join(bytes([r % 256]) * row_bytes for r in range(n_vocab)))]
    h = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, t, v in kvs:
        h += gguf_str(k) + struct.pack("<I", t)
        if t == 8:
            h += gguf_str(v)
        elif t == 9:
            h += struct.pack("<IQ", 8, len(v)) + b"".join(gguf_str(x) for x in v)
        else:
            h += struct.pack("<I", v)
    off = 0
    for name, dims, ty, data in tensors:
        h += gguf_str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        h += struct.pack("<IQ", ty, off)
        off += (len(data) + 31) // 32 * 32
    h += b"\0" * (-len(h) % 32)
    body = b"".join(d + b"\0" * (-len(d) % 32) for _, _, _, d in tensors)
    Path(path).write_bytes(h + body)


def read_gguf(path):
    f = open(path, "rb")
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
    rs = lambda: f.read(u("Q")).decode()
    assert f.read(4) == b"GGUF"
    u("I"); nt = u("Q"); nkv = u("Q")
    kv = {}
    for _ in range(nkv):
        k = rs(); t = u("I")
        if t == 8:
            kv[k] = rs()
        elif t == 9:
            et = u("I"); kv[k] = [rs() for _ in range(u("Q"))]
        else:
            kv[k] = u("I")
    tensors = {}
    for _ in range(nt):
        name = rs(); dims = [u("Q") for _ in range(u("I"))]; ty = u("I"); off = u("Q")
        tensors[name] = (dims, ty, off)
    start = (f.tell() + 31) // 32 * 32
    data = open(path, "rb").read()
    return kv, tensors, lambda name, n: data[start + tensors[name][2]:start + tensors[name][2] + n]


class AddD2t(unittest.TestCase):

    def run_tool(self, counts, n_draft, extra_kv=()):
        d = Path(tempfile.mkdtemp())
        write_gguf(d / "in.gguf", 256, 300, extra_kv)
        (d / "counts.txt").write_text("".join(f"{t} {c}\n" for t, c in counts))
        subprocess.run([sys.executable, TOOLS / "gguf-add-d2t.py", d / "in.gguf", d / "out.gguf",
                        d / "counts.txt", str(n_draft)], check=True, capture_output=True)
        return read_gguf(d / "out.gguf")

    def test_draft_vocab_is_the_most_frequent_ids_filled_with_the_lowest(self):
        kv, tensors, data = self.run_tool([(299, 9), (7, 5), (150, 2), (3, 1)], 6)
        self.assertEqual(tensors["d2t"][:2], ([6], I32))
        self.assertEqual(struct.unpack("<6i", data("d2t", 24)), (0, 1, 3, 7, 150, 299))

    def test_draft_head_rows_are_the_output_rows_of_d2t(self):
        kv, tensors, data = self.run_tool([(299, 9), (7, 5)], 4)
        dims, ty, _ = tensors["blk.1.nextn.shared_head_head.weight"]
        self.assertEqual((dims, ty), ([256, 4], PTQ1_0))
        head = data("blk.1.nextn.shared_head_head.weight", 4 * 56)
        self.assertEqual([head[i * 56] for i in range(4)], [0, 1, 7, 299 % 256])
        self.assertEqual(data("blk.0.ffn_up.weight", 4), b"\x01" * 4)

    def test_folded_output_makes_a_folded_draft_head(self):
        kv, _, _ = self.run_tool([(5, 1)], 2, [("prism.hadamard.weight_names", 9, ["output.weight"])])
        self.assertEqual(kv["prism.hadamard.weight_names"],
                         ["output.weight", "blk.1.nextn.shared_head_head.weight"])


class D2tShard(unittest.TestCase):

    def run_tool(self, counts, n_draft, check=True, extra_kv=(), cut=0):
        d = Path(tempfile.mkdtemp())
        write_gguf(d / "model.gguf", 256, 300, extra_kv)
        if cut:
            (d / "model.gguf").write_bytes((d / "model.gguf").read_bytes()[:-cut])
        for i, c in enumerate(counts):
            (d / f"counts{i}.txt").write_text("".join(f"{t} {n}\n" for t, n in c))
        before = (d / "model.gguf").read_bytes()
        r = subprocess.run([sys.executable, TOOLS / "gguf-d2t-shard.py", d / "model.gguf", d / "shard.gguf",
                            str(n_draft), "1", *(d / f"counts{i}.txt" for i in range(len(counts)))],
                           check=check, capture_output=True, text=True)
        self.assertEqual((d / "model.gguf").read_bytes(), before)
        return r if not check else read_gguf(d / "shard.gguf")

    def test_the_shard_holds_only_the_map_and_the_rows_of_its_tokens(self):
        kv, tensors, data = self.run_tool([[(299, 9), (7, 5)]], 4)
        self.assertEqual((kv, set(tensors)), ({}, {"d2t", "blk.1.nextn.shared_head_head.weight"}))
        self.assertEqual(tensors["d2t"][:2], ([4], I32))
        self.assertEqual(struct.unpack("<4i", data("d2t", 16)), (0, 1, 7, 299))
        self.assertEqual(tensors["blk.1.nextn.shared_head_head.weight"][:2], ([256, 4], PTQ1_0))
        head = data("blk.1.nextn.shared_head_head.weight", 4 * 56)
        self.assertEqual([head[i * 56] for i in range(4)], [0, 1, 7, 299 % 256])

    def test_counts_of_several_files_are_added(self):
        _, _, data = self.run_tool([[(10, 5), (20, 4)], [(30, 3), (20, 4)]], 2)
        self.assertEqual(struct.unpack("<2i", data("d2t", 8)), (10, 20))

    def test_more_draft_tokens_than_the_vocabulary_has_is_an_error(self):
        self.assert_stops(self.run_tool([[(1, 1)]], 301, check=False), "300")

    def test_a_folded_output_is_an_error(self):
        r = self.run_tool([[(1, 1)]], 2, check=False,
                          extra_kv=[("prism.hadamard.weight_names", 9, ["blk.0.ffn_up.weight", "output.weight"])])
        self.assert_stops(r, "gguf-add-d2t.py")

    def test_no_counted_token_is_an_error(self):
        for counts in ([], [[]], [[(300, 5)]]):
            self.assert_stops(self.run_tool(counts, 2, check=False), "no counted token")

    def test_a_model_file_that_ends_too_early_is_an_error(self):
        self.assert_stops(self.run_tool([[(299, 1)]], 2, check=False, cut=60), "model.gguf")

    def assert_stops(self, r, message):
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(message, r.stderr)


class SlotTokenCounts(unittest.TestCase):

    def test_counts_tokens_of_every_slot_file_most_frequent_first(self):
        d = Path(tempfile.mkdtemp())
        for name, toks in (("a.bin", [5, 5, 9, -1]), ("b.bin", [9, 9, 2])):
            (d / name).write_bytes(struct.pack("<III", 0x67677371, 4, len(toks))
                                   + struct.pack(f"<{len(toks)}i", *toks) + b"state")
        (d / "junk.bin").write_bytes(b"not a slot file")
        out = subprocess.run([sys.executable, TOOLS / "slot-token-counts.py", d],
                             check=True, capture_output=True, text=True).stdout
        self.assertEqual(out.split("\n")[:3], ["9 3", "5 2", "2 1"])


if __name__ == "__main__":
    unittest.main()
