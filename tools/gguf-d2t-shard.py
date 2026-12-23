#!/usr/bin/env python3
"""Write a GGUF shard that holds only a trimmed MTP draft head, for --shard.

tools/gguf-d2t-shard.py <model.gguf that holds output.weight> <out.gguf> <n_draft> <mtp layer> <counts.txt>...

counts.txt: lines "<token id> <count>" (tools/slot-token-counts.py). Counts of
all files are added. The draft vocabulary is the n_draft most frequent ids,
filled up with the lowest ids not in it, then sorted. The shard holds:
  d2t                                    I32 [n_draft], target id of each draft row
  blk.<L>.nextn.shared_head_head.weight  the output.weight rows of those ids
The model files are not changed.
"""
import collections
import struct
import sys

BLOCK = {143: (128, 28), 8: (32, 34), 0: (1, 4), 1: (1, 2), 30: (1, 2)}  # PTQ1_0, Q8_0, F32, F16, BF16: (elements, bytes) per block
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_header(path):
    f = open(path, "rb")
    u = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]
    rstr = lambda: f.read(u("Q")).decode()

    def skip(t):
        if t == 8:
            rstr()
        elif t == 9:
            et, n = u("I"), u("Q")
            for _ in range(n):
                skip(et)
        else:
            f.seek(struct.calcsize(SC[t]), 1)

    assert f.read(4) == b"GGUF"
    u("I")
    nt, nkv = u("Q"), u("Q")
    align, folded = 32, []
    for _ in range(nkv):
        k, t = rstr(), u("I")
        if k == "general.alignment":
            align = u("I")
        elif k == "prism.hadamard.weight_names":
            u("I")
            folded = [rstr() for _ in range(u("Q"))]
        else:
            skip(t)
    tensors = {}
    for _ in range(nt):
        name = rstr()
        dims = [u("Q") for _ in range(u("I"))]
        tensors[name] = (dims, u("I"), u("Q"))
    data = (f.tell() + align - 1) // align * align
    return f, tensors, data, folded


def main():
    src, dst, n_draft, layer = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    counts = collections.Counter()
    for p in sys.argv[5:]:
        for line in open(p):
            tid, c = line.split()
            counts[int(tid)] += int(c)

    f, tensors, data, folded = read_header(src)
    if "output.weight" in folded:
        sys.exit(f"the rows of output.weight in {src} are folded: use gguf-add-d2t.py, a shard cannot say that its head is")
    dims, ty, off = tensors["output.weight"]
    n_embd, n_vocab = dims
    el, by = BLOCK[ty]
    row = n_embd // el * by
    if n_draft > n_vocab:
        sys.exit(f"expected at most {n_vocab} draft tokens, got {n_draft}")

    ids = [t for t, _ in counts.most_common() if 0 <= t < n_vocab][:n_draft]
    if not ids:
        sys.exit(f"no counted token is in the vocabulary of {n_vocab}: check the counts files")
    have = set(ids)
    t = 0
    while len(ids) < n_draft:
        if t not in have:
            ids.append(t)
        t += 1
    ids.sort()
    seen = sum(counts[i] for i in ids) / max(1, sum(counts.values()))
    print(f"draft vocab {n_draft} of {n_vocab}: covers {seen:.4%} of {sum(counts.values())} counted tokens", file=sys.stderr)

    head = bytearray()
    for i in ids:
        f.seek(data + off + i * row)
        b = f.read(row)
        if len(b) != row:
            sys.exit(f"{src} ends inside output.weight, at token {i}")
        head += b
    d2t = struct.pack(f"<{n_draft}i", *ids)

    align = 32
    pad = lambda n: (align - n % align) % align
    wstr = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    name_head = f"blk.{layer}.nextn.shared_head_head.weight"
    infos = [("d2t", [n_draft], 26, d2t), (name_head, [n_embd, n_draft], ty, bytes(head))]
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(infos), 0))
    o = 0
    for name, d, t_, blob in infos:
        out += wstr(name) + struct.pack("<I", len(d)) + b"".join(struct.pack("<Q", x) for x in d) + struct.pack("<IQ", t_, o)
        o += len(blob) + pad(len(blob))
    out += b"\0" * pad(len(out))
    for _, _, _, blob in infos:
        out += blob + b"\0" * pad(len(blob))
    open(dst, "wb").write(out)
    print(f"wrote {dst}: {len(out)} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
