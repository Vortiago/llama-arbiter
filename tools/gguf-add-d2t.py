#!/usr/bin/env python3
"""Copy a qwen35 MTP GGUF and add a trimmed draft head.

tools/gguf-add-d2t.py <in.gguf> <out.gguf> <token-counts.txt> <n_draft>

token-counts.txt: lines "<token id> <count>", most frequent first, as
tools/slot-token-counts.py writes them. The draft
vocabulary is the n_draft most frequent ids, filled up with the lowest ids
that are not in it. Adds:
  d2t                                    I32 [n_draft], target id of each draft row
  blk.<L>.nextn.shared_head_head.weight  the output.weight rows of those ids
and lists the new head in prism.hadamard.weight_names, because the rows of
output.weight are stored folded.
"""
import struct
import sys

GGML_TYPE_I32 = 26
BLOCK = {143: (128, 28), 2: (32, 18), 8: (32, 34), 0: (1, 4), 1: (1, 2)}  # type: (elements, bytes) per block


def main():
    src, dst, counts, n_draft = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    f = open(src, "rb")

    def rd(n):
        b = f.read(n)
        assert len(b) == n
        return b

    def u(fmt):
        return struct.unpack("<" + fmt, rd(struct.calcsize(fmt)))[0]

    def rstr():
        n = u("Q")
        return rd(n).decode()

    SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rval(t):
        if t == 8:
            return rstr()
        if t == 9:
            et = u("I")
            n = u("Q")
            return (et, [rval(et) for _ in range(n)])
        return u(SC[t])

    def wstr(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    def wval(t, v):
        if t == 8:
            return wstr(v)
        if t == 9:
            et, items = v
            return struct.pack("<IQ", et, len(items)) + b"".join(wval(et, x) for x in items)
        return struct.pack("<" + SC[t], v)

    assert rd(4) == b"GGUF"
    version = u("I")
    n_tensors = u("Q")
    n_kv = u("Q")
    kvs = []
    for _ in range(n_kv):
        k = rstr()
        t = u("I")
        kvs.append([k, t, rval(t)])
    kv = {k: (t, v) for k, t, v in kvs}
    align = kv.get("general.alignment", (4, 32))[1]
    arch = kv["general.architecture"][1]
    n_layer = kv[f"{arch}.block_count"][1]
    n_nextn = kv.get(f"{arch}.nextn_predict_layers", (4, 0))[1]
    assert n_nextn == 1, "one NextN layer expected"
    mtp_layer = n_layer - n_nextn

    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        nd = u("I")
        dims = [u("Q") for _ in range(nd)]
        ty = u("I")
        off = u("Q")
        tensors.append([name, dims, ty, off])
    data_start = (f.tell() + align - 1) // align * align
    names = {t[0] for t in tensors}
    head_name = f"blk.{mtp_layer}.nextn.shared_head_head.weight"
    assert "d2t" not in names and head_name not in names, "already trimmed"

    out_t = next(t for t in tensors if t[0] == "output.weight")
    n_embd, n_vocab = out_t[1]
    per, bsz = BLOCK[out_t[2]]
    row_bytes = n_embd // per * bsz

    ranked = [int(line.split()[0]) for line in open(counts) if line.strip()]
    chosen = set(ranked[:n_draft])
    tid = 0
    while len(chosen) < n_draft:
        chosen.add(tid)
        tid += 1
    d2t = sorted(chosen)
    assert len(d2t) == n_draft and d2t[-1] < n_vocab

    def nbytes(t):
        n = 1
        for d in t[1]:
            n *= d
        per, bsz = BLOCK[t[2]]
        return n // per * bsz

    for k_ in kvs:
        if k_[0] == "prism.hadamard.weight_names":
            et, items = k_[2]
            k_[2] = (et, items + [head_name])

    layout = []
    off = 0
    for t in tensors:
        layout.append((t[0], t[1], t[2], off, ("copy", t[3], nbytes(t))))
        off = (off + nbytes(t) + align - 1) // align * align
    layout.append(("d2t", [n_draft], GGML_TYPE_I32, off, ("d2t",)))
    off = (off + 4 * n_draft + align - 1) // align * align
    layout.append((head_name, [n_embd, n_draft], out_t[2], off, ("rows", out_t[3])))

    with open(dst, "wb") as o:
        h = b"GGUF" + struct.pack("<IQQ", version, len(layout), len(kvs))
        for k, t, v in kvs:
            h += wstr(k) + struct.pack("<I", t) + wval(t, v)
        for name, dims, ty, toff, _ in layout:
            h += wstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
            h += struct.pack("<IQ", ty, toff)
        h += b"\0" * ((len(h) + align - 1) // align * align - len(h))
        o.write(h)
        base = len(h)
        for name, dims, ty, toff, how in layout:
            o.write(b"\0" * (base + toff - o.tell()))
            if how[0] == "copy":
                f.seek(data_start + how[1])
                left = how[2]
                while left:
                    b = f.read(min(left, 64 << 20))
                    o.write(b)
                    left -= len(b)
            elif how[0] == "d2t":
                o.write(struct.pack(f"<{n_draft}i", *d2t))
            else:
                for t in d2t:
                    f.seek(data_start + how[1] + t * row_bytes)
                    o.write(rd(row_bytes))
    print(f"{dst}: {len(layout)} tensors, draft vocab {n_draft} of {n_vocab}, head {head_name} {n_draft * row_bytes / 2**20:.1f} MiB")


main()
