#!/usr/bin/env python3
"""Count the tokens in saved slot files: what the router's conversations
really hold. Prints "<token id> <count>" lines, most frequent first, for
tools/gguf-add-d2t.py.

  tools/slot-token-counts.py <slot dir>... > counts.txt

A slot file starts with u32 magic 'ggsq', u32 version, u32 n_tokens, then
n_tokens int32 ids (-1 is media). Other files are skipped.
"""
import collections
import pathlib
import struct
import sys

MAGIC = 0x67677371

counts = collections.Counter()
for d in sys.argv[1:]:
    for p in sorted(pathlib.Path(d).rglob("*")):
        if not p.is_file():
            continue
        with open(p, "rb") as f:
            head = f.read(12)
            if len(head) < 12:
                continue
            magic, _, n = struct.unpack("<III", head)
            if magic != MAGIC:
                continue
            body = f.read(4 * n)
            if len(body) < 4 * n:
                continue
        counts.update(t for t in struct.unpack(f"<{n}i", body) if t >= 0)
for t, c in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
    print(t, c)
