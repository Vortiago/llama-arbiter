#!/usr/bin/env python3
"""Copy a model file into RAM for one NUMA node.

    copy-pages.py <node> <source> <copy>

prime runs it under `numactl --membind=<node>` for each LLAMA_NUMA_MIRROR copy
that is missing, with the copy in /dev/shm: the node gets its own pages, and
no second copy sits on disk. The source must be cached on its own node first,
or this read pulls its missing pages onto this node.

The copy is written in parallel chunks to a temporary name and renamed at the
end, so a copy that stopped half way never looks complete. One stream wrote
1 GB/s into /dev/shm on the test machine, eight 5 GB/s (11 Dec 2026).
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

CHUNK = 64 << 20
STREAMS = 16


def copy(node, source, target):
    size = os.path.getsize(source)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    partial = f"{target}.partial"
    src = os.open(source, os.O_RDONLY)
    dst = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(dst, size)

        def one(offset):
            # pread and pwrite release the GIL: the streams run in parallel.
            end = min(offset + CHUNK, size)
            while offset < end:
                data = os.pread(src, end - offset, offset)
                if not data:
                    raise OSError(f"{source} ended at {offset} of {size}")
                os.pwrite(dst, data, offset)
                offset += len(data)

        with ThreadPoolExecutor(STREAMS) as pool:
            list(pool.map(one, range(0, size, CHUNK)))
        os.close(dst)
        dst = None
        os.rename(partial, target)
    except BaseException:
        if dst is not None:
            os.close(dst)
        os.unlink(partial)
        raise
    finally:
        os.close(src)
    print(f"{target}: {size} bytes on node {node}", flush=True)


def main():
    node, source, target = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    copy(node, source, target)


if __name__ == "__main__":
    main()
