#!/usr/bin/env python3
"""Put the page cache of model files on one NUMA node.

    place-pages.py <node> <file> ...

Run it under `numactl --membind=<node>`, as prime does. It maps each file and
reads in every page that is not cached: those come from disk onto the node.
Then it moves every cached page that is on another node. A read alone never
moves a page, so a copy read while its node was full kept part of its pages
on the other node: Qwen4 generated 12% slower for it (the test machine, 11 Dec 2026).

A page another process maps stays where it is: start the server after this.
"""
import ctypes
import os
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor

PAGE = os.sysconf("SC_PAGE_SIZE")
BATCH = 1 << 16                     # pages per chunk: 256 MiB
THREADS = 16
PROT_READ, MAP_SHARED = 1, 1
MADV_POPULATE_READ = 22             # Linux 5.14
MPOL_MF_MOVE = 2
SYS_MOVE_PAGES = 279                # x86_64

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.syscall.restype = ctypes.c_long


def read_in(addr, size):
    """Fault in every page of the mapping: what is not cached is read."""
    if libc.madvise(addr, size, MADV_POPULATE_READ) == 0:
        return
    # An older kernel: touch one byte a page.
    byte = ctypes.c_char
    for offset in range(0, size, PAGE):
        byte.from_address(addr + offset).value


def place(node, path, pool):
    """Place one file: chunks of BATCH pages, each read in and moved in a
    thread of `pool`. madvise and move_pages release the GIL."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size == 0:
            return 0, 0
        addr = libc.mmap(None, size, PROT_READ, MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f"mmap {path}")
    finally:
        os.close(fd)

    def chunk(first):
        end = min(first + BATCH * PAGE, addr + size)
        read_in(first, end - first)
        pages = array("Q", range(first, end, PAGE))
        count = len(pages)
        nodes = array("i", [node]) * count
        status = array("i", [0]) * count
        done = libc.syscall(
            SYS_MOVE_PAGES, 0, ctypes.c_ulong(count),
            (ctypes.c_uint64 * count).from_buffer(pages),
            (ctypes.c_int * count).from_buffer(nodes),
            (ctypes.c_int * count).from_buffer(status), MPOL_MF_MOVE)
        if done < 0:
            raise OSError(ctypes.get_errno(), f"move_pages {path}")
        return sum(1 for s in status if s == node), count

    try:
        counts = list(pool.map(chunk, range(addr, addr + size, BATCH * PAGE)))
        return sum(c[0] for c in counts), sum(c[1] for c in counts)
    finally:
        libc.munmap(addr, size)


def main():
    node = int(sys.argv[1])
    with ThreadPoolExecutor(THREADS) as pool:
        for path in sys.argv[2:]:
            on, total = place(node, path, pool)
            print(f"{path}: {on}/{total} pages on node {node}", flush=True)


if __name__ == "__main__":
    main()
