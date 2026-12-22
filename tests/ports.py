"""Free ports for the tests' own servers."""
import random
import socket


def is_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def free_ports(count):
    """The first of `count` free ports in a row. Each backend and reader takes the next one.

    Below the kernel's ephemeral range, so another test's stub with port 0 never lands there.
    """
    for first in random.sample(range(20000, 30000, 8), 200):
        if all(is_free(first + k) for k in range(count)):
            return first
    raise RuntimeError(f"expected {count} free ports in a row, found none")
