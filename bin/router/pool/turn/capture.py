"""What a client sent, written down for comparing two turns offline."""

import time

from ...identity import short_key


def capture(directory, conv, body, keep):
    """Write one request body down, for comparing two turns offline. Kept
    per conversation, so a busy client cannot crowd out a quiet one."""
    if directory is None:
        return
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tag = short_key(conv).replace("/", "_")
        name = f"{time.time_ns()}-{tag}.json"
        (directory / name).write_bytes(body)
        kept = sorted(directory.glob(f"*-{tag}.json"))
        # max: a negative bound counts from the end and would keep fewer.
        for spent in kept[:max(0, len(kept) - keep)]:
            spent.unlink(missing_ok=True)
    except OSError as err:
        print(f"[router] could not write the capture: {err}", flush=True)
