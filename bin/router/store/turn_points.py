"""What one turn measures, and every kept turn of a model as columns, for
the dashboard's dots.

A turn row is the tuple ModelStats keeps:
(ts, read, cached, out, tg, pre_ms, client, started, ctx, wait).
"""

import bisect

# A turn too short to measure says more about overhead than about speed.
# Qwen4 on 9-10 Dec 2026: reads under 256 tokens ran at about 70 tok/s, reads
# of 256 or more at 255-300 tok/s.
MIN_READ = 256
MIN_GEN = 16


def write_rate(out, tg):
    """Tokens a second the turn wrote, or None when it wrote too few."""
    return tg if out >= MIN_GEN and tg else None


def read_rate(read, pre_ms):
    """Tokens a second the turn read, or None when it read too few."""
    return read / pre_ms * 1000 if read >= MIN_READ and pre_ms else None


def wait_of(row):
    """Seconds the turn waited, card and swaps included, or None. wait_ms
    holds the whole wait; an older row has only waited, the wait for a
    backend."""
    if row.get("wait_ms") is not None:
        return row["wait_ms"] / 1000
    return row.get("waited")


def _round(value):
    return None if value is None else round(value, 1)


def columns(name, rows, start):
    """The turns of `rows` from `start` on, one list per field. `t` is
    whole seconds since `start`."""
    t, write, read, ctx, wait = [], [], [], [], []
    for ts, n_read, _, out, tg, pre_ms, _, _, n_ctx, n_wait in rows[
            bisect.bisect_left(rows, (start,)):]:
        t.append(int(ts - start))
        write.append(_round(write_rate(out, tg)))
        read.append(_round(read_rate(n_read, pre_ms)))
        ctx.append(n_ctx)
        wait.append(_round(n_wait))
    return {"name": name, "t": t, "write": write, "read": read, "ctx": ctx, "wait": wait}
