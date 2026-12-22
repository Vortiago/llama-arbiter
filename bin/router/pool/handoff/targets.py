"""Where a turn read on one backend may generate instead.

pref is the operator's order of where to generate, so a turn only moves
forward in it. Peers of one pref are equal places.
"""

from ...backends import generates


def ahead(backends, source, path=None):
    """Every backend that is a better place than `source` to generate this
    path, up or not, in pref order. A peer of the same pref is no better
    place. A source that may not generate this path takes any generator.
    Whether the target also reads does not matter."""
    may_stay = generates(source, path)
    return [be for be in sorted(backends, key=lambda b: b["pref"])
            if be is not source and generates(be, path)
            and not (may_stay and be["pref"] >= source["pref"])]


def eligible(backends, tokens, source, path=None):
    """Every backend a turn read on `source` may move to, up or not, in pref
    order: a better place, and big enough. Held under the lock."""
    return [be for be in ahead(backends, source, path) if tokens <= be["n_ctx"]]


def best(backends):
    """Those of the best pref, of backends in pref order."""
    return [be for be in backends if be["pref"] == backends[0]["pref"]]
