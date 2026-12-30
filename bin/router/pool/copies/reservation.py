"""The park reservation: the right to save one conversation from one slot."""

from dataclasses import dataclass
from ...identity import copy_is_current, copy_will_do, worth_keeping


@dataclass(frozen=True)
class SweepPark:
    """The router parks a conversation no turn holds. `allowed` is its rule:
    the record is idle on the backend, worth a copy, and no other park holds
    it."""

    name: str
    fresh: bool         # refuse a copy that is already of this turn
    queued: bool        # it runs later: check the slot and generation again
    keeps_close: bool   # keep a copy park_min_new_tokens says will do
    hold = True         # set `parking`, and refuse one already set
    settle = True       # the copy leaves the page cache

    def permits(self, pool, conv, record, be):
        return allowed(pool, conv, record, be, self)


@dataclass(frozen=True)
class OwnerPark:
    """A turn parks its own conversation. The turn owns the record, so the
    idle and worth rules do not apply."""

    name: str
    fresh: bool         # refuse a copy that is already of this turn
    hold: bool          # False: the turn's lease holds the slot all through
    settle: bool        # False: a restore reads the copy at once
    queued = False

    def permits(self, pool, conv, record, be):
        if self.hold and record.get("parking"):
            return False
        return not (self.fresh and copy_is_current(record))


# Before a request lands (ensure_parked), and at a stop or a drain (park_all).
SWEEP = SweepPark("sweep", fresh=True, queued=False, keeps_close=True)
# After the reply, on the worker (park_later).
LATER = SweepPark("later", fresh=False, queued=True, keeps_close=False)
# What a read the client gave up on got through (park_partial). It can run
# after the turn released its slot, so it holds the record.
PARTIAL = OwnerPark("partial", fresh=True, hold=True, settle=True)
# The read a handoff carries to a generator.
CARRY = OwnerPark("carry", fresh=False, hold=False, settle=False)


@dataclass(frozen=True)
class Reservation:
    """A save of `conv` from `slot` on `be`, that Copies.save can write."""

    conv: str
    be: dict
    slot: int
    policy: SweepPark | OwnerPark
    generation: int         # the backend's restart count at the reservation


def _idle(pool, conv, record, be):
    """No turn uses the record, and it is on `be`."""
    return (not pool.ledger.in_flight(conv)
            and record.get("backend") == be["name"])


def allowed(pool, conv, record, be, park):
    """The rule for a sweep park of this record on `be`. Held under the
    lock."""
    if record.get("parking"):
        return False        # a copy is running: two of them write one file
    if park.fresh and copy_is_current(record):
        return False        # a save from a slot it has left deletes the copy
    if park.keeps_close and copy_will_do(record, pool.tuning):
        return False        # the next turn loads it and reads the rest
    if not worth_keeping(record, pool.tuning):
        return False
    return _idle(pool, conv, record, be)


def reserve(pool, conv, be, policy, slot=None):
    """Check the policy's rules and, when they hold, hold the record still.
    `slot` None reads the slot from the record. Returns a Reservation, or
    None. Held under the lock."""
    record = pool.pins.get(conv) if conv else None
    if record is None:
        return None
    slot = record.get("slot") if slot is None else slot
    if slot is None or not policy.permits(pool, conv, record, be):
        return None
    if policy.hold:
        record["parking"] = True
    return Reservation(conv, be, slot, policy, pool.ledger.generation(be))


def still_good(pool, reservation):
    """For a queued save: the record still names the slot, no turn uses it,
    and the backend has not restarted. take_slot can give the slot to another
    conversation while the job waits, and a restart keeps the record's slot
    claim. Held under the lock."""
    if not reservation.policy.queued:
        return True
    record = pool.pins.get(reservation.conv)
    be = reservation.be
    return (record is not None and _idle(pool, reservation.conv, record, be)
            and record.get("slot") == reservation.slot
            and reservation.generation == pool.ledger.generation(be))


def let_go(pool, reservation):
    """The save is over, or was skipped. Held under the lock.

    Cleared whatever happened, and whatever turn the record is on now. Every
    path that starts a copy refuses one already running, so this save is the
    one that set it. Left set, it refuses every later copy of this
    conversation for the life of the process."""
    record = pool.pins.get(reservation.conv)
    if record:
        record["parking"] = False
