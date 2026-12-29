"""The park reservation: the right to save one conversation from one slot."""

from dataclasses import dataclass
from ...identity import copy_is_current, worth_keeping


@dataclass(frozen=True)
class Policy:
    """Why a caller parks, and so which rules its reservation keeps."""

    name: str
    hold: bool      # set `parking`, and refuse one already set
    fresh: bool     # refuse a copy that is already of this turn
    worth: bool     # refuse a cache shorter to read than to copy
    idle: bool      # refuse a record a turn uses or another backend has
    recheck: bool   # queued: check the slot and the generation again
    settle: bool    # False: a restore reads the copy at once


# Before a request lands (ensure_parked), and at a stop or a drain (park_all).
SWEEP = Policy("sweep", hold=True, fresh=True, worth=True, idle=True,
               recheck=False, settle=True)
# What a read the client gave up on got through (park_partial). Its turn
# still holds the record, and the copy is worth the read it saves.
PARTIAL = Policy("partial", hold=True, fresh=True, worth=False, idle=False,
                 recheck=False, settle=True)
# After the reply, on the worker (park_later).
LATER = Policy("later", hold=True, fresh=False, worth=True, idle=False,
               recheck=True, settle=True)
# The read a handoff carries to a generator. The turn holds the record.
CARRY = Policy("carry", hold=False, fresh=False, worth=False, idle=False,
               recheck=False, settle=False)


@dataclass(frozen=True)
class Reservation:
    """A save of `conv` from `slot` on `be`, that Copies.save can write."""

    conv: str
    be: dict
    slot: int
    policy: Policy
    generation: int         # the backend's restart count at the reservation


def _idle(pool, conv, record, be):
    """No turn uses the record, and it is on `be`."""
    return (not pool.ledger.in_flight(conv)
            and record.get("backend") == be["name"])


def allowed(pool, conv, record, be, policy):
    """The policy's rules hold for this record on `be`. Held under the lock."""
    if policy.hold and record.get("parking"):
        return False        # a copy is running: two of them write one file
    if policy.fresh and copy_is_current(record):
        return False        # a save from a slot it has left deletes the copy
    if policy.worth and not worth_keeping(record, pool.tuning):
        return False
    return not policy.idle or _idle(pool, conv, record, be)


def reserve(pool, conv, be, policy, slot=None):
    """Check the policy's rules and, when they hold, hold the record still.
    `slot` None reads the slot from the record. Returns a Reservation, or
    None. Held under the lock."""
    record = pool.pins.get(conv) if conv else None
    if record is None:
        return None
    slot = record.get("slot") if slot is None else slot
    if slot is None or not allowed(pool, conv, record, be, policy):
        return None
    if policy.hold:
        record["parking"] = True
    return Reservation(conv, be, slot, policy, pool.ledger.generation(be))


def still_good(pool, reservation):
    """For a queued save: the record still names the slot, no turn uses it,
    and the backend has not restarted. take_slot can give the slot to another
    conversation while the job waits, and a restart keeps the record's slot
    claim. Held under the lock."""
    if not reservation.policy.recheck:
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
