"""The park reservation: the right to save one conversation from one slot."""

from dataclasses import dataclass
from ...identity import copy_is_current, worth_keeping


@dataclass(frozen=True)
class Policy:
    """Why a caller parks, and so which rules its reservation keeps."""

    name: str
    hold: bool = True       # set `parking`, and refuse one already set
    fresh: bool = True      # refuse a copy that is already of this turn
    worth: bool = True      # refuse a cache shorter to read than to copy
    idle: bool = True       # refuse a record a turn uses or another backend has
    recheck: bool = False   # queued: check the slot and the generation again
    settle: bool = True     # False: a restore reads the copy at once


# Before a request lands, the caches in its way (ensure_parked).
NOW = Policy("now")
# At a stop or a drain (park_all).
ALL = Policy("all")
# What a read the client gave up on got through (park_partial). Its turn
# still holds the record, and the copy is worth the read it saves.
PARTIAL = Policy("partial", worth=False, idle=False)
# After the reply, on the worker (park_later).
LATER = Policy("later", fresh=False, idle=False, recheck=True)
# The read a handoff carries to a generator. The turn holds the record.
CARRY = Policy("carry", hold=False, fresh=False, worth=False, idle=False,
               settle=False)


@dataclass(frozen=True)
class Reservation:
    """A save of `conv` from `slot` on `be`, that Copies.save can write."""

    conv: str
    be: dict
    slot: int
    policy: Policy
    generation: int         # the backend's restart count at the reservation


def reserve(pool, conv, be, policy, slot=None):
    """Check the policy's rules and, when they hold, hold the record still.
    `slot` None reads the slot from the record. Returns a Reservation, or
    None. Held under the lock."""
    record = pool.pins.get(conv) if conv else None
    if record is None:
        return None
    slot = record.get("slot") if slot is None else slot
    if slot is None:
        return None
    if policy.hold and record.get("parking"):
        return None         # a copy is running: two of them write one file
    if policy.fresh and copy_is_current(record):
        return None         # a save from a slot it has left deletes the copy
    if policy.worth and not worth_keeping(record, pool.tuning):
        return None
    if policy.idle and (record.get("inflight")
                        or record.get("backend") != be["name"]):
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
    return (record is not None and not record.get("inflight")
            and record.get("backend") == be["name"]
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
