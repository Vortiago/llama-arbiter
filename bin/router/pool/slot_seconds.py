"""Slot-seconds by phase: the rule History and the sample event share."""

PHASES = {"reading": "read", "generating": "gen"}


def empty():
    """Slot-seconds before any are charged."""
    return {"read": 0.0, "gen": 0.0}


def charge(into, phases, seconds):
    """Add `seconds` for each slot to the phase it was in. An idle slot
    adds nothing."""
    for phase in phases:
        if phase in PHASES:
            into[PHASES[phase]] += seconds
