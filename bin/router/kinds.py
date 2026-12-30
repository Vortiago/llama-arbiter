"""The words the feed and the event log use for how a turn started and for
what was done with a slot file. They are the words of CONTEXT.md."""

# How a turn started: what it extended instead of reading.
SLOT = "slot"             # its own cache was still in its slot
RECALL = "recall"         # its own parked copy came back
OPENING = "opening"       # an opening was recalled into the slot
COLD = "cold"             # nothing: it read the whole prompt
STARTS = (SLOT, RECALL, OPENING, COLD)

# What was done with a slot file. RECALL is a move as well as a start.
PARK = "park"
PARK_OPENING = "park opening"
RECALL_OPENING = "recall opening"
HANDOFF = "handoff"
MOVES = (PARK, RECALL, PARK_OPENING, RECALL_OPENING, HANDOFF)

# The event logs of an older router name the starts in its own words.
OLD_STARTS = {"warm slot": SLOT, "recalled": RECALL, "saved prompt": OPENING}


def start_of(word):
    """A start as this router names it, from a row of any age."""
    return OLD_STARTS.get(word, word)


def how_started(warm, recalled, loaded):
    """Name what a request extended instead of reading. `warm`: its own
    cache was in a slot. `recalled`: its own copy came back from disk.
    `loaded`: an opening was recalled into the slot."""
    if recalled:
        return RECALL
    if loaded:
        return OPENING
    if warm:
        return SLOT
    return COLD
