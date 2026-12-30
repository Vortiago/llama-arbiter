"""The numbers this router was tuned to."""

import os
from dataclasses import dataclass, replace

def handoff_on(env=None):
    """Whether a turn may move to another backend.

    One reader, so every spelling that turns the handoff off also trips the
    startup guard in backends.py. That guard catches a table with nothing
    left to generate on."""
    env = os.environ if env is None else env
    return env.get("HANDOFF", "1") == "1"


EFFORT_MAP_FORM = "level=level pairs, comma separated, as medium=high"


def parse_effort_map(text):
    """EFFORT_MAP as pairs: an effort level a client asks for, and the level
    the template gets for it. Nothing set is no map.

    A value this cannot read stops the router at start. Skipped, the level
    it meant to map reaches a template that refuses it on every turn."""
    if not text or not text.strip():
        return ()
    pairs = {}
    for item in text.split(","):
        asked, sign, given = (part.strip() for part in item.partition("="))
        if not (sign and asked and given) or "=" in given or asked in pairs:
            raise SystemExit(f"[router] EFFORT_MAP expects {EFFORT_MAP_FORM}, "
                             f"found {item.strip()!r} in {text!r}")
        pairs[asked] = given
    return tuple(pairs.items())


@dataclass(frozen=True)
class Tuning:
    """The numbers this router was tuned to, and where each one came from.

    docs/LAYOUT.md says which of these are properties of llama.cpp, which are
    properties of Linux, and which belong to one machine. A caller that wants
    another set builds another Tuning; nothing reads these from the module.
    """

    # -- pins and slots
    max_pins: int = 512               # conversations to remember
    pin_patience: float = 20.0        # seconds a conversation waits for the
                                      # backend that holds its cache before
                                      # taking a free one
    poll: float = 2.0                 # seconds between backend checks
    rate_window: float = 10.0         # seconds a per-slot rate is measured over
    stall_rate: float = 0.5           # tokens/s. Under this a generating slot
                                      # is stalled behind another slot's read.
                                      # Measured 0.02 to 0.06 against 6.3 solo.

    # -- what a turn may take
    forward_timeout: float = 7200.0   # longest a backend may take to answer
    read_timeout: float = 7200.0      # a read runs 30 to 40 minutes
    ping_every: float = 15.0          # seconds of quiet before a ping. Clients
                                      # drop a stream after 300 s of silence.
    post_timeout: float = 300.0       # a save waits for the slot to finish
    max_body: int = 256 * 1024 * 1024  # largest request body read into memory.
                                      # A turn at ctx 150000 is a few megabytes.
    body_timeout: float = 600.0       # seconds one request body may take to
                                      # arrive. A body is read a chunk at a
                                      # time; a client that trickles forever
                                      # is answered 408 rather than held.
    body_total: int = 1024 ** 3       # bytes of request bodies being read at
                                      # once, over every connection. max_body
                                      # bounds one body; this bounds their sum,
                                      # so a hundred slow clients cannot each
                                      # pin max_body.
    chars_per_tok: float = 4.0
    reply_tokens: int = 1024          # room to reserve for the reply

    # -- stopping and draining
    drain_deadline: float = 1800.0    # seconds a drain waits for running work
    park_all_timeout: float = 75.0    # longest one save may take at shutdown.
                                      # Measured: median 11 s, p90 19 s, 77 of
                                      # 952 saves over 20 s.
    park_all_budget: float = 80.0     # wall-clock cap over all shutdown saves.
                                      # stop-all.sh gives the router 90 s.

    # -- the disk
    park_floor: int = 64 * 1024 * 1024  # a real state file is about 112 MiB.
                                      # A smaller file means the slot changed
                                      # hands.
    # Disk for the conversation copies, in bytes. A copy is about 115 MiB plus
    # 36.6 KiB a token: 0.2 to 5.4 GiB at ctx 150000. Size it to the disk RUN
    # is on. Too low displaces a copy still in use, which costs a full re-read.
    park_budget: int = 256 * 1024 ** 3
    # Seconds a copy stays after its conversation last ran. 0 turns it off.
    park_max_age: float = 7 * 86400.0
    # A prompt shorter than this is read again rather than copied to disk. A
    # copy costs about the same whatever little it holds, and a prompt this
    # short is back in seconds. Measured over 3,806 turns: a floor halves the
    # saves, 496 a day to 229, and costs 75 turns a day a re-read, median
    # 2.4 s and worst 40 s. Sizes come in two clumps, one-shot questions near
    # 300 tokens and sessions at 57,000 and up, so anything from 512 to 4096
    # does the same thing. 0 turns the floor off and copies everything.
    park_min_tokens: int = 1024
    # A conversation that has a copy on disk and fewer new tokens than this
    # beyond it keeps that copy. It is not written again before another
    # conversation takes the slot, or at a stop. 0 always writes it again.
    park_min_new_tokens: int = 0
    # Disk for the saved openings, in bytes. One block is 0.6 to 3.7 GB. Least
    # recently used goes first. Size it to the disk the blocks are on.
    block_budget: int = 64 * 1024 ** 3
    mount_poll: float = 30.0          # seconds between disk usage checks, and
                                      # between looks for copies past their age

    # -- openings
    prefix_min_chars: int = 8000      # about 2000 tokens. A shorter cut is not
                                      # worth a file.
    system_min_chars: int = 2000      # the only cut two sessions share. Claude
                                      # Code sends 6,100 characters: a minute
                                      # to read, a fifth of a second to load.
    build_patience: float = 1800.0    # longest a request waits for another to
                                      # save the opening they share

    # -- moving a turn
    # A restored slot needs its context checkpoints in the state file, which
    # needs patches/slot-state-carries-checkpoints.patch. Without the patch a
    # move is followed by a full re-read: turn this off.
    handoff: bool = True
    # Longest a read turn waits for a generator, then it is answered as
    # overloaded and sent again. Ten minutes ended 38 turns whose clients were
    # still there. Thirty is the cap Claude Code puts on its byte watchdog,
    # the longest quiet any of its settings allows.
    generate_patience: float = 1800.0

    # -- what the dashboard is shown
    history_step: float = 10.0        # seconds per history bucket
    history_keep: int = 60            # buckets kept: ten minutes
    gpu_poll: float = 10.0            # seconds between nvidia-smi runs. Each
                                      # costs 50 to 100 ms, so it runs as a
                                      # child.
    recent_requests: int = 20         # requests the dashboard lists
    recent_files: int = 24            # slot files the dashboard lists. A turn
                                      # boundary can write three in one push.
    flow_log: int = 150               # stage transitions the flow view replays
    capture_keep: int = 24            # bodies kept per conversation

    # -- the template
    # Pairs of an effort level a client asks for and the level the template
    # gets, for a template that refuses some level. Pairs, not a dict: a
    # frozen dataclass hashes its fields.
    effort_map: tuple = ()

    # -- telemetry
    cache_log: bool = True            # one JSON line per cache decision
    sample_every: int = 30            # polls between `sample` events: one
                                      # about every 60 s at poll=2.0

    @classmethod
    def from_env(cls, env=None):
        """The settings a machine overrides. Everything else is measured,
        and changing it means changing this file."""
        env = os.environ if env is None else env
        return cls(
            park_budget=int(float(env.get("PARK_BUDGET_GB") or 256) * 1024 ** 3),
            park_max_age=float(env.get("PARK_MAX_AGE_DAYS") or 7) * 86400,
            park_min_tokens=int(env.get("PARK_MIN_TOKENS") or 1024),
            park_min_new_tokens=int(env.get("PARK_MIN_NEW_TOKENS") or 0),
            block_budget=int(float(env.get("BLOCK_BUDGET_GB") or 64) * 1024 ** 3),
            handoff=handoff_on(env),
            effort_map=parse_effort_map(env.get("EFFORT_MAP")),
            cache_log=env.get("CACHE_LOG", "1") == "1")


# The settings a model in the backend table may set for itself, and the field
# of Tuning each one becomes. A model without one takes the global value.
MODEL_SETTINGS = {
    "effort_map": ("effort_map", parse_effort_map),
    "park_budget_gb": ("park_budget", lambda gb: int(float(gb) * 1024 ** 3)),
    "park_max_age_days": ("park_max_age", lambda days: float(days) * 86400),
    "block_budget_gb": ("block_budget", lambda gb: int(float(gb) * 1024 ** 3)),
    "park_min_tokens": ("park_min_tokens", int),
    "park_min_new_tokens": ("park_min_new_tokens", int),
    "prefix_min_chars": ("prefix_min_chars", int),
    "system_min_chars": ("system_min_chars", int),
    "park_floor_mib": ("park_floor", lambda mib: int(float(mib) * 1024 ** 2)),
}


def model_tuning(tuning, said, model):
    """The tuning of one model: the global tuning with what the model's
    entry in the backend table sets. A setting this does not know stops the
    router at start: ignored, a misspelt one would leave the global value
    with no word said."""
    unknown = sorted(set(said) - set(MODEL_SETTINGS))
    if unknown:
        raise SystemExit(f"[router] model {model} sets {', '.join(unknown)}, "
                         f"which is none of {', '.join(MODEL_SETTINGS)}")
    try:
        changes = {MODEL_SETTINGS[key][0]: MODEL_SETTINGS[key][1](value)
                   for key, value in said.items()}
    except (TypeError, ValueError) as err:
        raise SystemExit(f"[router] model {model} has a setting this cannot "
                         f"read: {err}")
    return replace(tuning, **changes)
