"""What the router's tests share: a sandbox, a Pool wired to it, pins, a stand-in
for the link to a backend, and a chat template.
"""
import atexit
import shutil
import tempfile
import threading

import router
from router.pool.conversations import Conversation, Hold, ParkedCopy
from router.pool.copies.reservation import OwnerPark

# A park that refuses nothing but a copy already running, for a test that
# needs a record held still or a save written.
ANY_PARK = OwnerPark("test", fresh=False)


class SANDBOX:
    """What this test run is wired to.

    A Pool is handed its store, its tuning and its event log, so there is no
    module state to redirect and nothing to put back. One sandbox serves
    every file that imports it, under the temporary directory, and a case
    wanting its own builds another. Without this a case would reach the
    checkout's own run/slots, where a live router keeps parked copies worth
    hundreds of gigabytes and a stray pins.json tells adopt() to delete every
    copy it does not name.
    """

    store = router.Store(tempfile.mkdtemp(prefix="router-run-"))
    # No age limit: a case writes `last` as 1.0 or 2.0, which is 1970.
    # copies/test_max_age.py sets one.
    tuning = router.Tuning(park_max_age=0)
    events = router.EventLog(on=False)

# Nothing else deletes this. The path is read now rather than at exit, because
# a case may point SANDBOX.store somewhere else and put it back.
atexit.register(shutil.rmtree, SANDBOX.store.run, ignore_errors=True)


def make_pool(backends, **kw):
    """A Pool wired to the sandbox. A case that wants another store, tuning or
    event log passes it, and that one wins."""
    kw.setdefault("store", SANDBOX.store)
    kw.setdefault("tuning", SANDBOX.tuning)
    kw.setdefault("events", SANDBOX.events)
    return router.Pool(backends, **kw)


def backend(name, slots=1, n_ctx=150000, up=True):
    return {"name": name, "slots": slots,
            "n_ctx": n_ctx, "up": up}


def pin(backend_name, slot=0, tokens=SANDBOX.tuning.reply_tokens + 8192,
        last=0.0, turns=1,
        moved=None, parked=None, parked_turn=None):
    # `tokens` clears PARK_MIN_TOKENS by default, or no test about parking
    # would park anything. A test about the floor names its own number.
    # A copy is of one turn. `parked_turn` defaults to the turn this pin is on,
    # so `parked=` alone means the copy is current; pass an earlier number for
    # a copy the slot has run past.
    return {"backend": backend_name, "slot": slot, "tokens": tokens,
            "last": last, "parking": False,
            "moved": moved, "parked": parked,
            "turns": turns,
            "parked_turn": turns if parked and parked_turn is None else parked_turn}


def conversation(slot=None, *, tokens=SANDBOX.tuning.reply_tokens + 8192,
                 turns=1, last=0.0, cuts=None, opening=None, turn=None,
                 parked=None, copy_bytes=0, copy_at=None, copy_turns=None,
                 copy_tokens=None, copy_cuts=None, copy_opening=None,
                 parking=False):
    """A Conversation record. `slot` names the backend whose slot holds its
    cache. `parked` names the file of its copy, and the copy_ fields say what
    the copy holds. A copy holds the conversation's turns and tokens unless
    a test says otherwise, so `parked=` alone is a current copy.

    `tokens` clears park_min_tokens by default, or no test about parking
    would park anything. A test about the floor names its own number."""
    hold = Hold(tokens=tokens, turns=turns,
                cuts=None if cuts is None else frozenset(cuts),
                turn=turn, opening=opening)
    copy = None
    if parked:
        copy = ParkedCopy(parked, copy_bytes, copy_at, Hold(
            tokens=tokens if copy_tokens is None else copy_tokens,
            turns=turns if copy_turns is None else copy_turns,
            cuts=None if copy_cuts is None else frozenset(copy_cuts),
            turn=turn, opening=copy_opening))
    return Conversation(slot=slot, hold=hold, copy=copy, last=last,
                        parking=parking)


def in_flight(pool, conv, slot=None):
    """Put a turn of `conv` in flight on its pin's backend, holding `slot`,
    with no count against the slots, so a test can still take one."""
    record = pool.pins[conv]
    be = next(b for b in pool.backends if b["name"] == record["backend"])
    pool.ledger.claim_read(be, slot, conv)
    pool.ledger.release(be)


class FakeLink:
    """Stand in for the link to a backend. Records what was asked of it.

    A call is (operation, backend name, ...), so a test says which operation
    on which slot with which file rather than matching a URL. The router no
    longer builds those URLs; the Link does, and a test that asserted on one
    would be asserting on the thing the Link exists to own.

    `written` is what a save reports it wrote. The router spends park_budget
    against that number, so a test about it says it here. `saved` is the
    tokens a save reports: 0 says the slot held nothing.

    `block` holds every call until release(), for the cases about a copy that
    is still being written: `started` says one has arrived and is waiting.
    """

    def __init__(self, fail_on=None, written=0, block=False, saved=3):
        self.calls = []
        self.fail_on = fail_on          # an operation that should fail
        self.written = written
        self.saved = saved
        self.started = threading.Event()
        self.go = threading.Event()
        if not block:
            self.go.set()

    def release(self):
        """Let every call through, the one waiting and any after it."""
        self.go.set()

    def ops(self):
        """Just the operation names, in order."""
        return [call[0] for call in self.calls]

    def files(self, op=None):
        """The file names this link was asked to save or restore. A prefill
        carries a block where those carry a name, so it is not one of these."""
        asked = (op,) if op else ("save", "restore")
        return [call[3] for call in self.calls
                if len(call) > 3 and call[0] in asked]

    def _note(self, op, be, *rest):
        self.calls.append((op, be["name"]) + rest)
        self.started.set()
        self.go.wait(10.0)
        if self.fail_on and self.fail_on == op:
            raise OSError("backend said no")
        return {"id_slot": 0, "n_saved": self.saved, "n_written": self.written}

    def save(self, be, slot, name, timeout=None):
        return self._note("save", be, slot, name)

    def restore(self, be, slot, name, timeout=None):
        return self._note("restore", be, slot, name)

    def prefill(self, be, block, slot, alive, timeout=None):
        return self._note("prefill", be, slot, block, alive)

    def render(self, be, route, payload, alive, timeout=None):
        self._note("render", be, route)
        # Two renderings that share everything up to the opening. The router
        # keeps the common prefix, so the answer decides what a block is.
        messages = payload.get("messages") or []
        return {"prompt": "".join(str(m.get("content", "")) for m in messages)}

    def props(self, be, timeout=None):
        return self._note("props", be)

    def slots(self, be, timeout=None):
        self._note("slots", be)
        return []

    def metrics(self, be, timeout=None):
        self._note("metrics", be)
        return ""


def with_link(pool, link):
    """Give this pool the link and hand the pool back, so a call that used to
    take a poster stays one expression."""
    pool.link = link
    return pool


def linked(pool, link):
    """Give this pool the link, and hand the link back.

    A Pool is handed one link when it is built and uses it for every call, so
    a test that wants to watch the calls replaces it here rather than passing
    a poster to each method."""
    pool.link = link
    return link


class Said:
    """An event log that keeps what it was told, for a case to read."""

    def __init__(self):
        self.rows = []

    def write(self, event, **fields):
        self.rows.append(dict(fields, event=event))

    def of(self, event):
        return [row for row in self.rows if row["event"] == event]


def text_of(content):
    """The words in a message, whether it is a string or a list of parts."""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content
                       if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def render(messages):
    """These messages as a chat template would lay them out.

    The trailing generation prompt is what makes two renderings of the same
    opening differ, which is how the router finds where the opening ends."""
    parts = [f"<|im_start|>{m.get('role')}\n{text_of(m.get('content'))}"
             f"<|im_end|>\n" for m in messages if isinstance(m, dict)]
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)
