"""Tests for one turn: the steps from a prompt to a reply.

A turn runs against a Client and a Link, so these need no socket. The Client
is whoever asked; the Link is the one way to a backend. Both are stood in for
here, which is what lets a whole turn run in this process.
"""
import atexit
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import router
from router.pool.copies import LATER, PARTIAL
from router.pool.slots import ReaderLease
from router.testing import in_flight


class SANDBOX:
    """What this file's turns are wired to. See the same class in
    router/testing.py: a Pool is handed its store, so nothing here can reach
    the checkout's own run/slots."""

    store = router.Store(tempfile.mkdtemp(prefix="router-turn-"))
    tuning = router.Tuning()
    events = router.EventLog(on=False)

# Nothing else deletes this. The path is read now rather than at exit, because
# a case may point SANDBOX.store somewhere else and put it back.
atexit.register(shutil.rmtree, SANDBOX.store.run, ignore_errors=True)


class FakeClient:
    """Whoever asked, without a socket. Records what the turn told it.

    `alive` is what the router watches while a backend reads: a turn that
    outlives its client must stop and park what it got.
    """

    kind = "test"
    facts = {}
    reply = router.Reply()             # what relay says the reply said
    went = "closed its end"

    def __init__(self, alive=True):
        self._alive = alive
        self.asked = threading.Event()  # set when the router first asks
        self.opened = None             # the opening event, once a stream began
        self.relayed = []              # the backends relay asked
        self.failed = []               # (code, message)
        self.sent = None               # what relay was given to forward
        self.did = []                  # every operation, in order
        self.wait = router.Wait()      # what it waited for before a backend

    def alive(self):
        self.asked.set()
        return self._alive

    def open(self, opening):
        self.opened = opening
        self.did.append("open")

    def settle(self):
        self.did.append("settle")

    def relay(self, link, be, fields, body=None, prefilled=None, begun=None):
        self.relayed.append(be["name"])
        self.link = link
        self.did.append("relay")
        # the body the backend was asked with
        self.sent = json.dumps(fields).encode() if body is None else body
        self.prefilled = prefilled     # what the read pass wrote
        if begun:
            begun()
        return self.reply

    def answer(self, payload):
        self.answered = payload
        self.did.append("answer")

    def fail(self, code, message):
        self.failed.append((code, message))
        self.did.append("fail")


class TurnLink:
    """The one way to a backend, answering without a socket.

    Records what was asked of it as (operation, backend name), so a test says
    which operation ran rather than matching a URL. `reading` is what a
    prefill pass answers: an exception here is raised instead, which is how a
    client that goes mid-read reaches the turn.
    """

    def __init__(self, reading=None, written=1 << 30):
        self.calls = []
        self.reading = reading
        self.written = written          # what a save reports it wrote

    def ops(self):
        """Just the operation names, in order."""
        return [call[0] for call in self.calls]

    def asked(self):
        """What the one read pass was sent."""
        return next(call[2] for call in self.calls if call[0] == "read")

    def save(self, be, slot, name, timeout=None):
        self.calls.append(("save", be["name"], name))
        return {"n_written": self.written}

    def restore(self, be, slot, name, timeout=None):
        self.calls.append(("restore", be["name"], name))
        return {"id_slot": slot, "n_restored": 3}

    def work(self, be, path, payload, alive, timeout=None):
        self.calls.append(("read", be["name"], payload))
        if isinstance(self.reading, BaseException):
            raise self.reading
        # llama-server reports what it read and what the cache saved it.
        return self.reading or {"timings": {"prompt_n": 12, "cache_n": 4}}


def make_pool(backends, **kw):
    """A Pool wired to the sandbox."""
    kw.setdefault("store", SANDBOX.store)
    kw.setdefault("tuning", SANDBOX.tuning)
    kw.setdefault("events", SANDBOX.events)
    kw.setdefault("link", TurnLink())
    kw.setdefault("watch", False)
    return router.Pool(backends, **kw)


def one_backend(n_ctx=150000, **kw):
    """A pool of one backend that is up. Pool.__init__ rebuilds every backend
    with n_ctx 0 and up False, which the watcher fills in on a live run."""
    pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}], **kw)
    pool.backends[0].update(up=True, n_ctx=n_ctx)
    return pool


def reads_first(**kw):
    """A pool whose turns read in a pass of their own. The better generator
    is down and may be up when a read ends. It never is here, so the reader
    answers."""
    pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 1},
                      {"name": "gpu", "url": "http://gpu", "pref": 0}], **kw)
    pool.backends[0].update(up=True, n_ctx=150000)
    pool.backends[1].update(n_ctx=150000)
    return pool


def reader_only():
    """A pool whose one up backend reads but may not generate. Its generator
    is down, so a turn read here waits for one."""
    pool = make_pool([
        {"name": "cpu", "url": "http://cpu", "pref": 0, "generate": False},
        {"name": "gpu", "url": "http://gpu", "pref": 1, "prefill": False}])
    pool.backends[0].update(up=True, n_ctx=150000)
    pool.backends[1].update(n_ctx=150000)
    return pool


def with_system(rules, said="hello"):
    """A chat request that opens with a system prompt, so it has a cut for
    an opening to be parked at."""
    return json.dumps({"messages": [{"role": "system", "content": rules},
                                    {"role": "user", "content": said}]}).encode()


def parked_copy(name="c1.park"):
    """A pin whose cache is on disk and in no slot."""
    return {"backend": "cpu", "slot": None, "parked": name, "bytes": 1 << 20,
            "turns": 1, "parked_turn": 1,
            "parking": False, "last": 0.0,
            "tokens": 1000, "moved": None}


def prompt(chars, **extra):
    """A chat request whose prompt is about this many characters long. `extra`
    adds top level fields, such as `stream=True`."""
    return json.dumps({**extra,
                       "messages": [{"role": "user",
                                     "content": "x" * chars}]}).encode()


class ATurnRefusesAPromptNoBackendCanHold(unittest.TestCase):
    """A prompt past the context window makes llama-server drop the whole
    slot it was read into. The router answers for itself instead, before any
    backend has seen the prompt."""

    def test_a_prompt_larger_than_the_largest_backend_is_refused(self):
        pool = one_backend(n_ctx=100)
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(200_000), None),
                  client)
        self.assertEqual([code for code, _ in client.failed], [413])


class ATypedPlanIsSizedByItsLargestQuestion(unittest.TestCase):
    """A typed plan asks every question against the slot the read pass filled.

    The handler rebuilds the turn body from the first question, and the size
    check read only that. A later, longer question could then exceed n_ctx
    mid-plan: the backend drops the whole slot and every answer is lost. The
    plan has to be refused up front instead."""

    def test_a_later_long_question_refuses_the_plan_up_front(self):
        pool = one_backend(n_ctx=2000)
        raw = json.dumps({
            "state": "x" * 40,
            "questions": {
                "small": {"type": "noul", "instructions": "one word"},
                "big": {"type": "noul", "instructions": "y" * 20000},
            },
        }).encode()
        plan = router.systemone_plan(raw)
        body = router.systemone_body(plan, plan["questions"][0])
        client = FakeClient()

        pool.turn(router.Ask(router.SYSTEMONE, body, None, plan, body), client)

        self.assertEqual([code for code, _ in client.failed], [413])
        self.assertEqual(pool.link.ops(), [],
                         "the link saw work despite the refusal")


class ATurnNeedsABackendThatReads(unittest.TestCase):
    """The largest prompt any prefiller will read is 0 while none is up. A
    turn that went on from there would wait in acquire for a backend that
    may never come."""

    def test_a_turn_with_no_backend_up_is_refused(self):
        pool = one_backend()
        pool.backends[0]["up"] = False
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), None), client)
        self.assertEqual([code for code, _ in client.failed], [503])


class ATurnThatLosesItsClientTakesNoSlot(unittest.TestCase):
    """claim_turn has no deadline: it waits for the turn ahead of it. A
    client that goes while it waits must leave the pool as it found it, or a
    slot stays busy on a reply nobody is there to read."""

    def test_a_client_that_goes_while_it_queues_takes_no_slot(self):
        pool = one_backend()
        ahead = pool.waiting.begin("conv", 10)
        pool.waiting.claim_turn("conv", ahead)          # the turn ahead holds it
        pool.waiting.end(ahead)

        client = FakeClient(alive=False)
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "conv"),
                  client)

        self.assertEqual(pool.ledger.busy(pool.backends[0]), 0)
        self.assertEqual([code for code, _ in client.failed], [503])

    def test_a_client_that_goes_while_it_queues_is_told_so(self):
        """The log must say the client left, not that no backend can
        serve: the second sends the reader looking for a fault."""
        pool = one_backend()
        ahead = pool.waiting.begin("conv", 10)
        pool.waiting.claim_turn("conv", ahead)
        pool.waiting.end(ahead)

        client = FakeClient(alive=False)
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "conv"),
                  client)

        self.assertEqual(client.failed,
                         [(503, "the client left while waiting for a backend")])

    def test_the_turn_ahead_keeps_the_conversation(self):
        """finish_turn matches on the ticket, so a turn that gave up waiting
        must not end the turn that is running."""
        pool = one_backend()
        ahead = pool.waiting.begin("conv", 10)
        pool.waiting.claim_turn("conv", ahead)
        pool.waiting.end(ahead)

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "conv"),
                  FakeClient(alive=False))

        self.assertEqual(pool.waiting.turns.get("conv"), ahead)


class ATurnRunsToTheEndAndPutsEverythingBack(unittest.TestCase):
    """Every way out of a turn runs the same ending. claim_turn has no
    deadline, so a claim left behind stops the conversation for good, and a
    slot never released is one the pool stops offering."""

    def test_a_cold_turn_reads_on_the_backend_and_relays_the_reply(self):
        pool = reads_first()
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(pool.link.ops(), ["read"])
        self.assertEqual(client.relayed, ["cpu"])

    def test_with_nowhere_else_to_generate_the_reply_reads_too(self):
        pool = one_backend()
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(pool.link.ops(), [])
        self.assertEqual(json.loads(client.sent),
                         dict(json.loads(prompt(10)), id_slot=0))
        self.assertEqual(pool.pins["c1"]["slot"], 0)

    def test_the_slot_and_the_conversation_are_given_back(self):
        pool = one_backend()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(pool.ledger.busy(pool.backends[0]), 0)
        self.assertNotIn("c1", pool.waiting.turns)

    def test_the_turn_is_written_down(self):
        pool = one_backend()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(len(pool.dashboard.requests), 1)
        self.assertEqual(pool.dashboard.requests[0]["started"], "cold")


class ATurnWritesDownWhatTheClientSent(unittest.TestCase):
    """A capture is for comparing two turns offline. It is written before
    anything is changed, so it holds what the client sent rather than what
    the router made of it."""

    def test_the_body_reaches_the_capture_directory(self):
        room = Path(tempfile.mkdtemp(prefix="router-capture-"))
        self.addCleanup(shutil.rmtree, room, ignore_errors=True)
        pool = one_backend(capture_dir=room)
        body = prompt(10)

        pool.turn(router.Ask("/v1/chat/completions", body, "c1"), FakeClient())

        self.assertEqual([p.read_bytes() for p in room.glob("*.json")], [body])


class ATurnHoistsALateSystemMessage(unittest.TestCase):
    """The template refuses a system message that is not at the front. Claude
    Code ends every turn with a token counter as a system message, so the
    router turns a late one into a user message before the backend sees it."""

    def test_a_late_system_message_does_not_reach_the_backend(self):
        pool = one_backend()
        late = json.dumps({"messages": [
            {"role": "user", "content": "hello"},
            {"role": "system", "content": "tokens: 12"}]}).encode()
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", late, "c1"), client)

        roles = [m["role"] for m in json.loads(client.sent)["messages"]]
        self.assertEqual(roles, ["user", "user"])

    def test_a_prompt_already_in_order_is_passed_on_untouched(self):
        pool = reads_first()
        body = prompt(10)
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", body, "c1"), client)

        self.assertIs(client.sent, body)


class ACardInUse:
    """A card another model holds, so each turn has to wait for it."""

    def enter(self, want=None, alive=None, wait=True, key=None):
        return want if wait else None

    def leave(self):
        pass

    def swap_seconds(self):
        return 0.0


@contextmanager
def json_calls(least):
    """What passes through json while this is open, as ("loads" or "dumps",
    characters). A text shorter than `least` is not counted: a turn reads
    and writes plenty of small json."""
    loads, dumps, calls = json.loads, json.dumps, []

    def note(what, text):
        if len(text) >= least:
            calls.append((what, len(text)))

    def watched_loads(text, *args, **kw):
        note("loads", text)
        return loads(text, *args, **kw)

    def watched_dumps(*args, **kw):
        text = dumps(*args, **kw)
        note("dumps", text)
        return text

    with mock.patch.object(json, "loads", watched_loads), \
            mock.patch.object(json, "dumps", watched_dumps):
        yield calls


class ATurnParsesItsBodyOnce(unittest.TestCase):
    """A body is megabytes, and each parse of one is milliseconds before the
    read. So a turn parses it once, from the choice of the model to the read
    pass, and writes it again only when it changed it."""

    def body(self, **extra):
        """A streamed request that names no conversation, so the turn has to
        read everything it knows out of the body. No message is half of it."""
        messages = [{"role": ("user", "assistant")[i % 2],
                     "content": f"{i} " + "word " * 100} for i in range(15)]
        return json.dumps({"model": "beta", "stream": True,
                           "messages": messages + extra.pop("late", []),
                           **extra}).encode()

    def turn(self, path, body):
        """Run it on the second of two models that take turns on a card.
        Returns the client, and what of the body went through json."""
        models = router.Models({"alpha": reads_first(), "beta": reads_first()},
                               "alpha")
        models.card = ACardInUse()
        client = FakeClient()
        with json_calls(least=len(body) // 2) as calls:
            models.turn(router.Ask(path, body), client)
        self.assertEqual(client.failed, [])
        self.assertEqual(client.did.count("relay"), 1)
        return client, [what for what, _ in calls]

    def test_a_body_nothing_changes_is_parsed_once_and_relayed_as_it_came(self):
        for path in ("/v1/messages", "/v1/chat/completions"):
            with self.subTest(path=path):
                body = self.body()
                client, calls = self.turn(path, body)
                self.assertEqual(calls, ["loads"])
                self.assertIs(client.sent, body)

    def test_a_body_changed_twice_is_written_once(self):
        """A late system message and an effort each change it."""
        late = [{"role": "system", "content": "tokens: 12"}]
        for path, effort in (
                ("/v1/messages", {"output_config": {"effort": "low"}}),
                ("/v1/chat/completions", {"reasoning_effort": "low"})):
            with self.subTest(path=path):
                client, calls = self.turn(path, self.body(late=late, **effort))
                self.assertEqual(calls, ["loads", "dumps"])
                sent = json.loads(client.sent)
                self.assertEqual(sent["messages"][-1]["role"], "user")
                self.assertEqual(sent["chat_template_kwargs"],
                                 {"reasoning_effort": "low"})

    def test_a_path_that_is_no_turn_parses_nothing_on_one_model(self):
        """/tokenize and the like take the same choice of a model."""
        models = router.Models.of(one_backend())
        ask = router.Ask("/tokenize", prompt(10))
        with json_calls(least=1) as calls:
            models.select_for(ask)
        self.assertEqual(calls, [])


class EachModelSaysWhichOpeningsAreWorthAFile(unittest.TestCase):
    """The table sets the shortest opening of one model. The turn cuts the
    prompt by the numbers of the model it runs on."""

    def cuts(self, body, **said):
        """The cuts one request gets on each of two models. `said` is what
        the table sets for beta."""
        root = Path(tempfile.mkdtemp(prefix="router-cuts-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        table = [{"name": name, "url": f"http://{name}", "pref": 0,
                  "model": model} for name, model in (("a0", "alpha"),
                                                      ("b0", "beta"))]
        models = router.build_models(table, {"beta": said}, "alpha",
                                     tuning=SANDBOX.tuning, run=root,
                                     events=SANDBOX.events, watch=False)
        found = {}
        for model, pool in models.pools.items():
            pool.link = TurnLink()
            pool.backends[0].update(up=True, n_ctx=150000)
            sent = json.dumps({"model": model, **json.loads(body)}).encode()
            with mock.patch.object(pool.openings, "warm_prefix",
                                   return_value=False) as warm:
                models.turn(router.Ask("/v1/chat/completions", sent),
                            FakeClient())
            found[model] = [index for index, _ in warm.call_args.args[1]]
        return found

    def test_a_system_prompt_under_the_minimum_of_its_model_gets_no_cut(self):
        body = with_system("r" * 3000)
        self.assertEqual(self.cuts(body, system_min_chars=4000),
                         {"alpha": [0], "beta": []})

    def test_a_deeper_cut_has_a_minimum_of_its_own(self):
        body = with_system("short", said="x" * 9000)
        self.assertEqual(self.cuts(body, prefix_min_chars=16000),
                         {"alpha": [1], "beta": []})


class ACopyBeatsAnOpening(unittest.TestCase):
    """A conversation's own copy holds its whole prompt; an opening holds
    only the start of it. Loading an opening over a recalled cache would
    throw the longer one away."""

    def test_a_recalled_copy_stops_an_opening_loading_over_it(self):
        pool = one_backend()
        body = with_system("rules " * 500)
        cuts = router.prompt_cuts(router.fields_of(body))[0]
        self.assertTrue(cuts, "the fixture needs a cut to share")
        pool.openings.shelf.files[cuts[0][1]] = "base-x.park"
        pool.pins["c1"] = parked_copy()

        pool.turn(router.Ask("/v1/chat/completions", body, "c1"), FakeClient())

        self.assertEqual(pool.link.ops(), ["restore"])
        self.assertEqual(pool.dashboard.requests[0]["started"], "recall")
        self.assertEqual(pool.dashboard.files[0]["did"], "recall")

    def test_a_turn_with_no_copy_loads_the_opening_it_shares(self):
        pool = one_backend()
        body = with_system("rules " * 500)
        cuts = router.prompt_cuts(router.fields_of(body))[0]
        pool.openings.shelf.files[cuts[0][1]] = "base-x.park"

        pool.turn(router.Ask("/v1/chat/completions", body, "c1"), FakeClient())

        self.assertEqual(pool.link.ops(), ["restore"])
        self.assertEqual(pool.dashboard.requests[0]["started"], "opening")
        self.assertEqual(pool.dashboard.files[0]["did"], "recall opening")


class ATurnSaysHowItStartedBeforeItReads(unittest.TestCase):
    """The flow board reads the start of a live turn from its row."""

    def test_the_live_row_names_the_start_when_the_read_begins(self):
        pool = reads_first()
        pool.pins["c1"] = parked_copy()
        seen, work = [], pool.link.work

        def reading(*a, **kw):
            seen.append(pool.dashboard.flow.live["c1"]["started"])
            return work(*a, **kw)

        pool.link.work = reading
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), FakeClient())
        self.assertEqual(seen, ["recall"])
        self.assertEqual(pool.dashboard.requests[0]["started"], "recall")


class AWaitForAnOpeningWatchesTheClient(unittest.TestCase):
    """One turn reads a shared opening and the rest wait for it. That wait
    holds a prefill slot for up to build_patience, half an hour, so a client
    that has gone has to end it."""

    def test_a_client_that_has_gone_does_not_wait_out_build_patience(self):
        patience = 5.0
        pool = one_backend(tuning=replace(SANDBOX.tuning,
                                          build_patience=patience))
        body = with_system("You follow these rules. " * 400)
        base = router.prompt_cuts(router.fields_of(body), pool.tuning)[0][0]
        pool.openings.builder.building[base[1]] = time.time()   # another turn is reading it

        began = time.monotonic()
        pool.turn(router.Ask("/v1/chat/completions", body, "c1"),
                  FakeClient(alive=False))
        waited = time.monotonic() - began

        self.assertLess(waited, patience / 2)


class AClientThatGoesMidReadLeavesItsCacheOnDisk(unittest.TestCase):
    """The read is the expensive half of a turn. What it got through is
    parked, so the next turn of that conversation starts from it instead of
    reading the same prompt again."""

    def test_what_the_read_got_through_is_parked(self):
        pool = reads_first(link=TurnLink(reading=router.Gone("the client left")))

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(pool.link.ops(), ["read", "save"])

    def test_a_client_that_left_is_told_nothing(self):
        pool = reads_first(link=TurnLink(reading=router.Gone("the client left")))
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(client.failed, [])
        self.assertEqual(client.relayed, [])

    def test_the_slot_and_the_conversation_are_given_back(self):
        pool = reads_first(link=TurnLink(reading=router.Gone("the client left")))

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(pool.ledger.busy(pool.backends[0]), 0)
        self.assertNotIn("c1", pool.waiting.turns)


class ATurnWithNowhereToGenerateStopsAfterTheRead(unittest.TestCase):
    """A backend set not to generate holds the prompt it read while it waits
    for a generator. A client that goes during that wait must not leave the
    prefill slot held: the wait has no deadline."""

    def test_nothing_is_held_once_the_client_has_gone(self):
        pool = reader_only()
        client = FakeClient(alive=False)

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(client.relayed, [])
        self.assertNotIn("c1", pool.waiting.turns)


class APrefillSlotIsNeverLeftHeld(unittest.TestCase):
    """acquire counts a slot the pool never gets back busy for the life of
    the process. hand_off gives up in two places: the later one releases the
    prefiller first and returns None, the earlier one raises Gone."""

    def test_giving_up_before_the_handoff_says_the_client_went(self):
        pool = reader_only()
        pool.readers.acquire("c1", 10)             # the prefiller is held from here
        self.assertEqual(pool.ledger.busy(pool.backends[0]), 1)

        with self.assertRaises(router.Gone):
            lease = ReaderLease(pool, pool.backends[0], "c1")
            pool.generate_queue.hand_off("c1", lease, 10, alive=lambda: False)

    def test_a_turn_that_loses_its_client_before_the_handoff_holds_nothing(self):
        pool = reader_only()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient(alive=False))

        self.assertEqual(pool.ledger.busy(pool.backends[0]), 0)
        # The read claim is the other half of holding a slot. Left set, the
        # pin is skipped by ensure_parked, park_all and the drain report, and
        # no other conversation can be given that slot.
        self.assertFalse(pool.ledger.in_flight("c1"))

    def test_the_read_it_finished_is_kept(self):
        """The read is the expensive half, and it completed. A turn that ends
        here has to leave it on disk, the same as a client that goes during
        the read itself."""
        pool = reader_only()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient(alive=False))

        self.assertEqual(pool.link.ops(), ["read", "save"])


class TheHandOffOutlivesItsGenerator(unittest.TestCase):
    """The wait for a generator slot is re-entered with whatever `generator`
    found, which is None once the last one has gone. A raise there is paid for
    twice: hand_off has released the prefiller, so the ending releases it
    again and the count falls below zero with no floor under it."""

    def test_no_generator_left_is_a_wait_and_not_a_raise(self):
        pool = make_pool([
            {"name": "cpu", "url": "http://cpu", "pref": 0, "generate": False},
            {"name": "gpu", "url": "http://gpu", "pref": 1, "prefill": False}])
        cpu, gpu = pool.backends
        cpu.update(up=True, n_ctx=150000)
        gpu.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(cpu, 0)  # it holds the read
        pool.ledger.claim_read(gpu, 0)  # its one slot is taken
        pool.pins["c1"] = parked_copy()
        pool.pins["c1"]["slot"] = 0
        asked = []

        def alive():
            """The client, and the generator going away inside the wait."""
            asked.append(None)
            if len(asked) == 1:
                gpu["up"] = False
            return len(asked) < 3          # and then the client gives up

        lease = ReaderLease(pool, cpu, "c1")
        self.assertIsNone(pool.generate_queue.hand_off("c1", lease, 10, alive=alive))
        # Once, by hand_off. The turn's ending releases what it still holds,
        # and past a None it holds nothing.
        self.assertEqual(pool.ledger.busy(cpu), 0)


class ATurnWithNoFreeSlotWaits(unittest.TestCase):
    """A busy box is a queue, not a refusal.

    acquire answers the backend and the slot together, under one hold of the
    lock. Asked as two questions it could admit a turn and then find every
    slot taken, and the turn was refused 503 where it should have queued: a
    copy starting on the last free slot did exactly that."""

    def test_it_queues_and_is_served_once_the_slot_comes_back(self):
        pool = one_backend()
        pool.backends[0].update(slots=1,
                                slots_detail=[{"id": 0, "busy": False}])
        pool.pins["first"] = parked_copy()
        # A read claim with `busy` at 0 is the window hand_off opens: the
        # source gives its count back when the prompt is parked, and the turn
        # holds the slot until the restore lands on the generator.
        pool.pins["first"]["slot"] = 0
        in_flight(pool, "first", 0)
        client = FakeClient()

        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        self.addCleanup(turn.join, 10)
        # acquire asks the client once per pass of its wait, and nothing else
        # asks here: the turn has looked for a slot and found none.
        self.assertTrue(client.asked.wait(10), "the turn never queued")
        self.assertEqual(client.failed, [], "it was refused instead")

        with pool.cv:                          # the turn ahead finishes
            pool.ledger.end_read("first", keep_slot=True)
            pool.cv.notify_all()
        turn.join(10)

        self.assertEqual(client.relayed, ["cpu"])
        self.assertEqual(pool.ledger.busy(pool.backends[0]), 0)

    def test_the_time_it_queued_is_the_clients_wait(self):
        pool = one_backend()
        pool.backends[0].update(slots=1,
                                slots_detail=[{"id": 0, "busy": False}])
        pool.pins["first"] = parked_copy()
        pool.pins["first"]["slot"] = 0
        in_flight(pool, "first", 0)
        client = FakeClient()
        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        self.addCleanup(turn.join, 10)
        self.assertTrue(client.asked.wait(10), "the turn never queued")
        time.sleep(0.2)
        with pool.cv:
            pool.ledger.end_read("first", keep_slot=True)
            pool.cv.notify_all()
        turn.join(10)
        self.assertGreaterEqual(client.wait.queue, 0.2)
        self.assertEqual(client.wait.swap, 0.0)


class ACacheIsWrittenToDiskOnce(unittest.TestCase):
    """Two saves of one conversation write the same file name from the same
    slot. The prefill slot is released before the partial copy is parked, so
    the turn taking that slot next meets the turn still on its way out."""

    def test_a_copy_already_being_written_is_not_written_twice(self):
        pool = one_backend()
        pool.pins["c1"] = parked_copy()
        pool.pins["c1"]["slot"] = 0
        pool.pins["c1"]["parked_turn"] = 0     # the copy is of an older turn
        self.assertTrue(pool.copies.reserve("c1", pool.backends[0], PARTIAL),
                        "a copy runs now")

        self.assertFalse(pool.copies.parks.park_partial("c1", pool.backends[0], 0))
        self.assertEqual(pool.link.ops(), [])

    def test_a_copy_on_the_worker_is_not_queued_over_a_running_save(self):
        """The same meeting, one step later. The turn's ending releases the
        backend, and park_all can take the record in
        the two lines before the copy is queued."""
        pool = one_backend()
        pool.backends[0]["prefill"] = False    # it cannot read the next turn
        pool.pins["c1"] = parked_copy()
        pool.pins["c1"]["slot"] = 0
        pool.pins["c1"]["tokens"] = 100_000    # worth a copy
        self.assertTrue(pool.copies.reserve("c1", pool.backends[0], LATER),
                        "a copy runs now")

        self.assertFalse(pool.copies.worker.park_later(pool.backends[0], "c1", "t1"))
        self.assertTrue(pool.copies.worker.jobs.empty())
        self.assertIsNone(pool.copies.worker.thread)         # no worker was even started


class ASlotHoldsOneConversation(unittest.TestCase):
    """A turn that takes a slot overwrites what was in it. A pin that still
    claimed the slot was saved again before every later turn on that
    backend, with another conversation's cache in it: on the test machine, 3861
    copies of 229 conversations in one day, 3.3 TB written."""

    def resident(self, pool):
        pool.pins["old"] = parked_copy("old.park")
        pool.pins["old"].update(slot=0, tokens=50_000)   # worth a copy

    def test_the_turn_that_takes_a_slot_ends_the_old_claim(self):
        pool = one_backend()
        self.resident(pool)
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertIsNone(pool.pins["old"]["slot"])

    def test_a_claim_that_ended_is_not_saved_again(self):
        pool = one_backend()
        self.resident(pool)
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())
        pool.pins["old"]["parked"] = None      # the budget took its copy
        pool.link.calls.clear()
        pool.turn(router.Ask("/v1/chat/completions", prompt(20), "c2"),
                  FakeClient())

        self.assertNotIn(("save", "cpu", "old.park"), pool.link.calls)


class AStreamSaysNothingAfterItsLastWord(unittest.TestCase):
    """A keep-alive chunk written after the stream's terminator stays on the
    connection, and the next request on that connection reads it as its own
    reply. So every way out stops the keep-alive before it says anything
    final."""

    def test_a_streamed_turn_opens_before_it_asks_for_a_slot(self):
        pool = one_backend()
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10, stream=True), "c1"),
                  client)

        self.assertIsNotNone(client.opened, "the stream never opened")
        self.assertEqual(client.did, ["open", "relay", "settle"])

    def test_a_backend_that_stops_mid_read_stops_the_keep_alive_first(self):
        pool = reads_first(link=TurnLink(reading=OSError("backend went away")))
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10, stream=True), "c1"),
                  client)

        self.assertEqual([code for code, _ in client.failed], [502])
        self.assertLess(client.did.index("settle"), client.did.index("fail"),
                        "the keep-alive was still running when the stream ended")


class TheReadNamesTheSlotTheTurnPicked(unittest.TestCase):
    """A reply names the slot it used only on some paths, so the router says
    which slot to read into rather than asking afterwards."""

    def test_the_read_carries_the_slot(self):
        pool = reads_first()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(pool.link.asked()["id_slot"], 0)

    def test_the_read_asks_for_no_tokens(self):
        """A generated token lands in the slot, and a restored slot has no
        checkpoint to rewind to, so the next turn would read it all again."""
        pool = reads_first()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertEqual(pool.link.asked()["max_tokens"], 0)
        self.assertIs(pool.link.asked()["stream"], False)


def anthropic_prompt(chars, **extra):
    """An anthropic request whose prompt is about this many characters."""
    return json.dumps({"model": "q", "max_tokens": 64, **extra,
                       "messages": [{"role": "user",
                                     "content": "x" * chars}]}).encode()


class ATurnWritesWhatTheReplyDid(unittest.TestCase):
    """The request event counts the tool calls of the reply and the tool
    errors the turn reports."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="router-events-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = router.EventLog(directory=self.dir, on=True)
        self.pool = one_backend(events=self.log)

    def request_event(self):
        self.log.flush()
        rows = [json.loads(line)
                for path in Path(self.dir).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]
        return [r for r in rows if r["event"] == "request"][-1]

    def test_the_tool_calls_and_tool_errors_are_counted(self):
        body = json.dumps({"model": "q", "max_tokens": 64, "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "content": "no",
                 "is_error": True}]}]}).encode()
        client = FakeClient()
        client.reply = router.Reply(facts={"tool_calls": 3, "stop_reason": "tool_use"})
        self.pool.turn(router.Ask("/v1/messages", body, "c8"), client)
        row = self.request_event()
        self.assertEqual((row["tool_calls"], row["stop_reason"],
                          row["tool_errors"]), (3, "tool_use", 1))


    def test_the_wait_before_a_backend_took_it_is_written(self):
        client = FakeClient()
        client.wait.add(0.5, 2.0)          # a card wait: 0.5 s queued, 2 s swapping
        self.pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c9"), client)
        row = self.request_event()
        self.assertEqual(row["swap_ms"], 2000)
        self.assertGreaterEqual(row["queue_ms"], 500)
        self.assertEqual(row["wait_ms"], row["queue_ms"] + row["swap_ms"])


class TheEffortFieldSetsTheTemplate(unittest.TestCase):
    """The API's effort field reaches the template before anything reads
    the prompt, so the read pass and the reply carry it, and the cuts of
    one effort are not another's."""

    def test_the_read_and_the_reply_carry_it(self):
        pool = reads_first()
        client = FakeClient()
        pool.turn(router.Ask("/v1/messages", anthropic_prompt(
            10, output_config={"effort": "low"}), "c1"), client)
        self.assertEqual(pool.link.asked()["chat_template_kwargs"],
                         {"reasoning_effort": "low"})
        self.assertEqual(json.loads(client.sent)["chat_template_kwargs"],
                         {"reasoning_effort": "low"})

    def test_the_request_event_names_the_effort_in_effect(self):
        where = tempfile.mkdtemp(prefix="router-events-")
        self.addCleanup(shutil.rmtree, where, ignore_errors=True)
        log = router.EventLog(directory=where, on=True)
        pool = one_backend(events=log)
        pool.turn(router.Ask("/v1/messages", anthropic_prompt(
            10, output_config={"effort": "medium"}), "c1"), FakeClient())
        log.flush()
        rows = [json.loads(line)
                for path in Path(where).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]
        row = [r for r in rows if r["event"] == "request"][-1]
        self.assertEqual(row["reasoning_effort"], "medium")
        self.assertNotIn("asked_effort", row)

    def test_a_mapped_turn_records_the_level_asked_and_the_level_given(self):
        for asked, given in (("medium", "high"), ("high", "xhigh")):
            row, sent = self.mapped_turn(asked)
            self.assertEqual((row["reasoning_effort"], row["asked_effort"]),
                             (given, asked))
            self.assertEqual(sent["chat_template_kwargs"],
                             {"reasoning_effort": given})
            self.assertEqual(sent["output_config"], {"effort": given})

    def mapped_turn(self, asked):
        """One turn at an asked level under the map medium=high,high=xhigh:
        its request event and the body the backend got."""
        where = tempfile.mkdtemp(prefix="router-events-")
        self.addCleanup(shutil.rmtree, where, ignore_errors=True)
        log = router.EventLog(directory=where, on=True)
        pool = one_backend(events=log, tuning=replace(
            SANDBOX.tuning, effort_map=(("medium", "high"), ("high", "xhigh"))))
        client = FakeClient()
        pool.turn(router.Ask("/v1/messages", anthropic_prompt(
            10, output_config={"effort": asked}), "c1"), client)
        log.flush()
        rows = [json.loads(line)
                for path in Path(where).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]
        return ([r for r in rows if r["event"] == "request"][-1],
                json.loads(client.sent))

    def test_two_turns_of_another_effort_share_no_cut(self):
        """The effort must be in the body before the turn reads its cuts:
        set after, both turns name the same cuts and the same opening, for
        prompts that differ from their first line."""
        pool = one_backend()
        for conv, level in (("c1", "low"), ("c2", "medium")):
            body = json.loads(with_system("r" * 3000))
            body["output_config"] = {"effort": level}
            pool.turn(router.Ask("/v1/messages", json.dumps(body).encode(),
                                 conv), FakeClient())
        low, medium = pool.pins["c1"], pool.pins["c2"]
        self.assertNotEqual(low["opening"], medium["opening"])
        self.assertFalse(low["holds"] & medium["holds"])


class AClientsOwnThinkingBudgetGoesThrough(unittest.TestCase):
    """A client that wants a hard cap on its thinking sends the API's own
    `thinking` of type "enabled". The server honours it, so the router
    passes it on as it came."""

    def test_the_read_and_the_reply_are_asked_with_it(self):
        pool = reads_first()
        client = FakeClient()
        thinking = {"type": "enabled", "budget_tokens": 2048}
        body = anthropic_prompt(10, thinking=thinking)
        pool.turn(router.Ask("/v1/messages", body, "c1"), client)
        self.assertEqual(client.sent, body)
        self.assertEqual(pool.link.asked()["thinking"], thinking)


class AClaimIsNeverLeftBehind(unittest.TestCase):
    """claim_turn has no deadline, so a claim a turn does not give back stops
    that conversation for good. Every way out of a turn has to reach
    finish_turn, including a way out nobody planned."""

    def test_a_failure_while_taking_a_backend_gives_the_claim_back(self):
        pool = one_backend()

        def boom(*a, **kw):
            raise RuntimeError("the pool fell over")

        pool.readers.acquire = boom
        with self.assertRaises(RuntimeError):
            pool.turn(router.Ask("/v1/chat/completions",
                                 prompt(10),
                                 "c1"), FakeClient())

        self.assertNotIn("c1", pool.waiting.turns,
                         "the conversation is claimed by a turn that is gone")

    def test_a_stream_already_open_is_stopped_on_the_way_out(self):
        """open() starts the keep-alive before the claim is taken, so a way
        out that skips settle() leaves the ping thread with nothing to stop
        it, and the flow board keeps a row the turn never finished."""
        pool = one_backend()

        def boom(*a, **kw):
            raise RuntimeError("the pool fell over")

        pool.readers.acquire = boom
        client = FakeClient()
        with self.assertRaises(RuntimeError):
            pool.turn(router.Ask("/v1/chat/completions",
                                 prompt(10, stream=True), "c1"), client)

        self.assertIn("settle", client.did, "the keep-alive was left running")
        self.assertNotIn("c1", pool.dashboard.flow.live,
                         "the board still shows a turn that is gone")


class ARequestEventCarriesTheNumbers(unittest.TestCase):
    """One decomposed line per turn: the reply's timings and the router's own
    stages. The event log is what an offline report is built from, so every
    field has a reader there."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="router-events-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = router.EventLog(directory=self.dir, on=True)

    OAI_READ = {"timings": {"prompt_n": 12, "cache_n": 4, "prompt_ms": 100.0,
                            "predicted_n": 0}}

    def turn(self, path="/v1/chat/completions", read=OAI_READ,
             client_facts=None, event="request", **reply):
        """The last `event` row of one turn whose relay returned this Reply."""
        make = reads_first if read else one_backend
        pool = make(events=self.log, link=TurnLink(reading=read))
        pool.backends[0]["node"] = 1
        client = FakeClient()
        client.facts = client_facts or {}
        client.reply = router.Reply(**reply)
        pool.turn(router.Ask(path, prompt(10), "c1"), client)
        self.log.flush()
        rows = []
        for path in Path(self.dir).glob("cache-events-*.jsonl"):
            rows += [json.loads(line) for line in path.read_text().splitlines()]
        return [r for r in rows if r["event"] == event][-1]

    def test_the_two_timings_are_decomposed(self):
        row = self.turn(timings={"prompt_n": 2, "cache_n": 8,
                                 "predicted_n": 40, "predicted_ms": 2000.0,
                                 "predicted_per_second": 20.0,
                                 "draft_n": 50, "draft_n_accepted": 25})
        self.assertEqual(row["gen_n"], 40)
        self.assertEqual(row["gen_ms"], 2000.0)
        self.assertEqual(row["tg"], 20.0)
        self.assertEqual(row["accept"], 50.0)      # 25 accepted of 50 drafts
        self.assertEqual(row["pre_ms"], 100.0)     # the read pass wrote the prompt
        self.assertEqual(row["ctx"], 56)           # 4 cached + 12 read + 40 written

    def test_a_forced_end_of_thinking_is_recorded(self):
        row = self.turn(timings={"predicted_n": 40,
                                 "reasoning_budget_hit": True},
                        facts={"tool_calls": 0, "stop_reason": "end_turn",
                                     "output_tokens": 40,
                                     "thinking_tokens": 30})
        self.assertIs(row["budget_hit"], True)
        self.assertEqual((row["thinking_tokens"], row["output_tokens"]),
                         (30, 40))

    def test_the_router_side_fields_are_named(self):
        row = self.turn(timings={"predicted_n": 1},
                        fingerprint="fp-1")
        self.assertEqual(row["serving"], "cpu")       # the generator
        self.assertEqual(row["backend"], "cpu")       # the reader
        self.assertEqual(row["slot"], 0)
        self.assertEqual(row["node"], 1)              # the reader's node
        self.assertEqual(row["serving_node"], 1)      # the generator's node
        self.assertEqual(row["fingerprint"], "fp-1")
        # It never waited: the one slot was free when acquire asked, so no
        # reason is recorded. Classified after the take, every served request
        # with a conversation read "pinned".
        self.assertIsNone(row.get("waited_on"))
        self.assertEqual(row["readers_on_node"], 0)
        self.assertEqual(row["recall_s"], 0.0)

    def test_an_anthropic_read_is_counted_from_its_usage(self):
        """The anthropic reply has no `timings`. Its usage says the same:
        input_tokens is what the read pass prefilled, cache_read what it
        found in the slot."""
        row = self.turn(path="/v1/messages", read={"usage": {
            "input_tokens": 12, "cache_read_input_tokens": 4,
            "output_tokens": 0}})
        self.assertEqual((row["read_prompt_n"], row["read_cache_n"]), (12, 4))
        self.assertEqual(row["ctx"], 16)           # the depth of the prompt

    def test_one_call_says_what_it_read_and_what_it_wrote(self):
        row = self.turn(read=None, timings={
            "prompt_n": 12, "cache_n": 4, "prompt_ms": 100.0,
            "predicted_n": 40, "predicted_ms": 2000.0})
        self.assertEqual((row["read_prompt_n"], row["read_cache_n"]), (12, 4))
        self.assertEqual((row["pre_ms"], row["gen_ms"]), (100.0, 2000.0))
        self.assertEqual(row["ctx"], 56)
        self.assertNotIn("handoff_s", row)         # nothing was asked to move

    def test_the_usage_the_client_was_told_is_written_in_its_dialect(self):
        row = self.turn(path="/v1/messages", event="usage", usage={
            "input_tokens": 12, "cache_read_input_tokens": 4,
            "cache_creation_input_tokens": 8, "output_tokens": 9})
        self.assertEqual({k: row.get(k) for k in ("backend", "conv", "path",
                          "input", "output", "cache_read", "cache_write")},
                         {"backend": "cpu", "conv": "c1", "path": "/v1/messages",
                          "input": 12, "output": 9, "cache_read": 4,
                          "cache_write": 8})

    def test_an_openai_usage_is_written_under_its_own_names(self):
        row = self.turn(event="usage", usage={
            "prompt_tokens": 16, "completion_tokens": 9,
            "prompt_tokens_details": {"cached_tokens": 4}})
        self.assertEqual((row["input"], row["output"], row["cached"]), (16, 9, 4))

    def test_one_anthropic_call_is_counted_from_its_usage(self):
        row = self.turn(path="/v1/messages", read=None, usage={
            "input_tokens": 12, "cache_read_input_tokens": 4,
            "output_tokens": 9})
        self.assertEqual((row["read_prompt_n"], row["read_cache_n"]), (12, 4))

    def test_the_reply_is_told_what_the_read_pass_prefilled(self):
        """The client reports it as the turn's cache write."""
        client = FakeClient()
        pool = reads_first(link=TurnLink(reading=self.OAI_READ))
        pool.turn(router.Ask("/v1/messages", prompt(10), "c1"), client)
        self.assertEqual(client.prefilled, 12)

    def test_what_the_client_said_about_itself_is_kept(self):
        row = self.turn(client_facts={"client_timeout": 600, "client_retry": 1,
                                      "client_version": "2.1.330"})
        self.assertEqual((row["client_timeout"], row["client_retry"],
                          row["client_version"]), (600, 1, "2.1.330"))


class ATurnRecallsItsCopyWhereASlotIsFree(unittest.TestCase):
    """The backends of a pool recall from one folder of copies. A turn whose
    cache is only in its parked copy does not wait for the backend it last
    ran on."""

    def test_the_copy_is_recalled_on_the_free_backend(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0},
                          {"name": "cpu2", "url": "http://cpu2", "pref": 1}])
        cpu, cpu2 = pool.backends
        cpu.update(up=True, n_ctx=150000, slots=1,
                   slots_detail=[{"id": 0, "busy": True}])
        cpu2.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(cpu, 0)
        pool.pins["c1"] = parked_copy()
        client = FakeClient()

        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        turn.join(5.0)
        client._alive = False
        self.addCleanup(turn.join, 5.0)

        self.assertEqual([call for call in pool.link.calls
                          if call[0] == "restore"],
                         [("restore", "cpu2", "c1.park")])
        self.assertEqual(client.relayed, ["cpu2"])

    def test_its_own_free_slot_is_used_with_no_recall(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 1},
                          {"name": "cpu2", "url": "http://cpu2", "pref": 0,
                           "generate": False}])
        for be in pool.backends:
            be.update(up=True, n_ctx=150000)
        pool.pins["c1"] = dict(parked_copy(), slot=0)

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertNotIn("restore", pool.link.ops())
        self.assertEqual(pool.dashboard.requests[0]["backend"], "cpu")


class TheWaitReasonIsSnapshotted(unittest.TestCase):
    """A turn that had no slot says why, and one served at once says nothing.

    The reason is taken while the turn is still in the queue. `Slots.take` points
    the record at the backend that just took the request, so classified after
    acquire every served conversation reads `pinned` and `turn`/`big` are
    unreachable."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="router-wait-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = router.EventLog(directory=self.dir, on=True)

    def row(self):
        self.log.flush()
        rows = []
        for path in Path(self.dir).glob("cache-events-*.jsonl"):
            rows += [json.loads(line) for line in path.read_text().splitlines()]
        return [r for r in rows if r["event"] == "request"][-1]

    def test_a_turn_served_at_once_records_no_reason(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                         events=self.log)
        pool.backends[0].update(up=True, n_ctx=150000)

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  FakeClient())

        self.assertNotIn("waited_on", self.row())

    def test_a_turn_that_waits_for_its_pin_records_pinned(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                         events=self.log)
        be = pool.backends[0]
        be.update(up=True, n_ctx=150000, slots=1,
                  slots_detail=[{"id": 0, "busy": True}])
        pool.ledger.claim_read(be, 0)
        pool.pins["c1"] = parked_copy()          # c1 is pinned to cpu
        client = FakeClient()

        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        self.addCleanup(turn.join, 10)
        self.assertTrue(client.asked.wait(10), "the turn never waited")

        with pool.cv:                            # the pinned slot frees
            pool.ledger.release(be)
            be["slots_detail"] = [{"id": 0, "busy": False}]
            pool.cv.notify_all()
        turn.join(10)

        self.assertEqual(client.relayed, ["cpu"])
        self.assertEqual(self.row()["waited_on"], "pinned")

    def test_a_turn_behind_another_of_its_conversation_records_turn(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                         events=self.log)
        pool.backends[0].update(up=True, n_ctx=150000)
        ahead = pool.waiting.begin("c1", 10)
        pool.waiting.claim_turn("c1", ahead)             # the turn ahead holds it
        pool.waiting.end(ahead)
        client = FakeClient()

        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        self.addCleanup(turn.join, 10)
        # claim_turn asks alive() once per pass of its wait.
        self.assertTrue(client.asked.wait(10), "the turn never queued")

        pool.waiting.finish_turn("c1", ahead)            # the turn ahead ends
        turn.join(10)

        self.assertEqual(client.relayed, ["cpu"])
        self.assertEqual(self.row()["waited_on"], "turn")

    def test_a_carried_turns_reason_is_the_wait_before_the_handoff(self):
        """It waits for its pin on the reader, then hand_off carries it to
        the generator. The reason reported is the wait before the carry."""
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1}],
            events=self.log)
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000)
        cpu.update(up=True, n_ctx=150000, slots=1,
                   slots_detail=[{"id": 0, "busy": True}])
        pool.ledger.claim_read(cpu, 0)
        pool.pins["c1"] = parked_copy()          # c1 is pinned to cpu
        client = FakeClient()

        turn = threading.Thread(
            target=pool.turn,
            args=(router.Ask("/v1/chat/completions", prompt(10), "c1"), client),
            daemon=True)
        turn.start()
        self.addCleanup(turn.join, 10)
        self.assertTrue(client.asked.wait(10), "the turn never waited")

        with pool.cv:                            # the reader's slot frees
            pool.ledger.release(cpu)
            cpu["slots_detail"] = [{"id": 0, "busy": False}]
            pool.cv.notify_all()
        turn.join(10)

        row = self.row()
        self.assertEqual(row["backend"], "cpu")  # the reader
        self.assertEqual(row["serving"], "gpu")  # the generator it moved to
        self.assertEqual(row["waited_on"], "pinned")


class AReplyCarriesItsGenerateSteps(unittest.TestCase):
    """A server that times its generate steps sends gen_steps and one
    gen_<part>_per_step_ms per part. The request event keeps them, so a
    slow day can be split into draft, decode and the rest afterwards."""

    def test_the_step_parts_reach_the_record(self):
        got = router.timing_fields({}, {"gen_steps": 43, "gen_decode_per_step_ms": 720.64,
                                        "gen_draft_per_step_ms": 8.73, "gen_draft_ms": 375.24})
        self.assertEqual(got["gen_steps"], 43)
        self.assertEqual(got["gen_decode_per_step_ms"], 720.64)
        self.assertEqual(got["gen_draft_per_step_ms"], 8.73)
        self.assertNotIn("gen_draft_ms", got)  # the total is steps times the mean

    def test_a_server_without_them_adds_nothing(self):
        got = router.timing_fields({}, {"predicted_n": 5})
        self.assertFalse([k for k in got if k.startswith("gen_") and k not in ("gen_ms", "gen_n")])


class ANonDictTimingsObjectIsTolerated(unittest.TestCase):
    """A malformed upstream can send `timings` as a list. The turn decomposes
    it in its finally, so a non-dict there must not raise and lose the
    request record."""

    def test_timing_fields_drops_a_non_dict(self):
        got = router.timing_fields(["not", "an", "object"], "nope")
        self.assertIsNone(got["ctx"])
        self.assertIsNone(got["gen_n"])
        self.assertIsNone(got["pre_ms"])

    def test_a_reply_with_non_dict_timings_still_writes_the_record(self):
        pool = one_backend()
        client = FakeClient()
        client.reply = router.Reply(timings=["not", "an", "object"])

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(len(pool.dashboard.requests), 1)

    def test_a_read_pass_with_non_dict_timings_still_serves(self):
        pool = one_backend(link=TurnLink(reading={"timings": ["oops"]}))
        client = FakeClient()

        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"), client)

        self.assertEqual(client.relayed, ["cpu"])
        self.assertEqual(len(pool.dashboard.requests), 1)


class ACpuGeneratesOnlyTypedTurns(unittest.TestCase):
    """`generate` may name the paths a backend generates for.

    A cpu that reads every prompt but answers only /v1/systemone must not
    answer a chat turn read on it. A chat turn waits for a generator instead;
    with none, the handoff waits and the client's leaving ends it. A typed
    question still writes one token where it was read."""

    def duo(self, draining=False):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000, draining=draining)
        cpu.update(up=True, n_ctx=150000)
        return pool, gpu, cpu

    def test_generates_honors_a_list(self):
        be = {"generate": [router.SYSTEMONE]}
        self.assertTrue(router.generates(be, router.SYSTEMONE))
        self.assertFalse(router.generates(be, "/v1/chat/completions"))
        self.assertTrue(router.generates(be))         # it generates something
        self.assertTrue(router.generates({"generate": True},
                                         "/v1/chat/completions"))
        self.assertFalse(router.generates({"generate": False},
                                          "/v1/chat/completions"))

    def test_a_chat_turn_is_never_sent_to_the_cpu_to_generate(self):
        pool, gpu, cpu = self.duo()
        with pool.cv:
            self.assertEqual(pool.generate_queue.generators(10, cpu, "/v1/chat/completions"),
                             [gpu])

    def test_a_draining_gpu_leaves_no_generator_at_all(self):
        pool, gpu, cpu = self.duo(draining=True)
        with pool.cv:
            self.assertEqual(pool.generate_queue.generators(10, cpu, "/v1/chat/completions"),
                             [])

    def test_a_chat_handoff_waits_rather_than_stay_on_the_cpu(self):
        pool, gpu, cpu = self.duo(draining=True)

        def alive():
            return False                  # the client gives up at once

        with self.assertRaises(router.Gone):
            lease = ReaderLease(pool, cpu, "c1")
            pool.generate_queue.hand_off("c1", lease, 10, path="/v1/chat/completions",
                          alive=alive)

    def test_a_chat_handoff_that_loses_its_generator_answers_nowhere(self):
        """The gpu is up when the carry starts, so the read is parked and the
        turn waits in `_wait_to_generate`. The generator goes away and then
        the client does. The turn must end with nothing to answer - not fall
        back to the cpu, which generates no chat path at all."""
        pool, gpu, cpu = self.duo()
        pool.pins["c1"] = parked_copy()
        pool.pins["c1"].update(backend="cpu", slot=0)
        pool.ledger.claim_read(cpu, 0)
        pool.ledger.claim_read(gpu, 0)  # its one slot is taken
        asked = []

        def alive():
            asked.append(None)
            if len(asked) == 1:
                gpu["up"] = False           # the generator goes away
            return len(asked) < 3           # and then the client gives up

        lease = ReaderLease(pool, cpu, "c1")
        self.assertIsNone(pool.generate_queue.hand_off("c1", lease, 10,
                                        path="/v1/chat/completions",
                                        alive=alive))
        self.assertEqual(pool.generate_queue.waits["gpu"], 0,
                         "the wait outlived the handoff")
        self.assertEqual(pool.ledger.busy(cpu), 0, "the cpu was left holding a slot")

    def test_a_first_loop_wait_is_counted_and_keeps_its_generator_free(self):
        """With no generator up at all, the cpu parks the read it took and
        gives the slot back, then waits for one to appear. That wait is
        counted against the generator it is headed for, so a read is kept off
        it: the wait shields its future generator, and the dashboard says
        so."""
        pool, gpu, cpu = self.duo()
        pool.pins["c1"] = parked_copy()
        pool.pins["c1"].update(backend="cpu", slot=0)
        pool.ledger.claim_read(cpu, 0)
        gpu["up"] = False                    # no generator up at all
        done = []

        def wait():
            try:
                lease = ReaderLease(pool, cpu, "c1")
                pool.generate_queue.hand_off("c1", lease, 10, path="/v1/chat/completions",
                              alive=lambda: not done)
            except router.Gone:
                pass

        hand = threading.Thread(target=wait, daemon=True)
        hand.start()
        for _ in range(200):
            if pool.status()["waiting_to_generate"] == 1:
                break
            time.sleep(0.01)
        self.assertEqual(pool.status()["waiting_to_generate"], 1,
                         "the wait was never counted")
        with pool.cv:
            owed = pool.readers._owed(gpu, "new", 10, "/v1/chat/completions")
        self.assertTrue(owed, "a read would land on the generator it waits for")
        done.append(True)
        with pool.cv:
            pool.cv.notify_all()
        hand.join(10)
        self.assertEqual(pool.generate_queue.waits["gpu"], 0,
                         "the count outlived the wait")

    def test_a_typed_turn_answers_where_it_was_read(self):
        pool, gpu, cpu = self.duo(draining=True)
        lease = ReaderLease(pool, cpu, "c1")
        self.assertIs(pool.generate_queue.hand_off("c1", lease, 10, migrate=False,
                                    path=router.SYSTEMONE), cpu)

    def test_a_wait_for_a_generator_gives_the_read_slot_back(self):
        """No generator up: a chat turn parks its read and gives the cpu slot
        back, so a typed turn that needs no gpu reads and answers on the same
        cpu while the chat waits. When one appears the chat is carried there,
        and the copy it parked is what travels - it is not read again."""
        pool, gpu, cpu = self.duo(draining=True)
        pool.pins["c1"] = parked_copy(name=None)      # not parked yet
        pool.pins["c1"].update(backend="cpu", slot=0)
        pool.ledger.claim_read(cpu, 0, "c1")
        got = []

        def wait():
            try:
                lease = ReaderLease(pool, cpu, "c1")
                got.append(pool.generate_queue.hand_off("c1", lease, 10, path="/v1/chat/completions",
                                         alive=lambda: not got))
            except router.Gone:
                got.append(None)

        hand = threading.Thread(target=wait, daemon=True)
        hand.start()
        for _ in range(300):
            if pool.pins["c1"].get("parked") and pool.ledger.busy(cpu) == 0:
                break
            time.sleep(0.01)
        self.assertEqual(pool.ledger.busy(cpu), 0, "the cpu slot was not given back")
        self.assertFalse(pool.ledger.in_flight("c1"),
                         "the pin still claims its read slot")
        self.assertIsNotNone(pool.ledger.pick_slot(cpu, "asker"),
                             "the freed cpu slot was not handed out")
        typed = pool.readers.acquire("asker", 10, path=router.SYSTEMONE)
        self.assertTrue(typed, "a typed turn could not read on the cpu")
        self.assertIs(typed.backend, cpu, "the typed turn did not take the cpu")

        gpu.update(up=True, draining=False)           # the generator appears
        with pool.cv:
            pool.cv.notify_all()
        hand.join(10)
        self.assertFalse(hand.is_alive(), "the handoff never finished")
        self.assertTrue(got and got[0] is gpu, "the chat did not reach the gpu")
        self.assertEqual(pool.pins["c1"]["backend"], "gpu")
        self.assertIn(("restore", "gpu", "c1.park"), pool.link.calls,
                      "the parked read was not restored onto the gpu")
        self.assertEqual(pool.generate_queue.waits["gpu"], 0,
                         "the wait outlived the handoff")


class ATurnWaitsForTheCopyOfItsOwnConversation(unittest.TestCase):
    """Another turn took this conversation's slot and is writing its cache to
    a new file. The recall wants that file: the one before it is a turn older,
    and it is deleted when the save ends."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}])
        self.pool.backends[0].update(up=True, n_ctx=150000, slots=2)
        self.pool.pins["c1"] = dict(parked_copy("c1.park"), backend="cpu",
                                    slot=0, turns=2, parked_turn=1,
                                    turn=7, tokens=90000)
        self.go, self.saving = threading.Event(), threading.Event()
        save = self.pool.link.save

        def slow(*args, **kwargs):
            self.saving.set()
            self.go.wait(10.0)
            return save(*args, **kwargs)

        self.pool.link.save = slow
        other = threading.Thread(target=self.pool.copies.parks.ensure_parked,
                                 args=(self.pool.backends[0], "c2"))
        other.start()
        self.addCleanup(other.join, 10.0)
        self.addCleanup(self.go.set)
        self.assertTrue(self.saving.wait(5.0))

    def start(self, client):
        turn = threading.Thread(target=self.pool.turn, daemon=True, args=(
            router.Ask("/v1/chat/completions", prompt(10), "c1"), client))
        turn.start()
        return turn

    def test_it_recalls_the_copy_that_was_being_written(self):
        turn = self.start(FakeClient())
        turn.join(0.3)
        self.assertNotIn("restore", self.pool.link.ops())
        self.go.set()
        turn.join(10.0)
        self.assertFalse(turn.is_alive())
        self.assertEqual([call for call in self.pool.link.calls
                          if call[0] == "restore"],
                         [("restore", "cpu", "c1~2.park")])

    def test_the_copy_names_the_turn_it_holds(self):
        """The save began after turn 7. The next turn's number is in the pin
        before the save ends."""
        turn = self.start(FakeClient())
        for _ in range(500):
            if self.pool.pins["c1"].get("turn") != 7:
                break
            time.sleep(0.01)
        self.assertNotEqual(self.pool.pins["c1"].get("turn"), 7)
        self.go.set()
        turn.join(10.0)
        self.assertFalse(turn.is_alive())
        parks = [(f["name"], f["turn"]) for f in self.pool.dashboard.files
                 if f["did"] == "park"]
        self.assertEqual(parks, [("c1", 7)])

    def test_a_client_that_leaves_ends_the_wait(self):
        client = FakeClient()
        turn = self.start(client)
        turn.join(0.3)
        self.assertTrue(turn.is_alive(), "it did not wait")
        client._alive = False
        turn.join(5.0)
        self.assertFalse(turn.is_alive())
        self.assertNotIn("restore", self.pool.link.ops())


class ASecondConversationIsReadWhileTheFirstWaitsToGenerate(unittest.TestCase):
    """The gpu is busy with another reply, and a chat turn read on the one
    cpu slot waits for it. The next conversation's prompt is read on that
    same cpu slot meanwhile, rather than queue behind a slot nobody uses."""

    def test_the_second_read_runs_during_the_first_wait(self):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(gpu, 0)  # another reply runs
        cpu.update(up=True, n_ctx=150000)
        # Both come back to a copy, as most turns do: a pin from an earlier
        # turn is what makes the claim on the slot.
        pool.pins["c1"] = parked_copy("c1.park")
        pool.pins["c2"] = parked_copy("c2.park")
        first, second = FakeClient(), FakeClient()
        turns = [threading.Thread(
                     target=pool.turn, daemon=True,
                     args=(router.Ask("/v1/chat/completions", prompt(10), conv),
                           client))
                 for conv, client in (("c1", first), ("c2", second))]
        turns[0].start()
        for _ in range(500):
            if pool.generate_queue.waits["gpu"] == 1:
                break
            time.sleep(0.01)
        turns[1].start()
        for _ in range(300):
            if pool.generate_queue.waits["gpu"] == 2:
                break
            time.sleep(0.01)
        reads = [call[2] for call in pool.link.calls if call[0] == "read"]
        with pool.cv:
            pool.ledger.release(gpu)  # the other reply ends
            pool.cv.notify_all()
        for turn in turns:
            turn.join(10)
        self.assertEqual(len(reads), 2,
                         "the second prompt was not read during the wait")
        self.assertEqual(first.relayed, ["gpu"])
        self.assertEqual(second.relayed, ["gpu"])


class ATurnThatCannotBeCarriedReadsWhereItGenerates(unittest.TestCase):
    """A turn with no conversation has no pin, so no slot to carry. Read on
    a cpu that may not answer its path, it had nowhere to go and failed. It
    is read only where it may also be generated."""

    def pair(self):
        pool = make_pool([
            {"name": "cpu", "url": "http://cpu", "pref": 0,
             "generate": [router.SYSTEMONE]},
            {"name": "gpu", "url": "http://gpu", "pref": 1}])
        cpu, gpu = pool.backends
        cpu.update(up=True, n_ctx=150000)
        gpu.update(up=True, n_ctx=150000)
        return pool, cpu, gpu

    def test_a_chat_with_no_conversation_reads_on_the_gpu(self):
        pool, cpu, gpu = self.pair()
        got = pool.readers.acquire(None, 10, path="/v1/chat/completions")
        self.assertIs(got.backend, gpu, "it was read where it cannot be answered")

    def test_a_chat_with_a_conversation_still_reads_on_the_cpu(self):
        pool, cpu, gpu = self.pair()
        got = pool.readers.acquire("c1", 10, path="/v1/chat/completions")
        self.assertIs(got.backend, cpu)

    def test_a_typed_turn_with_no_conversation_reads_on_the_cpu(self):
        pool, cpu, gpu = self.pair()
        got = pool.readers.acquire(None, 10, path=router.SYSTEMONE)
        self.assertIs(got.backend, cpu)

    def test_with_the_gpu_draining_it_waits_and_never_takes_the_cpu(self):
        pool, cpu, gpu = self.pair()
        gpu["draining"] = True
        asked = []

        def alive():
            asked.append(None)
            return len(asked) < 2

        self.assertIsNone(pool.readers.acquire(None, 10, alive,
                                       path="/v1/chat/completions"))
        self.assertEqual(pool.ledger.busy(cpu), 0, "it took the cpu")


class ATurnWithNoConversationIsCarriedUnderAOnceKey(unittest.TestCase):
    """A table where no backend both reads and generates had nowhere to read
    a turn with no conversation, and refused it with a 503. It is read on a
    reader and carried under a key of its own, which is gone after the reply."""

    BODY = json.dumps({"input": "say hi"}).encode()

    def split(self):
        pool = make_pool([
            {"name": "gen", "url": "http://gen", "pref": 0, "prefill": False},
            {"name": "pre", "url": "http://pre", "pref": 1, "generate": False}])
        gen, pre = pool.backends
        gen.update(up=True, n_ctx=150000)
        pre.update(up=True, n_ctx=150000)
        return pool, gen, pre

    def test_a_split_table_needs_a_carry_key(self):
        pool, gen, pre = self.split()
        self.assertTrue(pool.readers.needs_carry_key("/v1/responses"))

    def test_a_backend_that_reads_and_generates_needs_none(self):
        self.assertFalse(one_backend().readers.needs_carry_key("/v1/responses"))

    def test_it_is_read_on_the_reader_and_answered_on_the_generator(self):
        pool, gen, pre = self.split()
        client = FakeClient()
        pool.turn(router.Ask("/v1/responses", self.BODY), client)
        self.assertEqual(client.failed, [])
        self.assertEqual(client.relayed, ["gen"])
        self.assertEqual([call[:2] for call in pool.link.calls
                          if call[0] in ("read", "restore")],
                         [("read", "pre"), ("restore", "gen")])

    def test_nothing_is_kept_under_the_key(self):
        pool, gen, pre = self.split()
        pool.turn(router.Ask("/v1/responses", self.BODY), FakeClient())
        self.assertEqual(dict(pool.pins), {})
        self.assertEqual((pool.ledger.busy(gen), pool.ledger.busy(pre)), (0, 0))


class ATurnIsSizedByWhereItCanBeGenerated(unittest.TestCase):
    """A chat turn read on a cpu waits for a generator that can hold it. One
    larger than every generator of its path waited for one that never came.
    It is refused up front instead, before any read."""

    def pair(self):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=1000)
        cpu.update(up=True, n_ctx=150000)
        return pool, gpu, cpu

    def test_a_chat_larger_than_every_generator_is_refused(self):
        pool, gpu, cpu = self.pair()
        client = FakeClient(alive=False)
        pool.turn(router.Ask("/v1/chat/completions", prompt(20000), "c1"),
                  client)
        self.assertEqual([code for code, _ in client.failed], [413])
        self.assertEqual(pool.link.ops(), [], "it was read anyway")

    def test_a_generator_that_is_down_still_counts(self):
        """The turn waits for a generator that restarts, so its ctx counts."""
        pool, gpu, cpu = self.pair()
        gpu.update(up=False, n_ctx=150000)
        self.assertEqual(pool.readers.largest("/v1/chat/completions"), 150000)

    def test_a_typed_turn_is_sized_by_the_cpu_that_answers_it(self):
        pool, gpu, cpu = self.pair()
        self.assertEqual(pool.readers.largest(router.SYSTEMONE), 150000)


class AWaitForAGeneratorHasADeadline(unittest.TestCase):
    """A chat turn read on a cpu waits for a generator. A streaming client
    keeps it alive, and the claim on its conversation holds back the next
    turn, so a gpu out for good held both for as long as the client stayed.
    The wait ends after generate_patience and the turn is answered as
    overloaded, which the client sends again. The read stays parked, so the
    next turn starts from it."""

    def test_a_client_that_stays_is_waited_for_thirty_minutes(self):
        """Ten minutes ended 38 turns whose clients were still there."""
        self.assertEqual(router.Tuning().generate_patience, 30 * 60)

    def duo(self, draining=False):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}],
            tuning=replace(SANDBOX.tuning, generate_patience=0.3))
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000, draining=draining)
        cpu.update(up=True, n_ctx=150000)
        pool.pins["c1"] = parked_copy(name=None)
        pool.pins["c1"].update(backend="cpu", slot=0)
        pool.ledger.claim_read(cpu, 0, "c1")  # the read holds it
        return pool, gpu, cpu

    def check_it_gave_up(self, pool, gpu, cpu):
        with self.assertRaises(router.Overloaded):
            lease = ReaderLease(pool, cpu, "c1")
            pool.generate_queue.hand_off("c1", lease, 10, path="/v1/chat/completions",
                          alive=lambda: True)
        # The reader went back for the wait and stays given back: another
        # turn may read in its slot by now.
        self.assertEqual(pool.ledger.busy(cpu), 0)
        self.assertEqual(pool.generate_queue.waits["gpu"], 0,
                         "the wait outlived the handoff")
        self.assertEqual(pool.ledger.pick_slot(gpu, "other"), 0,
                         "a slot handed to the carry is still held")
        self.assertTrue(pool.pins["c1"]["parked"], "the read was not kept")

    def test_a_gpu_that_stays_out_ends_the_wait(self):
        pool, gpu, cpu = self.duo(draining=True)
        self.check_it_gave_up(pool, gpu, cpu)

    def test_a_gpu_with_no_free_slot_ends_the_wait(self):
        pool, gpu, cpu = self.duo()
        pool.ledger.claim_read(gpu, 0)  # its one slot is taken
        self.check_it_gave_up(pool, gpu, cpu)
        self.assertEqual(pool.ledger.busy(gpu), 1)

    def test_the_turn_fails_and_puts_everything_back(self):
        pool, gpu, cpu = self.duo(draining=True)
        del pool.pins["c1"]
        pool.ledger.release(cpu)
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  client)
        self.assertEqual([code for code, _ in client.failed], [529])
        self.assertEqual(client.relayed, [])
        self.assertEqual(pool.ledger.busy(cpu), 0)
        self.assertEqual(pool.ledger.busy(gpu), 0)
        self.assertNotIn("c1", pool.waiting.turns)
        self.assertFalse(pool.ledger.in_flight("c1"))
        self.assertTrue(pool.pins["c1"]["parked"], "the read was not kept")


class TwoGeneratorsAnswerTwoTurnsAtOnce(unittest.TestCase):
    """gen0 and gen1 have one slot each. A turn carried while gen0 writes a
    reply is answered on gen1, not queued behind gen0."""

    def test_the_second_turn_is_answered_on_the_free_generator(self):
        pool = make_pool([
            {"name": "gen0", "url": "http://gen0", "pref": 0, "prefill": False},
            {"name": "gen1", "url": "http://gen1", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gen0, gen1, cpu = pool.backends
        for be in pool.backends:
            be.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(gen0, 0)  # another reply runs
        client = FakeClient()
        turn = threading.Thread(target=pool.turn, daemon=True, args=(
            router.Ask("/v1/chat/completions", prompt(10), "c1"), client))
        turn.start()
        turn.join(5)
        client._alive = False                  # ends a wait gone wrong
        with pool.cv:
            pool.cv.notify_all()
        turn.join(5)
        self.assertEqual(client.relayed, ["gen1"])
        self.assertEqual([pool.ledger.busy(be) for be in (gen0, gen1, cpu)],
                         [1, 0, 0])


class AFaultInTheWaitGivesTheReaderBackOnce(unittest.TestCase):
    """A fault nobody planned for, raised while a turn waits for a generator
    with its reader already given back. The turn's ending gave the reader
    back a second time, and its count went below zero."""

    def test_the_reader_count_stays_whole(self):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(gpu, 0)  # another reply runs
        cpu.update(up=True, n_ctx=150000)

        def fault(*args, **kwargs):
            raise RuntimeError("a fault in the wait")

        pool.generate_queue.wait_to_generate = fault
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  client)
        self.assertEqual([code for code, _ in client.failed], [502])
        self.assertEqual(pool.ledger.busy(cpu), 0)
        self.assertEqual(pool.ledger.busy(gpu), 1)
        self.assertNotIn("c1", pool.waiting.turns)
        self.assertFalse(pool.ledger.in_flight("c1"))

    def test_a_fault_while_no_generator_is_up_is_counted_once(self):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000, draining=True)
        cpu.update(up=True, n_ctx=150000)
        looked = []
        first_look = pool.generate_queue.generators

        def fault_on_the_second_look(*args, **kwargs):
            looked.append(None)
            if len(looked) > 1:
                raise RuntimeError("a fault in the wait")
            return first_look(*args, **kwargs)

        pool.generate_queue.generators = fault_on_the_second_look
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  client)
        self.assertEqual([code for code, _ in client.failed], [502])
        self.assertEqual(pool.ledger.busy(cpu), 0)

    def test_a_reader_that_kept_its_slot_is_released_once(self):
        """A reader that may answer the path keeps its slot through the
        wait, so the turn's ending is the one that releases it."""
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000)
        pool.ledger.claim_read(gpu, 0)
        cpu.update(up=True, n_ctx=150000)

        def fault(*args, **kwargs):
            raise RuntimeError("a fault in the wait")

        pool.generate_queue.wait_to_generate = fault
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  client)
        self.assertEqual([code for code, _ in client.failed], [502])
        self.assertEqual(pool.ledger.busy(cpu), 0)
        self.assertFalse(pool.ledger.in_flight("c1"))


class ASlotGivenBackIsNotSavedAgain(unittest.TestCase):
    """A chat turn waiting for a generator has parked its read and given the
    cpu slot back. Another turn may read in that slot now. If the copy is
    then dropped for disk room and the client leaves, the turn's ending must
    not save that slot under this conversation's name: it is not its own."""

    def test_a_client_that_leaves_after_the_slot_went_back_saves_nothing(self):
        pool = make_pool([
            {"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False},
            {"name": "cpu", "url": "http://cpu", "pref": 1,
             "generate": [router.SYSTEMONE]}])
        gpu, cpu = pool.backends
        gpu.update(up=True, n_ctx=150000, draining=True)
        cpu.update(up=True, n_ctx=150000)
        client = FakeClient()

        def alive():
            record = pool.pins.get("c1") or {}
            if record.get("parked") and pool.ledger.busy(cpu) == 0:
                with pool.cv:
                    record["parked"] = None     # dropped for disk room
                return False                    # and the client leaves
            return True

        client.alive = alive
        pool.turn(router.Ask("/v1/chat/completions", prompt(10), "c1"),
                  client)
        saves = [call for call in pool.link.calls if call[0] == "save"]
        self.assertEqual(len(saves), 1,
                         "a slot given back was saved under its name")
        self.assertEqual(pool.ledger.busy(cpu), 0)
        self.assertNotIn("c1", pool.waiting.turns)


class AConversationIsNamedOnce(unittest.TestCase):
    """A request that waits for its model's turn is named for the card's
    queue and again for its pool. Ask.fields parses the body once, and
    Ask.naming makes the guess from it once."""

    def test_the_guess_is_made_once(self):
        from unittest import mock
        import router.pool.turn as turn
        body = json.dumps({"messages": [{"role": "system", "content": "s" * 100},
                                        {"role": "user", "content": "hi"}]}).encode()
        ask = router.Ask("/v1/chat/completions", body)
        with mock.patch.object(turn, "conversation_id", wraps=turn.conversation_id) as named:
            first = ask.naming
            self.assertEqual(ask.naming, first)
        self.assertEqual(named.call_count, 1)


if __name__ == "__main__":
    unittest.main()
