"""One turn: the steps from a prompt to the reply, and the seam back to
whoever asked.

A Turn talks to its client through these operations and values. The
handler is the only real client; a test writes its own, which is what lets a
whole turn run with no socket.

    kind                   which client program asked, for the event log
    facts                  what it says about itself in its headers: its
                           timeout, retry and version, for the event log
    went                   why the client stopped waiting, once alive() is False
    wait                   a Wait: what the request waited for before a
                           backend took it. The card and the turn add to it
    alive()                False once the client has gone
    open(opening)          start the stream, with its protocol's opening event
    settle()               stop the keep-alive. Twice is safe
    relay(link, be, fields, body, prefilled, begun)
                           ask this backend, through its pool's link, for the
                           reply and send it to the client, with what the
                           read pass prefilled reported as a cache write.
                           `body` is the bytes the client sent, or None when
                           `fields` is not what they say. `begun` is called
                           when the reply begins. Returns the Reply: what the
                           reply said of itself. Raises Gone when the client
                           has left
    answer(payload)        send one whole reply the router composed. Raises
                           Gone when the client has left
    fail(code, message)    say the turn cannot be served. Once a stream has
                           begun there is no status line left, so a client
                           that opened one may only be able to send `message`
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property

from ..identity import conversation_id, once_key, prompt_key, short_key
from ..protocol.systemone import SYSTEMONE_UP, answers, systemone_largest
from ..protocol.body import (fields_of, hoist_system, prompt_cuts, read_only,
                             tool_errors, wants_stream, with_template_effort)
from ..protocol.dialect import dialect_of
from ..protocol.reply import Reply
from ..sizing import request_cost
from ..transport import Gone, Overloaded, holds_reader


def capture(directory, conv, body, keep):
    """Write one request body down, for comparing two turns offline. Kept
    per conversation, so a busy client cannot crowd out a quiet one."""
    if directory is None:
        return
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tag = short_key(conv).replace("/", "_")
        name = f"{time.time_ns()}-{tag}.json"
        (directory / name).write_bytes(body)
        kept = sorted(directory.glob(f"*-{tag}.json"))
        # max: a negative bound counts from the end and would keep fewer.
        for spent in kept[:max(0, len(kept) - keep)]:
            spent.unlink(missing_ok=True)
    except OSError as err:
        print(f"[router] could not write the capture: {err}", flush=True)


def how_started(warm, recalled, loaded):
    """Name what a request extended instead of reading. `warm`: its own
    cache was in a slot. `recalled`: its own copy came back from disk.
    `loaded`: a saved opening was put in the slot."""
    if recalled:
        return "recalled"
    if loaded:
        return "saved prompt"
    if warm:
        return "warm slot"
    return "cold"


def timing_fields(read, reply):
    """What a turn's two timing objects say, decomposed for the request
    event. `read` is the read pass's, `reply` the streamed answer's. `ctx` is
    the slot after generation: cached, read and written, or None when neither
    object carried a number. Either may be missing, or not an object at all
    if an upstream sent something else, so a non-dict is dropped."""
    read = read if isinstance(read, dict) else {}
    reply = reply if isinstance(reply, dict) else {}
    cache_n, prompt_n = read.get("cache_n"), read.get("prompt_n")
    predicted, drafted = reply.get("predicted_n"), reply.get("draft_n")
    accepted = reply.get("draft_n_accepted")
    parts = [v for v in (cache_n, prompt_n, predicted) if v is not None]
    # A server with the step timings (exp/gentrace) splits a generate step
    # into parts. Keep the count and each part's mean; a total is the two
    # multiplied.
    steps = {k: v for k, v in reply.items()
             if k == "gen_steps" or (k.startswith("gen_") and k.endswith("_per_step_ms"))}
    return steps | {
        "ctx": sum(parts) if parts else None,
        "pre_ms": read.get("prompt_ms"),
        "gen_ms": reply.get("predicted_ms"),
        "gen_n": predicted,
        "tg": reply.get("predicted_per_second"),
        "draft_n": drafted,
        "accept": (round(100.0 * accepted / drafted, 1)
                   if drafted and accepted is not None else None),
        # True when the server cut the thinking at the session's budget.
        "budget_hit": reply.get("reasoning_budget_hit"),
    }


def read_timings(answer):
    """What the read pass's reply says it read, as a `timings` object. The
    anthropic reply has none, and its usage holds the same two counts:
    input_tokens is what the pass prefilled, cache_read_input_tokens what
    it found in the slot. A malformed reply gives an empty object."""
    answer = answer if isinstance(answer, dict) else {}
    timing = answer.get("timings")
    if isinstance(timing, dict):
        return timing
    usage = answer.get("usage")
    if not isinstance(usage, dict):
        return {}
    return {"prompt_n": usage.get("input_tokens"),
            "cache_n": usage.get("cache_read_input_tokens")}


def model_fields(served, asked):
    """The request event's model fields: the model that served, and the one
    asked for when it was another. A router that names no model writes
    neither, as it did before it knew of models."""
    if served is None:
        return {}
    return {"model": served, "asked_model": asked if asked != served else None}


def name_conversation(ask):
    """Which conversation this turn belongs to, and how the router knew it.

    The conversation the client named beats a guess from the prompt, and
    covers /v1/messages, where the system prompt is a separate field. Read it
    as Ask.naming, which decides once per request: a request that waits for
    the card is named for the card's queue and again for its pool.
    """
    if ask.conv:
        return ask.conv, "header"
    named = prompt_key(ask.fields)
    if named:
        return named, "cache_key"
    named = conversation_id(ask.fields)
    return named, ("hash" if named else "none")


class Wait:
    """What one request waited for before a backend took it: its place in
    a queue, and model swaps. Seconds."""

    def __init__(self):
        self.queue = 0.0
        self.swap = 0.0

    def add(self, queue, swap=0.0):
        self.queue += queue
        self.swap += swap

    @contextmanager
    def timed(self, swap_clock):
        """Add the time spent inside. What swap_clock(), the seconds spent
        swapping so far, grew by meanwhile is swap; the rest is queue."""
        began, swapped = time.monotonic(), swap_clock()
        try:
            yield
        finally:
            waited = time.monotonic() - began
            swap = min(waited, swap_clock() - swapped)
            self.add(waited - swap, swap)

    def fields(self):
        """Milliseconds, as the request event and the reply headers give them."""
        queue, swap = round(1000 * self.queue), round(1000 * self.swap)
        return {"queue_ms": queue, "swap_ms": swap, "wait_ms": queue + swap}


@dataclass(frozen=True)
class Ask:
    """What one client sent for one turn, as the router reads it.

    `conv` is the conversation a header named, which beats any guess from the
    prompt. The rest of what a turn needs it reads out of the body.
    """

    path: str
    body: bytes
    conv: str | None = None
    # What a typed question asks for, or None for an ordinary turn. The
    # handler plans it: a body it cannot plan is a 400 the public port owes
    # the client.
    plan: dict | None = None
    # What the client posted, when `body` is not it. A typed question's body
    # is rebuilt from the plan, and what came in is not: a capture of the
    # rebuilt one says nothing about the client. None means `body` is it.
    sent: bytes | None = None

    @cached_property
    def fields(self):
        """The body as json, or None when it is not json. Parsed at the first
        look and never again: a body is megabytes. Every step of the turn
        reads this one, so nothing may change it."""
        return fields_of(self.body)

    naming = cached_property(name_conversation)

    @cached_property
    def dialect(self):
        """The chat protocol the client speaks, chosen once from the path."""
        return dialect_of(self.path)


class Turn:
    """One prompt the client sends, and the reply it gets."""

    def __init__(self, pool):
        self.pool = pool

    def say_answers(self, plan, be, slot, client, began, timing):
        """Ask every question against the slot that holds the state, and
        answer in one piece. There is one reply a question to gather, so
        there is nothing to stream on."""
        said, wrote, steps = answers(self.pool.link, be, slot, plan,
                                     self.pool.tuning.read_timeout,
                                     client.alive)
        read = timing.get("prompt_n") or 0
        reused = timing.get("cache_n") or 0
        client.answer({
            "model": plan["model"],
            "answers": said,
            "usage": {"input_tokens": read + reused, "output_tokens": wrote},
            "router": {"backend": be["name"], "read": read, "reused": reused,
                       "took": round(time.time() - began, 2),
                       "questions": steps},
        })

    def run(self, ask, client):
        pool = self.pool
        # A typed plan asks every question against one slot, so size it by
        # its longest question, not by the first one the read pass carries.
        sized = Ask(ask.path, systemone_largest(ask.plan)) if ask.plan else ask
        tokens, images, image_charge = request_cost(
            sized.body, sized.fields, pool.watch.vision(), pool.tuning)
        # `tokens` carries reply_tokens of room the client never sent.
        prompt_tokens = max(0, tokens - pool.tuning.reply_tokens)
        largest = pool.readers.largest(ask.path)
        if largest and tokens > largest:
            return client.fail(413, f"needs about {tokens} tokens. "
                                    f"The largest backend holds {largest}.")
        if not largest:
            return client.fail(503, "no backend is up yet")

        conv, conv_source = ask.naming
        work = "typed" if ask.plan else None
        # The backend has never heard of the router's typed path.
        up_path = SYSTEMONE_UP if ask.plan else ask.path
        # What came in, not what the router rebuilt from it: a capture of the
        # router's own body is the one thing it cannot be read back for.
        # Before a once key: captures are kept per key, so one key a turn
        # would never be trimmed.
        capture(pool.capture_dir, conv, ask.sent or ask.body,
                pool.tuning.capture_keep)
        once = not conv and pool.readers.needs_carry_key(ask.path)
        if once:
            conv, conv_source = once_key(), "once"
        short = short_key(conv) if conv else None
        # Some templates refuse a late system message.
        fields = hoist_system(ask.fields)
        if fields is not ask.fields:
            print(f"[router] a late system message became a user message "
                  f"for {ask.path}", flush=True)
            pool.events.write("start_over", conv=short, reason="late_system",
                              client=client.kind, path=ask.path)
        # Before anything reads the prompt: the effort changes its first
        # line, so the cuts and the read pass must see it.
        fields, effort, asked_effort = with_template_effort(
            fields, ask.dialect, pool.tuning.effort_map)
        # A body nothing changed goes on as the bytes the client sent.
        body = ask.body if fields is ask.fields else None
        cuts, messages, system, tools = prompt_cuts(fields, pool.tuning)
        errors = tool_errors(messages)
        start = time.time()
        asked = read_only(fields)
        if asked is not None and wants_stream(fields):
            client.open(ask.dialect.opening(fields))

        ticket = pool.waiting.begin(conv, tokens, images, image_charge)
        mine = False
        waited_on = None
        try:
            mine = pool.waiting.claim_turn(conv, ticket, client.alive, work)
            got = pool.readers.acquire(conv, tokens, client.alive, ask.path,
                               ticket) if mine else None
        except BaseException:
            # The same ending as the branch below, for a way out nobody
            # planned. finish_turn matches on the ticket, so it is a no-op
            # unless this turn held the claim; "done" is guarded, because one
            # for a turn that never claimed deletes the row of the one
            # running. settle() stops a keep-alive `open` may already have
            # started: it runs before the claim is taken.
            if mine:
                pool.dashboard.note_stage(conv, "done")
            pool.waiting.finish_turn(conv, ticket)
            client.settle()
            raise
        finally:
            # The reason acquire stopped waiting, kept before the waiter is
            # dropped.
            waited_on = pool.waiting.end(ticket)
        waited = time.time() - start
        client.wait.add(waited)
        if not got:
            # Only if this turn held it: Flow is keyed by conversation,
            # so otherwise this deletes the running turn's row.
            if mine:
                pool.dashboard.note_stage(conv, "done")
            pool.waiting.finish_turn(conv, ticket)
            client.settle()
            return client.fail(503, "no backend can serve this request"
                               if client.alive()
                               else "the client left while waiting for a backend")
        be, slot = got
        serving = be
        answered = False                       # a generator began the reply
        left = False                           # the client gave up
        timing = {}                            # what it says of the read
        reply = Reply()                        # what the reply says of itself
        # With nowhere else to generate, the call that generates reads too: a
        # second call would render and tokenize the whole prompt again.
        one_call = (asked is not None and not ask.plan
                    and pool.generate_queue.stays(be, ask.path))
        recalled = loaded = warm = False
        recall_s = handoff_s = readers = None

        def begun():
            """The prompt is read, and the reply begins."""
            nonlocal answered, readers
            answered = True
            if one_call:
                pool.slots.note_slot(conv, slot)
            if serving is be:
                # Nothing was carried. hand_off already noted a carried turn.
                pool.dashboard.note_stage(conv, "generate", be["name"], slot, work)
            # Counted where the reply will be generated: a read landing there
            # while it runs is what makes the first tokens late.
            readers = pool.readers.on_node(serving.get("node"))

        # Held from here. Every way out runs the same ending: claim_turn
        # has no deadline, so a claim left behind stops the conversation.
        try:
            warm = bool(conv) and pool.slots.holds_slot(conv)
            # A typed turn answers where it is read: hand_off is not asked to
            # move it, so nothing waits for a generator on its behalf.
            pool.dashboard.note_stage(conv, "prefill", be["name"], slot, work,
                            stays=bool(ask.plan) or one_call)
            if not pool.copies.parks.wait_for_copy(conv, client.alive):
                raise Gone("while its copy was written")
            pool.copies.parks.ensure_parked(be, conv)
            pool.slots.take_slot(be, slot, conv)
            if pool.copies.forget_stale_park(conv, cuts):
                pool.events.write("start_over", conv=short, reason="stale_copy",
                                  client=client.kind, path=ask.path)
            started_recall = time.time()
            recalled = pool.copies.recall(conv, be, slot)
            recall_s = time.time() - started_recall
            loaded = (not recalled
                      and pool.openings.warm_prefix(
                          conv, cuts, messages, system, tools, be, slot,
                          ask.path, alive=client.alive,
                          template=(asked or {}).get("chat_template_kwargs")))
            if one_call:
                fields, body = dict(fields, id_slot=slot), None
            elif asked is not None:
                answer = pool.link.work(be, up_path,
                                        dict(asked, id_slot=slot),
                                        client.alive, pool.tuning.read_timeout)
                timing = read_timings(answer)
                pool.slots.note_slot(conv, slot)
                started_handoff = time.time()
                serving = pool.generate_queue.hand_off(
                    conv, be, tokens, alive=client.alive,
                    migrate=not ask.plan, path=ask.path)
                handoff_s = time.time() - started_handoff
                if serving is None:
                    raise Gone("after its prompt was parked")
            if not one_call:
                begun()
            if ask.plan:
                client.settle()
                self.say_answers(ask.plan, serving,
                                 slot if serving is be else None,
                                 client, start, timing)
            else:
                reply = client.relay(pool.link, serving, fields, body,
                                     timing.get("prompt_n"),
                                     begun if one_call else None)
        except Gone as gone:
            # Nobody to answer. What the read got through is parked below.
            print(f"[router] {short} left {gone}, {time.time() - start:.0f}s "
                  f"into {(serving or be)['name']} ({client.went})", flush=True)
            left = True
        except Overloaded as err:
            if not holds_reader(err):
                serving = None                 # nothing left to release
            client.settle()                    # before the stream's last word
            client.fail(529, str(err))
        except Exception as err:
            if not holds_reader(err):
                serving = None                 # nothing left to release
            client.settle()                    # before the stream's last word
            client.fail(502, f"{be['name']}: {err}")
        finally:
            client.settle()
            parking = False
            try:
                if serving is not None:
                    pool.holds.note(conv, serving, cuts)
                # Before the release: ensure_parked skips a record in flight,
                # so no other turn starts a save of this one.
                if once:
                    pool.slots.forget(conv)
                if serving is not None:
                    pool.slots.release(serving, conv)
                # After the release: these write the copy that is not behind.
                # None: hand_off parked the read and gave the slot back, so
                # what is in it now may be another turn's. A read that ended
                # is whole in its slot.
                if left and not answered and serving is not None:
                    pool.copies.parks.park_partial(conv, be, slot)
                if serving is not None:
                    parking = pool.copies.worker.park_later(serving, conv, ticket,
                                                     path=ask.path)
            except Exception as err:
                # claim_turn has no deadline, so the lines below must run.
                print(f"[router] {short} could not be put away: {err}",
                      flush=True)
            took = time.time() - start
            if one_call:
                timing = read_timings({"timings": reply.timings,
                                       "usage": reply.usage})
            started = how_started(warm, recalled, loaded)
            pool.dashboard.note_stage(conv, "done")
            if not parking:
                pool.waiting.finish_turn(conv, ticket)
            # One decomposed record of what this turn took. `backend` above is
            # the reader and `serving` the generator. Each carries its own
            # build and node: `build`/`node` describe the reader, so a carried
            # turn is not filed under the reader with the generator's build.
            settled = serving or be
            record = timing_fields(timing, reply.timings)
            record.update(
                serving=settled["name"],
                slot=(slot if serving is be else pool.slots.pin_slot(conv)),
                node=be.get("node"),
                build=pool.watch.read_settings(be).get("build"),
                serving_node=settled.get("node"),
                serving_build=pool.watch.read_settings(settled).get("build"),
                fingerprint=reply.fingerprint,
                recall_s=round(recall_s, 2) if recall_s is not None else None,
                handoff_s=round(handoff_s, 2) if handoff_s is not None else None,
                readers_on_node=readers,
                waited_on=waited_on,
                reasoning_effort=effort,
                asked_effort=asked_effort,
                **model_fields(pool.model, (ask.plan or asked or {}).get("model")))
            read = {"read_prompt_n": timing.get("prompt_n"),
                    "read_cache_n": timing.get("cache_n")}
            pool.dashboard.note_request(conv, be, ask.path, took, waited, started,
                              prompt_tokens, images=images,
                              image_tokens_=image_charge, **read, **record)
            if reply.usage is not None:
                pool.events.write("usage", backend=settled["name"], conv=short,
                                  path=ask.path,
                                  **ask.dialect.usage_event(reply.usage))
            pool.events.write("request", conv=short, source=conv_source,
                              client=client.kind, path=ask.path,
                              est_tokens=tokens, n_cuts=len(cuts),
                              backend=be["name"], started=started,
                              took=round(took, 3), waited=round(waited, 3),
                              left=left or None, **read, **record,
                              **client.wait.fields(),
                              tool_errors=errors, **client.facts,
                              **(reply.facts or {}))
            # Only POST reaches a turn: the handler refuses every other method
            # on an inference path. The reader may not be the generator: a cpu
            # reads a chat prompt and the gpu says the words. Naming both keeps
            # an operator from reading the reader's name as where it answered.
            if answered:
                print(f"[router] POST {ask.path} read on {be['name']}, "
                      f"generates on {settled['name']} {took:.1f}s", flush=True)
            else:
                print(f"[router] POST {ask.path} read on {be['name']}, "
                      f"no reply {took:.1f}s", flush=True)
