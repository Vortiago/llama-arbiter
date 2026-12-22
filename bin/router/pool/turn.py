"""One turn: the steps from a prompt to the reply, and the seam back to
whoever asked.

A Turn talks to its client through six operations and five values. The
handler is the only real client; a test writes its own, which is what lets a
whole turn run with no socket.

    kind                   which client program asked, for the event log
    facts                  what it says about itself in its headers: its
                           timeout, retry and version, for the event log
    reply_facts            what the reply did, once relayed: its tool calls
                           and why it stopped, or None
    went                   why the client stopped waiting, once alive() is False
    wait                   a Wait: what the request waited for before a
                           backend took it. The card and the turn add to it
    alive()                False once the client has gone
    open(opening)          start the stream, with its protocol's opening event
    settle()               stop the keep-alive. Twice is safe
    relay(be, body, conv, prefilled)
                           send this backend's reply to the client, with what
                           the read pass prefilled reported as a cache write
    answer(payload)        send one whole reply the router composed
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
from ..protocol.body import (hoist_system, prompt_cuts, read_only,
                             tool_errors, wants_stream, with_template_effort)
from ..protocol.sse import opening_event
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
    as Ask.naming, which decides once per request: a re-parse of a ctx 150000
    turn is megabytes, and a request that waits for the card is named twice.
    """
    if ask.conv:
        return ask.conv, "header"
    named = prompt_key(ask.body)
    if named:
        return named, "cache_key"
    named = conversation_id(ask.body)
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

    naming = cached_property(name_conversation)


class Turn:
    """One prompt the client sends, and the reply it gets."""

    def __init__(self, pool):
        self.pool = pool

    def say_answers(self, plan, be, slot, client, began, read_stats):
        """Ask every question against the slot that holds the state, and
        answer in one piece. There is one reply a question to gather, so
        there is nothing to stream on."""
        said, wrote, steps = answers(self.pool.link, be, slot, plan,
                                     self.pool.tuning.read_timeout,
                                     client.alive)
        read = read_stats.get("read_prompt_n") or 0
        reused = read_stats.get("read_cache_n") or 0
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
        sized = systemone_largest(ask.plan) if ask.plan else ask.body
        tokens, images, image_charge = request_cost(sized, pool.vision(),
                                                    pool.tuning)
        # `tokens` carries reply_tokens of room the client never sent.
        prompt_tokens = max(0, tokens - pool.tuning.reply_tokens)
        largest = pool.largest(ask.path)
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
        once = not conv and pool.needs_carry_key(ask.path)
        if once:
            conv, conv_source = once_key(), "once"
        short = short_key(conv) if conv else None
        # Some templates refuse a late system message. A typed body is
        # built by the handler, and always in order, so asking would parse the
        # whole state again to learn nothing.
        body = ask.body if ask.plan else hoist_system(ask.body)
        if body is not ask.body:
            print(f"[router] a late system message became a user message "
                  f"for {ask.path}", flush=True)
            pool.events.write("start_over", conv=short, reason="late_system",
                              client=client.kind, path=ask.path)
        # Before anything reads the prompt: the effort changes its first
        # line, so the cuts and the read pass must see it.
        body, effort, asked_effort = (
            (body, None, None) if ask.plan
            else with_template_effort(body, ask.path, pool.tuning.effort_map))
        cuts, messages, system, tools = prompt_cuts(body, pool.tuning)
        # Read here, from the parse prompt_cuts already made.
        errors = tool_errors(messages)
        start = time.time()
        asked = read_only(body)
        if asked is not None and wants_stream(body):
            client.open(opening_event(ask.path, body))

        ticket = pool.begin_wait(conv, tokens, images, image_charge)
        mine = False
        waited_on = None
        try:
            mine = pool.claim_turn(conv, ticket, client.alive, work)
            got = pool.acquire(conv, tokens, client.alive, ask.path,
                               ticket) if mine else None
        except BaseException:
            # The same ending as the branch below, for a way out nobody
            # planned. finish_turn matches on the ticket, so it is a no-op
            # unless this turn held the claim; "done" is guarded, because one
            # for a turn that never claimed deletes the row of the one
            # running. settle() stops a keep-alive `open` may already have
            # started: it runs before the claim is taken.
            if mine:
                pool.note_stage(conv, "done")
            pool.finish_turn(conv, ticket)
            client.settle()
            raise
        finally:
            # The reason acquire stopped waiting, kept before the waiter is
            # dropped.
            waited_on = pool.end_wait(ticket)
        waited = time.time() - start
        client.wait.add(waited)
        if not got:
            # Only if this turn held it: Flow is keyed by conversation,
            # so otherwise this deletes the running turn's row.
            if mine:
                pool.note_stage(conv, "done")
            pool.finish_turn(conv, ticket)
            client.settle()
            return client.fail(503, "no backend can serve this request"
                               if client.alive()
                               else "the client left while waiting for a backend")
        be, slot = got
        serving = be
        answered = False                       # a body reached a generator
        left = False                           # the client gave up mid-read
        read_stats = {}
        recalled = loaded = warm = False
        recall_s = handoff_s = readers = None
        # Held from here. Every way out runs the same ending: claim_turn
        # has no deadline, so a claim left behind stops the conversation.
        try:
            warm = bool(conv) and pool.holds_slot(conv)
            # A typed turn answers where it is read: hand_off is not asked to
            # move it, so nothing waits for a generator on its behalf.
            pool.note_stage(conv, "prefill", be["name"], slot, work,
                            stays=bool(ask.plan))
            pool.ensure_parked(be, conv)
            pool.take_slot(be, slot, conv)
            if pool.forget_stale_park(conv, cuts):
                pool.events.write("start_over", conv=short, reason="stale_copy",
                                  client=client.kind, path=ask.path)
            started_recall = time.time()
            recalled = pool.recall(conv, be, slot)
            recall_s = time.time() - started_recall
            loaded = (not recalled
                      and pool.warm_prefix(conv, cuts, messages, system, tools,
                                           be, slot, ask.path,
                                           alive=client.alive,
                                           template=(asked or {}).get(
                                               "chat_template_kwargs")))
            # warm_prefix was their last reader, and each holds a parsed
            # copy of the prompt. The read below runs for tens of minutes.
            messages = system = tools = None
            if asked is not None:
                # `asked` is reused: a second parse of this body is megabytes.
                answer = pool.link.work(be, up_path,
                                        dict(asked, id_slot=slot),
                                        client.alive, pool.tuning.read_timeout)
                timing = read_timings(answer)
                read_stats = {"read_prompt_n": timing.get("prompt_n"),
                              "read_cache_n": timing.get("cache_n"),
                              # The whole object, so the request record can
                              # decompose it with the reply's.
                              "read_timings": timing}
                pool.note_slot(conv, slot)
                started_handoff = time.time()
                serving = pool.hand_off(conv, be, tokens,
                                        alive=client.alive,
                                        migrate=not ask.plan,
                                        path=ask.path)
                handoff_s = time.time() - started_handoff
                if serving is None:
                    raise Gone("after its prompt was parked")
            if serving is be:
                # Nothing was carried. hand_off already noted a carried turn.
                pool.note_stage(conv, "generate", be["name"], slot, work)
            # Counted where the reply will be generated: a read landing there
            # while it runs is what makes the first tokens late.
            readers = pool.readers_on_node(serving.get("node"))
            client.settle()
            answered = True
            if ask.plan:
                self.say_answers(ask.plan, serving,
                                 slot if serving is be else None,
                                 client, start, read_stats)
            else:
                client.relay(serving, body, conv,
                             read_stats.get("read_prompt_n"))
        except Gone as gone:
            # Nobody to answer. What the read got through is parked below.
            print(f"[router] {short} left {gone}, {time.time() - start:.0f}s "
                  f"into {be['name']} ({client.went})", flush=True)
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
                    pool.note_holds(conv, serving, cuts)
                # Before the release: ensure_parked skips a record in flight,
                # so no other turn starts a save of this one.
                if once:
                    pool.forget(conv)
                if serving is not None:
                    pool.release(serving, conv)
                # After the release: these write the copy that is not behind.
                # None: hand_off parked the read and gave the slot back, so
                # what is in it now may be another turn's.
                if left and serving is not None:
                    pool.park_partial(conv, be, slot)
                if serving is not None:
                    parking = pool.park_later(serving, conv, ticket,
                                              path=ask.path)
            except Exception as err:
                # claim_turn has no deadline, so the lines below must run.
                print(f"[router] {short} could not be put away: {err}",
                      flush=True)
            took = time.time() - start
            started = how_started(warm, recalled, loaded)
            pool.note_stage(conv, "done")
            if not parking:
                pool.finish_turn(conv, ticket)
            # One decomposed record of what this turn took. `backend` above is
            # the reader and `serving` the generator. Each carries its own
            # build and node: `build`/`node` describe the reader, so a carried
            # turn is not filed under the reader with the generator's build.
            settled = serving or be
            record = timing_fields(read_stats.get("read_timings"),
                                   getattr(client, "timings", None))
            record.update(
                serving=settled["name"],
                slot=(slot if serving is be else pool.pin_slot(conv)),
                node=be.get("node"),
                build=pool.read_settings(be).get("build"),
                serving_node=settled.get("node"),
                serving_build=pool.read_settings(settled).get("build"),
                fingerprint=getattr(client, "system_fingerprint", None),
                recall_s=round(recall_s, 2) if recall_s is not None else None,
                handoff_s=round(handoff_s, 2) if handoff_s is not None else None,
                readers_on_node=readers,
                waited_on=waited_on,
                reasoning_effort=effort,
                asked_effort=asked_effort,
                **model_fields(pool.model, (ask.plan or asked or {}).get("model")))
            read = {"read_prompt_n": read_stats.get("read_prompt_n"),
                    "read_cache_n": read_stats.get("read_cache_n")}
            pool.note_request(conv, be, ask.path, took, waited, started,
                              prompt_tokens, images=images,
                              image_tokens_=image_charge, **read, **record)
            pool.events.write("request", conv=short, source=conv_source,
                              client=client.kind, path=ask.path,
                              est_tokens=tokens, n_cuts=len(cuts),
                              backend=be["name"], started=started,
                              took=round(took, 3), waited=round(waited, 3),
                              left=left or None, **read, **record,
                              **client.wait.fields(),
                              tool_errors=errors, **client.facts,
                              **(client.reply_facts or {}))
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
