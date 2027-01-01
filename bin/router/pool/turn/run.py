"""The steps of one turn from a prompt to the reply, and the seam back to
whoever asked.

The Runner talks to its client through these operations and values. The
handler is the only real client; a test writes its own, which is what lets a
whole turn run with no socket.

    kind                   which client program asked, for the event log
    agent                  its User-Agent, for the text log's one rule
    facts                  what it says about itself in its headers: its
                           timeout, retry and version, for the event log
    went                   why the client stopped waiting, once alive() is False
    wait                   a Wait: what the request waited for before a
                           backend took it. The card and the turn add to it
    alive()                False once the client has gone
    open(opening)          start the stream, with its protocol's opening event
    settle()               stop the keep-alive. Twice is safe
    relay(link, be, fields, body, begun, tap)
                           ask this backend, through its pool's link, for the
                           reply and send it to the client.
                           `body` is the bytes the client sent, or None when
                           `fields` is not what they say. `begun` is called
                           when the reply begins. `tap` is told what the
                           client gets (web/relay.py), or is None. Returns the
                           Reply: what the reply said of itself. Raises Gone
                           when the client has left
    answer(payload)        send one whole reply the router composed. Raises
                           Gone when the client has left
    fail(code, message)    say the turn cannot be served. Once a stream has
                           begun there is no status line left, so a client
                           that opened one may only be able to send `message`
"""

import time

from ...identity import short_key
from ...kinds import how_started
from ...protocol.systemone import SYSTEMONE_UP, answers, systemone_largest
from ...protocol.body import (hoist_system, prompt_cuts, read_only,
                              tool_errors, wants_stream, with_template_effort)
from ...protocol.reply import Reply
from ...sizing import request_cost
from ...transport import Gone
from ..slots import ONE_SLOT
from .ask import Ask
from .capture import capture
from .model_fields import asked_name, model_fields
from .timings import read_timings, timing_fields


def no_swaps():
    """The swap clock of a router with no card."""
    return 0.0


class Runner:
    """Run one turn of one conversation, from the prompt to the reply."""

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

    def run(self, ask, client, place=None):
        """`place` is the turn's place on the card, or None with no card:
        see Readers.acquire."""
        pool = self.pool
        # A typed plan asks every question against one slot, so size it by
        # its longest question, not by the first one the read pass carries.
        sized = Ask(ask.path, systemone_largest(ask.plan)) if ask.plan else ask
        tokens, images, image_charge = request_cost(
            sized.body, sized.fields, pool.watch.vision(), pool.tuning)
        # `tokens` carries reply_tokens of room the client never sent.
        prompt_tokens = max(0, tokens - pool.tuning.reply_tokens)
        largest = pool.readers.largest()
        # The model can leave the card after the card let this turn in. Its
        # backends are then out of service, and the turn waits for the card.
        while not largest and place is not None and not place.open():
            with client.wait.timed(place.swap_seconds, "card"):
                back = place.wait(client.alive)
            if not back:
                client.settle()
                return client.fail(503, "the client left while waiting for its model's turn")
            largest = pool.readers.largest()
        if largest and tokens > largest:
            return client.fail(413, f"needs about {tokens} tokens. "
                                    f"The largest backend holds {largest}.")
        if not largest:
            return client.fail(503, "no backend is up yet")

        conv, conv_source = ask.naming
        # The text log's ear on this turn, or None (textlog/).
        heard = pool.texts.listen(ask, client)
        # The backend has never heard of the router's typed path.
        up_path = SYSTEMONE_UP if ask.plan else ask.path
        # What came in, not what the router rebuilt from it: a capture of the
        # router's own body is the one thing it cannot be read back for.
        capture(pool.capture_dir, conv, ask.sent or ask.body,
                pool.tuning.capture_keep)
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

        named = (ask.plan or asked or {}).get("model")
        turn = pool.waiting.begin(conv, tokens, images, image_charge,
                                  kind="typed" if ask.plan else None,
                                  asked=asked_name(pool.model, named),
                                  effort=effort, client=client.kind)
        try:
            waited_on = None
            # A turn back in the card's queue can wait for a swap.
            with client.wait.timed(place.swap_seconds if place else no_swaps):
                try:
                    got = (turn.claim(client.alive)
                           and pool.readers.acquire(conv, tokens, client.alive,
                                                    turn.number, place))
                finally:
                    # The reason acquire stopped waiting, kept before the
                    # waiter is dropped.
                    waited_on = pool.waiting.end(turn)
            waited = time.time() - start
            if not got:
                client.settle()
                return client.fail(
                    503, "no backend can serve this request" if client.alive()
                    else "the client left while waiting for a backend")
            lease = got
            be, slot = lease.backend, ONE_SLOT
            answered = False                       # the reply began
            left = False                           # the client gave up
            timing = {}                            # what it says of the read
            reply = Reply()                        # what the reply says of itself
            # A typed turn reads in a pass of its own and asks its questions
            # against the slot after it. Any other turn reads and answers in one
            # call: a second call would render and tokenize the whole prompt
            # again.
            one_call = asked is not None and not ask.plan
            recalled = loaded = warm = False
            recall_s = None

            def begun():
                """The prompt is read, and the reply begins."""
                nonlocal answered
                answered = True
                if one_call:
                    pool.slots.note_slot(conv, be)
                pool.dashboard.note_stage(turn, "generate", be["name"], slot)

            try:
                warm = bool(conv) and pool.slots.holds_slot(conv)
                pool.dashboard.note_stage(turn, "prefill", be["name"], slot)
                step = client.wait.step
                with step("copy"):
                    if not pool.copies.parks.wait_for_copy(conv, client.alive):
                        raise Gone("while its copy was written")
                with step("save"):
                    pool.copies.parks.ensure_parked(be, conv)
                pool.slots.take_slot(be, conv)
                if pool.copies.forget_stale_park(conv, cuts):
                    pool.events.write("start_over", conv=short, reason="stale_copy",
                                      client=client.kind, path=ask.path)
                started_recall = time.time()
                with step("recall"):
                    recalled = pool.copies.recall(conv, be)
                recall_s = time.time() - started_recall
                with step("opening"):
                    loaded = (not recalled
                              and pool.openings.warm_prefix(
                                  conv, cuts, messages, system, tools, be, slot,
                                  ask.dialect, alive=client.alive,
                                  template=(asked or {}).get("chat_template_kwargs"),
                                  turn=turn.number))
                pool.dashboard.note_start(
                    turn, how_started(warm, recalled, loaded))
                if one_call:
                    fields, body = dict(fields, id_slot=slot), None
                elif asked is not None:
                    answer = pool.link.work(be, up_path,
                                            dict(asked, id_slot=slot),
                                            client.alive, pool.tuning.read_timeout)
                    timing = read_timings(answer)
                    pool.slots.note_slot(conv, be)
                if not one_call:
                    begun()
                if ask.plan:
                    client.settle()
                    self.say_answers(ask.plan, be, slot, client, start, timing)
                else:
                    reply = client.relay(pool.link, be, fields, body,
                                         begun if one_call else None,
                                         tap=heard)
            except Gone as gone:
                # Nobody to answer. What the read got through is parked below.
                print(f"[router] {short} left {gone}, {time.time() - start:.0f}s "
                      f"into {be['name']} ({client.went})", flush=True)
                left = True
            except Exception as err:
                client.settle()                    # before the stream's last word
                client.fail(502, f"{be['name']}: {err}")
            finally:
                try:
                    pool.holds.note(conv, be, cuts)
                    # Before the release: ensure_parked skips a record in flight,
                    # so no other turn starts a save of this one.
                    lease.release()
                    # After the release: these write the copy that is not behind.
                    # A read that ended is whole in its slot.
                    if left and not answered:
                        pool.copies.parks.park_partial(conv, be)
                except Exception as err:
                    # The turn is still written down below.
                    print(f"[router] {short} could not be put away: {err}",
                          flush=True)
                took = time.time() - start
                if one_call:
                    timing = read_timings({"timings": reply.timings,
                                           "usage": reply.usage})
                started = how_started(warm, recalled, loaded)
                # One decomposed record of what this turn took.
                record = timing_fields(timing, reply.timings)
                record.update(
                    slot=slot,
                    build=pool.watch.read_settings(be).get("build"),
                    fingerprint=reply.fingerprint,
                    recall_s=round(recall_s, 2) if recall_s is not None else None,
                    waited_on=waited_on,
                    reasoning_effort=effort,
                    asked_effort=asked_effort,
                    asked=turn.asked,
                    **model_fields(pool.model, named))
                read = {"read_prompt_n": timing.get("prompt_n"),
                        "read_cache_n": timing.get("cache_n")}
                pool.dashboard.note_request(
                    conv, be, ask.path, took, waited, started, prompt_tokens,
                    turn=turn.number, images=images,
                    image_tokens_=image_charge, client=client.kind,
                    arrived=round(client.wait.arrived, 3),
                    spans=client.wait.spans, **read, **record)
                if reply.usage is not None:
                    pool.events.write("usage", backend=be["name"], conv=short,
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
                if heard:
                    try:
                        pool.texts.keep(heard.record(
                            at=start, conv=conv, model=pool.model,
                            build=record["build"], effort=effort, left=left))
                    except Exception as err:   # the text log never fails a turn
                        print(f"[router] text log: left out a turn: {err}",
                              flush=True)
                # Only POST reaches a turn: the handler refuses every other method
                # on an inference path.
                print(f"[router] POST {ask.path} on {be['name']}"
                      f"{'' if answered else ', no reply'} {took:.1f}s", flush=True)
        finally:
            # The one release of the claim, on every way out.
            client.settle()
            turn.release()
