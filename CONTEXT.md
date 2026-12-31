# llama-arbiter

A router that gives every conversation a warm prompt cache, not only the few
that fit in a slot. These are the words this project uses for that. Use them
in code, in comments and in commit messages. Where two words exist for one
thing, the one here is the one to write.

## The work

**Conversation**:
One client's continuing run of turns with the model. The router keeps one
record of it: the conversation's slot, its hold, its parked copy and when it
last ran. The record lives while a slot or a copy holds the conversation's
cache. One turn runs at a time. The running turn's own facts are on the
turn, not here.
_Avoid_: session, chat, thread, pin (it reads as keeping work on one device,
which the router does not do)

**Turn**:
One prompt the client sends, and the reply it gets, inside a conversation.
One backend reads the prompt and writes the reply, in one slot. The router
keeps one record of a running turn: its number, its conversation and its
kind. The record holds the turn's claim on its conversation, and releases it
once.
_Avoid_: exchange, round, request as a name for the whole turn

**Turn number**:
The number the router gives a turn when it takes the request. It counts up
from 1 and is unique while the router runs. A restart counts from 1 again.
Each part of the feed that belongs to the turn names it as `turn`: its slot,
its flow rows, its request row, its waiter and its file moves. The dashboard
joins the parts of a turn by it, in one place.
_Avoid_: turn id, request id, ticket as a name outside the wait queue

**Waiting reason**:
Why a turn with no slot still waits: `turn` (the turn ahead holds its
conversation), `prefill` (the slot of a backend that holds it is busy),
`down` (every backend that holds it is down or draining) or `big` (no
backend holds it). The feed calls it `waiting_on`.
_Avoid_: wait cause, blocker

**Ask**:
What one client sent for one turn, as the router reads it: the path, the
body, and the conversation a header named, when it did.
_Avoid_: request, payload, params

**Client**:
Whoever asked, behind the one seam a turn writes to. The public port is the
only real one; a test writes its own and runs a whole turn with no socket.
_Avoid_: caller, consumer, peer, connection

**Prefill**:
To read a prompt. The work is compute bound and runs for tens of minutes.
_Avoid_: ingest, process, evaluate

**Generate**:
To write the reply. The work is memory bound and runs for seconds.
_Avoid_: inference, decode, completion

## Where the work runs

**Backend**:
One `llama-server` process. It reads and answers its own turns, and serves
one model. A turn never moves from one backend to another.
_Avoid_: instance, server, worker, node

**Model**:
The weights a backend serves, by the name the backend reports for itself. A
request asks for one in its `model` field. A router with one model needs no
name for it.
_Avoid_: engine, checkpoint, weights as a name for the model

**Default model**:
The model the router serves first, and the one a request goes to when it
asks for no model the router serves and no model is on the card. A request
like that goes to the model on the card when there is one. `DEFAULT_MODEL`
names it, and its files keep the store's own directories.
_Avoid_: fallback, primary

**current**:
The model name a client asks for when any model will do. The request runs
on the model on the card, or on the default model when the card is empty.
No served model may have this name. A name the router does not serve works
the same way, but current is the one to use.
_Avoid_: pin, auto, any

**Model colour**:
The colour the dashboard shows a model in, with its own shape in the charts:
one of blue, orange, aqua, yellow, magenta, green, violet and red. A model's
entry under `models` in the backend table may set it as `colour`. A model
that sets none gets one from its name, so it keeps it after other models
come or go. No two models share one, and a model past the eighth has none.
_Avoid_: model colour by place, accent, grey

**Pool**:
The backends of one model, and what the router keeps for them: the
conversations, the openings and the store. A turn, a copy or an opening
never moves from one pool to another. One model is one pool.
_Avoid_: cluster, fleet, group

**Slot**:
One place inside a backend that can hold a prompt. Each backend runs one,
because a slot reading a long prompt stops every other slot beside it.
_Avoid_: worker, lane, seat

**Conversation's slot**:
The backend whose slot holds a conversation's cache, or none. A backend is
one slot, so the backend says it all. The next turn takes the
conversation's slot when it is free. Else it takes the first free backend
in the table, and recalls the parked copy there. A turn never waits for one
backend. The conversation's slot holds no claim: the ledger does.
_Avoid_: pin, assignment, binding, lease, affinity, home

**Claim**:
What holds a slot while work uses it: a turn that reads and answers in it, or
a save that reads it.
A slot with no claim is free. A turn also claims its conversation, so one
turn of it runs at a time.
_Avoid_: lock, reservation, booking

**Slot ledger**:
The one record of every claim on the slot of a backend. Every answer to
"is the slot free" reads it. It also says which turn reads in which slot,
and so which conversation has a turn in flight. Short form: **ledger**.
_Avoid_: busy count, slot accounts, `inflight` or `using` on the conversation

**Reader lease**:
A turn's claim on the slot it reads and answers in. The take that claims the
slot makes it. The turn releases it at its end, and the claim goes back
once. It is not the conversation's slot. Short form: **lease**.
_Avoid_: reader_released, holds_reader, `Slots.release`

## The card

**Card**:
The one GPU that the models take turns on. One model is on it at a time.
_Avoid_: GPU as a name for the role, device

**Swap**:
To change which model is on the card.
_Avoid_: switch, load, reload

**Card time**:
How long one model keeps the card while other models wait. It starts when the
model comes onto the card.
_Avoid_: turn, shift, window

**Kept row**:
A row with `KEEP=1`. Its backend stays in RAM across a swap: it releases
the card when its model leaves, and takes it when its model comes back. A
release or a take that fails stops the backend, and the swap starts it
again. Only a backend with the card routes can do this. Every other row
stops and starts.
_Avoid_: resident, parked backend (park is for conversations), sleep

**Release**:
A kept row's backend gives the card back and keeps its model in RAM. The
process keeps its port. While released it answers every request with 503.
A released backend stops when a start needs its RAM, the one released
longest ago first. Not the end of a card hold.
_Avoid_: unload, suspend, evict, park

**Take**:
A released backend puts its model on the card again. The take is done when
the backend answers `/health` with 200. Only then does the router send it
a request.
_Avoid_: load, resume, reload, acquire

**Card hold**:
A time when only one model may use the card. The other models wait. It ends at
its time or when it is released. Short form, where the card is clear: **hold**.
_Avoid_: reservation, reserve, lock

## What is kept

**Park**:
To copy a conversation's cache out of its slot and onto disk, before anything
can take the slot.
_Avoid_: save, evict, spill, persist

**Park reservation**:
The right to park one conversation from one slot. A park is one of two
kinds:
- A sweep park: the router parks a conversation no turn holds (sweep). The record must be idle on the backend, worth a copy, and held by
  no other park. `allowed` is this one rule.
- An owner park: a turn parks its own conversation (partial). The
  turn owns the record, so the idle and worth rules do not apply.

It holds the conversation still until the park ends, whatever the park does.
It takes the hold of the slot when it is made, and the copy gets that hold,
whatever the next turn does while the save runs. Short form:
**reservation**.
_Avoid_: setting `parking` by hand, one flag per caller

**Parked copy**:
What a park leaves on disk: the file, its size, when it was written, and its
hold. Short form: **copy**.
_Avoid_: conversation cache, live cache, state file, snapshot

**Recall**:
To put a parked copy or an opening back into a slot.
_Avoid_: load, restore, rehydrate

**Opening**:
A parked cache of the prompt prefix that new conversations start from, so that
none of them has to read it again. Usually a system prompt.
_Avoid_: block, prefix cache, template, preamble

**Cut**:
A point in a prompt where a shared prefix can end. The router can park an
opening there.
_Avoid_: split, boundary, checkpoint

**Hold**:
What a cache holds: its tokens, its turn count, the cuts it covers, the
opening it starts with, and the number of the turn it comes from. A slot has a hold, and so has a parked copy.
A copy is current when its turn count is the slot's. Not a card hold.
_Avoid_: contents, state

**Want**:
Only ever what the request asked the router for: `wants_stream`,
`wants_usage`, `wants_ping`. Whether the client is still there is `alive`, the
name the Client port uses. Why a queued request is still queued is
`waiting_on`.
_Avoid_: `wanted` for liveness, `wants` for a queue reason

**Shelf**:
The kind an opening belongs to. A **base** opening is a system prompt that
every conversation shares. A **deep** opening is parked at a cut where two
conversations diverge.
_Avoid_: tier, class, category

**Store**:
Everything one run keeps on disk for one model: the parked copies, the
openings, and the two files that say what they are. A caller names a file.
Where it lives is the store's business. The default model's store is the run's
slot and block directories. Every other model's store is a folder of its name
in each.
_Avoid_: disk, filesystem, storage, or slot directory, as a name for the store

## The port

**Port settings**:
The limits of the public port: the largest body, how long a body may take
to arrive, the bodies read at once, the keep-alive interval and the longest
a backend may take to answer. One set for every model. A turn's calls to a
backend go through its own pool's link.
_Avoid_: server config, global tuning

**Dialect**:
Which of the two chat protocols a client speaks: Anthropic on
`/v1/messages`, OpenAI everywhere else. The Ask has it, chosen once from the
path. It owns every shape that differs: the keep-alive, the opening event,
an error inside a stream, the usage names, and how a reply is read.
_Avoid_: protocol check, `"/messages" in path`, flavour, API kind

**Reply record**:
What a relayed reply said of itself: its timings, the usage the client was
told, its facts (tool calls, why it stopped) and the backend's fingerprint.
The relay returns it, and the turn writes it into its records.
_Avoid_: result, response stats, reply attributes on the Client

**Sink**:
Where the relay writes a reply's bytes: the port's socket in production, a
buffer in a test. It sends the head, frames the body, keeps a quiet stream
alive and ends the reply.
_Avoid_: writer, output, socket as a name for the seam
