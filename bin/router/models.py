"""The models this router serves: one pool for each, and which pool a request
goes to."""

import json, time
from .card import ClientGone
from .protocol.body import wants_stream
from .protocol.sse import opening_event
from .pool.pool import Pool
from .pool.turn import name_conversation
from .settings import model_tuning
from .store.files import Store, store_for

GIB = 1024 ** 3


def build_models(table, settings, default, *, tuning, run, block_dir=None,
                 events=None, capture_dir=None, watch=True):
    """One pool for each model of a checked table, each with its own store
    and tuning. The default model keeps the store's own directories."""
    models = list(dict.fromkeys([default] + [be.get("model") for be in table]))
    pools = {}
    for model in models:
        store = store_for(model, default, run, block_dir)
        if model is not None and model == default:
            if len(models) > 1:
                refuse_unmarked_copies(store, model)
            store.claim(model)
        elif model is not None:
            # The launch scripts make it too. Either may start first, and a
            # save into a folder that is not there fails.
            store.slots.mkdir(parents=True, exist_ok=True)
        pools[model] = Pool([be for be in table if be.get("model") == model],
                            store=store,
                            tuning=model_tuning(tuning, settings.get(model) or {},
                                                model),
                            events=events, capture_dir=capture_dir,
                            watch=watch, model=model)
    return Models(pools, default)


def refuse_unmarked_copies(store, default):
    """Stop when copies with no mark lie where the default model reads. A
    router that named no model left them, and nothing says which model made
    them. A default model that did not make them refuses each one, and the
    router deletes each copy a backend refuses."""
    if store.marked() is None and store.holds_copies():
        raise SystemExit(
            f"[router] {store.slots} holds copies from a router that named "
            f"no model, and the table names several. If {default} made "
            f"them, write {default} into {store.mark}. Otherwise set "
            f"DEFAULT_MODEL to the model that made them, or move the copies "
            f"away. Then start again")


class Models:
    """One pool for each model, and the default model.

    Nothing crosses from one pool to another: each has its own backends,
    pins, openings, queue and store. So a copy of one model is never offered
    to a backend of another, and never deleted because another refused it.
    One model that the table does not name is keyed None, and behaves as the
    router did before it knew of models.
    """

    def __init__(self, pools, default):
        """`pools` maps each model to its pool, the default first."""
        self.pools = dict(pools)
        self.default = default
        # The Card when the models take turns on one card (CARD_TURNS=1),
        # else None: every model's backends serve at once.
        self.card = None

    @classmethod
    def of(cls, pool):
        """The one pool of a router that serves one model."""
        return cls({pool.model: pool}, pool.model)

    @property
    def default_pool(self):
        return self.pools[self.default]

    @property
    def named(self):
        """True when the table names the models it serves."""
        return self.default is not None

    def select(self, asked):
        """The pool of the model a request asked for. A name no pool serves
        goes to the default model: clients send names of their own, and
        must keep working. A served model whose backends are all down is
        still its own pool, so the request gets that pool's answer."""
        return self.pools.get(asked) or self.default_pool

    def select_for(self, body, plan=None):
        """The pool a request body selects. With one model nothing is
        parsed: a turn's body is megabytes."""
        if len(self.pools) == 1:
            return self.default_pool
        return self.select(asked_model(body, plan))

    def turn(self, ask, client):
        """Run one turn on the pool its body selects. With a card, wait for
        that model's turn on it, and run a request that names no served
        model on the model loaded now. Raises SwapFailed (router/card.py)
        when the swap this turn waited for failed."""
        if self.card is None:
            return self.select_for(ask.body, ask.plan).turn(ask, client)
        said = asked_model(ask.body, ask.plan)
        want = said if said in self.pools else None
        began, swapped = time.monotonic(), self.card.swap_seconds()
        try:
            model = self.card.enter(want, wait=False)
            if model is None:
                # The wait can be a whole turn and a swap, and a client drops a
                # quiet stream. turn.run's own open is then a no-op.
                if wants_stream(ask.body):
                    client.open(opening_event(ask.path, ask.body))
                try:
                    model = self.card.enter(want, alive=client.alive,
                                            key=name_conversation(ask)[0])
                except ClientGone:
                    client.settle()
                    return client.fail(503, "the client left while waiting for its model's turn")
                except BaseException:
                    client.settle()
                    raise
        finally:
            waited = time.monotonic() - began
            swap = min(waited, self.card.swap_seconds() - swapped)
            client.wait.add(waited - swap, swap)
        try:
            return self.pools[model].turn(ask, client)
        finally:
            self.card.leave()

    def backends(self):
        """Every backend of every model, the default model's first."""
        return [be for pool in self.pools.values() for be in pool.backends]

    def status(self):
        """What /router/json reports. One model reports as one pool always
        has. Several report the default model's status, with every model's
        backends, turns and files in its lists, each row naming its model,
        and one entry for each model in `models`."""
        if len(self.pools) == 1:
            return self.default_pool.status()
        parts = {model: pool.status() for model, pool in self.pools.items()}
        merged = dict(parts[self.default])
        for key in MERGED_LISTS:
            merged[key] = [dict(item, model=model)
                           for model, part in parts.items()
                           for item in part.get(key) or ()]
        for key in NEWEST_FIRST:
            merged[key].sort(key=lambda row: row.get("at") or 0, reverse=True)
        for key in MERGED_COUNTS:
            merged[key] = sum(part.get(key) or 0 for part in parts.values())
        merged["flow"] = {which: [row for part in parts.values()
                                  for row in part["flow"][which]]
                          for which in ("live", "log")}
        history = dict(merged["history"])
        history["backends"] = {name: series for part in parts.values()
                               for name, series in
                               part["history"]["backends"].items()}
        merged["history"] = history
        merged["models"] = [{"name": model, "default": model == self.default,
                             "backends": [row["name"]
                                          for row in part["backends"]],
                             "up": any(row["up"] for row in part["backends"]),
                             "disk": part["disk"], "openings": part["openings"]}
                            for model, part in parts.items()]
        if self.card:
            merged["card"] = self.card.status()
        return merged

    def adopt(self):
        """Take over what the last run left in each model's store."""
        for pool in self.pools.values():
            pool.adopt()

    def drain_parks(self, timeout):
        """Wait for the copies each pool's worker holds, under one clock.
        True when every one landed."""
        stop = time.time() + timeout
        return all([pool.drain_parks(max(0.0, stop - time.time()))
                    for pool in self.pools.values()])

    def park_all(self, timeout, budget):
        """Copy every live cache to disk at shutdown. `budget` is one wall
        clock over every model: the stop script waits for the router once."""
        stop = time.time() + budget
        parked = 0
        for pool in self.pools.values():
            left = stop - time.time()
            if left <= 0:
                print(f"[router] out of time before model {pool.model}",
                      flush=True)
                break
            parked += pool.park_all(timeout=timeout, budget=left)
        return parked

    def save_pins(self):
        """Write each model's pin map. Returns the pins written."""
        return sum(pool.save_pins() or 0 for pool in self.pools.values())

    def budgets(self):
        """One line for each model's disk budgets, and their sum: two models
        each take their whole budget of the same disk."""
        rows = [(pool.model, pool.tuning.park_budget, pool.tuning.block_budget)
                for pool in self.pools.values()]
        said = [f"{model}: copies {park / GIB:.0f} GiB, openings "
                f"{block / GIB:.0f} GiB" for model, park, block in rows]
        said.append(f"all: copies {sum(r[1] for r in rows) / GIB:.0f} GiB, "
                    f"openings {sum(r[2] for r in rows) / GIB:.0f} GiB")
        return "; ".join(said)

    def holding(self, name):
        """The pool that holds the backend of this name, or None."""
        return next((pool for pool in self.pools.values()
                     if any(be["name"] == name for be in pool.backends)),
                    None)


# The status lists that hold one row for each backend, turn or file. With
# several models each row is kept and names its model.
MERGED_LISTS = ("backends", "slots_hold", "cache_choices", "waiting_detail",
                "recent_files", "recent_requests")

# The merged lists the dashboard shows newest first, as each pool keeps them.
NEWEST_FIRST = ("recent_files", "recent_requests")

# The status counts that add up over the models.
MERGED_COUNTS = ("waiting", "waiting_to_generate", "pinned_conversations",
                 "saved_prompts")


def asked_model(body, plan=None):
    """The `model` field a request names, or None."""
    if plan is not None:
        said = plan.get("model")
    else:
        try:
            fields = json.loads(body)
        except Exception:
            return None
        said = fields.get("model") if isinstance(fields, dict) else None
    return said if isinstance(said, str) else None
