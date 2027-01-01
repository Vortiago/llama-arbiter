"""The models this router serves: one pool for each, and which pool a request
goes to."""

import time
from functools import cached_property
from .backend.engine_state import effort_ends
from .card import ClientGone
from .protocol.body import wants_stream
from .pool.pool import Pool
from .colours import check_colours, colours_of
from .settings import model_tuning
from .store.files import Store, store_for

GIB = 1024 ** 3
# The status's name for one model that the table does not name.
UNNAMED = "model"


def build_models(table, settings, default, *, tuning, run, block_dir=None,
                 events=None, capture_dir=None, texts=None, watch=True):
    """One pool for each model of a checked table, each with its own store
    and tuning. The default model keeps the store's own directories."""
    models = list(dict.fromkeys([default] + [be.get("model") for be in table]))
    pools = {}
    for model in models:
        store = store_for(model, default, run, block_dir)
        if model is not None and model == default:
            store.claim(model)
        elif model is not None:
            # The launch scripts make it too. Either may start first, and a
            # save into a folder that is not there fails.
            store.slots.mkdir(parents=True, exist_ok=True)
        pools[name_of(model)] = Pool([be for be in table if be.get("model") == model],
                            store=store,
                            tuning=model_tuning(tuning, settings.get(model) or {},
                                                model),
                            events=events, capture_dir=capture_dir,
                            texts=texts,
                            watch=watch, model=model)
    check_colours({name: pool.tuning.colour for name, pool in pools.items()})
    return Models(pools, name_of(default))


def name_of(model):
    """A model's name as the status gives it."""
    return UNNAMED if model is None else model


class Models:
    """One pool for each model, and the default model.

    Nothing crosses from one pool to another: each has its own backends,
    conversations, openings, queue and store. So a copy of one model is
    never offered to a backend of another, and never deleted because
    another refused it.
    One model that the table does not name is keyed by the name "model". Its
    pool's own model is None: its backends may serve any model.
    """

    def __init__(self, pools, default):
        """`pools` maps each model's name to its pool, the default first."""
        self.pools = dict(pools)
        self.default = default
        # The Card the models take turns on. None with one model.
        self.card = None

    @classmethod
    def of(cls, pool):
        """The one pool of a router that serves one model."""
        return cls({name_of(pool.model): pool}, name_of(pool.model))

    @property
    def default_pool(self):
        return self.pools[self.default]

    @property
    def names(self):
        """Each model's name, the default first."""
        return list(self.pools)

    @property
    def named(self):
        """True when the table names the models it serves."""
        return self.default_pool.model is not None

    @cached_property
    def colours(self):
        """Each model's colour on the dashboard, or None past the eighth."""
        return colours_of({name: pool.tuning.colour for name, pool in self.pools.items()})

    def select(self, asked):
        """The pool of the model a request asked for. A name no pool serves
        goes to the model on the card, else to the default model: clients
        send names of their own, and must keep working. A served model whose
        backends are all down is still its own pool, so the request gets
        that pool's answer."""
        return self.pools.get(asked) or self.pools[self.unnamed_goes_to()]

    def unnamed_goes_to(self):
        """The model a request goes to when it names no served model: the
        one on the card, else the default."""
        return self.card.loaded if self.card else self.default

    def select_for(self, ask):
        """The pool a request selects. With one model nothing is parsed: a
        body is megabytes, and not every path has to read it."""
        if len(self.pools) == 1:
            return self.default_pool
        return self.select(asked_model(ask))

    def turn(self, ask, client):
        """Run one turn on the pool its body selects. With a card, wait for
        that model's turn on it, and run a request that names no served
        model on the model loaded now. The turn counts as running on the
        card only once it has a slot (router/card.py). Raises SwapFailed
        when the swap this turn waited for failed."""
        if self.card is None:
            return self.select_for(ask).turn(ask, client)
        said = asked_model(ask)
        want = said if said in self.pools else None
        place = self.card.admit(want, wait=False, key=ask.naming[0])
        if place is None:
            with client.wait.timed(self.card.swap_seconds, "card"):
                # The wait can be a whole card time and a swap, and a client
                # drops a quiet stream. turn.run's own open is then a no-op.
                if wants_stream(ask.fields):
                    client.open(ask.dialect.opening(ask.fields))
                try:
                    place = self.card.admit(want, alive=client.alive,
                                            key=ask.naming[0])
                except ClientGone:
                    client.settle()
                    return client.fail(503, "the client left while waiting for its model's turn")
                except BaseException:
                    client.settle()
                    raise
        try:
            return self.pools[place.model].turn(ask, client, place)
        finally:
            place.leave()

    def backends(self):
        """Every backend of every model, the default model's first."""
        return [be for pool in self.pools.values() for be in pool.backends]

    def status(self):
        """What /router/json reports: the default model's status and one
        entry for each model in `models`. Every model's backends, turns and
        files are in its lists, each row naming its model."""
        parts = {name: pool.status() for name, pool in self.pools.items()}
        merged = dict(parts[self.default])
        for key in MERGED_LISTS:
            merged[key] = [dict(item, model=model)
                           for model, part in parts.items()
                           for item in part.get(key) or ()]
        for key in NEWEST_FIRST:
            merged[key].sort(key=lambda row: row.get("at") or 0, reverse=True)
        for key in MERGED_COUNTS:
            merged[key] = sum(part.get(key) or 0 for part in parts.values())
        merged["flow"] = {which: [dict(row, model=model)
                                  for model, part in parts.items()
                                  for row in part["flow"][which]]
                          for which in ("live", "log")}
        history = dict(merged["history"])
        history["backends"] = {name: series for part in parts.values()
                               for name, series in
                               part["history"]["backends"].items()}
        merged["history"] = history
        merged["models"] = self._entries(parts)
        if self.card:
            merged["card"] = self.card.status()
        return merged

    def _entries(self, parts):
        """One entry for each model, from {name: its pool's status}."""
        return [{"name": name, "default": name == self.default,
                 "colour": self.colours[name],
                 "backends": [row["name"] for row in part["backends"]],
                 "up": any(row["up"] for row in part["backends"]),
                 "effort": self._effort(name, part["backends"]),
                 "disk": part["disk"], "openings": part["openings"]}
                for name, part in parts.items()]

    def _effort(self, name, rows):
        """The model's effort levels, as its first engine that says them."""
        said = next((row["engine_settings"]["effort"] for row in rows
                     if (row.get("engine_settings") or {}).get("effort")), None)
        return effort_ends(said, self.pools[name].tuning.effort_map)

    def adopt(self):
        """Take over what the last run left in each model's store."""
        for pool in self.pools.values():
            pool.adopt()

    def wait_for_saves(self, timeout):
        """Wait for the saves each pool is writing, under one clock. True
        when every one landed."""
        stop = time.time() + timeout
        return all([pool.copies.wait_for_saves(max(0.0, stop - time.time()))
                    for pool in self.pools.values()])

    def park_all(self, budget):
        """Copy every live cache to disk at shutdown. `budget` is one wall
        clock over every model and every save: the stop script waits for the
        router once."""
        stop = time.time() + budget
        parked = 0
        for pool in self.pools.values():
            left = stop - time.time()
            if left <= 0:
                print(f"[router] out of time before model {pool.model}",
                      flush=True)
                break
            parked += pool.copies.parks.park_all(budget=left)
        return parked

    def save_conversations(self):
        """Write each model's map of conversations. Returns the rows written."""
        return sum(pool.copies.kept.save_conversations() or 0
                   for pool in self.pools.values())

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

    # -- what the port asks

    def client_model(self):
        """The model name and context a client config offers: the default
        model's. A client that names it reaches it. The context is the
        smallest last known n_ctx of its backends: what the backend said
        while it was up, else what its log says. A model off the card keeps
        its size."""
        pool = self.default_pool
        # Before the lock: read_settings reads a backend's log.
        logged = {be["name"]: pool.watch.read_settings(be).get("n_ctx")
                  for be in pool.backends}
        with pool.cv:
            model = pool.model or next((be["model"] for be in pool.backends
                                        if be["model"]), "qwen")
            known = [be["n_ctx"] or logged[be["name"]] for be in pool.backends]
        return model, min([n for n in known if isinstance(n, int) and n > 0],
                          default=150000)

    def reset_rates(self):
        """Start every model's averages again. Returns when, as the default
        model's rates say it."""
        for pool in self.pools.values():
            pool.watch.rates.reset(True)
        return self.default_pool.watch.rates.since

    def slots(self):
        """/slots of every backend that is up, each row naming its backend,
        or None when none is up. Each backend is asked through its own
        model's link."""
        live = [(pool, be) for pool in self.pools.values()
                for be in pool.backends if be["up"]]
        if not live:
            return None
        slots = []
        for pool, be in live:
            part = pool.link.slots(be, timeout=5)
            # Each row as well as the list: a proxy in front of a backend
            # answers 200 with whatever it likes.
            for slot in part if isinstance(part, list) else ():
                if isinstance(slot, dict):
                    slot["backend"] = be["name"]
                    slots.append(slot)
        return slots

    def props(self):
        """/props of the default model, with its slots counted over every
        backend that is up: one backend's answer makes the router look like
        a one-slot server. None when no backend is up. Raises Unanswered
        when the backend asked does not answer with an object."""
        pool = self.default_pool
        live = [be for be in pool.backends if be["up"]]
        if not live:
            return None
        props = pool.link.props(live[0], timeout=5)
        # A proxy in front of a backend answers 200 with a list.
        if not isinstance(props, dict):
            raise Unanswered(live[0]["name"])
        props["total_slots"] = sum(be["slots"] for be in live)
        return props

    def model_list(self):
        """/v1/models for every model the table names, the default first.
        Each entry is what one of its backends says of itself. A model with
        no backend up is listed with the standard fields alone: the status
        page says that it is down."""
        listed = []
        for model, pool in self.pools.items():
            up = next((be for be in pool.backends if be["up"]), None)
            said = pool.link.models(up, timeout=5) if up else None
            entry = next((dict(item) for item in (said or {}).get("data") or ()
                          if isinstance(item, dict)), None)
            entry = entry or {"object": "model", "created": 0,
                              "owned_by": "llama-arbiter"}
            entry["id"] = model
            if self.card:
                # As llama-server's own router mode says it.
                entry["status"] = {"value": "loaded" if model == self.card.loaded
                                   else "unloaded"}
            listed.append(entry)
        return {"object": "list", "data": listed}


class Unanswered(Exception):
    """A backend did not answer what the port asked. The message is its
    name."""


# The status lists that hold one row for each backend, turn or file. Each
# row names its model.
MERGED_LISTS = ("backends", "slots_hold", "cache_choices", "waiting_detail",
                "recent_files", "recent_requests")

# The merged lists the dashboard shows newest first, as each pool keeps them.
NEWEST_FIRST = ("recent_files", "recent_requests")

# The status counts that add up over the models.
MERGED_COUNTS = ("waiting", "conversations", "saved_prompts")


def asked_model(ask):
    """The `model` field a request names, or None."""
    fields = ask.fields if ask.plan is None else ask.plan
    said = fields.get("model") if isinstance(fields, dict) else None
    return said if isinstance(said, str) else None
