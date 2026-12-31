"""Read the environment once, wire the router, and serve."""

import argparse, os, signal, socket, subprocess, sys, threading, time
from pathlib import Path
from .backends import card_loaded, models_in, read_table, run_dir
from .card import Card
from .models import Models, build_models
from .settings import Tuning
from .store.events import EventLog
from .store.stats import ModelStats
from .textlog import TextLog
from .web.handler import Handler, own_names, passed_paths
from .web.port import PortSettings
from .web.server import Server, Stamped

def build(env=None):
    """Read the environment once and wire the router from it.

    Importing this module does none of this. It defines names, and nothing
    else: no thread starts, no directory is read, and a bad backend table
    fails here rather than at the import of whatever asked for it."""
    env = os.environ if env is None else env
    tuning = Tuning.from_env(env)
    run = run_dir(env)
    events = EventLog(env.get("CACHE_LOG_DIR") or run, on=tuning.cache_log)
    table, settings, whence = read_table(env)
    _, default = models_in(table, env)
    models = build_models(table, settings, default, tuning=tuning, run=run,
                          block_dir=env.get("BLOCK_DIR"), events=events,
                          capture_dir=Path(env["CAPTURE"]) if env.get("CAPTURE")
                          else None,
                          texts=TextLog.from_env(env))
    return models, whence, PortSettings.of(tuning)


def park_everything(models, tuning):
    """Copy every live cache of these models before their backends go away:
    at shutdown, and before a swap stops a model. A cache only exists in a
    slot."""
    # The saves already running first. park_all skips a record being copied.
    # Both share park_all_timeout.
    stop = time.time() + tuning.park_all_timeout
    if not models.wait_for_saves(tuning.park_all_timeout):
        print("[router] a copy being written did not land in time", flush=True)
    parked = models.park_all(budget=max(1.0, stop - time.time()))
    kept = models.save_conversations()
    print(f"[router] parked {parked} conversation(s), kept {kept} copy row(s)",
          flush=True)


def card_for(models, env, events, stats=None):
    """The Card when the router serves two models or more, else None.

    The models take turns on one card. The router starts with the model
    named in RUN/card-loaded, which start-all.sh starts too, or else the
    default. A swap parks the old model's caches, takes its backends out of
    service, runs SWAP_CMD OLD NEW (bin/swap-model.sh: the old model's
    backends leave the card, the new model's come on), and waits until the
    new model's pool sees them up. It returns the seconds of the park. The usual
    swap times come from `stats` (store/stats.py), at the start and after
    each swap."""
    if len(models.pools) < 2:
        return None
    state = run_dir(env) / "card-loaded"
    loaded = card_loaded(run_dir(env), list(models.pools), models.default)
    command = env.get("SWAP_CMD") or str(Path(__file__).resolve().parents[1] / "swap-model.sh")
    ready = float(env.get("SWAP_UP_TIMEOUT") or 600)

    def swap(old, new):
        began = time.monotonic()
        park_everything(Models.of(models.pools[old]), models.pools[old].tuning)
        parked = time.monotonic() - began
        models.pools[old].off_card()
        models.pools[new].on_card()
        done = subprocess.run([command, old, new])
        if done.returncode != 0:
            raise RuntimeError(f"{command} {old} {new} exited with {done.returncode}")
        for model in (old, new):
            models.pools[model].lost_every_slot()
        if not models.pools[new].wait_up(ready):
            raise RuntimeError(f"the {new} backends did not come up in {ready:.0f} s")
        state.write_text(new + "\n")
        return parked

    def usual():
        events.flush()                  # the swap just made is in the log
        return stats.usual_swap()

    state.write_text(loaded + "\n")
    card = Card(list(models.pools), loaded, swap,
                card_time=float(env.get("CARD_TIME") or 900), events=events,
                usual=usual if stats else None)
    card.learn_usual_swap()
    return card


if __name__ == "__main__":
    sys.stdout = Stamped(sys.stdout)
    sys.stderr = Stamped(sys.stderr)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--host", default="::")   # "::" means IPv6 and IPv4
    args = parser.parse_args()
    Server.address_family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
    MODELS, BACKENDS_FROM, PORT = build()
    POOL = MODELS.default_pool
    MODELS.adopt()
    stats = None
    if POOL.events.on:
        stats = ModelStats(POOL.events, MODELS.names, MODELS.default)
        stats.read_in_background()
    MODELS.card = card_for(MODELS, os.environ, POOL.events, stats)

    stopping = threading.Event()

    def shut_down(signum, frame):
        """Copy every live cache out before the backends go away. A cache
        only exists in a slot."""
        if stopping.is_set():
            sys.exit(1)           # a second signal means stop arguing
        stopping.set()
        print("[router] stopping, parking caches", flush=True)
        # sys.exit ends a daemon thread mid-copy, so park first.
        park_everything(MODELS, POOL.tuning)
        # sys.exit drops what the daemon writer still holds.
        POOL.events.flush()
        POOL.texts.flush(10)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shut_down)
    signal.signal(signal.SIGINT, shut_down)
    for model, pool in MODELS.pools.items():
        print(f"[router] {len(pool.backends)} backend(s) from {BACKENDS_FROM}"
              + (f" for model {model}" if pool.model else "")
              + (" (the default)" if pool.model and model == MODELS.default else "")
              + f": {', '.join(b['name'] for b in pool.backends)}", flush=True)
    if MODELS.named:
        print(f"[router] disk budgets, {MODELS.budgets()}", flush=True)
    if MODELS.card:
        print(f"[router] the models take turns on the card: {MODELS.card.loaded} "
              f"is loaded", flush=True)
    # Before the first poll every backend looks down, and a turn got 503.
    # A backend that does not answer costs its /props deadline here.
    for pool in MODELS.pools.values():
        pool.watch.wait_first_poll(60)
    print(f"[router] listening on {args.host}:{args.port}", flush=True)
    server = Server((args.host, args.port), Handler, models=MODELS, port=PORT,
                    stats=stats, benches=run_dir(os.environ) / "exp",
                    passed=passed_paths(), names=own_names(),
                    control_key=os.environ.get("ROUTER_CONTROL_KEY"))
    if not server.control_key:
        print("[router] ROUTER_CONTROL_KEY is unset: drain, resume and "
              "reset-rates are open (set it to require X-Router-Key)",
              flush=True)
    server.serve_forever()
