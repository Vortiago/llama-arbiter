"""Read the environment once, wire the router, and serve."""

import argparse, json, os, signal, socket, subprocess, sys, threading, time
from pathlib import Path
from .backends import read_backend_table
from .models import Models
from .pool.pool import Pool
from .settings import Tuning
from .store.events import EventLog
from .store.files import Store
from .store.stats import ModelStats
from .web.handler import Handler, passed_paths
from .web.server import Server, Stamped

def build(env=None):
    """Read the environment once and wire the router from it.

    Importing this module does none of this. It defines names, and nothing
    else: no thread starts, no directory is read, and a bad backend table
    fails here rather than at the import of whatever asked for it."""
    env = os.environ if env is None else env
    tuning = Tuning.from_env(env)
    store = Store(env.get("RUN")
                  # bin/router/__main__.py -> the checkout
                  or Path(__file__).resolve().parents[2] / "run",
                  env.get("BLOCK_DIR"))
    events = EventLog(env.get("CACHE_LOG_DIR") or store.run, on=tuning.cache_log)
    table, whence = read_backend_table(env)
    pool = Pool(table, store=store, tuning=tuning, events=events,
                capture_dir=Path(env["CAPTURE"]) if env.get("CAPTURE")
                else None)
    return pool, whence


def park_everything(pool):
    """Copy every live cache out, before the backends go away: at shutdown
    and before a model swap. A cache only exists in a slot."""
    # The worker's copy first. park_all skips a record being copied.
    began = time.time()
    if not pool.drain_parks(pool.tuning.park_all_timeout):
        print("[router] a copy on the worker did not land in time", flush=True)
    parked = pool.park_all(timeout=pool.tuning.park_all_timeout,
                           budget=max(1.0, pool.tuning.park_all_budget
                                      - (time.time() - began)))
    kept = pool.save_pins()
    print(f"[router] parked {parked} conversation(s), wrote {kept} pin(s)",
          flush=True)
    pool.events.flush()


def model_stats(env, pool):
    """The ModelStats for the models view, or None with the event log off.
    Each model's pool logs into its own RUN (or CACHE_LOG_DIR), so with
    several models each one's log is read."""
    if not pool.events.on:
        return None
    if env.get("ROUTER_MODELS"):
        sets = json.loads(env["ROUTER_MODELS"])
        return ModelStats({name: env.get("CACHE_LOG_DIR") or m["run"] for name, m in sets.items()},
                          ids={name: m["id"] for name, m in sets.items()})
    return ModelStats({env.get("MODEL_SET") or "model": pool.events.directory})


def model_swapper(server, env):
    """The Models for ROUTER_MODELS, or None for one model.

    ROUTER_MODELS is JSON: {model set: {"id", "run", "block_dir", "backends"}},
    written by bin/run-lib.sh from MODEL_SETS. MODEL_SET is the one up now. A
    swap parks the loaded model's conversations, runs SWAP_CMD OLD NEW to put
    the new model's backends on the card, and points the server at a Pool
    built on the new model's RUN, BLOCK_DIR and backend table."""
    if not env.get("ROUTER_MODELS"):
        return None
    sets = json.loads(env["ROUTER_MODELS"])
    state = env.get("MODEL_STATE")

    def record(name):
        if state:
            Path(state).write_text(name + "\n")

    def swap(old, new):
        pool = server.pool
        park_everything(pool)
        pool.close()
        done = subprocess.run([env["SWAP_CMD"], old, new])
        if done.returncode != 0:
            raise RuntimeError(f"{env['SWAP_CMD']} {old} {new} exited with {done.returncode}")
        fresh, _ = build(dict(env, RUN=sets[new]["run"], BLOCK_DIR=sets[new]["block_dir"],
                              ROUTER_BACKENDS=sets[new].get("backends")
                              or env.get("ROUTER_BACKENDS", "")))
        # The dashboard's last ten minutes go on across the swap.
        fresh.history, fresh.machine = pool.history, pool.machine
        fresh.adopt()
        stop = time.time() + 120
        while not all(be["up"] for be in fresh.backends):
            if time.time() > stop:
                fresh.close()
                raise RuntimeError(f"the {new} backends did not come up")
            time.sleep(0.2)
        server.pool = fresh
        record(new)

    def logged(swap_record):
        # Into the log of the model now loaded: the models view reads it.
        server.pool.events.write("swap", **{k: v for k, v in swap_record.items() if k != "at"})

    record(env["MODEL_SET"])
    return Models({name: m["id"] for name, m in sets.items()}, loaded=env["MODEL_SET"],
                  swap=swap, max_wait=float(env.get("SWAP_MAX_WAIT") or 300),
                  on_swap=logged)


if __name__ == "__main__":
    sys.stdout = Stamped(sys.stdout)
    sys.stderr = Stamped(sys.stderr)
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--host", default="::")   # "::" means IPv6 and IPv4
    args = parser.parse_args()
    Server.address_family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
    POOL, BACKENDS_FROM = build()
    POOL.adopt()
    server = Server((args.host, args.port), Handler)
    server.pool = POOL
    server.models = model_swapper(server, os.environ)
    server.stats = model_stats(os.environ, POOL)

    stopping = threading.Event()

    def shut_down(signum, frame):
        if stopping.is_set():
            sys.exit(1)           # a second signal means stop arguing
        stopping.set()
        print("[router] stopping, parking caches", flush=True)
        # sys.exit kills the daemon worker mid-copy, so park first.
        park_everything(server.pool)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shut_down)
    signal.signal(signal.SIGINT, shut_down)
    print(f"[router] {len(POOL.backends)} backend(s) from {BACKENDS_FROM}: "
          f"{', '.join(b['name'] for b in POOL.backends)}", flush=True)
    if server.models:
        print(f"[router] models {server.models.models}, loaded {server.models.loaded}",
              flush=True)
    print(f"[router] listening on {args.host}:{args.port}", flush=True)
    server.passed = passed_paths()
    server.control_key = os.environ.get("ROUTER_CONTROL_KEY")
    if not server.control_key:
        print("[router] ROUTER_CONTROL_KEY is unset: drain, resume and "
              "reset-rates are open (set it to require X-Router-Key)",
              flush=True)
    server.serve_forever()
