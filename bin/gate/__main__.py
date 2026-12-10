"""python3 -m gate: start the model gate. start-all.sh runs it when
MODEL_SETS names more than one model."""
import argparse
import signal
import subprocess
import sys
import threading
from pathlib import Path

from . import Gate, serve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="::")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--upstream", required=True, help="the router of the loaded model")
    p.add_argument("--model", action="append", required=True, metavar="SET=ID",
                   help="a model set and the model id its backend reports")
    p.add_argument("--loaded", required=True, help="the model set running now")
    p.add_argument("--swap-cmd", required=True, help="run as: SWAP_CMD OLD NEW")
    p.add_argument("--max-wait", type=float, default=300.0)
    p.add_argument("--state", help="file that holds the loaded model set")
    a = p.parse_args()

    models = dict(m.split("=", 1) for m in a.model)
    state = Path(a.state) if a.state else None

    def record(name):
        if state:
            state.write_text(name + "\n")

    def swap(old, new):
        print(f"swap {old} -> {new}", flush=True)
        r = subprocess.run([a.swap_cmd, old, new], stdout=sys.stdout, stderr=subprocess.STDOUT)
        # The stack that is up is the truth for every script, whatever came of it.
        record(new if r.returncode == 0 else old)
        if r.returncode != 0:
            raise RuntimeError(f"{a.swap_cmd} {old} {new} exited with {r.returncode}")
        print(f"swap {old} -> {new} done", flush=True)

    record(a.loaded)
    gate = Gate(models, loaded=a.loaded, upstream=a.upstream, swap=swap, max_wait=a.max_wait)
    server = serve(gate, a.host, a.port)
    print(f"gate on {a.host}:{a.port}, models {models}, loaded {a.loaded}", flush=True)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    done.wait()
    server.shutdown()


main()
