"""The checks of one model: the steps, the holds they run in, their result files.

Each step writes one file in the folder of the model. A step without a file is
open. A client that waits ends the hold, and the next hold goes on with the
first open step.

A file has the "result", or the "error" of the build, or "ended": why the
machine gave the step no time."""
import dataclasses
import json
import os
import threading
import time
from pathlib import Path

from .card import CardError, ClientWaits, HoldEnds, started_by
from .scores import run_scores
from .server import ServerFailed, TestServer, stop_process
from .speed import run_speed
from .tool_calls import run_tools

STEPS = ("scores-large", "scores-small", "live-tools", "live-speed", "new-tools", "new-speed")
HOLD = 3600
EVERY = 3   # seconds between two looks at the router
TRIES = 5   # holds in a row that clients may end before one step is done


@dataclasses.dataclass
class Build:
    row: dict
    server: Path
    effort_map: str | None
    env: dict       # wins over the row

    def settings(self):
        words = dict(word.split("=", 1) for word in self.row["launch"].split()[1:])
        return {**words, **self.env, "SERVER_MTP": str(self.server)}


@dataclasses.dataclass
class Model:
    name: str       # of its row
    folder: Path
    live: Build
    new: Build
    score_model: str | None = None

    def check_live(self, live):
        if str(self.live.server) not in live.args:
            raise CardError(f"the live server of {self.name} is {live.args[0]}, and its row says {self.live.server}")


def read(folder, step):
    """What the file of a step says, and {} for an open step."""
    try:
        return json.loads((Path(folder) / f"{step}.json").read_text())
    except FileNotFoundError:
        return {}


def save(folder, step, **outcome):
    part = folder / f"{step}.part"
    part.write_text(json.dumps(outcome, indent=1))
    os.replace(part, folder / f"{step}.json")


def open_steps(folder):
    return [step for step in STEPS if not read(folder, step)]


def run_model(card, model, port, text, root):
    """Do every open step. A step without a result in an earlier run is open again."""
    for step in STEPS:
        if "result" not in read(model.folder, step):
            (model.folder / f"{step}.json").unlink(missing_ok=True)
    lost = 0
    while todo := open_steps(model.folder):
        try:
            with card.hold(model.name, HOLD, accept=model.check_live) as live:
                _run_steps(card, model, live, port, text, root)
        except (ClientWaits, HoldEnds) as why:
            card.say(f"{model.name}: {why}")
            lost = lost + 1 if open_steps(model.folder) == todo else 0
            if lost >= (1 if isinstance(why, HoldEnds) else TRIES):
                save(model.folder, todo[0], ended=f"no step was done in {lost} holds: {why}")
                return


def _run_steps(card, model, live, port, text, root):
    live_set, new_set = model.live.settings(), model.new.settings()
    changed = {name: new_set.get(name) for name in live_set.keys() | new_set.keys()
               if live_set.get(name) != new_set.get(name)}
    todo = open_steps(model.folder)
    for shape in ("large", "small"):
        if f"scores-{shape}" in todo:
            before = started_by(os.getpid())
            _step(card, model, f"scores-{shape}",
                  lambda told: run_scores(live, model.live.server.parent, model.new.server.parent, changed, text,
                                          model.folder, score_model=model.score_model, waits=told, shapes=(shape,)),
                  lambda: [stop_process(pid, 30) for pid in started_by(os.getpid()) - before])
    for which in ("live", "new"):
        steps = [step for step in todo if step.startswith(which)]
        if steps:
            _serve(card, model, which, steps, port, root)


def _serve(card, model, which, steps, port, root):
    build = getattr(model, which)
    runs = {"tools": lambda told: run_tools(server.url, build.row["model"], {}),
            "speed": lambda told: run_speed(server.url, build.row["model"], {}, build.effort_map)}
    try:
        with TestServer(build.row, build.server, port, model.folder / f"{which}-slots", build.env, root,
                        log=model.folder / f"{which}-server.log", look=card.check_clients) as server:
            for step in steps:
                _step(card, model, step, runs[step.removeprefix(f"{which}-")], server.stop)
    except ServerFailed as why:
        # When the server ended after the last answer, the last step has the error.
        for step in [s for s in steps if "result" not in read(model.folder, s)] or steps[-1:]:
            save(model.folder, step, error=str(why))


def _step(card, model, step, work, cancel):
    card.say(f"{model.name}: {step}")
    began = time.monotonic()
    try:
        outcome = {"result": attend(work, card.client_waits, cancel)}
    except (ClientWaits, HoldEnds, CardError):
        raise
    except Exception as why:    # the other steps can still run, and an error is no PASS
        outcome = {"error": f"{type(why).__name__}: {why}"}
        card.say(f"{model.name}: {step}: {outcome['error']}")
    save(model.folder, step, seconds=round(time.monotonic() - began), **outcome)


def attend(work, waits, cancel):
    """Run `work(told)` in a thread and return its result. Raises ClientWaits
    once waits() is true. On every early way out, told() is true from then on
    and cancel() ends what the thread waits for."""
    told, box = threading.Event(), {}

    def run():
        try:
            box["result"] = work(told.is_set)
        except BaseException as why:    # noqa: BLE001 - raised again below
            box["error"] = why

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while thread.is_alive():
            thread.join(EVERY)
            if thread.is_alive() and waits():
                raise ClientWaits("a client waits")
    except BaseException:
        told.set()
        while thread.is_alive():
            cancel()
            thread.join(1)
        raise
    if "error" in box:
        raise box["error"]
    return box["result"]
