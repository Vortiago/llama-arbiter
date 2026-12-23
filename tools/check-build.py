#!/usr/bin/env python3
"""Check a new llama.cpp build against the live one: token scores, tool calls
and speed, for each model.

    check-build.py run --new DIR [--new-rows FILE] [--models ROW,ROW] [--out DIR]
    check-build.py report DIR

Exit code: 0 for PASS, 1 for FAIL, 2 when the command cannot start.
tools/README.md says what the checks see and what they do not see.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from check_build.card import Card, CardError
from check_build.report import SETUP, report
from check_build.server import clean_env
from check_build.steps import Build, Model, run_model

HERE = Path(__file__).resolve().parent
TEXTS = ("bench-text/contend-read.md", "bench-text/long-read.md", "bench-text/source-file.txt",
         "quality-tasks/x2/corpus/router-cd765cce.txt")     # more than 4 x 8192 tokens
PROGRAMS = ("llama-server", "llama-perplexity")
LIBRARY = re.compile(r"(lib(?:llama|ggml|mtmd)\S*) => (/\S+|not found)")


class Refused(Exception):
    """The command cannot start. Nothing was stopped."""


def full(path):
    """The scripts run in ROOT, so a relative path would lead them somewhere else."""
    return Path(path).absolute()


def main_checkout():
    """The live router runs from the main checkout. This file can be in a worktree."""
    done = subprocess.run(["git", "-C", HERE, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                          capture_output=True, text=True)
    return Path(done.stdout.strip()).parent if done.returncode == 0 else HERE.parent


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="do the open steps, then report")
    run.add_argument("--new", type=full, required=True, help="the folder of the new llama-server and llama-perplexity")
    run.add_argument("--new-rows", type=full, help="the rows for the new build; default: the live rows")
    run.add_argument("--new-lib", type=full, help="LD_LIBRARY_PATH for a new build that was copied")
    run.add_argument("--models", help="names of rows, with commas; default: every row with a launch")
    run.add_argument("--out", type=full, help="default: a folder in ROOT/run/check-build for this build and its rows")
    run.add_argument("--score-model", action="append", default=[], metavar="ROW=FILE",
                     help="another file with the same model, when llama-perplexity cannot load the file of the row; "
                          "default: \"score_model\" in the row")
    run.add_argument("--root", type=full, default=main_checkout(),
                     help="the checkout that the live router runs from (%(default)s)")
    run.add_argument("--rows", type=full, help="the live rows; default: $ROUTER_BACKENDS, "
                                               "or backends.card-turns.local.json in ROOT")
    run.add_argument("--router", default="http://127.0.0.1:8090", help="%(default)s")
    run.add_argument("--port", type=int, default=8096, help="the port of the test servers (%(default)s)")
    run.add_argument("--lock", type=full, help="the lock file for work on the card; default: the one in ROOT/run")
    commands.add_parser("report", help="show the results again").add_argument("out", type=full)
    return parser, parser.parse_args(argv)


def read_rows(path):
    """The rows that start here, by name, and the settings of each model."""
    try:
        said = json.loads(path.read_text())
    except (OSError, ValueError) as why:
        raise Refused(f"cannot read the rows: {path}: {why}") from why
    rows, models = (said["backends"], said.get("models") or {}) if isinstance(said, dict) else (said, {})
    return {row["name"]: row for row in rows if row.get("launch") and row.get("model")}, models


def pick(rows, name, where):
    if name not in rows:
        raise Refused(f"no row {name} in {where}")
    return rows[name]


def read_builds(args):
    """({row name: (live, new)}, the live rows, the new rows)."""
    live_path = args.rows or full(os.environ.get("ROUTER_BACKENDS") or args.root / "backends.card-turns.local.json")
    new_path = args.new_rows or live_path
    (live_rows, live_models), (new_rows, new_models) = read_rows(live_path), read_rows(new_path)
    new_env = {"LD_LIBRARY_PATH": str(args.new_lib)} if args.new_lib else {}
    builds = {}
    for name in args.models.split(",") if args.models else live_rows:
        live, new = pick(live_rows, name, live_path), pick(new_rows, name, new_path)
        server = re.search(r"\sSERVER_MTP=(\S+)", live["launch"])
        if not server:
            raise Refused(f"the row {name} in {live_path} has no SERVER_MTP")
        builds[name] = (Build(live, Path(server[1]), live_models.get(live["model"], {}).get("effort_map"), {}),
                        Build(new, args.new / "llama-server", new_models.get(new["model"], {}).get("effort_map"), new_env))
        for build in builds[name]:
            for program in PROGRAMS:
                if not os.access(build.server.with_name(program), os.X_OK):
                    raise Refused(f"no program {build.server.with_name(program)}")
        check_libraries(builds[name][1], args.new_lib or args.new)
    return builds, live_rows, new_rows


def check_libraries(build, folder):
    """A program that was copied still loads the libraries of its first folder.
    The check would then judge another build than the one in --new."""
    for program in PROGRAMS:
        said = subprocess.run(["ldd", build.server.with_name(program)], env=clean_env(**build.settings()),
                              capture_output=True, text=True).stdout
        for name, path in LIBRARY.findall(said):
            if path == "not found" or Path(path).parent.resolve() != folder.resolve():
                raise Refused(f"{build.server.with_name(program)} loads {name} => {path}, not the one in "
                              f"{folder}. Give the folder of its libraries with --new-lib")


def check_way_back(root, names):
    """Without a name, the script stops nothing and says which rows it can start."""
    said = subprocess.run([root / "bin" / "restart-backend.sh"], env=clean_env(), stdin=subprocess.DEVNULL,
                          capture_output=True, text=True).stderr
    for name in names:
        if name not in re.split(r"[\s|]+", said):
            raise Refused(f"{root}/bin/restart-backend.sh cannot start the row {name}. "
                          f"Does the live router run from this --root? It says: {said.strip()}")


def plan(args):
    """(out folder, models). What can be refused is refused here, before the live server stops."""
    builds, live_rows, new_rows = read_builds(args)
    score_models = {name: live.row["score_model"] for name, (live, _) in builds.items() if "score_model" in live.row}
    score_models.update(word.partition("=")[::2] for word in args.score_model)
    for name, path in score_models.items():
        pick(builds, name, "this run, for --score-model")
        if not Path(path).is_file():
            raise Refused(f"no file {path}")
    check_way_back(args.root, builds)

    files = {file for folder in (args.new, args.new_lib or args.new) for name in (*PROGRAMS, "*.so*")
             for file in folder.glob(name) if file.is_file()}
    setup = {"rows": {name: {"model": row["model"], "live": row["launch"], "new": new_rows.get(name, {}).get("launch")}
                      for name, row in live_rows.items()},
             "files": sorted([str(f), f.stat().st_size, f.stat().st_mtime_ns] for f in files)}
    out = args.out or default_out(args.root, setup)
    if re.search(r"\s", f"{out}{args.new}{args.new_lib}"):
        raise Refused(f"a launch line has no space in a path: {out}, {args.new}")
    write_setup(out, setup, f"http://127.0.0.1:{args.port}")
    models = [Model(name, out / name, *pair, score_models.get(name)) for name, pair in builds.items()]
    for model in models:
        model.folder.mkdir(exist_ok=True)
    return out, models


def default_out(root, setup):
    """The same build with the same rows has the same folder, so the same command goes on where it stopped."""
    return root / "run" / "check-build" / hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:8]


def write_setup(out, setup, url):
    path = out / SETUP
    if path.exists() and {k: v for k, v in json.loads(path.read_text()).items() if k != "url"} != setup:
        raise Refused(f"{out} has results of another build or of other rows. Give another --out")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**setup, "url": url}, indent=1))


def run(args, card):
    """The reason when the run stopped early, else None."""
    args.out, models = plan(args)
    print(f"results: {args.out}", flush=True)
    text = args.out / "text.txt"
    text.write_text("\n\n".join((HERE / name).read_text() for name in TEXTS))
    the_card = card(args.router, args.lock, args.root)
    try:
        for model in models:
            run_model(the_card, model, args.port, text, args.root)
    except CardError as why:
        return why
    return None


def main(argv=None, card=Card):
    parser, args = options(argv)
    try:
        stopped = run(args, card) if args.command == "run" else None
        if not (args.out / SETUP).is_file():
            raise Refused(f"no results in {args.out}")
    except Refused as why:
        parser.error(str(why))
    text, passed = report(args.out)
    print("\n" + text)
    if stopped:
        print(f"\nSTOPPED: {stopped}")
    return 0 if passed and not stopped else 1


if __name__ == "__main__":
    sys.exit(main())
