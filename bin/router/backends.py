"""The table of backends to serve, and what each one may do."""

import json, os, re
from pathlib import Path
from urllib.parse import urlsplit
from .settings import handoff_on
from .store.files import DEFAULT_MARK, STORE_SUFFIXES, store_for

# A prefill is compute bound for tens of minutes. A generation is memory
# bound for seconds. A turn moves forward in `pref` to the first instance
# that generates: GenerateQueue.generators. One slot per instance: a slot
# reading a long prompt blocks every other slot on it.
DEFAULT_BACKENDS = [
    {"name": "solo", "url": "http://127.0.0.1:8080", "pref": 0,
     "prefill": True, "generate": True, "node": 0, "launch": "qwen-mtp.sh"},
]


def read_backend_table(env=None):
    """The backends to serve, and where the table came from. See read_table."""
    table, _, whence = read_table(env)
    return table, whence


def read_table(env=None):
    """The backends to serve, the settings of each model, and where the table
    came from.

    ROUTER_BACKENDS names a JSON file holding another table: the same fields,
    as a list of rows, or as {"models": {...}, "backends": [...]} where each
    model may carry settings of its own. A table this cannot serve raises
    here, at startup, rather than at the first turn that needs the field.
    This is a function and not work done at import, so that importing this
    module cannot exit the process that did it.
    """
    env = os.environ if env is None else env
    whence = env.get("ROUTER_BACKENDS")
    if not whence:
        table = [dict(be) for be in DEFAULT_BACKENDS]
        default_model(table, env, "the built-in default")
        return table, {}, "the built-in default"

    said = json.loads(Path(whence).read_text())
    table, settings = ((said.get("backends"), said.get("models") or {})
                       if isinstance(said, dict) else (said, {}))
    if not isinstance(table, list) or not isinstance(settings, dict):
        raise SystemExit(f"[router] {whence} holds a list of backends, or an "
                         f"object with a `backends` list and a `models` "
                         f"object")
    check_names(table, whence)
    default = default_model(table, env, whence)
    unserved = set(settings) - {be.get("model") for be in table}
    if unserved:
        raise SystemExit(f"[router] {whence} has settings for "
                         f"{', '.join(sorted(unserved))}, which no backend "
                         f"serves")
    for model, rows in by_model(table, default).items():
        check_rows(rows, whence if model is None
                   else f"{whence} for model {model}", env)
    return table, settings, whence


def run_dir(env):
    """The run directory: RUN, else run/ in the checkout."""
    # bin/router/backends.py -> the checkout
    return Path(env.get("RUN") or Path(__file__).resolve().parents[2] / "run")


def card_loaded(run, models, default):
    """The model on the card: the one the router loaded last
    (RUN/card-loaded) when a row still serves it, else the default."""
    state = Path(run) / "card-loaded"
    said = state.read_text().strip() if state.exists() else None
    return said if said in models else default


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# A launch line does not say what the table says: the port is the url's, the
# model is ALIAS, and the model names the folder of its slot files.
TABLE_WORDS = ("PORT", "ALIAS", "SLOT_DIR")


def launch_rows(table, env):
    """The backends this machine starts, in table order: one
    "name port script [VAR=value ...]" line for each row with a `launch`.
    The table gives each line its ALIAS and SLOT_DIR. A row with no
    `launch` runs somewhere else."""
    _, default = models_in(table, env)
    run = run_dir(env)
    if any(char.isspace() for char in str(run)):
        raise SystemExit(f"[router] RUN is {str(run)!r}. A launch line is "
                         f"words, and its SLOT_DIR is under RUN: give RUN a "
                         f"path with no space")
    lines = []
    for be in table:
        if be.get("launch") is None:
            continue
        words = be["launch"].split() if isinstance(be["launch"], str) else []
        if not words:
            raise SystemExit(f"[router] backend {be['name']} has a launch "
                             f"with no script")
        said = sorted({word.split("=", 1)[0] for word in words[1:]}
                      & set(TABLE_WORDS))
        if said:
            raise SystemExit(f"[router] the launch of backend {be['name']} "
                             f"sets {', '.join(said)}. The table says that: "
                             f"the port is the url's, the model is ALIAS")
        url = urlsplit(be["url"])
        try:
            port = url.port
        except ValueError:
            port = None
        if url.hostname not in LOCAL_HOSTS or port is None:
            raise SystemExit(f"[router] backend {be['name']} is started here, "
                             f"so its url is http://127.0.0.1:<port>, not "
                             f"{be['url']}")
        model = be.get("model")
        words += [f"ALIAS={model}"] if model else []
        words.append(f"SLOT_DIR={store_for(model, default, run).slots}")
        lines.append(" ".join([be["name"], str(port), *words]))
    return lines


# One part of a path: the name of a model other than the default names its
# folder in the store.
MODEL_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def check_names(table, whence):
    """Refuse two backends of one name, a model name that cannot be a folder,
    and a table where some rows name a model and others do not."""
    names = [be.get("name") for be in table if isinstance(be, dict)]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise SystemExit(f"[router] {whence} names {', '.join(twice)} twice")
    models = [be.get("model") for be in table if isinstance(be, dict)]
    for model in models:
        if model is not None:
            check_model_name(model, whence)
    if None in models and any(model is not None for model in models):
        raise SystemExit(f"[router] {whence} names a model on some backends "
                         f"and not on others. Name one on every backend")
    check_case(models, whence)


def check_model_name(model, whence):
    """Refuse a model name that cannot be a folder beside the default model's
    files."""
    if not (isinstance(model, str) and MODEL_NAME_RE.fullmatch(model)
            and ".." not in model):
        raise SystemExit(f"[router] {whence} has model {model!r}. A model "
                         f"name is letters, numbers, '.', '_' and '-', "
                         f"starts with a letter or a number and holds no "
                         f"'..', because it names a folder in the store")
    if model == DEFAULT_MARK or model.endswith(STORE_SUFFIXES):
        raise SystemExit(f"[router] {whence} has model {model!r}, which is "
                         f"the name of a file in the store. A model name is "
                         f"not {DEFAULT_MARK} and does not end in "
                         f"{', '.join(STORE_SUFFIXES)}")


def check_case(models, whence):
    """Refuse two model names that differ only by case: on a disk that
    ignores case their two folders are one."""
    named = sorted({model for model in models if model is not None})
    folded = [model.casefold() for model in named]
    clash = [model for model, fold in zip(named, folded)
             if folded.count(fold) > 1]
    if clash:
        raise SystemExit(f"[router] {whence} has models "
                         f"{', '.join(clash)}, which differ only by case")


def models_in(table, env=None):
    """The models a checked table serves, the default first, and the
    default. One model that no row names is [None], None."""
    env = os.environ if env is None else env
    default = default_model(table, env, "the table")
    return list(by_model(table, default)), default


def default_model(table, env, whence):
    """The model a request for no served model goes to, or None when no row
    names a model.

    DEFAULT_MODEL names it. The launch scripts read the same setting to put
    the slot files of every other model in a folder of its own, so it must be
    set when the table names two models, and must be one of them."""
    models = list(dict.fromkeys(be.get("model") for be in table))
    said = (env.get("DEFAULT_MODEL") or "").strip() or None
    if models in ([], [None]):
        if said:
            raise SystemExit(f"[router] DEFAULT_MODEL is {said}, but no "
                             f"backend in {whence} names a model")
        return None
    if said is None and len(models) > 1:
        raise SystemExit(f"[router] {whence} names {len(models)} models: "
                         f"{', '.join(models)}. Set DEFAULT_MODEL to the one "
                         f"that a request for any other name goes to")
    if said is not None and said not in models:
        raise SystemExit(f"[router] DEFAULT_MODEL is {said}, which no "
                         f"backend in {whence} serves: {', '.join(models)}")
    return said or models[0]


def by_model(table, default):
    """The rows of each model, the default first. One unnamed model is
    keyed None."""
    groups = {default: []}
    for be in table:
        groups.setdefault(be.get("model"), []).append(be)
    return groups


def check_rows(table, whence, env):
    """Refuse the rows of one model when some turn could not be served on
    them."""
    for be in table:
        short = {"name", "url", "pref", "prefill", "generate", "node"} - set(be)
        if short:
            hint = ("  (`reads: true` is now `prefill` and `generate`; "
                    "`reads: false` is `prefill: false, generate: true`)"
                    if "reads" in be else "")
            raise SystemExit(f"[router] backend {be.get('name', be)} has no "
                             f"{', '.join(sorted(short))}{hint}")
        if not (prefills(be) or generates(be)):
            raise SystemExit(f"[router] backend {be['name']} neither prefills "
                             f"nor generates, so nothing can be sent to it")
    for job in ("prefill", "generate"):
        if not any(be[job] for be in table):
            raise SystemExit(f"[router] no backend in {whence} can "
                             f"{job}, so no request could be served")
    if not any(be["prefill"] is True for be in table):
        raise SystemExit(f"[router] no backend in {whence} reads every path, "
                         f"so some request could not be served")
    # Every path is read somewhere, so every path needs a generator: a path
    # read on a backend set not to answer it would otherwise wait for a
    # generator that is not there, or answer on the reader.
    if not any(be["generate"] is True for be in table):
        raise SystemExit(f"[router] no backend in {whence} generates every "
                         f"path, so some request could not be served")
    # A turn leaves its reader only through the handoff.
    if not handoff_on(env) and not all(be["generate"] is True for be in table):
        raise SystemExit("[router] the handoff is off, which keeps every turn "
                         "on the backend that read it, so every backend has "
                         "to generate every path")


def prefills(be, path=None):
    """May a prompt sent to this path be read on this backend.

    `prefill` is true, false, or the paths the backend reads for. No path
    asks whether it reads anything at all."""
    said = be.get("prefill", True)
    if isinstance(said, list):
        return bool(said) if path is None else path in said
    return bool(said)


def generates(be, path=None):
    """May a reply for this path be generated on this backend.

    `generate` is true, false, or the paths the backend generates for. No
    path asks whether it generates anything at all."""
    said = be.get("generate", True)
    if isinstance(said, list):
        return bool(said) if path is None else path in said
    return bool(said)


def engine(be):
    """The program that serves this row: "arbiter-engine" when its launch
    script name starts with `arbiter`, else "llama.cpp"."""
    words = (be.get("launch") or "").split()
    return "arbiter-engine" if words and words[0].startswith("arbiter") \
        else "llama.cpp"


PLACE_RE = re.compile(r"(\d+)_(\d+)$")


def by_place(name):
    """Sort key from a backend name: the socket, then the instance on it.
    gpu0_0 sorts with cpu0_0. A name without a place sorts last."""
    found = PLACE_RE.search(name or "")
    if not found:
        return (9, 9, name or "")
    return (int(found.group(1)), int(found.group(2)), name)
