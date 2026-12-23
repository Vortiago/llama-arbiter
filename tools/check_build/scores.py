"""Token scores of the new build against the live build, with llama-perplexity.

The reference is the live build at micro-batch 512. Live at another
micro-batch shows how much rounding alone changes the scores."""
import re
import subprocess
from pathlib import Path

from check_build.card import ClientWaits

CHUNKS = 4
BATCH = 2048
REFERENCE_UBATCH = 512
# A micro-batch of 3 has the shape of a draft check.
SHAPES = {"large": (8192, (("noise", "live", 256), ("new", "new", 512))),
          "small": (2048, (("live", "live", 3), ("new", "new", 3)))}
# The longest measured run took 202 s. A run that hangs must not keep the card.
RUN_SECONDS = 1200

# What a score does not depend on, and what each run sets itself. Any other flag of the live
# server goes to llama-perplexity, which refuses a flag that it does not know.
SERVER_FLAGS = {
    "--alias", "--parallel", "--jinja", "--agent", "--metrics", "--cache-ram", "--checkpoint-min-step",
    "--ctx-checkpoints", "--no-cache-idle-slots", "-lv", "--host", "--port", "--slot-save-path", "--mmproj",
    "--no-mmproj-offload", "--tools-runtime", "--mcp-servers-config", "--kv-unified", "--kv-unified-per-slot",
    "--temp", "--top-p", "--top-k", "--min-p", "--backend-sampling",
    "--ctx-size", "--batch-size", "--ubatch-size"}
DRAFT_FLAG = re.compile(r"--spec-|--.*draft")
FLAG = re.compile(r"--?[A-Za-z]")

VALUES = {"kld": r"Mean\s+KLD", "same_top": r"Same top p", "ppl": r"Mean PPL\(Q\)",
          "ln_ppl_ratio": r"Mean ln\(PPL\(Q\)/PPL\(base\)\)"}
ERROR = re.compile(r"\berror\b|failed|GGML_ASSERT|out of memory|what\(\)", re.I)


def _error_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return next(filter(ERROR.search, lines), lines[-1] if lines else "the log is empty")


def parse_log(text):
    """The means of a --kl-divergence log and their standard errors.
    same_top is in percent."""
    values = {}
    for name, label in VALUES.items():
        found = re.search(rf"^{label}\s*:\s*(\S+)\s*±\s*(\S+)", text, re.M)
        if not found:
            raise ValueError(f"no {name} in the log: {_error_line(text)}")
        values[name], values[name + "_err"] = map(float, found.groups())
    del values["ppl_err"]
    return values


def _model_args(server_args, score_model):
    """The flags of the live server that change how the model computes."""
    kept, keep = [], False
    for word in server_args[1:]:
        if FLAG.match(word):
            keep = word not in SERVER_FLAGS and not DRAFT_FLAG.match(word)
        if keep:
            kept.append(word)
    if score_model:
        kept[kept.index("--model") + 1] = str(score_model)
    return kept


def _build(folder, env):
    """The scores must load the same libraries as the server of the build, so the
    environment has only the library path that the server gets."""
    return Path(folder) / "llama-perplexity", {k: str(v) for k, v in env.items() if v is not None}


def run_scores(live, live_bin, new_bin, new_env, text_path, work_dir, score_model=None, waits=lambda: False,
               shapes=tuple(SHAPES)):
    """Three runs for each shape, on the empty card. `live_bin` and `new_bin` are the folders of
    llama-perplexity. `new_env` changes the environment of live for the new
    build; None as a value removes a name. The logs stay in `work_dir`.
    `score_model` names another file with the same model, for a file that
    llama-perplexity does not load."""
    builds = {"live": _build(live_bin, live.env), "new": _build(new_bin, {**live.env, **new_env})}
    model_args = _model_args(live.args, score_model)
    reference = Path(work_dir) / "reference.kld"

    def run(name, build, context, ubatch, mode):
        if waits():
            raise ClientWaits(f"a client waits, before the score run {name}")
        program, env = builds[build]
        command = [program, *model_args, "-f", text_path, "-c", context, "-b", BATCH, "-ub", ubatch,
                   "--chunks", CHUNKS, *mode, reference]
        log = Path(work_dir) / f"{name}.log"
        with open(log, "w") as out:
            code = subprocess.run([str(word) for word in command], env=env, stdin=subprocess.DEVNULL, stdout=out,
                                  stderr=subprocess.STDOUT, timeout=RUN_SECONDS).returncode
        text = log.read_text(encoding="utf-8", errors="replace")
        if code:
            why = f"score run {name} ended with {code}: {_error_line(text)}"
            if build == "live" and "unable to load model" in text:
                why += (f". Name a file of this model that llama-perplexity loads, as \"score_model\" in the row "
                        f"{live.name} or with --score-model {live.name}=<file>")
            raise RuntimeError(why)
        return text

    result = {}
    try:
        for shape in shapes:
            context, runs = SHAPES[shape]
            run(f"{shape}-reference", "live", context, REFERENCE_UBATCH, ["--save-all-logits"])
            result[shape] = {
                name: parse_log(run(f"{shape}-{name}", build, context, ubatch,
                                    ["--kl-divergence", "--kl-divergence-base"]))
                for name, build, ubatch in runs}
    finally:
        reference.unlink(missing_ok=True)
    return result
