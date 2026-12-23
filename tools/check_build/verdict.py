"""PASS or FAIL from the measured numbers. No files, no processes."""
import math

# The large scores compare live with itself at another batch size. That is its rounding noise.
LIVE_RUN = {"large": "noise", "small": "live"}

# A new build fails when it is more than this many standard errors worse than live.
# Four models give 24 score checks. At 3 errors, about one good build in 20 fails by chance.
ERRORS = 3
# Smaller differences pass, also when live has no noise. The smallest noise of a measured
# live build was KLD 0.00012, with another top token in 0.42 % of the places.
KLD_FLOOR = 0.0002  # one token with a KLD of 5 adds 0.0003 to the large run
OTHER_TOP_FLOOR = 0.5
LN_PPL_FLOOR = 0.001  # 0.1 % of the perplexity

CHANCE = 0.05

# The mean of all tasks may be this much slower, and one long task twice as much. Two starts with
# the same replies differed by 3 % in the mean time of a round, and by 8.5 % in one task.
STEP_LIMIT = 0.05
PREFILL_LIMIT = 0.10
# One build gave one case rounds of 25 ms and, with another seed, of 34 ms, in 146 and 114 rounds.
# From 200 rounds, 473 of 486 such pairs differed by less than 10 %.
LONG_ROUNDS = 200
# One build read the same 1137 tokens at 222 and at 192 tokens a second.
LONG_PROMPT = 4096
# Good builds had 0.905 to 1.046 of live's tokens a round. Without accepted drafts it is 0.3 to 0.45.
DRAFT_LIMIT = 0.15


def _limit(live, live_error, floor):
    """The error of the difference comes from live only: a few very wrong
    tokens raise the error of the new build, and would hide themselves."""
    return max(live + ERRORS * math.sqrt(2) * live_error, floor)


def _within(value, limit):
    return math.isfinite(value) and math.isfinite(limit) and value <= limit


def judge_scores(scores):
    checks = []
    for shape, live_run in LIVE_RUN.items():
        live, new = scores[shape][live_run], scores[shape]["new"]

        limit = _limit(live["kld"], live["kld_err"], KLD_FLOOR)
        checks.append({"check": f"scores {shape}, distance", "ok": _within(new["kld"], limit),
                       "why": f"KLD {new['kld']:.6f}, live {live['kld']:.6f}, limit {limit:.6f}"})

        live_other, new_other = 100 - live["same_top"], 100 - new["same_top"]
        limit = _limit(live_other, live["same_top_err"], OTHER_TOP_FLOOR)
        checks.append({"check": f"scores {shape}, top token", "ok": _within(new_other, limit),
                       "why": f"another top token {new_other:.3f} %, live {live_other:.3f} %, limit {limit:.3f} %"})

        # Both ratios are against the same stored reference, so its 16-bit error cancels.
        # Lower fails too: a model that sees later tokens has a lower perplexity.
        change = new["ln_ppl_ratio"] - live["ln_ppl_ratio"]
        limit = _limit(0, live["ln_ppl_ratio_err"], LN_PPL_FLOOR)
        checks.append({"check": f"scores {shape}, perplexity", "ok": _within(abs(change), limit),
                       "why": f"ln(PPL new / live) {change:+.6f}, limit {limit:.6f} up or down"})
    return checks


def fisher_lower(new_right, new_total, live_right, live_total):
    """Fisher's exact test, one-sided: the chance of `new_right` or fewer when
    both builds are equally good."""
    right, total = new_right + live_right, new_total + live_total
    ways = sum(math.comb(right, k) * math.comb(total - right, new_total - k) for k in range(new_right + 1))
    return ways / math.comb(total, new_total)


def _names(rows):
    return ", ".join(f"{r['id']}/{r['seed']} ({r['why']})" for r in rows)


def judge_tools(live_rows, new_rows):
    live, new = ({(r["id"], r["seed"]): r for r in rows} for rows in (live_rows, new_rows))
    if not live or live.keys() != new.keys():
        return [{"check": "tool calls, complete", "ok": False,
                 "why": f"{len(new)} rows, live {len(live)}: both builds must answer the same cases"}]
    total = len(live)

    invalid = [r for r in new.values() if not r["valid"]]
    live_invalid = sum(not r["valid"] for r in live.values())
    valid = {"check": "tool calls, valid", "ok": len(invalid) <= live_invalid,
             "why": f"{total - len(invalid)} of {total}, live {total - live_invalid} of {total}"}
    if not valid["ok"]:
        valid["why"] += f"; not valid: {_names(invalid)}"

    right, live_right = (sum(bool(r["good"]) for r in rows.values()) for rows in (new, live))
    p = fisher_lower(right, total, live_right, total)
    good = {"check": "tool calls, right", "ok": p >= CHANCE,
            "why": f"{right} of {total}, live {live_right} of {total}, p {p:.3f}"}
    if not good["ok"]:
        good["why"] += f"; only live is right: {_names(r for k, r in new.items() if live[k]['good'] and not r['good'])}"
    return [valid, good]


def _judge_times(check, what, live, new, limit, enough):
    """`live` and `new`: {task: (time, weight)}. A new build writes other text, and that alone
    changes the time of a short task. So a task counts by its weight, and one task alone fails
    a build only from the weight `enough`."""
    missing = sorted(live.keys() ^ new.keys())
    if missing or not live:
        return {"check": check, "ok": False, "why": f"no result for {', '.join(missing) or 'any task'}"}
    slower = {task: new[task][0] / live[task][0] for task in live}
    weight = {task: min(live[task][1], new[task][1]) for task in live}
    mean = sum(slower[t] * weight[t] for t in live) / sum(weight.values())
    why, ok = f"new/live {mean:.3f}, limit {1 + limit:.2f}", _within(mean, 1 + limit)
    long = [task for task in live if weight[task] >= enough]
    if long:
        worst = max(long, key=slower.get)
        why += f"; {worst} {slower[worst]:.3f}, limit {1 + 2 * limit:.2f}"
        ok = ok and _within(slower[worst], 1 + 2 * limit)
    times = ", ".join(f"{t} {live[t][0]:.1f}/{new[t][0]:.1f}" for t in live)
    return {"check": check, "ok": ok, "why": f"{why}; {what} live/new: {times}"}


def _judge_drafts(live, new):
    """`live` and `new`: {task: row}. A round gives one token and the accepted drafts."""
    live_rate, new_rate = (sum(r["predicted_n"] for r in rows.values())
                           / (sum(r["gen_steps"] for r in rows.values()) or math.nan) for rows in (live, new))
    limit = (1 - DRAFT_LIMIT) * live_rate
    speeds = ", ".join(f"{t} {live[t]['gen_tps']:.1f}/{new[t]['gen_tps']:.1f}" for t in live if t in new)
    return {"check": "speed, tokens a round", "ok": _within(limit, new_rate),
            "why": f"{new_rate:.3f} tokens a round, live {live_rate:.3f}, limit {limit:.3f}; "
                   f"tokens a second, live/new: {speeds}"}


def _task(row):
    return row["task"] + (" with tools" if row["tools"] else "")


def judge_speed(live, new):
    """Tokens a second depend on the time of a round and on the tokens that a
    round gives. The second one changes more with the text, so it has its own limit."""
    made, read = ([{_task(r): r for r in rows if r[key]} for rows in (live, new)] for key in ("step_ms", "prompt_tps"))
    rounds = ({t: (r["step_ms"], r["gen_steps"]) for t, r in rows.items()} for rows in made)
    prefill = ({t: (1000 / r["prompt_tps"], r["prompt_n"]) for t, r in rows.items()} for rows in read)
    return [_judge_times("speed, round", "ms a round,", *rounds, STEP_LIMIT, LONG_ROUNDS),
            _judge_drafts(*made),
            _judge_times("speed, prefill", "ms a token,", *prefill, PREFILL_LIMIT, LONG_PROMPT)]
