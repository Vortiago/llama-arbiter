"""What a turn's timing objects say, for the request event."""


def timing_fields(read, reply):
    """What a turn's two timing objects say, decomposed for the request
    event. `read` is the read pass's, `reply` the streamed answer's. `ctx` is
    the slot after generation: cached, read and written, or None when neither
    object carried a number. Either may be missing, or not an object at all
    if an upstream sent something else, so a non-dict is dropped."""
    read = read if isinstance(read, dict) else {}
    reply = reply if isinstance(reply, dict) else {}
    cache_n, prompt_n = read.get("cache_n"), read.get("prompt_n")
    predicted, drafted = reply.get("predicted_n"), reply.get("draft_n")
    accepted = reply.get("draft_n_accepted")
    parts = [v for v in (cache_n, prompt_n, predicted) if v is not None]
    # A server with the step timings (exp/gentrace) splits a generate step
    # into parts. Keep the count and each part's mean; a total is the two
    # multiplied.
    steps = {k: v for k, v in reply.items()
             if k == "gen_steps" or (k.startswith("gen_") and k.endswith("_per_step_ms"))}
    return steps | {
        "ctx": sum(parts) if parts else None,
        "pre_ms": read.get("prompt_ms"),
        "gen_ms": reply.get("predicted_ms"),
        "gen_n": predicted,
        "tg": reply.get("predicted_per_second"),
        "draft_n": drafted,
        "accept": (round(100.0 * accepted / drafted, 1)
                   if drafted and accepted is not None else None),
        # True when the server cut the thinking at the session's budget.
        "budget_hit": reply.get("reasoning_budget_hit"),
    }


def read_timings(answer):
    """What the read pass's reply says it read, as a `timings` object. The
    anthropic reply has none, and its usage holds the same two counts:
    input_tokens is what the pass prefilled, cache_read_input_tokens what
    it found in the slot. A malformed reply gives an empty object."""
    answer = answer if isinstance(answer, dict) else {}
    timing = answer.get("timings")
    if isinstance(timing, dict):
        return timing
    usage = answer.get("usage")
    if not isinstance(usage, dict):
        return {}
    return {"prompt_n": usage.get("input_tokens"),
            "cache_n": usage.get("cache_read_input_tokens")}
