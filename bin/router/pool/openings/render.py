"""An opening as text, from the backend's own template."""

from ...protocol.body import common_prefix, template_route
from ...transport import Overloaded, Rejected


def render_block(system, tools, head, be, link, path, alive,
                 template=None, start=None):
    """One opening, as the backend's own template renders it: what two
    renderings that differ only after the opening share. /apply-template
    refuses anthropic tool_use and tool_result blocks, so an opening from
    /v1/messages goes through the anthropic route."""
    route = template_route(path)
    extra = {"tools": tools} if tools else {}
    # The request's template options. They can change the top of the
    # prompt: this model's template writes a reasoning line into the
    # system prompt unless thinking is off.
    if template:
        extra["chat_template_kwargs"] = template
    # The anthropic route takes the system prompt in its own field, where
    # llama.cpp normalises it: server-chat.cpp
    # normalize_anthropic_billing_header rewrites Claude Code's cch=<hash>
    # to cch=fffff. Sent as a message it went through untouched, and the
    # saved block parted from every real turn about fifteen tokens in.
    opening = list(head)
    if system:
        if route.startswith("/v1/messages"):
            extra["system"] = system
        else:
            opening = [{"role": "system", "content": system}] + opening
    if start is not None:
        # Into a user message: rendered with a mark after the shared
        # start, and cut at the mark.
        mark = "\u2063\u2063mark\u2063\u2063"
        said = link.render(be, route, dict(extra, messages=opening + [
            {"role": "user", "content": start + mark}]), alive)
        return said["prompt"].split(mark)[0]

    def said(more):
        return link.render(be, route, dict(extra, messages=opening + more),
                           alive)["prompt"]

    # What every rendering the template accepts shares: a user turn next,
    # and no turn next. Some templates refuse no turn ("No user query
    # found in messages"); no real request takes it then, so the bound
    # is another user turn, apart only in its text.
    turn = said([{"role": "user", "content": "x"}])
    try:
        other = said([])
    except Overloaded:
        raise
    except Rejected:
        other = said([{"role": "user", "content": "y"}])
    return common_prefix(turn, other)
