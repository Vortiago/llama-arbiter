"""Each model's colour on the dashboard. A model's entry in the table may set
one. Every other model takes the colour its name picks, so it keeps that
colour on every start and when other models come or go."""

import re

# In the order a name picks from. bin/web/lib/model-mark.js has a shape for each.
COLOURS = ("blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red")


def parse_colour(name):
    """A model's colour, one of COLOURS."""
    if name not in COLOURS:
        raise ValueError(f"colour {name!r} is none of {', '.join(COLOURS)}")
    return name


def check_colours(pinned):
    """{model: the colour it sets, or None}. Two models that set one colour
    stop the router at start: the dashboard would show them alike."""
    taken = {}
    for model, colour in pinned.items():
        if colour is None:
            continue
        if colour in taken:
            raise SystemExit(f"[router] models {taken[colour]} and {model} "
                             f"both set colour {colour}")
        taken[colour] = model


def hash_of(name):
    """A name's 32-bit FNV-1a hash, over its UTF-16 code units."""
    data = name.encode("utf-16-le", "surrogatepass")
    said = 0x811C9DC5
    for i in range(0, len(data), 2):
        said = ((said ^ int.from_bytes(data[i:i + 2], "little")) * 0x01000193) & 0xFFFFFFFF
    return said


def name_order(name):
    """The dashboard's order of models: case aside, numbers in their order."""
    parts = re.split(r"(\d+)", name.casefold())
    return [int(p) if i % 2 else p for i, p in enumerate(parts)], name


def colours_of(pinned):
    """{model: its colour, or None}, by name, from {model: the colour it
    sets, or None}. The colours set go first. Then each other model, by name,
    takes the colour its name hashes to, or the next free one after it. Past
    the eighth model, the last by name has none."""
    taken = {c for c in pinned.values() if c is not None}
    said = {}
    for model in sorted(pinned, key=name_order):
        colour = pinned[model]
        if colour is None:
            first = hash_of(model) % len(COLOURS)
            colour = next((c for c in COLOURS[first:] + COLOURS[:first]
                           if c not in taken), None)
            taken.add(colour)
        said[model] = colour
    return said
