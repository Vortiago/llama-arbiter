"""The request event's model fields."""

from ...backends import ANY_MODEL


def model_fields(served, asked):
    """The request event's model fields: the model that served, and the one
    asked for when it was another. A router that names no model writes
    neither, as it did before it knew of models."""
    if served is None:
        return {}
    return {"model": served, "asked_model": asked if asked != served else None}


def asked_name(served, asked):
    """The model a request asked for, as the dashboard names it: the served
    model when it named it, else `current`. `current`, no name and a name no
    pool serves all run on the model on the card. None when the router names
    no model."""
    if served is None:
        return None
    return served if asked == served else ANY_MODEL
