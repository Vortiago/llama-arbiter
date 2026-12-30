"""The request event's model fields."""


def model_fields(served, asked):
    """The request event's model fields: the model that served, and the one
    asked for when it was another. A router that names no model writes
    neither, as it did before it knew of models."""
    if served is None:
        return {}
    return {"model": served, "asked_model": asked if asked != served else None}
