"""Which rows of the dashboard's lists stay: a turn's flow steps, its request
and its file moves go together, when the turn is out of the Turns card's
window."""


def kept(rows, since, live, last):
    """The rows of `rows`, newest first, that stay: the newest `last`, each
    row of a turn in `live`, and each row of a turn whose newest row is at
    `since` or later. A row that names no turn is a turn of its own."""
    newest = {}
    for i, row in enumerate(rows):
        newest.setdefault(_turn(row, i), row["at"])
    return [row for i, row in enumerate(rows)
            if i < last or row.get("turn") in live or newest[_turn(row, i)] >= since]


def _turn(row, i):
    return ("turn", row["turn"]) if row.get("turn") is not None else ("row", i)
