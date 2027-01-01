"""Which rows of the dashboard's lists stay: a turn's flow steps, its request
and its file moves go together, when the turn is out of the Turns card's
window."""


def stay(lists, since, live):
    """The turns whose rows stay: each turn in `live`, and each turn whose
    newest row in any of `lists` is at `since` or later."""
    return live | {row["turn"] for rows in lists for row in rows
                   if row.get("turn") is not None and row["at"] >= since}


def kept(rows, since, turns, last):
    """The rows of `rows`, newest first, that stay: the newest `last`, each
    row of a turn in `turns`, and each row that names no turn and is at
    `since` or later."""
    return [row for i, row in enumerate(rows)
            if i < last or (row["turn"] in turns if row.get("turn") is not None
                            else row["at"] >= since)]
