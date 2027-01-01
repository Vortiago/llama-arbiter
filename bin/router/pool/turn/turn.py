"""The router's record of one running turn."""


class Turn:
    """One running turn: its number, its conversation and its kind.

    Waiting makes it when the turn is admitted. It holds the turn's claim on
    its conversation from claim to release, and gives it back once. `conv` is
    None for a turn with no conversation, and `kind` is None for an ordinary
    turn. A record with no `waiting` claims nothing: a test of the dashboard
    makes one. `asked` is the model it asked for (model_fields.asked_name),
    `effort` its reasoning effort and `client` the client program, each None
    when unknown. There is no lock here: see Pool."""

    def __init__(self, number, conv=None, kind=None, waiting=None, *,
                 asked=None, effort=None, client=None):
        self.number = number
        self.conv = conv
        self.kind = kind
        self.waiting = waiting
        self.asked = asked
        self.effort = effort
        self.client = client
        self.held = False          # True from claim to release

    def claim(self, alive=None):
        """Hold the conversation. One turn of it at a time. False means the
        client left first and nothing is held. No deadline: a re-read costs
        more than any wait."""
        return self.waiting.claim(self, alive)

    def release(self):
        """The turn has ended: end its row on the flow board, and let the next
        turn of its conversation start. Twice is safe."""
        self.waiting.release(self)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
