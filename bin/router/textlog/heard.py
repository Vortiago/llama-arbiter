"""One turn the text log listens to: what the client asked, and the answer
as the relay sends it."""

from .answer import reader_for


class Heard:
    """The relay feeds this what it sends to the client. See web/relay.py."""

    def __init__(self, ask):
        self.ask = ask
        self.reader = reader_for(ask.dialect)

    def feed(self, data):
        self.reader.feed(data)

    def whole(self, body):
        self.reader.whole(body)

    def record(self, *, at, conv, model, build, effort, left):
        """What the writer gets once the answer has ended."""
        fields = self.ask.fields
        return {"time": at, "conv": conv,
                "model": model or fields.get("model"), "build": build,
                "effort": effort, "path": self.ask.path,
                "messages": fields.get("messages"),
                "system": fields.get("system"), "tools": fields.get("tools"),
                "answer": self.reader.answer(left)}
