"""The reply record: what a backend's reply said of itself."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reply:
    """What one relayed reply said, for the turn's records. Each is None
    when the reply did not say it.

    `timings` is the server's own numbers for the reply. `usage` is the
    usage the client was told. `facts` is the tool calls and why it
    stopped. `fingerprint` is what the backend says it is."""

    timings: dict | None = None
    usage: dict | None = None
    facts: dict | None = None
    fingerprint: str | None = None

    @classmethod
    def of(cls, timings, usage, facts=None, fingerprint=None):
        """A Reply, with an empty or non-object `timings` or `usage` as None."""
        return cls(timings=timings if isinstance(timings, dict) and timings
                   else None,
                   usage=usage if isinstance(usage, dict) and usage else None,
                   facts=facts, fingerprint=fingerprint)
