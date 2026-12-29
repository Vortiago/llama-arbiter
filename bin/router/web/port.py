"""The port settings: the limits of the public port, the same for every model."""

from dataclasses import dataclass, fields
from ..settings import Tuning


@dataclass(frozen=True)
class PortSettings:
    """What the port allows a client and a backend. Tuning says where each
    number comes from."""

    max_body: int = Tuning.max_body
    body_timeout: float = Tuning.body_timeout
    body_total: int = Tuning.body_total
    ping_every: float = Tuning.ping_every
    forward_timeout: float = Tuning.forward_timeout

    @classmethod
    def of(cls, tuning):
        return cls(**{field.name: getattr(tuning, field.name)
                      for field in fields(cls)})
