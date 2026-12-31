"""The text log: the text of each request and its answer, for training
draft models. textlog.py says what it keeps, lines.py how a line looks, and
rebuild.py reads it back."""

from .rebuild import turns
from .textlog import SKIPPED_AGENTS, TextLog
