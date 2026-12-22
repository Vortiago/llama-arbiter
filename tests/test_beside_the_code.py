"""The router's own tests are beside its code, in bin/router. This finds them,
so that one command runs every test.
"""
import sys
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"
sys.path.insert(0, str(BIN))


def load_tests(loader, tests, pattern):
    return loader.discover(str(BIN / "router"), "test_*.py", str(BIN))
