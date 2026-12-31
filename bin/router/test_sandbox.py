"""The guards that keep the tests out of a running router's files."""
import dataclasses
import tempfile
import unittest
from pathlib import Path

import router
from router.testing import SANDBOX, make_pool


class TheSuiteCannotTouchARunningRouter(unittest.TestCase):
    """The one case that is about the tests.

    STORE is the default store a Pool takes when it is handed none.
    A case that forgets to hand it one writes into the checkout's own
    run/slots. Two of the files there are instructions. conversations.json says
    which parked copies to keep, and adopt() deletes every copy it does not
    name. A fixture conversations.json is therefore a delete-everything order, against
    copies that cost twenty minutes each to rebuild. Guarded in
    router/testing.py, and here so that removing the guard fails rather than goes
    quiet."""

    def test_the_slot_directory_is_not_the_one_a_router_uses(self):
        # The checkout, not bin/: router.__file__ is bin/router/__init__.py now
        # that the router is a package, so the parents this counts must match
        # __main__.build(), which takes parents[2] of bin/router/__main__.py.
        # Counted from the wrong depth this compared against bin/run, a
        # directory no router writes to, and could no longer fail.
        checkout = Path(router.__file__).resolve().parents[2] / "run"
        self.assertNotEqual(SANDBOX.store.run.resolve(), checkout,
                            "STORE points at a live router's files")
        # Both directories, as the guard this replaced covered both SLOT_DIR
        # and BLOCK_DIR. A store that kept its copies elsewhere but put its
        # openings in the live blocks directory passed the first line alone.
        self.assertNotEqual(SANDBOX.store.blocks.resolve(), checkout / "blocks",
                            "STORE points its openings at a live router's files")

    def test_the_files_that_are_instructions_land_in_the_sandbox(self):
        for path in (SANDBOX.store.slots / "conversations.json",
                     SANDBOX.store.slots / "openings.json"):
            self.assertTrue(str(path).startswith(tempfile.gettempdir()), path)

    def test_the_tuned_numbers_are_not_module_globals(self):
        """The same reasoning as the directories, for the numbers.

        A test lowered POLL or PIN_PATIENCE by assignment, which reached the
        readers only while they shared this module. Three of them could not
        be reached at all, because they were default arguments that Python
        binds once at import: tests/live/test_router_live.py had to size a
        9,000 character system prompt around PREFIX_MIN_CHARS rather than
        lower it. A Tuning is passed in, and a frozen one cannot be edited by
        halves."""
        for name in ("POLL", "PIN_PATIENCE", "PARK_BUDGET", "BLOCK_BUDGET",
                     "DEEP_OPENINGS", "PREFIX_MIN_CHARS",
                     "PING_EVERY", "MAX_BODY", "REPLY_TOKENS", "PARK_FLOOR"):
            self.assertFalse(
                hasattr(router, name),
                f"router.{name} is a module global again. A test can assign "
                f"it, and a reader that does not share this module will not "
                f"see the assignment.")

    def test_an_event_log_that_is_on_needs_a_directory(self):
        """The guard that replaces the CACHE_LOG preamble.

        This repository once lost 1,073 fixture rows into a live router's
        event log, and again 1,440 while this branch was being written: a
        commit changed EventLog's default to on=True while the module still
        built one at import, so the environment variable the preamble set no
        longer decided anything. An env var cannot guard a mechanism that
        moved. A log that is on and does not know where to write cannot."""
        with self.assertRaises(ValueError):
            router.EventLog()
        with self.assertRaises(ValueError):
            router.EventLog(on=True)

    def test_a_pool_writes_no_events_unless_it_is_given_a_log(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                         events=None, watch=False)
        self.assertFalse(pool.events.on)
        self.assertIsNone(pool.events.directory)

    def test_a_tuning_cannot_be_edited_by_halves(self):
        """Frozen on purpose. A half-changed Tuning is the global it replaced."""
        with self.assertRaises(dataclasses.FrozenInstanceError):
            SANDBOX.tuning.poll = 0.01

    def test_the_directories_are_not_module_globals(self):
        """Store owns the directories, where no test can redirect them.

        While RUN_DIR, SLOT_DIR and BLOCK_DIR were module globals, a test
        redirected them by assignment. That works only while every reader
        lives in this one module. A reader in another module binds the name
        at import and never sees the redirect. The suite would have gone on
        passing while that reader wrote into the live run/slots."""
        for name in ("RUN_DIR", "SLOT_DIR", "BLOCK_DIR"):
            self.assertFalse(
                hasattr(router, name),
                f"router.{name} is a module global again. A test can redirect "
                f"it. A reader outside this module does not see the redirect, "
                f"and that is how a test comes to write into a live router's "
                f"slot directory.")
