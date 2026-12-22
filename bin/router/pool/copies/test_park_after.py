"""A turn that generated away from its reader leaves a copy."""
import threading
import unittest

from router.testing import FakeLink, linked, make_pool, pin, with_link


class ParkAfterGenerating(unittest.TestCase):
    """A turn that generated on a backend which does not read leaves a copy.

    Nothing else can read there, so the next turn has to start somewhere else.
    Without a copy on disk it would read the whole prompt again."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True}],
            watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    def saver(self, written=200_000_000):
        return FakeLink(written=written)

    def park(self, be, conv, link, ticket="t"):
        """Queue the copy and wait for the worker, as one call."""
        self.pool.link = link
        took = self.pool.copies.worker.park_later(be, conv, ticket)
        self.assertTrue(self.pool.copies.worker.drain(10.0), "the copy never landed")
        return took

    def test_parks_a_turn_that_generated_where_nothing_reads(self):
        self.pool.pins["a"] = pin("gpu", slot=0)
        post = linked(self.pool, self.saver())
        self.assertTrue(self.park(self.gpu, "a", post))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")
        self.assertEqual(post.ops()[0], "save")

    def test_leaves_a_turn_that_generated_where_reading_happens(self):
        """It can be read again in place, so a copy would be wasted work."""
        self.pool.pins["a"] = pin("cpu", slot=0)
        post = linked(self.pool, self.saver())
        self.assertFalse(self.park(self.cpu, "a", post))
        self.assertEqual(post.calls, [])

    def test_does_nothing_without_a_known_slot(self):
        self.pool.pins["a"] = pin("gpu", slot=None)
        post = linked(self.pool, self.saver())
        self.assertFalse(self.park(self.gpu, "a", post))
        self.assertEqual(post.calls, [])

    def test_the_copy_comes_back_on_the_next_turn(self):
        """park then acquire then recall is the whole round trip."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.park(self.gpu, "a", self.saver())
        be, _ = self.pool.readers.acquire("a", 1000)
        self.assertEqual(be["name"], "cpu")
        post = linked(self.pool, FakeLink())
        self.assertTrue(self.pool.copies.recall("a", be, 1))
        self.assertEqual(post.ops()[0], "restore")

    def test_a_copy_already_on_the_worker_is_not_started_again(self):
        """park_later marks the conversation before the request thread leaves.

        park_all skips a record that is being copied, so a stop arriving
        mid-copy does not start a second save of the same slot. It is also why
        the stop drains the worker first: skipped here and never written there
        would lose the copy altogether."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        slow = FakeLink(written=200_000_000, block=True)
        self.assertTrue(
            with_link(self.pool, slow).copies.worker.park_later(self.gpu, "a", "t"))
        self.assertTrue(self.pool.pins["a"]["parking"],
                        "nothing says the worker has this record")
        self.assertEqual(
            with_link(self.pool, self.saver()).copies.parks.park_all(only="gpu"), 0,
                         "a copy already being written was started again")
        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_a_stop_waits_for_a_copy_that_a_turn_is_writing(self):
        """A turn copies the caches in its way itself, not on the worker. The
        map the stop writes names the copy only once it has landed."""
        self.pool.pins["a"] = pin("cpu", slot=0)
        slow = linked(self.pool, FakeLink(written=200_000_000, block=True))
        turn = threading.Thread(
            target=self.pool.copies.parks.ensure_parked, args=(self.cpu, "b"))
        turn.start()
        self.assertTrue(slow.started.wait(5.0))
        self.assertFalse(self.pool.copies.worker.drain(0.2))
        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")
        turn.join(5.0)

    def test_the_turn_is_not_over_until_the_copy_has_landed(self):
        """The copy replaces the file the next turn restores from.

        A turn let go early would restore the copy of the turn before. The
        ticket travels with the job for that reason."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.pool.waiting.claim_turn("a", "t")
        slow = FakeLink(written=200_000_000, block=True)
        self.assertTrue(
            with_link(self.pool, slow).copies.worker.park_later(self.gpu, "a", "t"))
        self.assertEqual(self.pool.waiting.turns.get("a"), "t")   # still held
        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertNotIn("a", self.pool.waiting.turns)            # and now given back

    def test_a_copy_that_throws_still_gives_the_turn_back(self):
        """claim_turn has no deadline, so a lost ticket wedges it for good.

        Worse than any copy not written, and the reason the worker ends the
        turn in a finally."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.pool.waiting.claim_turn("a", "t")

        def explode(*args, **kwargs):
            raise RuntimeError("the disk is gone")

        self.pool.copies.save_park = explode      # past its own error handling
        self.assertTrue(
            with_link(self.pool, self.saver()).copies.worker.park_later(self.gpu, "a", "t"))
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertNotIn("a", self.pool.waiting.turns)

    def test_one_copy_at_a_time(self):
        """Two multi-gigabyte writes at once only divide the same disk."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.pool.pins["b"] = pin("gpu", slot=0)
        slow = FakeLink(written=200_000_000, block=True)
        self.pool.link = slow
        self.pool.copies.worker.park_later(self.gpu, "a", "ta")
        self.pool.copies.worker.park_later(self.gpu, "b", "tb")
        slow.started.wait(5.0)
        self.assertEqual(len(slow.calls), 1, "both copies ran at once")
        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertEqual(len(slow.calls), 2)

    def test_a_slot_that_changed_hands_while_the_job_waited_is_not_saved(self):
        """park_later captures the slot under the lock, but the job runs
        outside it. take_slot can hand that slot to another conversation
        before the worker wakes, and the copy would land under A's name."""
        self.gpu["slots"] = 2
        self.gpu["slots_detail"] = [{"id": 0, "busy": False},
                                    {"id": 1, "busy": False}]
        self.pool.pins["other"] = pin("gpu", slot=0)
        self.pool.pins["a"] = pin("gpu", slot=1)
        slow = FakeLink(written=200_000_000, block=True)
        self.pool.link = slow
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "other", "to"))
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "a", "ta"))
        self.assertTrue(slow.started.wait(5.0), "the earlier copy never began")

        # B takes A's slot while A's job waits behind the earlier save.
        self.pool.slots.take(self.gpu, "b", tokens=10)
        self.pool.slots.take_slot(self.gpu, 1, "b")
        self.assertIsNone(self.pool.pins["a"]["slot"])

        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertNotIn("a.park", slow.files("save"))
        self.assertIsNone(self.pool.pins["a"]["parked"],
                          "a cache that changed hands was written under A's name")

    def test_a_job_queued_before_a_restart_is_not_saved(self):
        """forget_slots skips a record being copied, so a queued job keeps its
        slot claim across the backend's restart. The claim alone would save
        whatever the fresh backend now holds in that slot under A's name. The
        generation the job captured says the backend is not the one it queued
        against."""
        self.gpu["slots"] = 2
        self.gpu["slots_detail"] = [{"id": 0, "busy": False},
                                    {"id": 1, "busy": False}]
        self.pool.pins["other"] = pin("gpu", slot=0)
        self.pool.pins["a"] = pin("gpu", slot=1)
        slow = FakeLink(written=200_000_000, block=True)
        self.pool.link = slow
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "other", "to"))
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "a", "ta"))
        self.assertTrue(slow.started.wait(5.0), "the earlier copy never began")

        # B restarts while A's job waits behind the earlier save. Its
        # `parking` record kept the slot claim; the generation did not.
        with self.pool.cv:
            self.pool.slots.forget_slots("gpu")
        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))

        self.assertNotIn("a.park", slow.files("save"))
        self.assertIsNone(self.pool.pins["a"]["parked"],
                          "a copy queued before the restart was written")
        self.assertFalse(self.pool.pins["a"]["parking"],
                         "a skipped job left the record reserved")

    def test_a_skipped_job_still_frees_the_record_and_the_turn(self):
        """A job refused because its slot moved must still clear `parking`
        and end its turn. Left set, no later copy of A is ever taken; left
        held, the conversation waits on a ticket no worker will finish."""
        self.gpu["slots"] = 2
        self.gpu["slots_detail"] = [{"id": 0, "busy": False},
                                    {"id": 1, "busy": False}]
        self.pool.pins["other"] = pin("gpu", slot=0)
        self.pool.pins["a"] = pin("gpu", slot=1)
        self.pool.waiting.claim_turn("a", "ta")
        slow = FakeLink(written=200_000_000, block=True)
        self.pool.link = slow
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "other", "to"))
        self.assertTrue(self.pool.copies.worker.park_later(self.gpu, "a", "ta"))
        self.assertTrue(slow.started.wait(5.0), "the earlier copy never began")

        self.pool.slots.take(self.gpu, "b", tokens=10)
        self.pool.slots.take_slot(self.gpu, 1, "b")

        slow.release()
        self.assertTrue(self.pool.copies.worker.drain(10.0))
        self.assertFalse(self.pool.pins["a"]["parking"],
                         "a refused job left the record reserved")
        self.assertNotIn("a", self.pool.waiting.turns,
                         "the turn waited on a ticket the worker never finished")
