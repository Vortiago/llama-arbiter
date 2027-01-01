"""A turn takes a slot only while the card is open to its model.

Once the card time is over and another model waits, the card is closed to
the loaded model. A turn of it with no slot yet then waits in the card's
queue (router/card.py), not for a slot."""
import threading
import unittest

from router.testing import make_pool


class Place:
    """A place on the card that a test opens and closes."""

    def __init__(self):
        self.is_open = True
        self.seats = 0
        self.waits = 0
        self.back = threading.Event()

    def open(self):
        return self.is_open

    def seat(self):
        if not self.is_open:
            return False
        self.seats += 1
        return True

    def wait(self, alive=None):
        self.waits += 1
        self.back.wait(5)
        return True


class AClosedCardSendsTheTurnBack(unittest.TestCase):

    def setUp(self):
        self.pool = make_pool([{"name": "a", "url": "http://a"}], watch=False)
        self.a = self.pool.backends[0]
        self.a.update(up=True, slots=1, n_ctx=150000)
        self.place = Place()

    def acquire(self):
        """acquire in a thread. Returns (got, thread)."""
        got = {}

        def run():
            got["lease"] = self.pool.readers.acquire("c1", 5000, place=self.place)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return got, thread

    def test_an_open_card_seats_the_turn_as_it_takes_the_slot(self):
        got, thread = self.acquire()
        thread.join(2.0)
        self.assertEqual(got["lease"].backend["name"], "a")
        self.assertEqual((self.place.seats, self.place.waits), (1, 0))

    def test_a_busy_slot_does_not_seat_the_turn(self):
        self.pool.ledger.claim_read(self.a)
        got, thread = self.acquire()
        thread.join(0.3)
        self.assertEqual((got, self.place.seats), ({}, 0))
        with self.pool.cv:
            self.pool.ledger.release(self.a)
            self.pool.cv.notify_all()
        thread.join(3.0)
        self.assertEqual(self.place.seats, 1)

    def test_a_closed_card_is_waited_for_while_its_backends_are_down(self):
        """The swap takes the old model's backends out of service. A turn
        back in the card's queue is no turn that no backend can serve."""
        self.place.is_open = False
        with self.pool.cv:
            self.a["up"] = False
        got, thread = self.acquire()
        thread.join(0.3)
        self.assertEqual(got, {}, "it gave up while its model was off the card")
        self.assertEqual((self.place.waits, self.place.seats), (1, 0))
        with self.pool.cv:
            self.a["up"] = True
        self.place.is_open = True
        self.place.back.set()
        thread.join(3.0)
        self.assertEqual(got["lease"].backend["name"], "a")
        self.assertEqual(self.place.seats, 1)


if __name__ == "__main__":
    unittest.main()
