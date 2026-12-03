"""The time window of tools/effort-report.py.

No router: each case gives request events and checks which of them a
window keeps.
"""
import importlib.util
import unittest
from datetime import datetime
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "effort_report", Path(__file__).resolve().parent.parent / "tools" / "effort-report.py")
effort_report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(effort_report)


def at(text):
    """The epoch seconds of a local date and time."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M").timestamp()


def request(text):
    return {"event": "request", "ts": at(text)}


class LocalTime(unittest.TestCase):
    def test_a_date_and_time_is_that_minute(self):
        self.assertEqual(effort_report.local_time("2026-12-03 17:00"), at("2026-12-03 17:00"))

    def test_a_date_alone_is_its_midnight(self):
        self.assertEqual(effort_report.local_time("2026-12-03"), at("2026-12-03 00:00"))

    def test_another_text_names_what_was_expected(self):
        with self.assertRaisesRegex(ValueError, "expected YYYY-MM-DD"):
            effort_report.local_time("tonight")


class Window(unittest.TestCase):
    def test_no_bound_keeps_every_request(self):
        rows = [request("2026-11-20 03:00"), request("2026-12-03 18:00")]
        self.assertEqual(effort_report.in_window(rows, None, None), rows)

    def test_since_drops_the_requests_before_it(self):
        old, new = request("2026-12-02 18:00"), request("2026-12-03 18:00")
        self.assertEqual(effort_report.in_window([old, new], at("2026-12-03 17:00"), None), [new])

    def test_since_keeps_a_request_at_the_bound(self):
        new = request("2026-12-03 17:00")
        self.assertEqual(effort_report.in_window([new], at("2026-12-03 17:00"), None), [new])

    def test_until_drops_the_requests_from_it_on(self):
        night, morning = request("2026-12-03 18:00"), request("2026-12-04 09:00")
        self.assertEqual(effort_report.in_window([night, morning], None, at("2026-12-04 09:00")), [night])

    def test_a_bound_drops_a_request_with_no_time(self):
        self.assertEqual(effort_report.in_window([{"event": "request"}], at("2026-12-03 17:00"), None), [])


if __name__ == "__main__":
    unittest.main()
