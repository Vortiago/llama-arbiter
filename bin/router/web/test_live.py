"""The live stream the dashboard reads: the status in parts, each sent when it
changes."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

import router
from router.web.live import parts_of


def status(**over):
    """A small status of two models, with the fields the parts divide."""
    disk = lambda free: {"copies": {"count": 1, "bytes": 5, "budget": 9},
                         "files": [{"name": "a.park"}],
                         "mounts": [{"path": "/slots", "total": 100, "free": free}]}
    free = over.pop("free", 40)
    said = {"backends": [{"name": "gpu", "up": True, "busy": 0, "config": {"n_ctx": 8}}],
            "waiting": 0, "card": {"loaded": "alpha"},
            "recent_requests": [], "recent_files": [], "cache_choices": [],
            "machine": {"gpu": None}, "history": {"step": 10},
            "openings": {"bases": [], "deeps": []}, "disk": disk(free),
            "models": [{"name": "alpha", "up": True, "disk": disk(free),
                        "openings": {"bases": [], "deeps": []}}]}
    said.update(over)
    return said


class Parts(unittest.TestCase):
    def test_free_space_is_not_in_the_caches(self):
        """The disks' free bytes change all the time and the files do not. In
        one part, the free bytes sent the whole file list again."""
        before, after = parts_of(status(free=40)), parts_of(status(free=39))
        self.assertEqual(before["caches"], after["caches"])
        self.assertEqual(after["machine"]["mounts"]["alpha"][0]["free"], 39)

    def test_the_settings_are_apart_from_the_backends(self):
        parts = parts_of(status())
        self.assertEqual(parts["settings"], {"gpu": {"n_ctx": 8}})
        self.assertNotIn("config", parts["now"]["backends"][0])

    def test_now_keeps_the_models_without_their_files(self):
        parts = parts_of(status())
        self.assertEqual(parts["now"]["models"], [{"name": "alpha", "up": True}])
        self.assertEqual(parts["caches"]["models"][0]["disk"]["files"], [{"name": "a.park"}])

    def test_now_alone_names_each_models_colour(self):
        """The dashboard finds the colour of a model in another part by its name."""
        said = status()
        said["models"] = [dict(said["models"][0], colour="red")]
        parts = parts_of(said)
        self.assertEqual(parts["now"]["models"][0]["colour"], "red")
        self.assertNotIn("colour", parts["caches"]["models"][0])

    def test_a_field_no_part_names_is_in_now(self):
        self.assertEqual(parts_of(status(brand_new=1))["now"]["brand_new"], 1)

    def test_the_status_itself_is_left_as_it_was(self):
        said = status()
        parts_of(said)
        self.assertEqual(said, status())

    def test_the_flow_log_is_with_the_turns(self):
        """The log holds the steps of the Turns card's window. In `now` it went
        out again each second that a slot moved."""
        said = status(flow={"live": [{"turn": 2}], "log": [{"turn": 1, "at": 5}]}, turns_keep=60.0)
        parts = parts_of(said)
        self.assertEqual(parts["now"]["flow"], {"live": [{"turn": 2}]})
        self.assertEqual(parts["turns"]["flow_log"], [{"turn": 1, "at": 5}])
        self.assertEqual(parts["turns"]["turns_keep"], 60.0)
        self.assertNotIn("turns_keep", parts["now"])

    def test_the_models_files_are_not_in_now(self):
        parts = parts_of(status())
        self.assertNotIn("disk", parts["now"])
        self.assertNotIn("openings", parts["now"])


class Stream(unittest.TestCase):
    """GET /router/live through the real Handler."""

    def serve(self):
        class Said:
            now = status()

            def status(self):
                return self.now
        server = router.Server(("127.0.0.1", 0), router.Handler, models=Said())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return server.models, f"http://127.0.0.1:{server.server_address[1]}/router/live"

    def event(self, reply):
        name = reply.readline().decode().strip()
        data = reply.readline().decode().strip()
        reply.readline()
        return name.removeprefix("event: "), json.loads(data.removeprefix("data: "))

    def test_sends_the_router_clock_first_on_each_connection(self):
        _, url = self.serve()
        for _ in range(2):
            before = time.time()
            with urllib.request.urlopen(url + "?parts=now", timeout=10) as reply:
                name, clock = self.event(reply)
                self.assertEqual(self.event(reply)[0], "now")
            self.assertEqual((name, list(clock)), ("clock", ["at"]))
            self.assertGreaterEqual(clock["at"], before)
            self.assertLessEqual(clock["at"], time.time())

    def test_sends_only_the_part_that_changed(self):
        models, url = self.serve()
        with urllib.request.urlopen(url, timeout=10) as reply:
            self.assertEqual(self.event(reply)[0], "clock")
            first = {self.event(reply)[0] for _ in range(6)}
            self.assertEqual(first, {"now", "turns", "machine", "history",
                                     "caches", "settings"})
            models.now = status(waiting=3)
            name, part = self.event(reply)
            self.assertEqual((name, part["waiting"]), ("now", 3))

    def test_sends_only_the_parts_asked_for(self):
        models, url = self.serve()
        with urllib.request.urlopen(url + "?parts=caches,now", timeout=10) as reply:
            self.assertEqual(self.event(reply)[0], "clock")
            self.assertEqual({self.event(reply)[0] for _ in range(2)}, {"now", "caches"})
            models.now = status(history={"step": 11}, waiting=1)
            self.assertEqual(self.event(reply)[0], "now")

    def test_the_whole_status_is_still_one_unnamed_event(self):
        _, url = self.serve()
        with urllib.request.urlopen(url.replace("live", "events"), timeout=10) as reply:
            line = reply.readline().decode()
        self.assertEqual(json.loads(line.removeprefix("data: ")), status())

    def test_refuses_a_part_it_does_not_have(self):
        _, url = self.serve()
        with self.assertRaises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(url + "?parts=now,nope", timeout=10)
        self.assertEqual(refused.exception.code, 400)
        refused.exception.close()


if __name__ == "__main__":
    unittest.main()
