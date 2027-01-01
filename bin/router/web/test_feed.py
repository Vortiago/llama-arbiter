"""The feed sample that the dashboard's tests read (bin/web/testing/feed.json)
has the shape that parts_of sends. A field one side adds, drops or renames
fails here or in the dashboard's tests."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import router
from router import kinds
from router.card import Card
from router.web.live import parts_of

SAMPLE = Path(__file__).resolve().parents[2] / "web" / "testing" / "feed.json"


def differences(sent, sample, path="feed"):
    """Where `sent` and `sample` differ in shape. Two objects that both have
    fields must have the same fields. Two lists that both have rows compare
    their first rows. An empty side, a null and a plain value say nothing
    about the shape."""
    if isinstance(sent, dict) and isinstance(sample, dict):
        if not sent or not sample:
            return []
        found = [f"{path}.{k}: only in the sample" for k in sample.keys() - sent.keys()]
        found += [f"{path}.{k}: not in the sample" for k in sent.keys() - sample.keys()]
        for k in sent.keys() & sample.keys():
            found += differences(sent[k], sample[k], f"{path}.{k}")
        return sorted(found)
    if isinstance(sent, list) and isinstance(sample, list):
        if not sent or not sample:
            return []
        return differences(sent[0], sample[0], f"{path}[0]")
    if sent is None or sample is None:
        return []
    if isinstance(sent, (dict, list)) or isinstance(sample, (dict, list)):
        return [f"{path}: {type(sent).__name__} sent, {type(sample).__name__} in the sample"]
    return []


def row(name, model):
    return {"name": name, "url": f"http://{name}", "model": model}


class Sample(unittest.TestCase):
    def models(self):
        """A router with the sample's models, backends and card."""
        root = Path(tempfile.mkdtemp(prefix="router-feed-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        models = router.build_models([row("gpu_a", "a"), row("gpu_b", "b")], {}, "a",
                                     tuning=router.Tuning(), run=root, watch=False)
        models.card = Card(list(models.pools), "a", lambda old, new: None)
        return models

    def sent(self):
        return parts_of(self.models().status())

    def sent_with_turns(self, sample):
        """The parts once one turn has ended and the next reads, noted as the
        pool notes them. An offline router has no rows of its own."""
        models = self.models()
        pool = models.pools["a"]
        be = pool.backends[0]
        be["slots_detail"] = [{k: v for k, v in s.items() if k != "turn"}
                              for s in sample["now"]["backends"][0]["slots_detail"]]
        ended, reads = pool.waiting.begin("x/1", 130), pool.waiting.begin("y/2", 130)
        pool.waiting.end(ended)
        pool.waiting.end(reads)
        note = pool.dashboard
        note.note_stage(ended, "queued")
        note.note_stage(ended, "prefill", "gpu_a", 0)
        asked = sample["turns"]["recent_requests"][0]
        own = ("conv", "turn", "backend", "path", "took", "waited", "started", "tokens",
               "read", "reused", "at", "model", "images", "image_tokens")
        note.note_request("x/1", be, asked["path"], asked["took"], asked["waited"],
                          asked["started"], asked["tokens"], turn=ended.number,
                          read_prompt_n=asked["read"], read_cache_n=asked["reused"],
                          **{k: v for k, v in asked.items() if k not in own})
        note.note_stage(ended, "done")
        note.note_file("park", "x/1", be, 0, 5, ended.number)
        note.note_stage(reads, "queued")
        note.note_stage(reads, "prefill", "gpu_a", 1)
        note.note_file("recall", "y/2", be, 1, 5, reads.number)
        note.note_start(reads, "recall")
        return parts_of(models.status())

    def test_the_sample_has_the_shape_the_router_sends(self):
        sample = json.loads(SAMPLE.read_text())
        self.assertEqual(differences(self.sent(), sample), [])

    def test_an_engine_that_says_its_state_has_the_shape_of_the_sample(self):
        sample = json.loads(SAMPLE.read_text())
        models = self.models()
        be = models.pools["b"].backends[0]
        be.update(state="released", engine_settings=sample["settings"]["gpu_b"]["engine"])
        sent = parts_of(models.status())
        self.assertEqual(differences(sent, sample), [])
        self.assertEqual(sent["now"]["models"][1]["effort"], sample["now"]["models"][1]["effort"])

    def test_the_rows_of_a_turn_have_the_shape_of_the_samples(self):
        sample = json.loads(SAMPLE.read_text())
        self.assertEqual(differences(self.sent_with_turns(sample), sample), [])

    def test_each_row_of_a_turn_names_it(self):
        """The dashboard joins a turn's rows by its number."""
        sent = self.sent_with_turns(json.loads(SAMPLE.read_text()))
        now, turns = sent["now"], sent["turns"]
        rows = (now["flow"]["live"] + now["flow"]["log"] + now["backends"][0]["slots_detail"]
                + turns["recent_requests"] + turns["recent_files"])
        self.assertTrue(all("turn" in r for r in rows))
        self.assertEqual(len({r["turn"] for r in rows if r["turn"] is not None}), 2)

    def test_the_sample_has_each_start_and_each_move_of_the_router(self):
        """So the dashboard's tests see every word the router sends."""
        turns = json.loads(SAMPLE.read_text())["turns"]
        self.assertEqual({r["started"] for r in turns["recent_requests"]}, set(kinds.STARTS))
        self.assertEqual({f["did"] for f in turns["recent_files"]}, set(kinds.MOVES))

    def test_a_field_on_one_side_only_is_a_difference(self):
        self.assertEqual(differences({"a": 1, "b": {"c": 1}}, {"a": 2, "b": {"d": 1}}),
                         ["feed.b.c: not in the sample", "feed.b.d: only in the sample"])
        self.assertEqual(differences({"a": [{"b": 1}]}, {"a": [{"c": 1}]}),
                         ["feed.a[0].b: not in the sample", "feed.a[0].c: only in the sample"])
        self.assertEqual(differences({"a": {"b": 1}}, {"a": [1]}),
                         ["feed.a: dict sent, list in the sample"])

    def test_empty_or_null_says_nothing(self):
        self.assertEqual(differences({"a": {}, "b": [], "c": None}, {"a": {"x": 1}, "b": [1], "c": {}}), [])


if __name__ == "__main__":
    unittest.main()
