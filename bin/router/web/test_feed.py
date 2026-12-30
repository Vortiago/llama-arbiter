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
    return {"name": name, "url": f"http://{name}", "pref": 0, "prefill": True,
            "generate": True, "node": 0, "model": model}


class Sample(unittest.TestCase):
    def sent(self):
        """The parts of a router with the sample's models, backends and card."""
        root = Path(tempfile.mkdtemp(prefix="router-feed-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        models = router.build_models([row("gpu_a", "a"), row("gpu_b", "b")], {}, "a",
                                     tuning=router.Tuning(), run=root, watch=False)
        models.card = Card(list(models.pools), "a", lambda old, new: None)
        return parts_of(models.status())

    def test_the_sample_has_the_shape_the_router_sends(self):
        sample = json.loads(SAMPLE.read_text())
        self.assertEqual(differences(self.sent(), sample), [])

    def test_the_sample_names_starts_and_moves_in_the_routers_words(self):
        turns = json.loads(SAMPLE.read_text())["turns"]
        self.assertLessEqual({r["started"] for r in turns["recent_requests"]}, set(kinds.STARTS))
        self.assertLessEqual({f["did"] for f in turns["recent_files"]}, set(kinds.MOVES))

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
