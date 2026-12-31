"""Tests for model selection: which model a backend serves, which model a
request goes to, and the wall between the models' pools and stores.

The table checks need no server. The cases that run turns drive real Pools
against stub backends on real sockets, as test_end_to_end.py does.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import threading
import urllib.error
import urllib.request

import router
from router.card import Card
import test_end_to_end
from test_end_to_end import EndToEnd, wait_for


def row(name, model=None):
    """One row of a backend table, serving `model` when it names one."""
    said = {"name": name, "url": f"http://{name}"}
    if model is not None:
        said["model"] = model
    return said


class TableCase(unittest.TestCase):

    def read(self, table, **env):
        """Read this table the way the router does. Returns (rows, settings,
        whence), or the message the router stops with."""
        room = Path(tempfile.mkdtemp(prefix="router-table-"))
        self.addCleanup(shutil.rmtree, room, ignore_errors=True)
        path = room / "backends.json"
        path.write_text(json.dumps(table))
        try:
            return router.read_table({"ROUTER_BACKENDS": str(path), **env})
        except SystemExit as stop:
            return str(stop)


class ABackendBelongsToAModel(TableCase):
    """Each row may name the model it serves. One model needs no name."""

    def test_a_table_that_names_no_model_is_one_model(self):
        rows, settings, _ = self.read([row("solo")])
        self.assertEqual(router.models_in(rows, {}), ([None], None))

    def test_one_named_model_is_the_default(self):
        rows, _, _ = self.read([row("a0", "alpha"), row("a1", "alpha")])
        self.assertEqual(router.models_in(rows, {}), (["alpha"], "alpha"))

    def test_two_models_need_a_default(self):
        said = self.read([row("a0", "alpha"), row("b0", "beta")])
        self.assertIn("DEFAULT_MODEL", said)

    def test_the_default_is_listed_first(self):
        table = [row("a0", "alpha"), row("b0", "beta")]
        rows, _, _ = self.read(table, DEFAULT_MODEL="beta")
        self.assertEqual(router.models_in(rows, {"DEFAULT_MODEL": "beta"}),
                         (["beta", "alpha"], "beta"))

    def test_a_default_no_backend_serves_is_refused(self):
        said = self.read([row("a0", "alpha"), row("b0", "beta")],
                         DEFAULT_MODEL="gamma")
        self.assertIn("gamma", said)

    def test_a_default_beside_a_table_that_names_no_model_is_refused(self):
        """The launch scripts would put the backend's files in a folder the
        router never reads."""
        said = self.read([row("solo")], DEFAULT_MODEL="alpha")
        self.assertIn("no backend", said)

    def test_named_and_unnamed_rows_are_refused(self):
        said = self.read([row("a0", "alpha"), row("solo")])
        self.assertIn("on every backend", said)

    def test_a_model_name_that_is_no_folder_name_is_refused(self):
        for name in ("a/b", "..", "a..b", "with space", ".hidden", ""):
            with self.subTest(name=name):
                said = self.read([row("a0", name)])
                self.assertIsInstance(said, str)
                self.assertIn("folder", said)

    def test_a_model_name_the_store_uses_for_a_file_is_refused(self):
        """The folder of a model sits beside the default model's files."""
        for name in ("default-model", "conversations.json", "openings.json",
                     "base-x.park", "conversations.json.new"):
            with self.subTest(name=name):
                said = self.read([row("a0", "alpha"), row("b0", name)],
                                 DEFAULT_MODEL="alpha")
                self.assertIsInstance(said, str)
                self.assertIn(repr(name), said)

    def test_the_name_that_asks_for_any_model_is_refused(self):
        """A request for current runs on the model on the card. A model of
        that name would take those requests."""
        for name in ("current", "Current"):
            with self.subTest(name=name):
                said = self.read([row("a0", "alpha"), row("b0", name)],
                                 DEFAULT_MODEL="alpha")
                self.assertIsInstance(said, str)
                self.assertIn(repr(name), said)
                self.assertIn("any model", said)

    def test_two_model_names_that_differ_only_by_case_are_refused(self):
        """On a disk that ignores case the two folders are one."""
        said = self.read([row("a0", "alpha"), row("b0", "Beta"),
                          row("b1", "beta")], DEFAULT_MODEL="alpha")
        self.assertIsInstance(said, str)
        self.assertIn("Beta", said)
        self.assertIn("case", said)

    def test_two_backends_of_one_name_are_refused(self):
        said = self.read([row("a0", "alpha"), row("a0", "beta")],
                         DEFAULT_MODEL="alpha")
        self.assertIn("twice", said)

    def test_a_bad_row_names_its_model(self):
        """The table checks run on each model's rows."""
        bad = {"name": "b0", "model": "beta"}
        said = self.read([row("a0", "alpha"), bad], DEFAULT_MODEL="alpha")
        self.assertIn("for model beta", said)
        self.assertIn("has no url", said)


class EachModelHasItsOwnSettings(TableCase):
    """The object form of the table carries settings for each model."""

    def table(self, models):
        return {"models": models,
                "backends": [row("a0", "alpha"), row("b0", "beta")]}

    def test_the_list_form_has_no_settings(self):
        _, settings, _ = self.read([row("solo")])
        self.assertEqual(settings, {})

    def test_the_object_form_loads_with_its_settings(self):
        rows, settings, _ = self.read(
            self.table({"beta": {"effort_map": "medium=high"}}),
            DEFAULT_MODEL="alpha")
        self.assertEqual([be["name"] for be in rows], ["a0", "b0"])
        self.assertEqual(settings, {"beta": {"effort_map": "medium=high"}})

    def test_settings_for_a_model_nobody_serves_are_refused(self):
        said = self.read(self.table({"gamma": {}}), DEFAULT_MODEL="alpha")
        self.assertIn("gamma", said)

    def test_a_model_setting_overrides_the_global_one(self):
        tuning = router.Tuning(effort_map=(("low", "high"),))
        mine = router.model_tuning(tuning, {"effort_map": "medium=high",
                                            "park_budget_gb": 2},
                                   "beta")
        self.assertEqual(mine.effort_map, (("medium", "high"),))
        self.assertEqual(mine.park_budget, 2 * 1024 ** 3)
        self.assertEqual(mine.block_budget, tuning.block_budget)

    def test_a_model_sets_the_days_a_copy_lives(self):
        week = router.Tuning.from_env({})
        self.assertEqual(week.park_max_age, 7 * 86400)
        self.assertEqual(router.Tuning().park_max_age, 7 * 86400)
        mine = router.model_tuning(week, {"park_max_age_days": 0.5}, "beta")
        self.assertEqual(mine.park_max_age, 43200)
        off = router.model_tuning(week, {"park_max_age_days": 0}, "beta")
        self.assertEqual(off.park_max_age, 0)

    def test_a_model_sets_the_new_tokens_a_copy_is_written_again_for(self):
        always = router.Tuning.from_env({})
        self.assertEqual(always.park_min_new_tokens, 0)
        self.assertEqual(router.Tuning().park_min_new_tokens, 0)
        mine = router.model_tuning(always, {"park_min_new_tokens": 2048},
                                   "beta")
        self.assertEqual(mine.park_min_new_tokens, 2048)

    def test_the_table_settings_have_no_twin_in_the_environment(self):
        """The table is the one place these are set."""
        said = router.Tuning.from_env({
            "EFFORT_MAP": "medium=high", "PARK_MIN_TOKENS": "1",
            "PARK_MIN_NEW_TOKENS": "4096", "PARK_MAX_AGE_DAYS": "0.5"})
        self.assertEqual(said, router.Tuning.from_env({}))

    def test_no_setting_keeps_the_global_one(self):
        tuning = router.Tuning(effort_map=(("low", "high"),))
        self.assertEqual(router.model_tuning(tuning, {}, "beta"), tuning)

    def test_an_empty_effort_map_turns_the_global_one_off(self):
        tuning = router.Tuning(effort_map=(("low", "high"),))
        mine = router.model_tuning(tuning, {"effort_map": ""}, "beta")
        self.assertEqual(mine.effort_map, ())

    def test_a_setting_the_router_does_not_know_is_refused(self):
        with self.assertRaises(SystemExit) as said:
            router.model_tuning(router.Tuning(), {"ctx": 4096}, "beta")
        self.assertIn("ctx", str(said.exception))
        self.assertIn("beta", str(said.exception))

    def test_a_model_may_set_its_colour_on_the_dashboard(self):
        mine = router.model_tuning(router.Tuning(), {"colour": "yellow"}, "beta")
        self.assertEqual(mine.colour, "yellow")
        self.assertIsNone(router.Tuning().colour)

    def test_a_colour_the_dashboard_has_not_is_refused(self):
        """A misspelt colour would leave the model in another one with no
        word said."""
        for value in ("grey", "Yellow", 3):
            with self.subTest(value=value), self.assertRaises(SystemExit) as said:
                router.model_tuning(router.Tuning(), {"colour": value}, "beta")
            for word in ("beta", str(value), ", ".join(router.COLOURS)):
                self.assertIn(word, str(said.exception))

    def test_the_colours_are_the_dashboards_in_its_order(self):
        """bin/web/lib/model-mark.js gives them out in this order."""
        self.assertEqual(router.COLOURS, ("blue", "orange", "aqua", "yellow",
                                          "magenta", "green", "violet", "red"))

    def test_two_models_of_one_colour_are_refused(self):
        with self.assertRaises(SystemExit) as said:
            router.build_models([row("a0", "alpha"), row("b0", "beta")],
                                {"alpha": {"colour": "red"},
                                 "beta": {"colour": "red"}},
                                "alpha", tuning=router.Tuning(),
                                run=Room.make(self), watch=False)
        for word in ("alpha", "beta", "red"):
            self.assertIn(word, str(said.exception))

    def test_a_model_sets_no_floor_for_its_copies(self):
        """The save says when it saved nothing. A file size does not."""
        with self.assertRaises(SystemExit):
            router.model_tuning(router.Tuning(), {"park_floor_mib": 96}, "beta")


class Room:
    """A store under the temporary directory, removed when the case ends."""

    @staticmethod
    def make(case):
        root = Path(tempfile.mkdtemp(prefix="router-models-"))
        case.addCleanup(shutil.rmtree, root, ignore_errors=True)
        return root


class ReportingLink:
    """A link to backends that each report the model `aliases` names."""

    def __init__(self, aliases):
        self.aliases = aliases

    def props(self, be, timeout=None):
        return {"total_slots": 1, "model_alias": self.aliases[be["name"]],
                "default_generation_settings": {"n_ctx": 4096}}

    def metrics(self, be, timeout=None):
        return ""

    def slots(self, be, timeout=None):
        return []


class ABackendOfAnotherModelIsOutOfService(unittest.TestCase):
    """The name a backend reports is the check on the table. A backend that
    serves another model would be offered this model's copies."""

    def pool(self, alias, model):
        made = router.Pool([row("b0", model)],
                           store=router.Store(Room.make(self)),
                           link=ReportingLink({"b0": alias}), watch=False,
                           model=model)
        made.watch.poll(made.backends[0])
        return made, made.backends[0]

    def test_the_model_the_table_names_comes_up(self):
        _, be = self.pool("alpha", "alpha")
        self.assertTrue(be["up"])

    def test_another_model_stays_down_with_the_reason(self):
        pool, be = self.pool("beta", "alpha")
        self.assertFalse(be["up"])
        self.assertIn("serves beta, not alpha", be["down_reason"])
        row_said = next(r for r in pool.status()["backends"]
                        if r["name"] == "b0")
        self.assertIn("serves beta", row_said["down_reason"])

    def test_a_backend_that_was_up_goes_down_at_once(self):
        pool, be = self.pool("alpha", "alpha")
        pool.link.aliases["b0"] = "beta"
        pool.watch.poll(be)
        self.assertFalse(be["up"])

    def test_one_unnamed_model_takes_whatever_the_backend_reports(self):
        _, be = self.pool("anything", None)
        self.assertTrue(be["up"])


class TheStoreIsSplitByModel(unittest.TestCase):
    """The default model keeps the run's own directories. Every other model
    has a folder of its own name under each, which is its backends'
    --slot-save-path: llama-server refuses a folder in a slot file name, so
    no backend can open another model's file."""

    def test_the_default_keeps_the_directories(self):
        root = Room.make(self)
        store = router.store_for("alpha", "alpha", root, root / "fast")
        self.assertEqual((store.slots, store.blocks),
                         (root / "slots", root / "fast"))

    def test_another_model_has_a_folder_of_its_name(self):
        root = Room.make(self)
        store = router.store_for("beta", "alpha", root, root / "fast")
        self.assertEqual((store.slots, store.blocks),
                         (root / "slots" / "beta", root / "fast" / "beta"))

    def test_one_unnamed_model_keeps_the_directories(self):
        root = Room.make(self)
        store = router.store_for(None, None, root)
        self.assertEqual(store.slots, root / "slots")

    def test_a_drop_in_one_model_leaves_the_other_alone(self):
        root = Room.make(self)
        alpha = router.store_for("alpha", "alpha", root)
        beta = router.store_for("beta", "alpha", root)
        for store in (alpha, beta):
            store.slots.mkdir(parents=True, exist_ok=True)
            (store.slots / "c1.park").write_bytes(b"x")
        beta.drop("c1.park")
        self.assertTrue((alpha.slots / "c1.park").exists())
        self.assertFalse((beta.slots / "c1.park").exists())

    def test_the_default_adopts_its_old_files_and_not_the_folders(self):
        """A start that adopts the root deletes what nobody vouches for. The
        folder of another model is not among them."""
        root = Room.make(self)
        alpha = router.store_for("alpha", "alpha", root)
        beta = router.store_for("beta", "alpha", root)
        beta.slots.mkdir(parents=True)
        (beta.slots / "kept.park").write_bytes(b"x")
        (alpha.slots / "stray.park").write_bytes(b"x")
        pool = router.Pool([row("a0", "alpha")], store=alpha, watch=False,
                           model="alpha")
        pool.adopt()
        self.assertTrue((beta.slots / "kept.park").exists())
        self.assertFalse((alpha.slots / "stray.park").exists())


class TheDefaultModelOwnsTheOldFiles(unittest.TestCase):
    """Files a router that named no model left are the default model's. A
    mark says which model that is, so a later change of the default stops
    the router rather than offering them to another model."""

    def test_the_first_start_writes_the_mark_and_deletes_nothing(self):
        root = Room.make(self)
        store = router.store_for("alpha", "alpha", root)
        store.slots.mkdir(parents=True)
        (store.slots / "old.park").write_bytes(b"x")
        store.claim("alpha")
        self.assertEqual((store.slots / "default-model").read_text().strip(),
                         "alpha")
        self.assertTrue((store.slots / "old.park").exists())

    def test_the_same_default_starts_again(self):
        root = Room.make(self)
        store = router.store_for("alpha", "alpha", root)
        store.claim("alpha")
        store.claim("alpha")

    def test_another_default_stops_the_router_with_both_cures(self):
        root = Room.make(self)
        router.store_for("alpha", "alpha", root).claim("alpha")
        with self.assertRaises(SystemExit) as said:
            router.store_for("beta", "beta", root).claim("beta")
        message = str(said.exception)
        self.assertIn("belong to model alpha", message)
        self.assertIn("DEFAULT_MODEL is beta", message)
        self.assertIn("move", message)

    def test_one_unnamed_model_writes_no_mark(self):
        root = Room.make(self)
        router.build_models([row("solo")], {}, None, tuning=router.Tuning(),
                            run=root, watch=False)
        self.assertFalse((root / "slots" / "default-model").exists())


class TwoModelsOverOldCopies(unittest.TestCase):
    """Copies a router that named no model left carry no model. They are
    the default model's, with one model named or with two: the first start
    that names models marks them, and deletes nothing."""

    TABLE = [row("a0", "alpha"), row("b0", "beta")]

    def start(self, root, default="alpha"):
        return router.build_models(self.TABLE, {}, default,
                                   tuning=router.Tuning(), run=root,
                                   watch=False)

    def old_copy(self, root):
        (root / "slots").mkdir(parents=True)
        (root / "slots" / "old.park").write_bytes(b"x")

    def test_the_first_start_marks_the_old_copies_as_the_defaults(self):
        root = Room.make(self)
        self.old_copy(root)
        self.assertEqual(self.start(root, default="beta").default, "beta")
        self.assertEqual(
            (root / "slots" / "default-model").read_text().strip(), "beta")
        self.assertTrue((root / "slots" / "old.park").exists())

    def test_a_mark_the_operator_wrote_lets_it_start(self):
        root = Room.make(self)
        self.old_copy(root)
        (root / "slots" / "default-model").write_text("alpha\n")
        self.assertEqual(self.start(root).default, "alpha")
        self.assertTrue((root / "slots" / "old.park").exists())

    def test_no_old_copies_needs_no_word(self):
        root = Room.make(self)
        self.start(root)
        self.assertEqual(
            (root / "slots" / "default-model").read_text().strip(), "alpha")

    def test_one_named_model_marks_the_old_copies_as_its_own(self):
        root = Room.make(self)
        self.old_copy(root)
        router.build_models([row("a0", "alpha")], {}, "alpha",
                            tuning=router.Tuning(), run=root, watch=False)
        self.assertEqual(
            (root / "slots" / "default-model").read_text().strip(), "alpha")


class SelectingAModel(unittest.TestCase):
    """The request's `model` field picks the pool. A name no pool serves goes
    to the model on the card, else to the default, because clients send
    names of their own."""

    def models(self):
        root = Room.make(self)
        return router.build_models([row("a0", "alpha"), row("b0", "beta")],
                                   {"beta": {"effort_map": "medium=high"}},
                                   "alpha", tuning=router.Tuning(), run=root,
                                   watch=False)

    def test_a_served_name_selects_its_model(self):
        models = self.models()
        ask = router.Ask("/tokenize", b'{"model": "beta"}')
        self.assertEqual(models.select_for(ask).model, "beta")

    def test_any_other_name_selects_the_default(self):
        models = self.models()
        for body in (b'{"model": "a-client-name"}', b"{}", b"not json",
                     b'{"model": 7}', b'["beta"]'):
            with self.subTest(body=body):
                self.assertEqual(models.select_for(
                    router.Ask("/tokenize", body)).model, "alpha")

    def test_any_other_name_selects_the_model_on_the_card(self):
        models = self.models()
        models.card = Card(models.names, "beta", lambda old, new: None)
        for body in (b'{"model": "a-client-name"}', b"{}", b"not json"):
            with self.subTest(body=body):
                self.assertEqual(models.select_for(
                    router.Ask("/tokenize", body)).model, "beta")
        self.assertEqual(models.select_for(
            router.Ask("/tokenize", b'{"model": "alpha"}')).model, "alpha")

    def test_a_typed_question_selects_by_its_plan(self):
        models = self.models()
        ask = router.Ask(router.SYSTEMONE, b"{}", plan={"model": "beta"})
        self.assertEqual(models.select_for(ask).model, "beta")

    def test_each_model_has_its_own_tuning(self):
        models = self.models()
        self.assertEqual(models.pools["beta"].tuning.effort_map,
                         (("medium", "high"),))

    def test_each_model_in_the_status_names_its_colour(self):
        """The dashboard picks a colour for a model that sets none."""
        root = Room.make(self)
        models = router.build_models([row("a0", "alpha"), row("b0", "beta")],
                                     {"beta": {"colour": "violet"}},
                                     "alpha", tuning=router.Tuning(), run=root,
                                     watch=False)
        self.assertEqual([(m["name"], m["colour"]) for m in models.status()["models"]],
                         [("alpha", None), ("beta", "violet")])
        self.assertEqual(models.colours, {"alpha": None, "beta": "violet"})
        self.assertEqual(models.pools["alpha"].tuning.effort_map, ())

    def test_a_backend_name_finds_its_model(self):
        models = self.models()
        self.assertEqual(models.holding("b0").model, "beta")
        self.assertIsNone(models.holding("nobody"))

    def test_the_request_event_names_both_models_when_they_differ(self):
        self.assertEqual(router.model_fields("alpha", "a-client-name"),
                         {"model": "alpha", "asked_model": "a-client-name"})
        self.assertEqual(router.model_fields("beta", "beta"),
                         {"model": "beta", "asked_model": None})

    def test_one_unnamed_model_adds_no_field(self):
        self.assertEqual(router.model_fields(None, "anything"), {})

    def test_the_budgets_line_names_each_model_and_the_sum(self):
        said = self.models().budgets()
        self.assertIn("alpha: copies 256 GiB", said)
        self.assertIn("all: copies 512 GiB, openings 128 GiB", said)

    def test_the_merged_recent_lists_are_newest_first(self):
        """Each pool keeps its own newest first. Merged by model, a busy
        default model's old rows came before the other model's new ones."""
        models = self.models()
        for model, ats in (("alpha", (3, 1)), ("beta", (4, 2))):
            pool = models.pools[model]
            for at in reversed(ats):
                pool.dashboard.requests.appendleft({"conv": model, "at": at})
                pool.dashboard.files.appendleft({"did": "parked", "at": at})
        status = models.status()
        for key in ("recent_requests", "recent_files"):
            self.assertEqual([row["at"] for row in status[key]], [4, 3, 2, 1],
                             key)


class OneModelInTheStatus(unittest.TestCase):
    """One model has a `models` list too, so a reader has one shape to read."""

    def build(self, table, default):
        return router.build_models(table, {}, default, tuning=router.Tuning(),
                                   run=Room.make(self), watch=False)

    def entry(self, models):
        return [{k: m[k] for k in ("name", "default", "backends", "up")}
                for m in models.status()["models"]]

    def test_one_named_model_is_listed(self):
        models = self.build([row("a0", "alpha")], "alpha")
        self.assertEqual(self.entry(models), [{"name": "alpha", "default": True,
                                               "backends": ["a0"], "up": False}])

    def test_one_unnamed_model_is_listed_by_the_name_model(self):
        models = self.build([row("solo")], None)
        self.assertEqual(self.entry(models), [{"name": "model", "default": True,
                                               "backends": ["solo"], "up": False}])
        self.assertEqual(models.names, ["model"])

    def test_one_unnamed_model_is_keyed_by_that_name(self):
        """Its pool still serves backends that name no model."""
        models = self.build([row("solo")], None)
        self.assertEqual((list(models.pools), models.default), (["model"], "model"))
        self.assertIsNone(models.default_pool.model)
        self.assertFalse(models.named)

    def test_each_row_of_one_model_names_it_as_the_list_does(self):
        for table, default, name in (([row("solo")], None, "model"),
                                     ([row("a0", "alpha")], "alpha", "alpha")):
            with self.subTest(name=name):
                status = self.build(table, default).status()
                self.assertEqual([be["model"] for be in status["backends"]], [name])
                self.assertEqual(status["models"][0]["name"], name)

    def test_the_entry_carries_the_files(self):
        status = self.build([row("solo")], None).status()
        self.assertEqual(status["models"][0]["disk"], status["disk"])
        self.assertEqual(status["models"][0]["openings"], status["openings"])


class Recorder:
    """An event log that keeps what it is given, for a test to read."""

    def __init__(self):
        self.rows = []

    def write(self, event, **fields):
        """Keep the row as EventLog writes it: a None field is left out."""
        kept = {name: value for name, value in fields.items()
                if value is not None}
        self.rows.append(dict(kept, event=event))

    def flush(self):
        pass


class Watched:
    """A pool's own link, which notes each reply and slots call it makes."""

    def __init__(self, pool):
        self.link, self.reached = pool.link, []
        pool.link = self

    def __getattr__(self, name):
        call = getattr(self.link, name)
        if name not in ("open", "slots"):
            return call

        def noted(be, *rest, **kw):
            self.reached.append((name, be["name"]))
            return call(be, *rest, **kw)
        return noted


class TwoModelsBehindOnePort(EndToEnd):
    """Two models, each on its own stub backend, through the real Handler.
    A turn goes to the model it names, and nothing it leaves reaches the
    other model."""

    # Two maps that give one asked level two different levels.
    SETTINGS = {"alpha": {"effort_map": "medium=high"},
                "beta": {"effort_map": "medium=low"}}

    def setUp(self):
        super().setUp()
        self.events = Recorder()
        tuning = test_end_to_end.SANDBOX.tuning
        self.alpha_store = router.store_for("alpha", "alpha", self.root)
        self.beta_store = router.store_for("beta", "alpha", self.root)
        table = [dict(self.stub("a0", model="alpha",
                                store=self.alpha_store), model="alpha"),
                 dict(self.stub("b0", model="beta",
                                store=self.beta_store), model="beta")]
        self.models = router.build_models(table, self.SETTINGS, "alpha",
                                          tuning=tuning, run=self.root,
                                          events=self.events)
        self.pools.extend(self.models.pools.values())
        self.assertTrue(wait_for(lambda: all(
            be["up"] for be in self.models.backends())))
        self.url = self.serve_models()

    def serve_models(self):
        server = router.Server(("127.0.0.1", 0), router.Handler,
                               models=self.models)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}"

    def ask(self, model, conv="c1", text="hello", **extra):
        body = json.dumps({"model": model, "prompt_cache_key": conv, **extra,
                           "messages": [{"role": "user", "content": text}]})
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", data=body.encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as reply:
            return json.load(reply)

    def requests(self):
        """The request events, once the turn has written its one. The event
        goes out after the reply, so the client can be answered first."""
        wait_for(lambda: any(row["event"] == "request"
                             for row in self.events.rows))
        return [row for row in self.events.rows if row["event"] == "request"]

    def test_a_turn_goes_to_the_model_it_names(self):
        self.ask("beta")
        self.assertEqual((len(self.a0.answers), len(self.b0.answers)), (0, 1))

    def test_any_other_name_goes_to_the_default(self):
        self.ask("a-client-name")
        self.assertEqual((len(self.a0.answers), len(self.b0.answers)), (1, 0))
        said = self.requests()[-1]
        self.assertEqual((said["model"], said["asked_model"]),
                         ("alpha", "a-client-name"))

    def test_the_request_event_names_the_model_that_served(self):
        self.ask("beta")
        said = self.requests()[-1]
        self.assertEqual(said["model"], "beta")
        self.assertNotIn("asked_model", said)

    def test_one_conversation_under_two_models_keeps_two_copies(self):
        """One session id can name two models. Each model's pool keeps it on
        its own, and each copy lands in its own model's folder."""
        self.ask("alpha", conv="shared")
        self.ask("beta", conv="shared")
        wait_for(lambda: all(not pool.waiting.turns
                             for pool in self.models.pools.values()))
        self.models.park_all(budget=10)
        self.assertTrue(self.models.wait_for_saves(10))
        self.assertTrue((self.alpha_store.slots / "shared.park").exists())
        self.assertTrue((self.beta_store.slots / "shared.park").exists())
        self.assertEqual(self.a0.restores + self.b0.restores, [])

    def test_a_refused_copy_is_deleted_in_its_own_models_folder_only(self):
        """One conversation has a copy under each model. The beta backend
        refuses its copy, and the router deletes that copy alone."""
        self.ask("alpha", conv="shared")
        self.ask("beta", conv="shared")
        wait_for(lambda: all(not pool.waiting.turns
                             for pool in self.models.pools.values()))
        self.models.park_all(budget=10)
        self.assertTrue(self.models.wait_for_saves(10))
        beta = self.models.pools["beta"]
        with beta.cv:
            beta.slots.forget_slots("b0")       # as after a restart of b0
        self.b0.fail_restore = True
        self.ask("beta", conv="shared")
        self.assertFalse((self.beta_store.slots / "shared.park").exists())
        self.assertTrue((self.alpha_store.slots / "shared.park").exists())
        self.assertEqual(self.models.pools["alpha"].conversations["shared"].copy.name,
                         "shared.park")

    def test_each_model_maps_the_effort_with_its_own_map(self):
        for model in ("alpha", "beta"):
            self.ask(model, conv=model, reasoning_effort="medium")
        levels = {name: {json.loads(r["body"])["chat_template_kwargs"]
                         ["reasoning_effort"]
                         for r in stub.requests
                         if r["path"] == "/v1/chat/completions"}
                  for name, stub in (("alpha", self.a0), ("beta", self.b0))}
        self.assertEqual(levels, {"alpha": {"high"}, "beta": {"low"}})
        self.assertEqual({row["model"]: row["asked_effort"]
                          for row in self.requests_of(2)},
                         {"alpha": "medium", "beta": "medium"})

    def requests_of(self, count):
        """The request events, once `count` turns have written theirs."""
        wait_for(lambda: len([row for row in self.events.rows
                              if row["event"] == "request"]) >= count)
        return [row for row in self.events.rows if row["event"] == "request"]

    def test_a_model_with_no_backend_up_gets_no_other_model(self):
        """A fault stays visible: a request for a served model whose backends
        are down is answered as today, never moved to another model."""
        self.b0.stop()
        self.assertTrue(wait_for(lambda: not self.backend(
            self.models.pools["beta"], "b0")["up"]))
        with self.assertRaises(urllib.error.HTTPError) as said:
            self.ask("beta")
        self.assertEqual(said.exception.code, 503)
        self.assertEqual(self.a0.answers, [])

    def test_the_model_list_names_every_model(self):
        with urllib.request.urlopen(self.url + "/v1/models", timeout=10) as reply:
            listed = json.load(reply)
        self.assertEqual([entry["id"] for entry in listed["data"]],
                         ["alpha", "beta"])

    def test_a_model_that_is_down_is_still_listed(self):
        self.b0.stop()
        self.assertTrue(wait_for(lambda: not self.backend(
            self.models.pools["beta"], "b0")["up"]))
        with urllib.request.urlopen(self.url + "/v1/models", timeout=10) as reply:
            listed = json.load(reply)
        self.assertEqual(listed["data"][1],
                         {"id": "beta", "object": "model", "created": 0,
                          "owned_by": "llama-arbiter"})

    def test_the_status_shows_each_backend_under_its_model(self):
        with urllib.request.urlopen(self.url + "/router/json", timeout=10) as reply:
            status = json.load(reply)
        self.assertEqual({row["name"]: row["model"] for row in status["backends"]},
                         {"a0": "alpha", "b0": "beta"})
        self.assertEqual([(m["name"], m["default"], m["backends"])
                          for m in status["models"]],
                         [("alpha", True, ["a0"]), ("beta", False, ["b0"])])

    def test_a_tokenizer_path_goes_to_the_model_its_body_names(self):
        """Two models have two tokenizers, so a count asked of the wrong one
        is wrong."""
        request = urllib.request.Request(
            self.url + "/tokenize", method="POST",
            data=json.dumps({"model": "beta", "content": "hello"}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=10).close()
        except urllib.error.HTTPError as answered:
            answered.close()              # the stub serves no tokenizer
        self.assertIn("/tokenize", [r["path"] for r in self.b0.requests])
        self.assertNotIn("/tokenize", [r["path"] for r in self.a0.requests])

    def watched_links(self):
        """The link of each model. The polls stand still, because they read
        the slots through it too."""
        for pool in self.models.pools.values():
            pool.watch.polling.acquire()
            self.addCleanup(pool.watch.polling.release)
        return {model: Watched(pool) for model, pool in self.models.pools.items()}

    def test_a_turn_on_another_model_goes_through_its_own_link(self):
        links = self.watched_links()
        self.ask("beta")
        self.assertEqual((links["alpha"].reached, links["beta"].reached),
                         ([], [("open", "b0")]))

    def test_a_tokenizer_path_goes_through_its_own_models_link(self):
        links = self.watched_links()
        request = urllib.request.Request(
            self.url + "/tokenize", method="POST",
            data=json.dumps({"model": "beta", "content": "hello"}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(request, timeout=10).close()
        except urllib.error.HTTPError as answered:
            answered.close()
        self.assertEqual((links["alpha"].reached, links["beta"].reached),
                         ([], [("open", "b0")]))

    def test_the_slots_of_each_model_come_through_its_own_link(self):
        links = self.watched_links()
        with urllib.request.urlopen(self.url + "/slots", timeout=10) as reply:
            reply.read()
        self.assertEqual((links["alpha"].reached, links["beta"].reached),
                         ([("slots", "a0")], [("slots", "b0")]))

    def test_a_drain_finds_the_backend_in_its_model(self):
        request = urllib.request.Request(self.url + "/router/drain/b0",
                                         data=b"", method="POST")
        with urllib.request.urlopen(request, timeout=10) as reply:
            self.assertEqual(reply.status, 200)
        self.assertTrue(self.backend(self.models.pools["beta"], "b0")["draining"])


if __name__ == "__main__":
    unittest.main()
