"""How the effort a client asks for reaches the template."""
import unittest

import router


class TheAnthropicEffortSetsTheTemplate(unittest.TestCase):
    """On /v1/messages the API's output_config.effort sets the template's
    reasoning_effort. Every level goes on as the client asked: the engine
    maps it to a level of its model."""

    PATH = "/v1/messages"
    LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

    def effort(self, fields, effort_map=()):
        sent, effort, _ = router.with_template_effort(fields, router.dialect_of(self.PATH),
                                                      effort_map)
        return fields, sent, effort

    def test_every_level_reaches_the_template_as_asked(self):
        for level in self.LEVELS:
            _, sent, effort = self.effort({"output_config": {"effort": level}})
            self.assertEqual(sent["chat_template_kwargs"],
                             {"reasoning_effort": level}, level)
            self.assertEqual(sent["output_config"], {"effort": level}, level)
            self.assertEqual(effort, level)

    def test_a_map_to_default_sends_no_level(self):
        """For a template whose highest level is its default, with no name."""
        _, sent, effort = self.effort(
            {"output_config": {"effort": "high", "format": "x"}},
            (("high", "default"),))
        self.assertEqual(sent["output_config"], {"format": "x"})
        self.assertNotIn("reasoning_effort", sent.get("chat_template_kwargs") or {})
        self.assertIsNone(effort)

    def test_no_effort_leaves_the_body_as_it_came(self):
        body, sent, effort = self.effort({"messages": []})
        self.assertIs(sent, body)
        self.assertIsNone(effort)

    def test_the_clients_own_template_setting_wins(self):
        body, sent, effort = self.effort(
            {"output_config": {"effort": "low"},
             "chat_template_kwargs": {"reasoning_effort": "medium"}})
        self.assertIs(sent, body)
        self.assertEqual(effort, "medium")


class TheOpenaiEffortAgreesWithTheServer(unittest.TestCase):
    """On the other routes the server reads a top-level reasoning_effort
    and sets the template's from it, over any chat_template_kwargs
    (server-common.cpp). The router keys its cuts on chat_template_kwargs,
    so it writes the level there first, as the server will use it."""

    PATH = "/v1/chat/completions"

    def effort(self, fields):
        sent, effort, _ = router.with_template_effort(fields, router.dialect_of(self.PATH))
        return sent, effort

    def test_low_moves_into_the_template_setting(self):
        fields, effort = self.effort({"reasoning_effort": "low"})
        self.assertNotIn("reasoning_effort", fields)
        self.assertEqual(fields["chat_template_kwargs"],
                         {"reasoning_effort": "low"})
        self.assertEqual(effort, "low")

    def test_every_level_wins_over_the_template_setting(self):
        """The server takes the top-level field. The engine maps each level
        to a level of its model."""
        for level in ("minimal", "medium", "high", "xhigh", "max"):
            fields, effort = self.effort(
                {"reasoning_effort": level,
                 "chat_template_kwargs": {"reasoning_effort": "low"}})
            self.assertNotIn("reasoning_effort", fields)
            self.assertEqual(fields["chat_template_kwargs"],
                             {"reasoning_effort": level}, level)
            self.assertEqual(effort, level)

    def test_a_map_to_default_sends_no_level(self):
        sent, effort, asked = router.with_template_effort(
            {"reasoning_effort": "high",
             "chat_template_kwargs": {"reasoning_effort": "low"}},
            router.dialect_of(self.PATH), (("high", "default"),))
        self.assertNotIn("reasoning_effort", sent)
        self.assertNotIn("reasoning_effort", sent.get("chat_template_kwargs") or {})
        self.assertEqual((effort, asked), (None, "high"))

    def test_none_turns_the_thinking_off(self):
        fields, effort = self.effort({"reasoning_effort": "none"})
        self.assertEqual(fields["chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertEqual(effort, "none")

    def test_the_two_forms_name_the_same_cuts(self):
        system = [{"role": "system", "content": "r" * 3000},
                  {"role": "user", "content": "hi"}]
        top = router.with_template_effort(
            {"messages": system, "reasoning_effort": "medium"},
            router.dialect_of(self.PATH))[0]
        kwarg = {"messages": system, "chat_template_kwargs": {
            "reasoning_effort": "medium"}}
        self.assertEqual(router.prompt_cuts(top)[0],
                         router.prompt_cuts(kwarg)[0])


class AnEffortMapGivesTheTemplateALevelItKnows(unittest.TestCase):
    """effort_map turns a level the client asks for into the level the
    template gets, for a template that refuses the level asked. The map's
    level is written as it stands, and the turn reports what was asked."""

    # Two pairs where the level one gives is the level the other asks for:
    # each level maps once, and no pair chains into the next.
    MAP = (("medium", "high"), ("high", "xhigh"))

    def effort(self, path, fields, effort_map=MAP):
        sent, effort, asked = router.with_template_effort(fields, router.dialect_of(path),
                                                          effort_map)
        return fields, sent, effort, asked

    def test_a_mapped_level_reaches_the_template_once(self):
        _, sent, effort, asked = self.effort(
            "/v1/messages", {"output_config": {"effort": "medium"}})
        self.assertEqual(sent["chat_template_kwargs"],
                         {"reasoning_effort": "high"})
        self.assertEqual(sent["output_config"], {"effort": "high"})
        self.assertEqual((effort, asked), ("high", "medium"))

    def test_the_templates_default_level_is_mapped_too(self):
        """Without a map, high is the template's default and needs no
        setting. A map that names it sets both fields the server reads."""
        _, sent, effort, asked = self.effort(
            "/v1/messages", {"output_config": {"effort": "high"}})
        self.assertEqual(sent["chat_template_kwargs"],
                         {"reasoning_effort": "xhigh"})
        self.assertEqual(sent["output_config"], {"effort": "xhigh"})
        self.assertEqual((effort, asked), ("xhigh", "high"))

    def test_a_mapped_level_replaces_the_level_the_server_reads(self):
        """The server copies output_config.effort over the template's
        level, and answers a level the template refuses with HTTP 400."""
        _, sent, _, _ = self.effort(
            "/v1/messages", {"output_config": {"effort": "medium",
                                               "format": "text"}})
        self.assertEqual(sent["output_config"],
                         {"effort": "high", "format": "text"})

    def test_the_openai_route_maps_each_level_once(self):
        for asked_level, given in (("medium", "high"), ("high", "xhigh")):
            _, sent, effort, asked = self.effort(
                "/v1/chat/completions", {"reasoning_effort": asked_level})
            self.assertNotIn("reasoning_effort", sent)
            self.assertEqual(sent["chat_template_kwargs"],
                             {"reasoning_effort": given})
            self.assertEqual((effort, asked), (given, asked_level))

    def test_a_pair_of_one_level_still_writes_the_level(self):
        _, sent, effort, asked = self.effort(
            "/v1/messages", {"output_config": {"effort": "high"}},
            (("high", "high"),))
        self.assertEqual(sent["chat_template_kwargs"],
                         {"reasoning_effort": "high"})
        self.assertEqual((effort, asked), ("high", None))

    def test_a_level_the_map_does_not_name_is_unchanged(self):
        _, sent, effort, asked = self.effort(
            "/v1/messages", {"output_config": {"effort": "low"}})
        self.assertEqual(sent["chat_template_kwargs"],
                         {"reasoning_effort": "low"})
        self.assertEqual((effort, asked), ("low", None))

    def test_no_effort_stays_no_effort(self):
        for path in ("/v1/messages", "/v1/chat/completions"):
            body, sent, effort, asked = self.effort(path, {"messages": []})
            self.assertIs(sent, body, path)
            self.assertEqual((effort, asked), (None, None), path)


class TheEffortMapSetting(unittest.TestCase):
    """A model's effort_map in the table is read once, at start. A value it
    cannot read stops the router there, so a typo never leaves a template
    refusing every turn."""

    def mapped(self, value):
        return router.model_tuning(router.Tuning(), {"effort_map": value},
                                   "alpha").effort_map

    def test_reads_pairs_comma_separated(self):
        self.assertEqual(self.mapped("medium=high, low=low"),
                         (("medium", "high"), ("low", "low")))

    def test_unset_is_no_map(self):
        self.assertEqual(router.Tuning.from_env({}).effort_map, ())
        self.assertEqual(self.mapped(" "), ())

    def test_a_bad_value_stops_the_router_naming_the_form_and_the_value(self):
        for value in ("medium", "medium=", "=high", "medium=high,",
                      "medium=high=xhigh", "medium=high,medium=low"):
            with self.assertRaises(SystemExit) as stopped:
                self.mapped(value)
            said = str(stopped.exception)
            self.assertIn("level=level", said, value)
            self.assertIn(repr(value), said, value)
