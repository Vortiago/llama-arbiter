"""What the router reads from a request's messages, and the one change it makes
to them.
"""
import json
import unittest

import router


class RequestShape(unittest.TestCase):
    """Describe a rejected request without keeping any of its text."""

    def test_lists_the_roles_in_order(self):
        body = json.dumps({"messages": [{"role": "system", "content": "a"},
                                        {"role": "user", "content": "b"},
                                        {"role": "system", "content": "c"}]})
        self.assertEqual(router.request_shape(router.fields_of(body))["roles"],
                         ["system", "user", "system"])

    def test_notes_a_top_level_system_field(self):
        body = json.dumps({"system": "be terse", "messages": []})
        self.assertEqual(router.request_shape(router.fields_of(body))["system"], "str")

    def test_notes_when_there_is_no_system_field(self):
        body = json.dumps({"messages": []})
        self.assertIsNone(router.request_shape(router.fields_of(body))["system"])

    def test_counts_tools(self):
        body = json.dumps({"messages": [], "tools": [{"name": "a"}, {"name": "b"}]})
        self.assertEqual(router.request_shape(router.fields_of(body))["tools"], 2)

    def test_keeps_no_message_text(self):
        body = json.dumps({"messages": [{"role": "user", "content": "SECRET"}]})
        self.assertNotIn("SECRET", json.dumps(router.request_shape(router.fields_of(body))))

    def test_a_body_it_cannot_parse_has_no_shape(self):
        self.assertIsNone(router.request_shape(None))


class HoistSystem(unittest.TestCase):
    """This model's template refuses a system message that is not at the front.

    Serving the request means changing it, and where the change lands decides
    whether the prompt can be cached. Claude Code sends a token counter as a
    system message at the end of every turn, and its value differs every time.
    Carried to the front, that one message ends the shared prefix a few
    thousand tokens in and the whole conversation behind it is read again.
    Left where it is, everything before it still matches."""

    def hoist(self, messages):
        return router.hoist_system({"messages": messages})["messages"]

    def test_a_late_system_message_stays_where_it_was(self):
        got = self.hoist([{"role": "user", "content": "a"},
                          {"role": "system", "content": "rules"}])
        self.assertEqual([m["content"] for m in got], ["a", "rules"])

    def test_and_becomes_a_role_the_template_accepts(self):
        got = self.hoist([{"role": "user", "content": "a"},
                          {"role": "system", "content": "rules"}])
        self.assertNotIn("system", [m["role"] for m in got[1:]])

    def test_everything_before_it_is_untouched(self):
        """The point of the whole exercise: the prefix has to still match."""
        head = [{"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "c"}]
        first = self.hoist(head + [{"role": "system", "content": "count 1"}])
        again = self.hoist(head + [{"role": "system", "content": "count 2"}])
        self.assertEqual(first[:len(head)], again[:len(head)])
        self.assertEqual(first[:len(head)], head)

    def test_a_leading_system_message_is_left_as_it_is(self):
        got = self.hoist([{"role": "system", "content": "rules"},
                          {"role": "user", "content": "a"},
                          {"role": "system", "content": "late"}])
        self.assertEqual(got[0], {"role": "system", "content": "rules"})

    def test_the_order_of_everything_is_kept(self):
        got = self.hoist([{"role": "user", "content": "a"},
                          {"role": "assistant", "content": "b"},
                          {"role": "system", "content": "rules"},
                          {"role": "user", "content": "c"}])
        self.assertEqual([m["content"] for m in got], ["a", "b", "rules", "c"])

    def test_treats_developer_like_system(self):
        got = self.hoist([{"role": "user", "content": "a"},
                          {"role": "developer", "content": "rules"}])
        self.assertNotIn("developer", [m["role"] for m in got])
        self.assertEqual([m["content"] for m in got], ["a", "rules"])

    def test_gives_back_the_fields_of_a_correct_body(self):
        """The same object, which is how a turn knows to send the client's
        own bytes on."""
        fields = {"messages": [{"role": "system", "content": "s"},
                               {"role": "user", "content": "u"}]}
        self.assertIs(router.hoist_system(fields), fields)

    def test_gives_back_the_fields_of_a_body_with_no_system_message(self):
        fields = {"messages": [{"role": "user", "content": "u"}]}
        self.assertIs(router.hoist_system(fields), fields)

    def test_leaves_a_body_that_is_not_a_request_alone(self):
        for fields in (None, [1, 2], {"messages": "hi"}):
            self.assertIs(router.hoist_system(fields), fields)


class TheToolErrorsATurnReports(unittest.TestCase):
    """A turn reports the results of the tool calls of the reply before
    it. Only those count, not every error since the conversation began."""

    def body(self, *messages):
        return list(messages)

    @staticmethod
    def result(is_error):
        return {"type": "tool_result", "tool_use_id": "t",
                "content": "x", "is_error": is_error}

    def test_counts_the_errors_after_the_last_reply(self):
        body = self.body(
            {"role": "user", "content": [self.result(True)]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [self.result(True),
                                         self.result(False),
                                         self.result(True)]})
        self.assertEqual(router.tool_errors(body), 2)

    def test_a_turn_with_no_tool_results_has_none(self):
        self.assertEqual(router.tool_errors(self.body(
            {"role": "user", "content": "hello"})), 0)

    def test_a_body_that_is_not_a_chat_has_none(self):
        self.assertIsNone(router.tool_errors(None))


class TextOf(unittest.TestCase):
    """A system prompt arrives as a string or as a list of parts."""

    def test_reads_a_string(self):
        self.assertEqual(router.text_of("rules"), "rules")

    def test_joins_a_list_of_parts(self):
        self.assertEqual(router.text_of([{"type": "text", "text": "a"},
                                         {"type": "text", "text": "b"}]), "ab")

    def test_reads_nothing_from_anything_else(self):
        self.assertEqual(router.text_of(None), "")
        self.assertEqual(router.text_of(7), "")
