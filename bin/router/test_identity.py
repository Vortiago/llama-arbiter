"""What names a conversation, and what a client says about itself."""
import unittest

import router


class AConversationKeyIsAFileName(unittest.TestCase):
    """Whatever names a conversation also names its slot file."""

    def test_a_colon_between_a_session_and_its_agent_becomes_a_dash(self):
        key = router.session_key({"x-claude-code-session-id": "abc",
                                  "x-claude-code-agent-id": "def"})
        self.assertEqual(key, "abc-def")

    def test_a_session_on_its_own_is_left_alone(self):
        self.assertEqual(
            router.session_key({"x-claude-code-session-id":
                                "44af7460-f95e-4430-830f-9441a4d0da20"}),
            "44af7460-f95e-4430-830f-9441a4d0da20")

    def test_no_client_key_can_name_a_path(self):
        self.assertEqual(router.file_safe("../../etc/passwd"),
                         "etc-passwd")

    def test_a_key_of_nothing_usable_still_names_something(self):
        self.assertEqual(router.file_safe("///"), "conversation")

    def test_it_obeys_the_two_rules_beyond_the_character_set(self):
        """llama.cpp refuses ".." anywhere and anything over 255 characters,
        before it looks at the slot. A key carrying either was never parked."""
        self.assertNotIn("..", router.file_safe("proj/../v2"))
        self.assertNotIn("..", router.file_safe("a...b"))
        self.assertLessEqual(len(router.file_safe("x" * 400)) + len(".park"), 255)

    def test_the_characters_llama_refuses_are_all_gone(self):
        safe = router.file_safe('a:b*c?d"e<f>g|h\\i/j')
        self.assertFalse(set(safe) & set(':*?"<>|/\\'), safe)


class WhatAClientSaysAboutItself(unittest.TestCase):
    """The timeout, the retry count and the version a client sends, for the
    request event. A log of why clients left needs to know which timeout
    each one ran with. Only bounded values are kept, never header text."""

    CLAUDE = {"User-Agent": "claude-cli/2.1.330 (external, cli)",
              "X-Stainless-Timeout": "600", "X-Stainless-Retry-Count": "2"}

    def test_reads_the_timeout_the_retry_and_the_version(self):
        self.assertEqual(router.client_facts(self.CLAUDE),
                         {"client_timeout": 600, "client_retry": 2,
                          "client_version": "2.1.330"})

    def test_a_client_that_says_nothing_has_no_facts(self):
        self.assertEqual(router.client_facts({"User-Agent": "curl/8.0"}), {})

    def test_a_value_that_is_not_a_number_is_dropped(self):
        facts = router.client_facts({"X-Stainless-Timeout": "soon",
                                     "X-Stainless-Retry-Count": "-1"})
        self.assertEqual(facts, {})

    def test_no_text_of_the_header_is_kept(self):
        facts = router.client_facts(
            {"User-Agent": "claude-cli/2.1.330x" + "A" * 500})
        self.assertEqual(facts, {})

    def test_reads_the_session_a_runner_named(self):
        """claude --session-id names it, and a subagent sends the same
        one, so a report can tie a session's conversations together."""
        session = "550e8400-e29b-41d4-a716-446655440000"
        self.assertEqual(router.client_facts(
            {"x-claude-code-session-id": session})["session"], session)

    def test_a_session_id_that_is_not_an_id_is_dropped(self):
        self.assertEqual(router.client_facts(
            {"x-claude-code-session-id": "<script>" + "x" * 300}), {})


class SessionKey(unittest.TestCase):
    """Claude Code names its own session in a header, so the router does not
    have to guess a conversation from the text of the prompt."""

    def test_reads_the_session_id(self):
        self.assertEqual(router.session_key({"x-claude-code-session-id": "abc"}),
                         "abc")

    def test_header_names_are_case_insensitive(self):
        self.assertEqual(router.session_key({"X-Claude-Code-Session-Id": "abc"}),
                         "abc")

    def test_a_subagent_is_its_own_conversation(self):
        """A subagent has its own prompt, so it must not share a record."""
        both = router.session_key({"x-claude-code-session-id": "abc",
                                   "x-claude-code-agent-id": "sub1"})
        self.assertNotEqual(both, router.session_key({"x-claude-code-session-id": "abc"}))
        self.assertIn("abc", both)
        self.assertIn("sub1", both)

    def test_no_header_means_no_key(self):
        self.assertIsNone(router.session_key({"content-type": "application/json"}))

    def test_an_empty_session_id_is_not_a_key(self):
        self.assertIsNone(router.session_key({"x-claude-code-session-id": ""}))


class PromptKey(unittest.TestCase):
    """OpenCode names its session in the body, the way Claude Code names its
    own in a header. Both beat guessing from the text of the prompt."""

    def test_reads_the_prompt_cache_key(self):
        fields = {"prompt_cache_key": "oc-123", "messages": []}
        self.assertEqual(router.prompt_key(fields), "oc-123")

    def test_no_key_in_the_body_means_none(self):
        self.assertIsNone(router.prompt_key({"messages": []}))

    def test_an_empty_key_is_not_a_key(self):
        self.assertIsNone(router.prompt_key(
            {"prompt_cache_key": "  ", "messages": []}))

    def test_a_body_it_cannot_parse_has_no_key(self):
        self.assertIsNone(router.prompt_key(router.fields_of(b"not json")))

    def test_a_key_that_is_not_text_is_ignored(self):
        self.assertIsNone(router.prompt_key(
            {"prompt_cache_key": 17, "messages": []}))
