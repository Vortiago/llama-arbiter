"""The client configs the dashboard offers."""
import unittest

import router


class ClientConfig(unittest.TestCase):
    """Configs are built from the address the reader used, so a download works
    whether it came over tailscale, the lan, or a tunnel."""

    def opencode(self, host="example.test:8090"):
        return router.client_config("opencode", host, "qwen-test", 150000)

    def claude(self, host="example.test:8090"):
        return router.client_config("claude", host, "qwen-test", 150000)

    def test_opencode_points_at_the_host_that_was_used(self):
        config = self.opencode()
        url = config["provider"][router.default_provider()]["options"]["baseURL"]
        self.assertEqual(url, "http://example.test:8090/v1")

    def test_opencode_names_the_model_the_backend_reports(self):
        config = self.opencode()
        self.assertEqual(config["model"], f"{router.default_provider()}/qwen-test")
        self.assertIn("qwen-test", config["provider"][router.default_provider()]["models"])

    def test_opencode_carries_the_measured_context_limit(self):
        limit = (self.opencode()["provider"][router.default_provider()]
                 ["models"]["qwen-test"]["limit"])
        self.assertEqual(limit["context"], 150000)

    def test_opencode_keeps_reasoning_turned_on(self):
        model = self.opencode()["provider"][router.default_provider()]["models"]["qwen-test"]
        self.assertTrue(model["reasoning"])
        self.assertEqual(model["interleaved"]["field"], "reasoning_content")

    def test_opencode_offers_images(self):
        """attachment alone leaves modalities.input empty, and OpenCode then
        reads the model as text only."""
        model = self.opencode()["provider"][router.default_provider()]["models"]["qwen-test"]
        self.assertTrue(model["attachment"])
        self.assertIn("image", model["modalities"]["input"])

    def test_claude_points_at_the_router_root(self):
        """Claude Code speaks the messages api, which the backends also serve."""
        env = self.claude()["env"]
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://example.test:8090")

    def test_claude_names_the_model(self):
        env = self.claude()["env"]
        self.assertEqual(env["ANTHROPIC_MODEL"], "qwen-test")

    def test_the_display_names_show_the_model_the_backend_reports(self):
        """A second model must not show the first one's name in the client."""
        provider = self.opencode()["provider"][router.default_provider()]
        self.assertIn("qwen-test", provider["name"])
        self.assertEqual(provider["models"]["qwen-test"]["name"], "qwen-test")
        self.assertEqual(self.claude()["env"]["ANTHROPIC_CUSTOM_MODEL_OPTION_NAME"], "qwen-test")
        for text in (provider["name"], self.claude()["env"]["ANTHROPIC_CUSTOM_MODEL_OPTION_NAME"]):
            self.assertNotIn("Qwen3.8", text)

    def test_claude_states_the_real_context_window(self):
        """Claude Code assumes 200k for a model it does not know, which is more
        than this backend holds. Auto-compact must use the real number."""
        env = self.claude()["env"]
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "150000")

    def test_the_context_window_follows_the_backend(self):
        env = router.client_config("claude", "h:1", "m", 96000)["env"]
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "96000")

    def test_claude_waits_longer_than_a_full_prompt_takes_to_read(self):
        """Reading a full window at 15 tokens a second is the worst case
        measured. Every timeout has to outlast it, or the client hangs up
        mid-prefill."""
        env = self.claude()["env"]
        floor_ms = 150000 // 15 * 1000
        for name in ("API_TIMEOUT_MS", "CLAUDE_STREAM_IDLE_TIMEOUT_MS"):
            self.assertGreaterEqual(int(env[name]), floor_ms, name)

    def test_claude_states_the_byte_watchdog_it_keeps(self):
        """Claude Code clamps the byte watchdog to 10 s to 30 min, so a larger
        value only claims a patience the client does not have."""
        env = router.client_config("claude", "h:1", "m", 400000)["env"]
        self.assertEqual(env["CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS"], "1800000")

    def test_claude_turns_off_the_five_minute_idle_timeout(self):
        self.assertEqual(self.claude()["env"]["API_FORCE_IDLE_TIMEOUT"], "0")

    def test_claude_points_background_work_at_the_same_model(self):
        """Background work uses the haiku slot, which would otherwise name a
        model this backend does not have."""
        self.assertEqual(self.claude()["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"],
                         "qwen-test")

    def test_claude_keeps_traffic_off_the_internet(self):
        env = self.claude()["env"]
        for name in ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
                     "DISABLE_TELEMETRY", "DISABLE_ERROR_REPORTING"):
            self.assertEqual(env[name], "1", name)

    def test_timeouts_grow_with_the_context_window(self):
        small = router.client_config("claude", "h:1", "m", 32000)["env"]
        large = router.client_config("claude", "h:1", "m", 400000)["env"]
        self.assertLess(int(small["CLAUDE_STREAM_IDLE_TIMEOUT_MS"]),
                        int(large["CLAUDE_STREAM_IDLE_TIMEOUT_MS"]))

    def test_opencode_waits_as_long_as_claude_does(self):
        options = self.opencode()["provider"][router.default_provider()]["options"]
        floor_ms = 150000 // 15 * 1000
        for name in ("timeout", "headerTimeout", "chunkTimeout"):
            self.assertGreaterEqual(options[name], floor_ms, name)

    def test_opencode_keeps_conversations_off_the_internet(self):
        """The analogue of turning telemetry off in the other client."""
        self.assertEqual(self.opencode()["share"], "disabled")

    def test_opencode_uses_the_same_model_for_background_work(self):
        config = self.opencode()
        self.assertEqual(config["small_model"], config["model"])

    def test_opencode_sends_a_cache_key(self):
        """Off by default. On, it names the session in every request."""
        options = self.opencode()["provider"][router.default_provider()]["options"]
        self.assertTrue(options["setCacheKey"])

    def test_an_unknown_client_has_no_config(self):
        self.assertIsNone(router.client_config("emacs", "h:1", "m", 10))

    def test_a_host_with_no_port_still_works(self):
        config = self.opencode(host="somehost")
        self.assertEqual(
            config["provider"][router.default_provider()]["options"]["baseURL"],
            "http://somehost/v1")


class ClaudeGatewaySettings(unittest.TestCase):
    """Settings that matter because this is not an Anthropic endpoint."""

    def env(self):
        return router.client_config("claude", "h:1", "qwen-test", 150000)["env"]

    def test_drops_the_attribution_block(self):
        """The block carries a per-conversation fingerprint at the very front
        of the system prompt, which stops two sessions sharing a prefix."""
        self.assertEqual(self.env()["CLAUDE_CODE_ATTRIBUTION_HEADER"], "0")

    def test_does_not_send_pre_release_body_fields(self):
        self.assertEqual(self.env()["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"], "1")

    def test_a_stream_of_only_pings_is_not_ended_by_the_event_watchdog(self):
        """A turn that waits for a generator streams only pings. The event
        watchdog ends such a stream at about 750 s, where clients left."""
        self.assertEqual(self.env()["CLAUDE_ENABLE_STREAM_WATCHDOG"], "0")

    def test_offers_the_model_in_the_picker(self):
        """Gateway discovery only keeps ids containing claude or anthropic, so
        this model would never appear on its own."""
        self.assertEqual(self.env()["ANTHROPIC_CUSTOM_MODEL_OPTION"], "qwen-test")

    def test_names_the_model_in_every_tier(self):
        """A tier left unset names a Claude model this backend does not have."""
        for tier in ("OPUS", "SONNET", "HAIKU", "FABLE"):
            self.assertEqual(self.env()[f"ANTHROPIC_DEFAULT_{tier}_MODEL"], "qwen-test", tier)

    def test_compacts_while_the_reply_still_fits(self):
        """Compacting at the full window leaves no room for the reply, and
        llama-server then shifts the context with no error."""
        window = int(self.env()["CLAUDE_CODE_AUTO_COMPACT_WINDOW"])
        self.assertLessEqual(window + 32768, 150000)

    def test_the_compact_window_follows_the_backend(self):
        small = router.client_config("claude", "h:1", "m", 96000)["env"]
        self.assertLess(int(small["CLAUDE_CODE_AUTO_COMPACT_WINDOW"]), 96000)

    def test_does_not_assume_a_1m_window(self):
        self.assertEqual(self.env()["CLAUDE_CODE_DISABLE_1M_CONTEXT"], "1")

    def test_sends_no_side_requests(self):
        """Each side request takes a slot from the task the user is waiting for."""
        env = self.env()
        self.assertEqual(env["CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION"], "0")
        self.assertEqual(env["CLAUDE_CODE_ENABLE_AWAY_SUMMARY"], "0")

    def test_runs_at_most_two_tools_at_a_time(self):
        self.assertEqual(self.env()["CLAUDE_CODE_MAX_TOOL_USE_CONCURRENCY"], "2")
