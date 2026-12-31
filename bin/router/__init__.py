"""Send each turn to the backend that already holds its cache.

A turn on the wrong backend reads the whole prompt again at about 25
tokens a second. Every wait here is cheaper than that.

    PYTHONPATH=bin python3 -m router [--port 8090] [--host 0.0.0.0]

/router is the dashboard. /router/json is the same data.
docs/LAYOUT.md gives the measurements behind the defaults.

Importing this package defines names and does nothing else: no thread
starts, no directory is read, and the environment is untouched until
__main__.build() asks for it.

The modules, in the order a turn meets them:

    web.handler     the public port, and what it refuses
    web.relay       a backend's reply, passed on to the client
    web.pages       the dashboard and the control endpoints
    web.config      the client configs the dashboard offers
    pool.turn       what a turn asks, its wait, and its steps to the reply
    sizing          what the request costs in tokens
    identity        what names this conversation
    protocol.body   its cuts, its system prompt, its shape
    pool.pool       the backends, the conversations, and the parts below
    pool.conversations  each conversation's slot, hold and parked copy
    pool.waiting    who waits, and one turn of a conversation at a time
    pool.readers    which backend takes the turn
    pool.slots      the slot it takes, and what each slot holds
    pool.copies     the park, the recall, and which copies are kept
    pool.openings   the opening a new conversation starts from
    pool.dashboard  what all of it reports
    textlog         the text of each request and its answer, when it is on
    pool.watch      the poll that says which backend is up, and what the polls
                    add up to
    store.files     what that leaves on disk
    backend.link    the one way to a backend
    transport       how any of it reaches a backend
"""

from .backends import (DEFAULT_BACKENDS, by_place, engine, models_in,
                       read_backend_table, read_table)
from .identity import (SHELF_MARKS, client_facts, client_kind, conversation_id,
                       file_safe, prompt_key, session_key, short_key)
from .backend.poll import (RATE_FLOOR, accepted_positions, counters,
                           per_second, slot_state, stats)
from .pool.machine import (GPU_CMD, Flow, History, Machine,
                           cpu_times, gpu_query, node_busy, node_meminfo,
                           parse_cpulist, read_nodes, resident_bytes)
from .pool.dashboard import disk_summary
from .pool.pool import Pool
from .kinds import how_started
from .pool.turn import Ask, Turn, Wait
from .pool.turn.ask import name_conversation
from .pool.turn.capture import capture
from .pool.turn.timings import timing_fields
from .protocol.body import (IGNORED_KEYS, SYSTEM_ROLES, closes,
                            common_prefix, content_size,
                            deepest_shared, fields_of, hoist_system,
                            leading_system,
                            message_shape, prompt_cuts, read_only,
                            tool_errors, with_template_effort,
                            request_shape, text_of,
                            wants_stream, without_ignored)
from .protocol.splice import (AnthropicSplice, OaiUsageSplice, read_oai,
                              reply_facts, take_timings, wants_usage,
                              with_usage)
from .protocol.systemone import (SYSTEMONE, SYSTEMONE_LETTERS,
                                 SYSTEMONE_RUBRIC, SYSTEMONE_UP,
                                 Refused, answers, noul_criteria,
                                 systemone_body, systemone_options,
                                 systemone_plan, systemone_read,
                                 systemone_says)
from .protocol.dialect import ANTHROPIC, OPENAI, dialect_of
from .protocol.reply import Reply
from .protocol.sse import read_event, sse_event, wants_ping
from .colours import COLOURS
from .settings import MODEL_SETTINGS, Tuning, model_tuning
from .sizing import (HEADER_B64, VISION, image_size, image_tokens, images_in,
                     request_cost, token_estimate)
from .store.backendlog import CacheWatch, cache_event, read_config, read_vision
from .store.events import EventLog
from .store.files import (Store, adopt_files, opening_key, shelf_of,
                          trim_openings)
from .transport import Gone, Rejected, http_post, http_post_watched, said, said_in
from .web.config import CONFIG_FILES, client_config, default_provider, host_only
from .web.handler import (DROP_HEADERS, INFERENCE, PASSED, Handler, own_names,
                          passed_paths)
from .web.pages import MIME, WEB, on_the_page
from .web.port import PortSettings
from .web.server import Server, Stamped
from .models import Models, asked_model, build_models, store_for
from .pool.turn.model_fields import model_fields

__all__ = ["ANTHROPIC", "AnthropicSplice", "Ask", "CONFIG_FILES",
    "CacheWatch", "DEFAULT_BACKENDS", "DROP_HEADERS", "EventLog", "Flow",
    "GPU_CMD", "Gone", "HEADER_B64", "Handler", "History", "IGNORED_KEYS",
    "INFERENCE", "MIME", "Machine", "OaiUsageSplice", "OPENAI", "PASSED", "Reply",
    "Pool", "PortSettings", "RATE_FLOOR", "Refused", "Rejected", "SHELF_MARKS", "SYSTEMONE",
    "SYSTEMONE_LETTERS", "SYSTEMONE_RUBRIC", "SYSTEMONE_UP", "SYSTEM_ROLES",
    "Server", "Stamped", "Store", "Tuning", "Turn", "VISION", "WEB",
    "accepted_positions", "adopt_files", "answers", "by_place", "engine",
    "cache_event", "capture", "client_config", "client_facts", "client_kind", "closes",
    "common_prefix", "content_size", "conversation_id",
    "counters", "cpu_times", "deepest_shared", "default_provider",
    "disk_summary", "fields_of", "file_safe", "gpu_query", "hoist_system",
    "host_only", "how_started", "http_post", "http_post_watched", "image_size",
    "image_tokens", "images_in", "leading_system",
    "message_shape", "name_conversation", "node_busy", "node_meminfo",
    "noul_criteria", "on_the_page", "opening_key",
    "own_names", "parse_cpulist", "passed_paths", "per_second", "dialect_of",
    "prompt_cuts", "prompt_key", "read_backend_table", "read_config",
    "read_table", "models_in", "model_tuning", "MODEL_SETTINGS", "COLOURS",
    "read_event", "read_nodes", "read_oai", "read_only", "read_vision",
    "tool_errors", "reply_facts", "with_template_effort",
    "take_timings",
    "request_cost", "request_shape", "resident_bytes", "said", "said_in",
    "session_key", "shelf_of", "short_key", "slot_state", "sse_event",
    "stats", "systemone_body", "systemone_options", "systemone_plan",
    "systemone_read", "systemone_says", "text_of",
    "timing_fields", "token_estimate", "trim_openings", "wants_ping",
    "wants_stream", "wants_usage", "with_usage", "without_ignored",
    "Models", "asked_model", "build_models", "store_for",
    "model_fields"]
