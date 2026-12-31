"""The backend and the slot directory that the opening tests share."""
import shutil
import tempfile
from pathlib import Path

import router
from router.testing import FakeLink, SANDBOX, in_flight, make_pool, conversation


class PrefixCase:
    """One backend with three slots, and a slot directory under /tmp.

    Slot 0 is working. The poll and the router's own busy count disagree
    about it, which is the state this code has to survive."""

    BLOCK = "<|im_start|>system\nrules<|im_end|>\n<|im_start|>"
    TALK = [{"role": "system", "content": "rules"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"}]
    CUTS = [(0, "k1"), (1, "k2"), (2, "k3")]

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        (root / "slots").mkdir()
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        self.addCleanup(shutil.rmtree, root)
        self.addCleanup(self.put_back)
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}],
            store=SANDBOX.store, watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=3, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": True},
                                      {"id": 1, "busy": False},
                                      {"id": 2, "busy": False}])
        self.pool.conversations.add("new", conversation(None))
        in_flight(self.pool, "new")

    def put_back(self):
        SANDBOX.store = self.was

    def talker(self, written=700_000_000, fail_on=None, saved=1):
        block = self.BLOCK

        class Talk(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                inner._note("render", be, route, alive)
                # The longer rendering carries the extra user message, so the
                # two differ exactly where the opening ends.
                last = payload["messages"][-1]
                return {"prompt": block + ("user\nx"
                                           if last["content"] == "x"
                                           else "assistant\n")}

            def prefill(inner, be, blk, slot, alive, timeout=None):
                inner._note("prefill", be, slot, blk, alive)
                return {"tokens_evaluated": 2048}

            def save(inner, be, slot, name, timeout=None):
                inner._note("save", be, slot, name)
                return {"n_saved": saved, "n_written": written}

        return Talk(fail_on=fail_on)

    def warm(self, link, conv="new", cuts=None, system="", slot=1,
             alive=None):
        """Slot 1 is the free one. The request path decides it once and hands
        it to everything that puts something in a slot."""
        self.pool.link = link
        return self.pool.openings.warm_prefix(
            conv, self.CUTS[:1] if cuts is None else cuts, self.TALK,
            system, [], self.cpu, slot, router.OPENAI, alive=alive)

    def paths(self, post):
        return post.ops()
