"""The openings one pool keeps: which are on disk, which is being read now, and
the load or the read that puts one in a slot."""

import time
from collections import OrderedDict, deque
from ...identity import short_key
from ...protocol.body import (common_prefix, deepest_shared, head_of,
                             lead_key, shared_start, start_key, template_route)
from ...store.files import opening_key, shelf_of, trim_openings
from ...transport import Overloaded, Rejected


class Openings:
    """Start a new conversation from an opening, and keep the openings.

    A turn calls warm_prefix. At startup Pool.adopt calls read_last_run,
    adopt and save_openings. The dashboard reads report, `files` and
    `sizes`.

    No pin is read here. The Pool answers has_cache, and note_choice
    measures what the pins and the holds could have offered. There is no
    lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # Opening key -> its file, least recently used first.
        self.files = OrderedDict()
        self.sizes = {}                # the same keys, and what each takes
        # Openings being read now. A session that needs one waits for it.
        self.building = {}
        # Deep opening key -> (base key, characters of the message it holds).
        self.starts = {}
        # Base key -> the last few messages that came after it.
        self.heads = {}
        self.loads = {}                # opening key -> times a request loaded it

    def warm_prefix(self, conv, cuts, messages, system, tools, be, slot,
                    path, alive=None, template=None):
        """Load the opening this request shares into a slot on this backend,
        or read and save the one nobody has yet. Returns True when an
        opening was loaded."""
        pool = self.pool
        with pool.cv:
            if pool.slots.has_cache(conv):
                return False       # its own cache is better
            saved = self.files
            stored = deepest_shared(cuts, saved) if cuts else None

            # The first cut is a system prompt by construction. A short one
            # is no cut, and then there is no base.
            base = cuts[0] if cuts else None
            unsaved = base is not None and base[1] not in saved
            # Nobody has this opening: one request reads it, the others wait.
            plan = None
            if stored:
                plan = ("load", stored[1], saved[stored[1]], slot)
            elif unsaved:
                if base[1] in self.building:
                    plan = ("wait", base[1], None, None)
                else:
                    plan = ("read", base[1], None, slot)
            # Deeper than the system prompt, into the first user message: a
            # start that message shares with an earlier one.
            start = None
            lead = head_of(messages)
            if lead and not unsaved and (stored is None or stored == base):
                index, head = lead
                anchor = lead_key(system, tools, messages[:index], template)
                found = self._stored_start(anchor, head)
                if found:
                    plan = ("load", found, saved[found], slot)
                else:
                    text = shared_start(head, self.heads.get(anchor, ()),
                                        pool.tuning.system_min_chars)
                    key = text and start_key(anchor, text)
                    if key and key not in self.building:
                        # The base opening ends where the start begins, so
                        # it is loaded first and only the start is read.
                        under = base if base and base[0] == index - 1 else None
                        start = (key, text, anchor, index, under)
                        plan = ("start", key, None, slot)
                kept = self.heads.setdefault(anchor, deque(maxlen=8))
                if head not in kept:
                    kept.append(head)
            if not cuts:
                if plan is None:
                    return False
                if plan[0] == "start":
                    self.building[plan[1]] = time.time()
            if cuts:
                pool.holds.note_choice(conv, cuts, stored,
                                 shelf_of(saved[stored[1]]) if stored else None,
                                 plan[0] if plan else None)
                if plan is None:
                    return False
                # Next to the finally that pops it, so nothing that raises
                # can sit between. A key left behind makes every later
                # conversation with this system prompt wait build_patience
                # for nothing.
                if plan[0] in ("read", "start"):
                    self.building[plan[1]] = time.time()

        if plan[0] == "load":
            return self._load_prefix(plan[1], plan[2], be, plan[3])
        if plan[0] == "wait":
            return self._wait_for_opening(plan[1], be, slot, alive)
        if plan[0] == "start":
            try:
                return self._read_start(start, messages, system, tools,
                                        be, slot, path, alive, template)
            finally:
                with pool.cv:
                    self.building.pop(plan[1], None)
                    pool.cv.notify_all()
        try:
            return self._read_prefix(base, messages, system, tools, be,
                                     plan[3], path, alive, template)
        finally:
            with pool.cv:
                self.building.pop(plan[1], None)
                pool.cv.notify_all()

    def _stored_start(self, anchor, head):
        """The deepest saved opening that runs under this lead into a message
        starting as this one does. Held under the lock."""
        best = None
        for key, (lead, chars) in self.starts.items():
            if (lead == anchor and key in self.files and len(head) >= chars
                    and start_key(lead, head[:chars]) == key
                    and (best is None or chars > self.starts[best][1])):
                best = key
        return best

    def _read_start(self, start, messages, system, tools, be, slot, path,
                    alive, template):
        """Read on into the start the message shares, from the system prompt's
        opening where there is one, and keep that as a deep opening. The
        request was going to read those tokens anyway, so it pays only the
        save. False only when the base would not load and nothing was read."""
        pool = self.pool
        key, text, anchor, index, under = start
        if under and not self._load_prefix(under[1], self.files.get(under[1]),
                                           be, slot):
            return False
        name = f"deep-{key}.park"
        began = time.time()
        pool.store.link_block(name)
        try:
            block = self._render_block(system, tools, messages[:index],
                                       be, pool.link, path, alive, template,
                                       start=text)
            read = pool.link.prefill(be, block, slot, alive,
                                     pool.tuning.read_timeout) or {}
            answer = pool.link.save(be, slot, name) or {}
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to save on "
                  f"{be['name']}: {err}", flush=True)
            pool.store.drop(name)
            pool.events.write("build", key=short_key(key), shelf="deep",
                              backend=be["name"], slot=slot, ok=False,
                              error=str(err)[:120],
                              secs=round(time.time() - began, 1))
            return bool(under)
        written = pool.store.size(name) or (answer.get("n_written") or 0)
        with pool.cv:
            self.files[key] = name
            self.files.move_to_end(key)
            self.sizes[key] = written
            self.starts[key] = (anchor, len(text))
            pool.dashboard.note_file("kept opening", key, be, slot, written)
            dropped = trim_openings(self.files, self.sizes,
                                    keep=set(self.building),
                                    budget=pool.tuning.block_budget)
            for gone in dropped:
                self.starts.pop(opening_key(gone), None)
        pool.store.settle(name)
        for extra in dropped:
            pool.store.drop(extra)
        self.save_openings()
        timing = read.get("timings") or {}
        pool.events.write("build", key=short_key(key), shelf="deep",
                          backend=be["name"], slot=slot, ok=True,
                          secs=round(time.time() - began, 1), bytes=written,
                          chars=len(text), prompt_n=timing.get("prompt_n"),
                          cache_n=timing.get("cache_n"))
        print(f"[router] read and kept opening {key[:8]} on {be['name']} "
              f"slot {slot}: {len(text)} characters into the message",
              flush=True)
        return True

    def _read_prefix(self, cut, messages, system, tools, be, slot, path,
                     alive, template=None):
        """Read one opening into a slot, then keep a copy of the slot."""
        pool = self.pool
        index, key = cut
        name = f"base-{key}.park"
        began = time.time()
        pool.store.link_block(name)   # so the save lands on the faster disk
        try:
            block = self._render_block(system, tools, messages[:index + 1],
                                       be, pool.link, path, alive, template)
            # The zero-token reply's timings: tokens processed and cached.
            read = pool.link.prefill(be, block, slot, alive,
                                     pool.tuning.read_timeout) or {}
            answer = pool.link.save(be, slot, name) or {}
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to save on "
                  f"{be['name']}: {err}", flush=True)
            pool.store.drop(name)  # take back the link made before the read
            pool.events.write("build", key=short_key(key), shelf="base",
                         backend=be["name"], slot=slot, ok=False,
                         error=str(err)[:120],
                         secs=round(time.time() - began, 1))
            return False
        # From the disk, as save_park: unpatched backends under-report.
        written = pool.store.size(name) or (answer.get("n_written") or 0)
        if written < pool.tuning.park_floor:
            pool.store.drop(name)  # the slot had already changed hands
            pool.events.write("build", key=short_key(key), shelf="base",
                         backend=be["name"], slot=slot, ok=False,
                         error="slot changed hands",
                         secs=round(time.time() - began, 1))
            return False

        with pool.cv:
            self.files[key] = name
            self.files.move_to_end(key)      # just read, so the newest
            self.sizes[key] = written
            pool.dashboard.note_file("kept opening", key, be, slot, written)
            # `building` has no file to count yet.
            dropped = trim_openings(self.files, self.sizes,
                                    keep=set(self.building),
                                    budget=pool.tuning.block_budget)
        pool.store.settle(name)
        for extra in dropped:
            pool.store.drop(extra)
        self.save_openings()
        timing = read.get("timings") or {}
        pool.events.write("build", key=short_key(key), shelf="base",
                     backend=be["name"], slot=slot, ok=True,
                     secs=round(time.time() - began, 1),
                     bytes=written,
                     prompt_n=timing.get("prompt_n"),
                     cache_n=timing.get("cache_n"))
        print(f"[router] read and kept opening {key[:8]} on {be['name']} "
              f"slot {slot}", flush=True)
        return True

    def _wait_for_opening(self, key, be, slot, alive=None):
        """Wait for another request to save the opening, then load it.
        Measured: five sessions starting together read 92,000 tokens where
        24,000 would do, and the last finished after seventeen minutes."""
        pool = self.pool
        deadline = time.time() + pool.tuning.build_patience
        with pool.cv:
            while key in self.building and time.time() < deadline:
                if alive is not None and not alive():
                    return False    # this wait holds a prefill slot
                pool.cv.wait(1.0)
            name = self.files.get(key)
            if not name:
                return False        # it failed or timed out, so read it here
        return self._load_prefix(key, name, be, slot)

    def _load_prefix(self, key, name, be, slot):
        """Put a saved opening back into a slot."""
        pool = self.pool
        began = time.time()
        try:
            pool.link.restore(be, slot, name)
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to load on "
                  f"{be['name']}: {err}", flush=True)
            pool.events.write("load", key=short_key(key), backend=be["name"],
                         slot=slot, ok=False, error=str(err)[:120])
            if isinstance(err, Rejected):
                self._drop_opening(key, name)
            return False
        pool.store.settle(name)
        # Sized: the dashboard draws each file event over its byte count.
        read = pool.store.size(name)
        with pool.cv:
            shelf = None
            if key in self.files:
                self.files.move_to_end(key)  # in use, so keep it longest
                shelf = shelf_of(self.files[key])
            self.loads[key] = self.loads.get(key, 0) + 1
            pool.dashboard.note_file("loaded opening", key, be, slot, read)
            loads = self.loads[key]
        self.save_openings()      # a load earns an opening its place
        pool.events.write("load", key=short_key(key), shelf=shelf,
                     backend=be["name"], slot=slot, ok=True,
                     bytes=read, secs=round(time.time() - began, 2),
                     loads=loads)
        print(f"[router] loaded opening {key[:8]} onto {be['name']} "
              f"slot {slot}", flush=True)
        return True

    def _drop_opening(self, key, name):
        """The backend refused the file, so no backend will load it: one
        saved by another llama.cpp state version, for one. The next request
        reads the opening again and keeps a new copy."""
        with self.pool.cv:
            if self.files.get(key) != name:
                return            # another request has dropped or replaced it
            del self.files[key]
            self.sizes.pop(key, None)
            self.starts.pop(key, None)
        self.pool.store.drop(name)
        self.save_openings()
        print(f"[router] dropped opening {key[:8]}: the backend refused "
              f"its file", flush=True)

    @staticmethod
    def _render_block(system, tools, head, be, link, path, alive,
                      template=None, start=None):
        """One opening, as the backend's own template renders it: what two
        renderings that differ only after the opening share. /apply-template
        refuses anthropic tool_use and tool_result blocks, so an opening from
        /v1/messages goes through the anthropic route."""
        route = template_route(path)
        extra = {"tools": tools} if tools else {}
        # The request's template options. They can change the top of the
        # prompt: this model's template writes a reasoning line into the
        # system prompt unless thinking is off.
        if template:
            extra["chat_template_kwargs"] = template
        # The anthropic route takes the system prompt in its own field, where
        # llama.cpp normalises it: server-chat.cpp
        # normalize_anthropic_billing_header rewrites Claude Code's cch=<hash>
        # to cch=fffff. Sent as a message it went through untouched, and the
        # saved block parted from every real turn about fifteen tokens in.
        opening = list(head)
        if system:
            if route.startswith("/v1/messages"):
                extra["system"] = system
            else:
                opening = [{"role": "system", "content": system}] + opening
        if start is not None:
            # Into a user message: rendered with a mark after the shared
            # start, and cut at the mark.
            mark = "\u2063\u2063mark\u2063\u2063"
            said = link.render(be, route, dict(extra, messages=opening + [
                {"role": "user", "content": start + mark}]), alive)
            return said["prompt"].split(mark)[0]
        def said(more):
            return link.render(be, route, dict(extra, messages=opening + more),
                               alive)["prompt"]

        # What every rendering the template accepts shares: a user turn next,
        # and no turn next. Some templates refuse no turn ("No user query
        # found in messages"); no real request takes it then, so the bound
        # is another user turn, apart only in its text.
        turn = said([{"role": "user", "content": "x"}])
        try:
            other = said([])
        except Overloaded:
            raise
        except Rejected:
            other = said([{"role": "user", "content": "y"}])
        return common_prefix(turn, other)

    def report(self):
        """A row for each opening, by shelf, for the dashboard. Held under
        the lock."""
        # Sizes from `sizes`, not a stat each, under the lock.
        def shelf(which, kind):
            return [{"name": key[:8], "file": name, "kind": kind,
                     "bytes": self.sizes.get(key, 0),
                     "loads": self.loads.get(key, 0)}
                    for key, name in self.files.items()
                    if shelf_of(name) == which]
        return {"bases": shelf("base", "system prompt"),
                "deeps": shelf("deep", "shared history")}

    def read_last_run(self, names):
        """Read what each opening earned last run: take over its load count,
        and sort `names`, the files that run left, in its order. Returns
        where each deep opening ends, for adopt."""
        # The order and load count each opening earned last run. Without it
        # the only order is the file mtime, which link_block sets once. An
        # opening the file does not name sorts at the back, by mtime.
        remembered = [row for row in self.pool.store.read_openings()
                      if isinstance(row, dict) and row.get("key")]
        was = {row["key"]: rank for rank, row in enumerate(remembered)}
        self.loads.update({row["key"]: row.get("loads") or 0
                           for row in remembered})
        starts = {row["key"]: (row["base"], row["chars"]) for row in remembered
                  if row.get("base") and isinstance(row.get("chars"), int)}
        names.sort(key=lambda n: was.get(opening_key(n), len(was)))
        return starts

    def adopt(self, files, sizes, starts):
        """Take over the openings the last run left. Held under the lock."""
        self.files, self.sizes = files, sizes
        self.starts = {key: starts[key] for key in files if key in starts}

    def save_openings(self):
        """Write down what each opening has earned, for the next run: the
        shelf order and the load counts."""
        with self.pool.cv:
            rows = [dict({"key": key, "file": name,
                          "loads": self.loads.get(key, 0)},
                         **({"base": self.starts[key][0],
                             "chars": self.starts[key][1]}
                            if key in self.starts else {}))
                    for key, name in self.files.items()]
        self.pool.store.write_openings(rows)
        return len(rows)
