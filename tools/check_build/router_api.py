"""The control calls of the router: its state, hold, release, drain and resume."""
import http.client
import json
import os
import time
import urllib.error
import urllib.request

from .server import LOCAL


class CardError(Exception):
    """The card could not be taken or given back."""


class Router:
    def __init__(self, url, poll):
        self.url, self.poll = url.rstrip("/"), poll

    def call(self, path, post=False, timeout=30):
        """Returns the status code, and the reply as JSON or the text of an error."""
        request = urllib.request.Request(self.url + path, method="POST" if post else "GET",
                                         headers={"X-Router-Key": os.environ.get("ROUTER_CONTROL_KEY", "")})
        try:
            with LOCAL.open(request, timeout=timeout) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as err:
            with err:
                return err.code, err.read().decode(errors="replace")[:300]
        except (OSError, http.client.HTTPException, ValueError) as err:
            raise CardError(f"the router does not answer {path}: {err!r}") from err

    def state(self, tries=24):
        """What /router/json says. A router that restarts gets time to answer."""
        for left in reversed(range(tries)):
            try:
                code, reply = self.call("/router/json", timeout=10)
                if code == 200 and reply.get("card"):
                    return reply
                raise CardError(f"the router has no card with turns ({code})")
            except CardError:
                if not left:
                    raise
            time.sleep(self.poll)

    def post_until(self, path, done):
        """Post until the router's state says that it is done. A call that a
        signal cut off can still arrive after this one, so look a moment later."""
        for _ in range(12):
            try:
                self.call(path, post=True)
                time.sleep(min(self.poll, 1))
                if done(self.state()):
                    return
            except CardError:
                pass
            time.sleep(self.poll)
        raise CardError(f"the router did not do {path}")
