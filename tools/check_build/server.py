"""A test server from a row of the backend table.

It runs the row's own launch script with the row's variables, as start_backend
in bin/run-lib.sh does. So the check tests the launch path that ships.
"""
import contextlib
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ERROR = re.compile(r"error|(?<![^0-9]0 )failed|out of memory|GGML_ASSERT", re.IGNORECASE)   # not "(0 failed)"
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))
LOOK_EVERY = 3      # seconds between two looks for a client during a start


class ServerFailed(Exception):
    """The server did not come up, or it ended by itself."""


def clean_env(**more):
    """An environment without the caller's knobs: PRIME=0 in a shell once
    reached every server that the shell started."""
    kept = {name: os.environ[name] for name in ("PATH", "HOME", "USER") if name in os.environ}
    return {**kept, "LANG": "C.UTF-8", **more}


def healthy(port):
    try:
        with LOCAL.open(f"http://127.0.0.1:{port}/health", timeout=3) as reply:
            return reply.status == 200
    except OSError:
        return False


def port_free(port):
    with socket.socket() as probe:
        # Without this, the closed connections of the last server hold the port.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def stop_process(pid, patience, group=False):
    """End a process: SIGTERM, then SIGKILL after `patience` seconds. Returns
    once it is gone and its memory is free. With `group`, its whole group."""
    send = os.killpg if group else os.kill
    with contextlib.suppress(ProcessLookupError):
        handle = os.pidfd_open(pid)
        try:
            for sig, limit in ((signal.SIGTERM, patience), (signal.SIGKILL, 60)):
                send(pid, sig)
                if select.select([handle], [], [], limit)[0]:
                    break
            else:
                raise RuntimeError(f"process {pid} does not end")
        finally:
            os.close(handle)
    if group:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)


class TestServer:
    def __init__(self, row, server_path, port, slot_dir, extra_env, root, limit=600, log=None,
                 look=lambda: None):
        """`extra_env` wins over the row. The log is `log`, or a file beside
        the slot folder. `limit`: the seconds that the start may take, and
        then the warm-up. The longest measured start took 99 s. `look` runs
        every few seconds until the server is ready. What it raises ends the
        start."""
        self.root, self.port, self.limit = Path(root), int(port), limit
        self.slot_dir = Path(slot_dir).absolute()
        self.log = Path(log or f"{self.slot_dir}.log")
        self.url = f"http://127.0.0.1:{self.port}"
        script, *words = row["launch"].split()
        self.script = self.root / "bin" / script
        values = dict(word.split("=", 1) for word in words)
        if row.get("model"):
            values["ALIAS"] = row["model"]
        values.update(extra_env, SERVER_MTP=str(server_path), PORT=str(self.port), SLOT_DIR=str(self.slot_dir))
        # common.sh splits BACKEND_ROW at spaces, and sets it again after the config of the machine.
        spaced = [name for name, value in values.items() if re.search(r"\s", str(value))]
        if spaced:
            raise ValueError(f"a value in a row holds no space: {', '.join(spaced)}")
        self.values = values
        self.env = clean_env(**values, BACKEND_ROW=" ".join(f"{k}={v}" for k, v in values.items()))
        self.look = look
        self.proc = self.pid = self.warm_up = None
        self.made_slots, self.copies = False, []

    def __enter__(self):
        self.look()
        if not port_free(self.port):
            raise ServerFailed(f"port {self.port} has a server already")
        self.copies = [d for d in self._run_lib("ram_dirs $BACKEND_ROW").splitlines() if not Path(d).exists()]
        self.made_slots = not self.slot_dir.exists()
        self.slot_dir.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.log, "wb") as log:
                self.proc = subprocess.Popen([self.script], env=self.env, cwd=self.root, start_new_session=True,
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            self.pid = self.proc.pid
            self._wait(lambda: healthy(self.port))
            if re.match("[1-9]", self.values.get("LLAMA_MOE_SPLIT", "")):
                self.warm_up = self._start_lib('warm_moe_split "$PORT"')
                self._wait(lambda: self.warm_up.poll() is not None)
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, kind, error, trace):
        died = self.proc is not None and self.proc.poll() is not None
        self.stop()
        if died and (error is None or isinstance(error, Exception)):
            raise ServerFailed(f"the server ended by itself: {self.error()}") from error

    def stop(self):
        try:
            if self.proc is not None:
                stop_process(self.proc.pid, 120, group=True)
                self.proc.wait()
                self.proc = None
            if self.warm_up is not None:
                self.warm_up.communicate()      # its request ended with the server
        finally:
            for folder in self.copies:
                self._run_lib('drop_ram_dir "$1"', folder)
            if self.made_slots:
                shutil.rmtree(self.slot_dir, ignore_errors=True)

    def error(self):
        """The first line of the log that names an error, else its last line."""
        lines = [line.strip() for line in self.log.read_text(errors="replace").splitlines() if line.strip()]
        return next((line for line in lines if ERROR.search(line)), lines[-1] if lines else "its log is empty")

    def _wait(self, ready):
        began = looked = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise ServerFailed(f"the server did not start: {self.error()}")
            if ready():
                return
            if time.monotonic() > began + self.limit:
                raise ServerFailed(f"the server did not start within {self.limit} s: {self.error()}")
            if time.monotonic() > looked + LOOK_EVERY:
                self.look()
                looked = time.monotonic()
            time.sleep(0.25)

    def _start_lib(self, command, *args):
        """Start a function of bin/run-lib.sh."""
        return subprocess.Popen(["bash", "-c", f'source "$ROOT/bin/run-lib.sh"; {command}', "check-build", *args],
                                env={**self.env, "ROOT": str(self.root)}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def _run_lib(self, command, *args):
        """Run a function of bin/run-lib.sh, and return what it prints."""
        return self._start_lib(command, *args).communicate()[0]
