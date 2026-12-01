"""A stub llama-server for the gencap tests: health, slots, and /completion.

It takes the flags gencap starts a backend with and reads --port alone. A slot
that was restored reads 3 prompt tokens. Any other slot reads the whole depth,
as a real backend does when a restore did not work. STUB_FORGET=1 makes every
restore fail that way. A request with no slot is a reader's: it reads
READ_TOKENS at READ_TOK_S, and GET /slots reports its progress. With
STUB_BATCH_SECONDS set, GET /slots answers only at the end of a batch of
that length, as a real server answers between two batches. Each event goes
as one JSON line to the file STUB_LOG names, with the pid files of STUB_PID_DIR
as they are at that moment.
"""
import http.server
import json
import os
import sys
import time
import urllib.parse

DEPTH_TOKENS = 100000
MS_PER_TOKEN = 5
READ_TOKENS = 2000
READ_TOK_S = 50.0


def port_of(argv):
    return int(argv[argv.index("--port") + 1])


class Handler(http.server.BaseHTTPRequestHandler):
    # Written by slot actions and completions, read by completions.
    restored = {}
    # Written when a reader's read starts, read by GET /slots.
    read = {"task": 0, "started": None}

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/slots":
            self.answer([self.slot_view()])
        else:
            self.answer({"status": "ok"})

    def slot_view(self):
        if self.read["started"] is None:
            return {"id": 0, "is_processing": False}
        batch = float(os.environ.get("STUB_BATCH_SECONDS", "0"))
        elapsed = time.monotonic() - self.read["started"]
        if batch:
            elapsed = batch * (int(elapsed / batch) + 1)
            time.sleep(max(0.0, self.read["started"] + elapsed - time.monotonic()))
        processed = min(READ_TOKENS, int(READ_TOK_S * elapsed))
        return {"id": 0, "is_processing": True, "id_task": self.read["task"],
                "n_prompt_tokens_processed": processed}

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if url.path.startswith("/slots/"):
            action = urllib.parse.parse_qs(url.query)["action"][0]
            self.answer(self.slot_action(int(url.path.split("/")[2]), action))
        else:
            self.answer(self.completion(body))

    def slot_action(self, slot, action):
        self.restored[slot] = action == "restore" and os.environ.get("STUB_FORGET") != "1"
        note({"event": action, "slot": slot})
        return {"id_slot": slot}

    def completion(self, body):
        slot = body.get("id_slot")
        if slot is None:
            self.read.update(task=self.read["task"] + 1, started=time.monotonic())
            time.sleep(READ_TOKENS / READ_TOK_S)
            return {"timings": {"prompt_n": READ_TOKENS, "prompt_per_second": READ_TOK_S}}
        read = 3 if self.restored.get(slot) else DEPTH_TOKENS
        self.restored[slot] = False
        predicted = body["n_predict"]
        time.sleep(predicted * MS_PER_TOKEN / 1000)
        note({"event": "completion", "slot": slot, "seed": body["seed"]})
        return {"timings": {"prompt_n": read, "predicted_n": predicted,
                            "predicted_ms": predicted * MS_PER_TOKEN,
                            "predicted_per_second": 1000 / MS_PER_TOKEN,
                            "draft_n": predicted, "draft_n_accepted": predicted // 2,
                            "gen_steps": predicted // 2}}

    def answer(self, reply):
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def note(event):
    event.update({"port": PORT, "pids": sorted(os.listdir(os.environ["STUB_PID_DIR"]))})
    with open(os.environ["STUB_LOG"], "a") as log:
        log.write(json.dumps(event) + "\n")


PORT = port_of(sys.argv)

if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
