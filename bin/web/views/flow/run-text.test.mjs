// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { describe } from "./run-text.js";
import { MARKS } from "../../lib/model-mark.js";

const models = [{ name: "b", mark: MARKS[1] }];
/** @param {any} over @returns {any} */
const run = (over) => ({ key: "1", conv: "x/1", from: 0, to: 40, asked: "current", model: "b", effort: "high", client: "opencode",
  parts: [{ stage: "wait", why: "prefill", from: 0, to: 3 }, { stage: "wait", why: "recall", from: 3, to: 4.25 },
    { stage: "read", why: null, from: 4.25, to: 20 }, { stage: "write", why: null, from: 20, to: 40 }],
  request: { read: 1000, pre_ms: 2000, reused: 500, started: "recall", gen_n: 300, tg: 27.5 }, ...over });

test("a picked run says its model, its waits by why, what it read and wrote and how fast", () => {
  const said = describe(run({}), models).split(", ");
  assert.deepEqual([said[0], said[1], said[2]], ["x/1", "current (b) high", "opencode"]);
  assert.deepEqual(said.slice(4), ["slot busy 3.0 s", "recall 1.3 s", "read 1,000 at 500 tok/s", "reused 500 from recall",
    "wrote 300 at 27.5 tok/s", "took 40 s"]);
});

test("a run that read all of its prompt says so, and one with no request yet says what it has", () => {
  assert.ok(describe(run({ request: { started: "cold", read: 9 } }), models).includes(", cold,"));
  assert.ok(describe(run({ request: null, client: null }), models).endsWith("read 1.3 s".replace("read", "recall") + ", took 40 s"));
});
