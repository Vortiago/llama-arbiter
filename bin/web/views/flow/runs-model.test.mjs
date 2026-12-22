// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { requestOf, runsOf } from "./runs-model.js";
import { on, request, row } from "./fixtures.mjs";

const parts = (/** @type {any} */ run) => run.parts.map((/** @type {any} */ p) => [p.stage, p.from, p.to]);

test("a turn is what it waited, read and wrote", () => {
  const { lanes } = runsOf({ live: [], log: [row("done", 50), row("generate", 20), row("prefill", 12), row("queued", 10)] }, 90);
  assert.deepEqual(parts(lanes[0].runs[0]), [["wait", 10, 12], ["read", 12, 20], ["write", 20, 50]]);
});

test("two stages of one moment keep the order of the log, which is newest first", () => {
  const { lanes } = runsOf({ live: [], log: [row("done", 50), row("generate", 20), row("prefill", 10), row("queued", 10)] }, 90);
  assert.deepEqual(lanes[0].runs.map(parts), [[["wait", 10, 10], ["read", 10, 20], ["write", 20, 50]]]);
});

test("a turn that runs goes on until now, and the axis with it", () => {
  const { lanes, from, to } = runsOf({ live: on(), log: [row("prefill", 12), row("queued", 10)] }, 90);
  assert.deepEqual([parts(lanes[0].runs[0]), from, to], [[["wait", 10, 12], ["read", 12, 90]], 10, 90]);
});

test("the axis ends with the last turn when none runs, and is never less than a minute", () => {
  const { from, to } = runsOf({ live: [], log: [row("done", 50), row("prefill", 45)] }, 5000);
  assert.deepEqual([from, to], [-10, 50]);
});

test("a conversation is one lane, and turns from longer ago than the axis are left out", () => {
  const log = [row("done", 9000), row("prefill", 8990), row("done", 8950, "y/2"), row("prefill", 8900, "y/2"), row("done", 8800), row("prefill", 8700), row("done", 20), row("prefill", 10)];
  const { lanes, from } = runsOf({ live: [], log }, 9100);
  assert.deepEqual(lanes.map((l) => [l.conv, l.runs.length]), [["x/1", 2], ["y/2", 1]]);
  assert.equal(from, 8700);
});

test("the logs of several models come one after the other, not by time", () => {
  const { lanes } = runsOf({ live: [], log: [row("done", 20), row("prefill", 10), row("done", 90, "y/2"), row("prefill", 80, "y/2")] }, 100);
  assert.deepEqual(lanes.map((l) => l.conv), ["x/1", "y/2"]);
});

test("only the latest conversations fit", () => {
  const log = Array.from({ length: 12 }, (_, i) => [row("done", 10 * i + 5, `c${i}`), row("prefill", 10 * i, `c${i}`)]).flat();
  const { lanes } = runsOf({ live: [], log }, 200);
  assert.deepEqual([lanes.length, lanes[0].conv, lanes[7].conv], [8, "c4", "c11"]);
});

test("a run finds the request that says what it read and wrote", () => {
  const { lanes } = runsOf({ live: [], log: [row("done", 50), row("prefill", 12)] }, 90);
  const requests = [request({ at: 200 }), request({ at: 50.4, gen_n: 31 }), request({ conv: "z", at: 50 })];
  assert.equal(requestOf(lanes[0].runs[0], /** @type {any} */ (requests))?.gen_n, 31);
  assert.equal(requestOf(lanes[0].runs[0], []), null);
});
