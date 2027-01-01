// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { aboutLane, runsOf as runsWith, swapsOf, waitsOf } from "./runs-model.js";
import { turnsOf } from "../../lib/turns.js";
import { on, request, row, said } from "./fixtures.mjs";

const parts = (/** @type {any} */ run) => run.parts.map((/** @type {any} */ p) => [p.stage, p.from, p.to]);
/** @param {any} feed @param {number} at @param {number} [keep] seconds of the window, else the sample's */
const runsOf = (feed, at, keep) => {
  const s = said(feed);
  return runsWith(turnsOf(s), at, [], keep ?? s.turns.turns_keep);
};

test("a turn is what it waited, read and wrote", () => {
  const { lanes } = runsOf({ log: [row("done", 50), row("generate", 20), row("prefill", 12), row("queued", 10)] }, 90);
  assert.deepEqual(parts(lanes[0].runs[0]), [["wait", 10, 12], ["read", 12, 20], ["write", 20, 50]]);
});

test("two stages of one moment keep the order of the log, which is newest first", () => {
  const { lanes } = runsOf({ log: [row("done", 50), row("generate", 20), row("prefill", 10), row("queued", 10)] }, 90);
  assert.deepEqual(lanes[0].runs.map(parts), [[["wait", 10, 10], ["read", 10, 20], ["write", 20, 50]]]);
});

test("a turn that runs goes on until now, and the axis with it", () => {
  const { lanes, from, to } = runsOf({ live: on(), log: [row("prefill", 12), row("queued", 10)] }, 90);
  assert.deepEqual([parts(lanes[0].runs[0]), from, to], [[["wait", 10, 12], ["read", 12, 90]], 10, 90]);
});

test("the axis ends with the last turn when none runs, and is never less than a minute", () => {
  const { from, to } = runsOf({ log: [row("done", 50), row("prefill", 45)] }, 5000);
  assert.deepEqual([from, to], [-10, 50]);
});

test("a conversation is one lane, and turns from longer ago than the axis are left out", () => {
  const log = [row("done", 9000, "x/1", 31), row("prefill", 8990, "x/1", 31), row("done", 8950, "y/2"), row("prefill", 8900, "y/2"),
    row("done", 8800, "x/1", 30), row("prefill", 8700, "x/1", 30), row("done", 20), row("prefill", 10)];
  const { lanes, from } = runsOf({ log }, 9100);
  assert.deepEqual(lanes.map((l) => [l.conv, l.runs.length]), [["x/1", 2], ["y/2", 1]]);
  assert.equal(from, 8700);
});

test("the logs of several models come one after the other, not by time", () => {
  const { lanes } = runsOf({ log: [row("done", 20), row("prefill", 10), row("done", 90, "y/2"), row("prefill", 80, "y/2")] }, 100);
  assert.deepEqual(lanes.map((l) => l.conv), ["x/1", "y/2"]);
});

test("each conversation with a run in the window has a lane", () => {
  const log = Array.from({ length: 20 }, (_, i) => [row("done", 10 * i + 5, `c${i}`), row("prefill", 10 * i, `c${i}`)]).flat();
  const { lanes } = runsOf({ log }, 200);
  assert.deepEqual([lanes.length, lanes[0].conv, lanes[19].conv], [20, "c0", "c19"]);
});

test("the window is as long as the router keeps turns", () => {
  const log = [row("done", 500, "y/2"), row("prefill", 350, "y/2"), row("done", 390), row("prefill", 300)];
  const { lanes, from } = runsOf({ log }, 500, 100);
  assert.deepEqual([lanes.map((l) => l.conv), from], [["y/2"], 400]);
});

test("a run has its own turn's request, whatever the time of either", () => {
  const requests = [request({ turn: 30, at: 50, gen_n: 9 }), request({ at: 200, gen_n: 31 })];
  const { lanes } = runsOf({ log: [row("done", 50), row("prefill", 12)], requests }, 90);
  const run = lanes[0].runs.find((r) => r.key === "1");
  assert.equal(run?.request?.gen_n, 31);
});

test("a run has its turn's model, asked model, effort and client", () => {
  const requests = [request({ turn: 1, model: "b", asked: "current", reasoning_effort: "max", client: "opencode" })];
  const { lanes } = runsOf({ log: [row("done", 50), row("prefill", 12)], requests }, 90);
  const { asked, model, effort, client } = lanes[0].runs[0];
  assert.deepEqual({ asked, model, effort, client }, { asked: "current", model: "b", effort: "max", client: "opencode" });
});

test("a live turn has the model and effort its flow rows say", () => {
  const live = on().map((r) => ({ ...r, asked: "a", model: "a", effort: "low" }));
  const { lanes } = runsOf({ live, log: [{ ...row("prefill", 12), model: "a", effort: "low" }] }, 90);
  assert.deepEqual([lanes[0].runs[0].model, lanes[0].runs[0].effort], ["a", "low"]);
});

test("a lane says its last run, and which runs changed model or effort", () => {
  const at = { arrived: undefined, asked: undefined };
  const requests = [request({ ...at, turn: 30, model: "a", reasoning_effort: "high" }), request({ ...at, turn: 31, model: "a", reasoning_effort: "high" }),
    request({ ...at, turn: 32, model: "b", reasoning_effort: "high" }), request({ ...at, turn: 33, model: "b", reasoning_effort: "max" })];
  const log = [30, 31, 32, 33].flatMap((t) => [row("done", t * 10 + 5, "x/1", t), row("prefill", t * 10, "x/1", t)]);
  const { last, changes } = aboutLane(runsOf({ log, requests }, 400).lanes[0]);
  assert.deepEqual([last.key, [...changes]], ["33", ["32", "33"]]);
});

test("a run sums its waits by why", () => {
  const log = [row("done", 50), row("prefill", 30), { ...row("queued", 20), why: "prefill" }, { ...row("queued", 10), why: "turn" },
    { ...row("queued", 5), why: "prefill" }];
  const { lanes } = runsOf({ log }, 90);
  assert.deepEqual(waitsOf(lanes[0].runs[0]), [["prefill", 15], ["turn", 10]]);
});

test("the card's swaps are the ended ones and the one that runs", () => {
  const swaps = [{ from: "a", to: "b", since: 5, until: 9, ok: true }];
  assert.deepEqual(swapsOf(/** @type {any} */ ({ swaps, swap_since: 20 }), 30), [{ from: 5, to: 9 }, { from: 20, to: 30 }]);
  assert.deepEqual(swapsOf(undefined, 30), []);
});
