// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { endedOf, turnsOf } from "./turns.js";
import { feed } from "../testing/feed.mjs";

const byId = (/** @type {any} */ said) => new Map(turnsOf(said).map((t) => [t.id, t]));

test("the sample: one turn that ended, and one that reads, newest first", () => {
  assert.deepEqual(turnsOf(feed()).map((t) => [t.id, t.conv, t.stage]), [[2, "y/2", "prefill"], [1, "x/1", "done"]]);
});

test("a turn that ended: its request, its wait, its slot and its copy", () => {
  const t = byId(feed()).get(1);
  assert.deepEqual([t?.request?.gen_n, t?.waited, t?.started, t?.since, t?.saved, t?.work],
    [30, 2, "slot", 41, 5, null]);
  assert.deepEqual(t?.places, [{ backend: "gpu_a", slot: 0 }]);
  assert.deepEqual(t?.steps.map((s) => [s.stage, s.why]), [["queued", null], ["queued", "prefill"], ["prefill", null], ["done", null]]);
});

test("a turn says the model it asked for, the one it ran on, its effort and its client", () => {
  const t = byId(feed()).get(1);
  assert.deepEqual([t?.asked, t?.model, t?.effort, t?.client], ["a", "a", "high", "opencode"]);
});

test("a turn that runs says them from its flow rows, before its request row is written", () => {
  const t = byId(feed()).get(2);
  assert.deepEqual([t?.asked, t?.model, t?.effort, t?.client], ["current", "a", "high", "opencode"]);
});

test("a turn that reads: its slot's numbers, its wait, and how it started", () => {
  const t = byId(feed()).get(2);
  assert.deepEqual([t?.work?.read, t?.work?.left, t?.waited, t?.started, t?.since, t?.request, t?.saved],
    [40, 60, 1, "recall", 61, null, null]);
  assert.deepEqual(t?.places, [{ backend: "gpu_a", slot: 1 }]);
});

test("a turn joins only the parts that name it, whatever their time or name", () => {
  const said = feed();
  const [request] = said.turns.recent_requests, [, park] = said.turns.recent_files;
  said.turns.recent_requests.unshift({ ...request, turn: 7, gen_n: 99 });
  said.turns.recent_files.unshift({ ...park, turn: 7, bytes: 99 });
  const t = byId(said).get(1);
  assert.deepEqual([t?.request?.gen_n, t?.saved], [30, 5]);
  assert.deepEqual([byId(said).get(7)?.request?.gen_n, byId(said).get(7)?.saved], [99, 99]);
});

test("a turn reads and writes in one slot, so it is in one place", () => {
  const said = feed();
  const live = { ...said.now.flow.live[0], stage: "generate" };
  said.now.flow.live = [live];
  said.turns.flow_log.unshift({ ...said.turns.flow_log[0], stage: "generate", at: 70 });
  const t = byId(said).get(2);
  assert.equal(t?.stage, "generate");
  assert.deepEqual(t?.places, [{ backend: "gpu_a", slot: 1 }]);
});

test("a finished turn is in the place its request names", () => {
  const said = feed();
  said.turns.recent_requests.unshift({ ...said.turns.recent_requests[0], turn: 7, backend: "gpu_b", slot: 0 });
  assert.deepEqual(byId(said).get(7)?.places, [{ backend: "gpu_b", slot: 0 }]);
});

test("a turn that waits has no slot yet", () => {
  const said = feed();
  said.now.flow.live = [{ ...said.now.flow.live[0], stage: "queued", backend: null, slot: null }];
  said.turns.flow_log = said.turns.flow_log.slice(1);
  said.now.backends[0].slots_detail[1].turn = null;
  const t = byId(said).get(2);
  assert.deepEqual([t?.stage, t?.since, t?.waited, t?.work, t?.places], ["waiting", null, null, null, []]);
});

test("a live turn's start is its row's, and a file in its slot does not change it", () => {
  const said = feed();
  said.now.flow.live[0].started = "opening";
  assert.equal(byId(said).get(2)?.started, "opening");
  said.now.flow.live[0].started = null;
  assert.equal(byId(said).get(2)?.started, null);
});

test("a busy slot that names no turn is no turn", () => {
  const said = feed();
  said.now.backends[0].slots_detail[0] = { ...said.now.backends[0].slots_detail[1], id: 0, turn: null };
  assert.deepEqual(turnsOf(said).map((t) => t.id), [2, 1]);
});

test("a turn that names no conversation is a turn, by its number", () => {
  const said = feed();
  for (const r of [...said.now.flow.live, ...said.turns.flow_log]) if (r.turn === 2) r.conv = null;
  const t = byId(said).get(2);
  assert.deepEqual([t?.conv, t?.stage, t?.work?.read], ["", "prefill", 40]);
});

test("a turn whose steps the log has let go keeps the slot its request names", () => {
  const said = feed();
  said.turns.flow_log = said.turns.flow_log.filter((/** @type {any} */ r) => r.turn !== 1);
  assert.deepEqual(byId(said).get(1)?.places, [{ backend: "gpu_a", slot: 0 }]);
});

test("the turns that ended, the last to end first", () => {
  const said = feed();
  const [request] = said.turns.recent_requests;
  said.turns.recent_requests.unshift({ ...request, turn: 0, at: 70 });
  assert.deepEqual(endedOf(said).map((t) => t.id), [0, 1]);
});
