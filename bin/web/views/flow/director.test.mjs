// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { createDirector, MOVE_SECONDS } from "./director.js";
import { file, on, reads, request, row, said, writes } from "./fixtures.mjs";

const place = { backend: "gpu_a", slot: 0 };
const aLog = [row("done", 50), row("generate", 20), row("prefill", 12)];
const bLog = [row("prefill", 60, "y/2"), row("queued", 59, "y/2"), ...aLog];
const aDone = { log: aLog, requests: [request()] };
const bReads = { slots: [reads], live: on("y/2"), log: bLog, requests: [request()] };

test("files from before the page opened are not played", () => {
  const d = createDirector(place);
  const s = d(said({ slots: [reads], live: on(), log: [row("prefill", 12)], files: [file("recalled", 13)] }), 14);
  assert.deepEqual([s.shown?.conv, s.move, s.joined], ["x/1", null, true]);
});

test("a recalled copy plays with the turn that loads it, then the turn goes on", () => {
  const d = createDirector(place);
  d(said(), 10);
  const now = said({ slots: [reads], live: on(), log: [row("prefill", 12)], files: [file("recalled", 13)] });
  const s = d(now, 14);
  assert.deepEqual([s.shown?.conv, s.move?.did, s.move?.k, s.joined], ["x/1", "recalled", 0, false]);
  assert.equal(d(now, 14 + MOVE_SECONDS / 2).move?.k, 0.5);
  assert.equal(d(now, 14 + MOVE_SECONDS).move, null);
});

test("the old turn's reply is saved before the next turn shows, then that turn's copy loads", () => {
  const d = createDirector(place);
  assert.equal(d(said(aDone), 51).shown?.conv, "x/1");
  const now = said({ ...bReads, files: [file("recalled", 62, { name: "y" }), file("parked", 61)] });
  assert.deepEqual([d(now, 63).shown?.conv, d(now, 63).move?.did], ["x/1", "parked"]);
  const next = d(now, 63 + MOVE_SECONDS);
  assert.deepEqual([next.shown?.conv, next.move?.did], ["y/2", "recalled"]);
  assert.deepEqual([d(now, 63 + 2 * MOVE_SECONDS).shown?.conv, d(now, 63 + 2 * MOVE_SECONDS).move], ["y/2", null]);
});

test("the turn that is saved shows its last numbers, though it ended between two looks", () => {
  const d = createDirector(place);
  d(said({ slots: [writes], live: on(), log: aLog.slice(1) }), 49);
  const s = d(said({ ...bReads, files: [file("parked", 61)] }), 62);
  assert.deepEqual([s.shown?.conv, s.shown?.phase, s.shown?.written], ["x/1", "done", 30]);
});

test("a copy waits until its turn is in the slot, and is dropped when none comes", () => {
  const d = createDirector(place);
  d(said(aDone), 51);
  const files = [file("recalled", 60)];
  assert.deepEqual([d(said({ ...aDone, files }), 61).move, d(said({ ...aDone, files }), 61).shown?.conv], [null, "x/1"]);
  assert.equal(d(said({ ...bReads, files }), 62).move?.did, "recalled");
  const e = createDirector(place);
  e(said(aDone), 51);
  e(said({ ...aDone, files }), 61);
  assert.equal(e(said({ ...bReads, files }), 99).move, null);
});

test("another slot's files are not this gate's", () => {
  const d = createDirector(place);
  d(said(), 10);
  assert.equal(d(said({ slots: [reads], live: on(), files: [file("recalled", 13, { slot: 1 })] }), 14).move, null);
});
