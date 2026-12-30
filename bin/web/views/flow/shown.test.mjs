// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { finishedOf, liveOf, placesOf as placesWith } from "./shown.js";
import { cardOf } from "../../lib/card.js";
import { backend, card, file, on, reads, request, row, said, slot, writes } from "./fixtures.mjs";

const place = { backend: "gpu_a", slot: 0 };
const placesOf = (/** @type {any} */ now, /** @type {any[]} */ kept) => placesWith(now, cardOf(now, 0), kept);
const at = (/** @type {string} */ backend, slot = 0) => ({ backend, slot });
const where = (/** @type {any[]} */ places) => places.map((p) => [p.backend, p.slot]);

test("a turn that reads: what the cache gave, and how far the rest is", () => {
  const t = liveOf(said({ slots: [reads], live: on(), log: [row("prefill", 12), row("queued", 10)] }), place);
  assert.deepEqual([t?.phase, t?.cached, t?.read, t?.toRead, t?.written, t?.rate], ["read", 100, 40, 100, 0, 20]);
  assert.deepEqual([t?.waited, t?.since, t?.started], [2, 12, "slot"]);
});

test("a turn that writes has read its whole prompt", () => {
  const t = liveOf(said({ slots: [writes], live: on() }), place);
  assert.deepEqual([t?.phase, t?.read, t?.toRead, t?.written, t?.limit, t?.rate], ["write", 100, 100, 7, 50, 27]);
});

test("a turn that names no conversation is shown in its slot", () => {
  const t = liveOf(said({ slots: [reads], live: on(/** @type {any} */ (null), 9), log: [row("prefill", 12, /** @type {any} */ (null), 9)] }), place);
  assert.deepEqual([t?.key, t?.conv, t?.phase], ["9", "", "read"]);
});

test("a turn in its slot that the router has not said the start of is cold", () => {
  const t = liveOf(said({ slots: [reads], live: on("x/1", 1, null), log: [row("prefill", 12)] }), place);
  assert.equal(t?.started, "cold");
});

test("a turn keeps its key when it finishes, and the next turn of the conversation has another", () => {
  const log = [row("done", 50), row("generate", 20), row("prefill", 12), row("queued", 10)];
  const live = liveOf(said({ slots: [writes], live: on(), log: log.slice(1) }), place);
  const [done] = finishedOf(said({ log, requests: [request()] }), place);
  assert.equal(live?.key, done.key);
  const next = liveOf(said({ slots: [reads], live: on("x/1", 3), log: [row("prefill", 61, "x/1", 3), row("queued", 60, "x/1", 3), ...log] }), place);
  assert.notEqual(next?.key, done.key);
});

test("a finished turn: its own numbers, and its copy once there is one", () => {
  const of = (/** @type {any[]} */ files) => finishedOf(said({ requests: [request(), request({ conv: "z/9", turn: 9, slot: 1 })], files }), place);
  const [t, ...others] = of([]);
  assert.equal(others.length, 0);
  assert.deepEqual([t.phase, t.cached, t.read, t.toRead, t.written, t.waited, t.rate, t.saved], ["done", 100, 100, 100, 30, 2, 27.5, null]);
  assert.equal(of([file("park", 55, { bytes: 9 })])[0].saved, 9);
  assert.equal(of([file("park", 55, { turn: 5 })])[0].saved, null);
});

test("a turn read in one slot and written in another finishes in the slot that wrote it", () => {
  const log = [row("done", 50), { ...row("generate", 20), slot: 1 }, row("prefill", 12)];
  const done = (/** @type {any} */ at) => finishedOf(said({ log, requests: [request({ slot: 1 })] }), at);
  assert.deepEqual([done(place).length, done({ backend: "gpu_a", slot: 1 }).length], [0, 1]);
});

test("each turn that runs has a gate, on whatever backend it runs", () => {
  const two = said({ backends: [backend({ slots_detail: [reads, slot({ id: 1 })] }), backend({ name: "cpu", slots_detail: [writes] })] });
  assert.deepEqual(where(placesOf(two.now, [])), [["gpu_a", 0], ["cpu", 0]]);
});

test("with no turn there is one gate: the last one, while its model is on the card", () => {
  const idle = said({ slots: [slot(), slot({ id: 1 })] }).now;
  assert.deepEqual(where(placesOf(idle, [])), [["gpu_a", 0]]);
  assert.deepEqual(where(placesOf(idle, [at("gpu_a", 1), at("gpu_a")])), [["gpu_a", 1]]);
  assert.deepEqual(where(placesOf(idle, [at("gpu_b")])), [["gpu_a", 0]]);
});

test("in a swap the gate is the model that comes", () => {
  assert.deepEqual(where(placesOf(said({ slots: [writes], card: card({ swap_to: "b" }) }).now, [at("gpu_a")])), [["gpu_b", 0]]);
});
