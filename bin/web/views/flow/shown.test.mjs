// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { finishedOf, liveOf, placesOf as placesWith } from "./shown.js";
import { cardOf } from "../../lib/card.js";
import { backend, card, file, on, reads, request, row, said, slot, writes } from "./fixtures.mjs";

const place = { backend: "gpu_a", slot: 0 };
const placesOf = (/** @type {any} */ now, /** @type {string[]} */ kept) => placesWith(now, cardOf(now, 0), kept);

test("a turn that reads: what the cache gave, and how far the rest is", () => {
  const t = liveOf(said({ slots: [reads], live: on(), log: [row("prefill", 12), row("queued", 10)] }), place);
  assert.deepEqual([t?.phase, t?.cached, t?.read, t?.toRead, t?.written, t?.rate], ["read", 100, 40, 100, 0, 20]);
  assert.deepEqual([t?.waited, t?.since, t?.started], [2, 12, "warm slot"]);
});

test("a turn that writes has read its whole prompt", () => {
  const t = liveOf(said({ slots: [writes], live: on() }), place);
  assert.deepEqual([t?.phase, t?.read, t?.toRead, t?.written, t?.limit, t?.rate], ["write", 100, 100, 7, 50, 27]);
});

test("the file that this turn loaded says how it started, and an older file does not", () => {
  const start = (/** @type {any[]} */ files, over = {}) => liveOf(said({ slots: [{ ...reads, ...over }], live: on(), log: [row("prefill", 12)], files }), place)?.started;
  assert.equal(start([file("recalled", 13)]), "recalled");
  assert.equal(start([file("loaded opening", 13)]), "opening");
  assert.equal(start([file("recalled", 11)]), "warm slot");
  assert.equal(start([file("recalled", 13, { slot: 1 })]), "warm slot");
  assert.equal(start([], { cached: 0 }), "cold");
});

test("a turn keeps its key when it finishes, and the next turn of the conversation has another", () => {
  const log = [row("done", 50), row("generate", 20), row("prefill", 12), row("queued", 10)];
  const live = liveOf(said({ slots: [writes], live: on(), log: log.slice(1) }), place);
  const [done] = finishedOf(said({ log, requests: [request()] }), place);
  assert.equal(live?.key, done.key);
  const next = liveOf(said({ slots: [reads], live: on(), log: [row("prefill", 61), row("queued", 60), ...log] }), place);
  assert.notEqual(next?.key, done.key);
});

test("a finished turn: its own numbers, and its copy once there is one", () => {
  const of = (/** @type {any[]} */ files) => finishedOf(said({ requests: [request(), request({ conv: "z/9", slot: 1 })], files }), place);
  const [t, ...others] = of([]);
  assert.equal(others.length, 0);
  assert.deepEqual([t.phase, t.cached, t.read, t.toRead, t.written, t.waited, t.rate, t.saved], ["done", 100, 100, 100, 30, 2, 27.5, null]);
  assert.equal(of([file("parked", 55, { bytes: 9 })])[0].saved, 9);
  assert.equal(of([file("parked", 40)])[0].saved, null);
});

test("each turn that runs has a gate, on whatever backend it runs", () => {
  const two = said({ backends: [backend({ slots_detail: [reads, slot({ id: 1 })] }), backend({ name: "cpu", slots_detail: [writes] })] });
  assert.deepEqual(placesOf(two.now, []).map((p) => p.key), ["gpu_a:0", "cpu:0"]);
});

test("with no turn there is one gate: the last one, while its model is on the card", () => {
  const idle = said({ slots: [slot(), slot({ id: 1 })] }).now;
  assert.deepEqual(placesOf(idle, []).map((p) => p.key), ["gpu_a:0"]);
  assert.deepEqual(placesOf(idle, ["gpu_a:1", "gpu_a:0"]).map((p) => p.key), ["gpu_a:1"]);
  assert.deepEqual(placesOf(idle, ["gpu_b:0"]).map((p) => p.key), ["gpu_a:0"]);
});

test("in a swap the gate is the model that comes", () => {
  assert.deepEqual(placesOf(said({ slots: [writes], card: card({ swap_to: "b" }) }).now, ["gpu_a:0"]).map((p) => p.key), ["gpu_b:0"]);
});
