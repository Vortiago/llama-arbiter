// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { cardGate, readCard } from "./card-gate.js";

const slot = (over = {}) => ({ id: 0, busy: false, phase: "idle", prompt: 0, done: 0, cached: 0,
  decoded: 0, whole: null, limit: null, pp_rate: null, tg_rate: null, ...over });
const backend = (over = {}) => ({ name: "gpu_a", url: "", model: "a", slots: 1, n_ctx: 1000, busy: 0,
  up: true, served: 0, active: 0, draining: false, down_reason: null, prefill: true, generate: true,
  node: 0, slots_detail: [slot()], ...over });
const card = (over = {}) => ({ models: ["a", "b"], loaded: "a", swap_to: null, held: null,
  swap_since: null, hold_since: null, hold_until: null, hold_seconds: 1800, usual_swap: { b: 100 },
  running: 0, card_time: 900, idle: 60, next: null, closes_in: null,
  waiting: { a: 0, b: 0 }, oldest_wait: { a: 0, b: 0 }, ...over });
const now = (over = {}) => /** @type {any} */ ({ backends: [backend(), backend({ name: "gpu_b", model: "b", up: false })],
  models: [{ name: "a", default: true }, { name: "b", default: false }],
  card: card(), flow: { live: [], log: [] }, ...over });
const slots = (/** @type {any[]} */ detail) => ({ backends: [backend({ slots_detail: detail })] });
const gateOf = (/** @type {any} */ n, link = true, at = 0) => cardGate(readCard(n, link, at));

test("an idle card shows its model and no work", () => {
  assert.deepEqual(gateOf(now()),
    { mode: "idle", model: "a", figure: "0", unit: "tok/s", arc: 0, turn: 0, rain: 0, swap: null });
});

test("a writing card rains at its write rate", () => {
  const g = gateOf(now(slots([slot({ busy: true, phase: "generating", whole: 200, cached: 190, done: 10, tg_rate: 27 })])));
  assert.deepEqual([g.mode, g.figure, g.rain, g.arc], ["write", "27.0", 27, 0]);
});

test("a reading card draws how much of the prompt it has read", () => {
  const g = gateOf(now(slots([slot({ busy: true, phase: "reading", whole: 200, cached: 100, done: 40, prompt: 60, pp_rate: 300 })])));
  assert.deepEqual([g.mode, g.figure, g.rain, g.arc], ["read", "300", 0, 0.7]);
});

test("a swap shows its time so far, of the usual time, and how far it is", () => {
  const g = gateOf(now({ card: card({ swap_to: "b", swap_since: 10 }) }), true, 35);
  assert.deepEqual([g.mode, g.model, g.figure, g.unit, g.arc, g.swap], ["swap", "b", "25 s", "of 100 s", 0.25, { sofar: 25, usual: 100, share: 0.25 }]);
});

test("a card hold draws what is left of it", () => {
  const g = gateOf(now({ card: card({ held: "a", hold_since: 0, hold_until: 1000 }) }), true, 250);
  assert.deepEqual([g.mode, g.arc], ["hold", 0.75]);
});

test("with no stream the card is down, even in a swap", () => {
  const read = readCard(now({ card: card({ swap_to: "b", swap_since: 10 }) }), false, 35);
  assert.deepEqual([read.state.mode, read.state.word, read.state.rate], ["down", "Offline", null]);
  assert.deepEqual(cardGate(read), { mode: "down", model: "b", figure: "–", unit: "", arc: 0, turn: 0, rain: 0, swap: null });
});
