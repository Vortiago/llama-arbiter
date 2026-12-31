// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { cardGate, readCard } from "./card-gate.js";
import { feed } from "../testing/feed.mjs";
import { marksOf } from "./model-mark.js";

const sample = feed().now;
/** The sample's idle slot and its backend, with one slot. */
const slot = (over = {}) => ({ ...sample.backends[0].slots_detail[0], ...over });
const backend = (over = {}) => ({ ...sample.backends[0], slots_detail: [slot()], ...over });
const card = (over = {}) => ({ ...sample.card, usual_swap: { b: 100 }, ...over });
const now = (over = {}) => /** @type {any} */ ({ ...sample, backends: [backend(), sample.backends[1]],
  card: card(), flow: { live: [], log: [] }, ...over });
const slots = (/** @type {any[]} */ detail) => ({ backends: [backend({ slots_detail: detail })] });
const gateOf = (/** @type {any} */ n, link = true, at = 0) => cardGate(readCard(n, link, at));
/** The colour the sample's model has on the dashboard. */
const colourOf = (/** @type {string} */ name) => marksOf(sample.models).get(name)?.colour;

test("an idle card shows its model and no work", () => {
  assert.deepEqual(gateOf(now()),
    { mode: "idle", model: "a", colour: colourOf("a"), figure: "0", unit: "tok/s", arc: 0, turn: 0, rain: 0, lit: 7, locked: 7, spin: 0.8, swapping: false });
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
  assert.deepEqual([g.mode, g.model, g.figure, g.unit, g.arc], ["swap", "b", "25", "of 100 s", 0.25]);
  assert.deepEqual([g.lit, g.locked, g.spin, g.swapping], [1, 2, 6, true]);
});

test("a short swap spins the ring a seventh of its usual time to each glyph", () => {
  const g = gateOf(now({ card: card({ swap_to: "b", swap_since: 10, usual_swap: { b: 14 } }) }), true, 35);
  assert.deepEqual([g.lit, g.locked, g.spin], [6, 7, 1.6]);
});

test("a card hold draws what is left of it", () => {
  const g = gateOf(now({ card: card({ held: "a", hold_since: 0, hold_until: 1000 }) }), true, 250);
  assert.deepEqual([g.mode, g.arc], ["hold", 0.75]);
});

test("with no stream the card is down, even in a swap", () => {
  const read = readCard(now({ card: card({ swap_to: "b", swap_since: 10 }) }), false, 35);
  assert.deepEqual([read.state.mode, read.state.word, read.state.rate], ["down", "Offline", null]);
  assert.deepEqual(cardGate(read), { mode: "down", model: "b", colour: colourOf("b"), figure: "–", unit: "", arc: 0, turn: 0, rain: 0,
    lit: 0, locked: 0, spin: 0.8, swapping: false });
});

test("the chevrons take the colour of the model on the card, and in a swap of the model that loads", () => {
  assert.equal(gateOf(now()).colour, colourOf("a"));
  assert.equal(gateOf(now({ card: card({ swap_to: "b", swap_since: 10 }) }), true, 35).colour, colourOf("b"));
});

test("a model with no colour of its own leaves the chevrons in the gate's colour", () => {
  const models = [...sample.models, ..."cdefghi".split("").map((name) => ({ name, default: false, backends: [], up: false }))];
  assert.equal(gateOf(now({ models, card: card({ swap_to: "i", swap_since: 10 }) }), true, 35).colour, null);
});
