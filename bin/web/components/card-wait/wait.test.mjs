// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { cardOf } from "../../lib/card.js";
import { waitOf } from "./wait.js";

const now = (over = {}) => /** @type {any} */ ({ backends: [], models: [{ name: "a" }, { name: "b" }, { name: "c" }],
  card: { models: ["a", "b", "c"], loaded: "a", swap_to: null, swap_since: null, held: null, hold_since: null,
    hold_until: null, hold_seconds: 1800, usual_swap: { b: 68 }, waiting: {}, oldest_wait: {}, ...over } });
const wait = (/** @type {any} */ n, /** @type {string} */ model, /** @type {number} */ since, /** @type {number} */ at) =>
  waitOf(cardOf(n, at), model, since, at);

test("a model on the card, or a router without card turns, waits for nothing", () => {
  assert.equal(wait(now(), "a", 0, 200), null);
  assert.equal(wait(now({ held: "a" }), "a", 0, 200), null);
  assert.equal(wait(/** @type {any} */ ({ backends: [] }), "a", 0, 200), null);
});

test("another model has the card", () => {
  assert.deepEqual(wait(now(), "b", 100, 178), { word: "Waiting", says: "1 min 18 s", why: "card busy", lit: 0 });
  assert.equal(wait(now({ held: "a" }), "b", 100, 178)?.why, "card held");
});

test("the swap to it runs: how far, and that share of its address", () => {
  assert.deepEqual(wait(now({ swap_to: "b", swap_since: 200 }), "b", 100, 229), { word: "Swapping", says: "29 of 68 s", why: "", lit: 2 });
  assert.deepEqual(wait(now({ swap_to: "b", swap_since: 200, usual_swap: {} }), "b", 100, 229), { word: "Swapping", says: "29 s", why: "", lit: 0 });
});

test("a swap to a third model is still a wait", () => {
  assert.equal(wait(now({ swap_to: "c", swap_since: 200 }), "b", 100, 229)?.word, "Waiting");
});

test("the model on the card is being swapped away", () => {
  assert.equal(wait(now({ swap_to: "b", swap_since: 200 }), "a", 100, 229)?.word, "Waiting");
});
