// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { waitOf } from "./wait.js";

const now = (over = {}) => /** @type {any} */ ({ backends: [], card: { models: ["a", "b"], loaded: "a", swap_to: null, swap_since: null, held: null, ...over } });

test("a model on the card, or a router without card turns, waits for nothing", () => {
  assert.equal(waitOf(now(), "a", 100, 0, 200), null);
  assert.equal(waitOf(/** @type {any} */ ({ backends: [] }), "a", 100, 0, 200), null);
});

test("another model has the card", () => {
  assert.deepEqual(waitOf(now(), "b", 68, 100, 178), { word: "Waiting", says: "1 min 18 s", why: "card busy", lit: 0 });
  assert.equal(waitOf(now({ held: "a" }), "b", 68, 100, 178)?.why, "card reserved");
});

test("the swap to it runs: how far, and that share of its address", () => {
  const swap = now({ swap_to: "b", swap_since: 200 });
  assert.deepEqual(waitOf(swap, "b", 68, 100, 229), { word: "Swapping", says: "29 of 68 s", why: "", lit: 2 });
  assert.deepEqual(waitOf(swap, "b", null, 100, 229), { word: "Swapping", says: "29 s", why: "", lit: 0 });
});

test("a swap to a third model is still a wait", () => {
  assert.equal(waitOf(now({ swap_to: "c", swap_since: 200 }), "b", 68, 100, 229)?.word, "Waiting");
});

test("the model on the card is being swapped away", () => {
  assert.equal(waitOf(now({ swap_to: "b", swap_since: 200 }), "a", 68, 100, 229)?.word, "Waiting");
});
