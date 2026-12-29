// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { moves } from "./moves.js";

const card = (over = {}) => ({ swap_to: null, held: null, hold_until: null, waiting: { a: 0, b: 0 }, ...over });
const now = (over = {}) => /** @type {any} */ ({ backends: [], card: card(), flow: { live: [], log: [] }, waiting: 0, ...over });

test("nothing moves on a quiet router", () => {
  assert.equal(moves(now()), false);
  assert.equal(moves(now({ card: undefined, flow: undefined, waiting: undefined })), false);
});

test("a swap, a card hold, a live run or a wait moves with the clock", () => {
  assert.equal(moves(now({ card: card({ swap_to: "b" }) })), true);
  assert.equal(moves(now({ card: card({ held: "a", hold_until: 1800 }) })), true);
  assert.equal(moves(now({ flow: { live: [{ conv: "x", stage: "prefill", backend: "gpu", slot: 0 }], log: [] } })), true);
  assert.equal(moves(now({ waiting: 1 })), true);
  assert.equal(moves(now({ card: card({ waiting: { a: 0, b: 2 } }) })), true);
});

test("a card hold that waits for the card has no end, and does not move", () => {
  assert.equal(moves(now({ card: card({ held: "a" }) })), false);
});
