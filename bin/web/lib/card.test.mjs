// @ts-check
// The header line for models that take turns on the card: which model holds
// it, which requests wait for another, a swap in progress.
import { test } from "node:test";
import assert from "node:assert/strict";
import { cardLine } from "./card.js";

const base = {
  models: ["qwen3.8", "qwen4"], loaded: "qwen4", swap_to: null,
  waiting: { "qwen3.8": 0, qwen4: 0 }, oldest_wait: { "qwen3.8": 0, qwen4: 0 },
};

test("names the loaded model", () => {
  assert.deepEqual(cardLine(base), { text: "model: qwen4", busy: false });
});

test("adds the other model's queue and how long it has waited", () => {
  const card = { ...base, waiting: { "qwen3.8": 2, qwen4: 0 }, oldest_wait: { "qwen3.8": 41.6, qwen4: 0 } };
  assert.equal(cardLine(card)?.text, "model: qwen4 · waiting: qwen3.8 2 (42 s)");
});

test("a swap in progress names both models", () => {
  assert.deepEqual(cardLine({ ...base, swap_to: "qwen3.8" }),
    { text: "swapping: qwen4 → qwen3.8", busy: true });
});

test("no card, no line", () => {
  assert.equal(cardLine(undefined), null);
});
