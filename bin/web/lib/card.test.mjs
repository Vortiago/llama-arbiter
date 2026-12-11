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

// ---------------------------------------------------------------- the queue
import { cardQueue } from "./card.js";

const three = {
  models: ["qwen3.8", "qwen4", "bonsai"], loaded: "qwen3.8", swap_to: null, held: null,
  running: 1, turn: 900, idle: 60, next: null, closes_in: null,
  waiting: { "qwen3.8": 0, qwen4: 0, bonsai: 0 }, oldest_wait: { "qwen3.8": 0, qwen4: 0, bonsai: 0 },
};

test("the queue has a row per model, with its state and its waiting requests", () => {
  const card = { ...three, waiting: { ...three.waiting, qwen4: 2 },
                 oldest_wait: { ...three.oldest_wait, qwen4: 75.4 }, next: "qwen4", closes_in: 524.6 };
  assert.deepEqual(cardQueue(card)?.rows, [
    { model: "qwen3.8", state: "on the card", queued: 0, oldest: 0 },
    { model: "qwen4", state: "swapped out", queued: 2, oldest: 75.4 },
    { model: "bonsai", state: "swapped out", queued: 0, oldest: 0 },
  ]);
});

test("the plan names the next model, and when the card goes to it", () => {
  const card = { ...three, next: "qwen4", closes_in: 524.6 };
  assert.equal(cardQueue(card)?.plan,
    "next: qwen4, once qwen3.8 has had nothing running for 60 s (1 running now), or when its turn ends in 525 s");
});

test("after its turn the loaded model is closed and only its running requests hold the card", () => {
  const card = { ...three, next: "qwen4", closes_in: 0, running: 2 };
  assert.equal(cardQueue(card)?.plan,
    "next: qwen4, qwen3.8's turn is over: it takes no new request and swaps when its 2 running end");
});

test("with no other model waiting there is no plan to swap", () => {
  assert.equal(cardQueue(three)?.plan, "no other model waits: qwen3.8 keeps the card");
});

test("a swap in progress and a hold say so", () => {
  const swapping = cardQueue({ ...three, swap_to: "bonsai" });
  assert.equal(swapping?.plan, "swapping qwen3.8 → bonsai");
  assert.equal(swapping?.rows[2].state, "swapping in");
  const held = cardQueue({ ...three, held: "qwen3.8", next: "qwen4" });
  assert.equal(held?.plan, "held for qwen3.8 (a benchmark): the others wait for its release");
  assert.equal(held?.rows[0].state, "on the card, held");
});

test("no card, no queue", () => {
  assert.equal(cardQueue(undefined), null);
});
