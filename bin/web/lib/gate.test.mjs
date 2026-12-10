// @ts-check
// The header line for the model gate: which model holds the card, which waits.
import { test } from "node:test";
import assert from "node:assert/strict";
import { gateLine } from "./gate.js";

const base = {
  loaded: "qwen4", models: { qwen4: "qwen4-35b-a3b-mtp", qwen38: "qwen3.8-flash-next-mtp" },
  swapping: false, swap_to: null, waiting: { qwen4: 0, qwen38: 0 },
  oldest_wait: { qwen4: 0, qwen38: 0 }, running: 1, max_wait: 300, swaps: [],
};

test("names the loaded model by its id", () => {
  assert.equal(gateLine(base).text, "model: qwen4-35b-a3b-mtp");
});

test("adds the other model's queue and how long it has waited", () => {
  const s = { ...base, waiting: { qwen4: 0, qwen38: 2 }, oldest_wait: { qwen4: 0, qwen38: 41.6 } };
  assert.equal(gateLine(s).text,
    "model: qwen4-35b-a3b-mtp · waiting: qwen3.8-flash-next-mtp 2 (42 s)");
});

test("a swap in progress names both models", () => {
  const s = { ...base, swapping: true, swap_to: "qwen38" };
  assert.equal(gateLine(s).text,
    "swapping: qwen4-35b-a3b-mtp → qwen3.8-flash-next-mtp");
  assert.equal(gateLine(s).busy, true);
});

test("the tooltip lists the last swaps, newest first", () => {
  const s = { ...base, swaps: [
    { from: "qwen4", to: "qwen38", ok: true, seconds: 21.4, at: "2026-12-10 16:52:15", error: null },
    { from: "qwen38", to: "qwen4", ok: false, seconds: 9, at: "2026-12-10 16:53:00", error: "boom" },
  ] };
  assert.equal(gateLine(s).title,
    "last swaps:\n2026-12-10 16:53:00 qwen38 → qwen4 failed after 9 s: boom\n" +
    "2026-12-10 16:52:15 qwen4 → qwen38 in 21 s");
});

test("no gate, no line", () => {
  assert.equal(gateLine(null), null);
});
