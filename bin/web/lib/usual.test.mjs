// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { usualTimes } from "./usual.js";

test("the median of the swaps to each model, without the failed ones", () => {
  const to = (/** @type {string} */ model, /** @type {number} */ seconds, ok = true) =>
    ({ from: "x", to: model, ok, seconds, ts: 0, error: null });
  assert.deepEqual([...usualTimes([to("a", 90), to("a", 100), to("a", 110), to("b", 30), to("b", 1, false)])],
    [["a", 100], ["b", 30]]);
  assert.equal(usualTimes([]).size, 0);
});
