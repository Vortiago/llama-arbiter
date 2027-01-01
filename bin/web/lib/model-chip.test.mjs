// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { chipOf, chipText } from "./model-chip.js";
import { MARKS } from "./model-mark.js";

const models = [{ name: "a", mark: MARKS[0] }, { name: "b", mark: MARKS[1] }];

test("a chip names the model asked for, in the colour of the one it ran on", () => {
  assert.deepEqual(chipOf({ asked: "current", model: "b", effort: "high" }, models),
    { label: "current", ran: "b", mark: MARKS[1], effort: "high" });
  assert.equal(chipText(chipOf({ asked: "current", model: "b", effort: "high" }, models)), "current (b) high");
  assert.equal(chipText(chipOf({ asked: "a", model: "a" }, models)), "a");
});

test("an older row with no asked model names the one it ran on, and a row with neither has no chip", () => {
  assert.equal(chipOf({ model: "a" }, models)?.label, "a");
  assert.equal(chipOf({}, models), null);
  assert.equal(chipText(null), "");
});

test("a model the page has no mark for has a chip without a colour", () => {
  assert.equal(chipOf({ asked: "current", model: "z" }, models)?.mark, null);
});
