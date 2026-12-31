// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { MARKS, colourOf, markFor, markIn, shapeOf } from "./model-mark.js";

test("eight colours, each with its own shape, none of them grey", () => {
  assert.equal(MARKS.length, 8);
  assert.equal(new Set(MARKS.map((m) => m.shape)).size, 8);
  assert.equal(new Set(MARKS.map((m) => m.colour)).size, 8);
  assert.ok(MARKS.every((m) => !/gr[ae]y/.test(m.name)));
});

test("a colour the router names has its mark, and another has none", () => {
  assert.equal(markFor("red"), MARKS[7]);
  assert.equal(markFor(null), null);
  assert.equal(markFor("grey"), null);
});

test("a chart draws a model in its mark's colour and shape, and one with no mark in ink, not grey", () => {
  const marks = [...MARKS, null];
  assert.deepEqual(marks.map(colourOf), [...MARKS.map((_, i) => `var(--model-${i + 1})`), "var(--ink)"]);
  assert.deepEqual(marks.map(shapeOf), ["circle", "square", "triangle", "diamond", "down", "plus", "pentagon", "star", "circle"]);
});

test("a model's mark is found by its name", () => {
  const models = [{ name: "alpha", mark: MARKS[3] }, { name: "beta", mark: null }];
  assert.equal(markIn(models, "alpha"), MARKS[3]);
  assert.equal(markIn(models, "beta"), null);
  assert.equal(markIn(models, "other"), null);
});
