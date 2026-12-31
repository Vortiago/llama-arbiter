// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { colourOf, dotPath, linePath, p99, quantile, scaleOf, secondsText, shapeOf, tickText } from "./chart-model.js";

setLocale("en");

test("a quantile is the value at the nearest rank", () => {
  assert.equal(quantile([1, 2, 3, 4], 0.5), 3);
  assert.equal(quantile([1, 2, 3, 4, 5], 0.5), 3);
  assert.equal(quantile([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], 0.9), 90);
  assert.equal(quantile([], 0.5), null);
});

test("the top of a scale is p99 and a twentieth more, on a nice step", () => {
  const values = Array.from({ length: 100 }, (_, i) => i + 1);
  assert.equal(p99(values), 99);
  assert.deepEqual(scaleOf(99), { top: 125, ticks: [0, 25, 50, 75, 100, 125] });
  assert.deepEqual(scaleOf(10), { top: 12.5, ticks: [0, 2.5, 5, 7.5, 10, 12.5] });
  assert.deepEqual(scaleOf(0.3), { top: 0.4, ticks: [0, 0.1, 0.2, 0.3, 0.4] });
  assert.equal(p99([]), null);
});

test("every turn is a dot, cut at the top", () => {
  assert.equal(dotPath([[0, 0], [0.5, 50], [1, 200]], 100), "M0.0 300.0h0.01M500.0 150.0h0.01M1000.0 0.0h0.01");
  assert.equal(dotPath([], 100), "");
});

test("a line breaks where a point is missing, and a lone point is a dot", () => {
  assert.equal(linePath([[0, 10], [0.1, 20], null, [0.3, 0]], 20), "M0.0 150.0L100.0 0.0M300.0 300.0h0.01");
  assert.equal(linePath([null, [0.2, 10], null], 20), "M200.0 150.0h0.01");
  assert.equal(linePath([null], 20), "");
});

test("a model's colour and shape are its mark, and a fifth with no mark is drawn in ink, not grey", () => {
  assert.deepEqual([0, 1, 2, 3, 4].map(colourOf), ["var(--model-1)", "var(--model-2)", "var(--model-3)", "var(--model-4)", "var(--ink)"]);
  assert.deepEqual([0, 1, 2, 3, 4].map(shapeOf), ["circle", "square", "triangle", "diamond", "circle"]);
});

test("ticks and seconds are written short", () => {
  assert.deepEqual([0, 2.5, 1000].map(tickText), ["0", "2.5", "1,000"]);
  assert.deepEqual([0.34, 4, 12.6, null].map(secondsText), ["0.3 s", "4.0 s", "13 s", "–"]);
});
