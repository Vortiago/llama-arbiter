// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { colourOf, dotsOf, linePath, p99, quantile, scaleOf, secondsText, shapeOf, shapePath, tickText } from "./chart-model.js";
import { MARKS } from "../../../lib/model-mark.js";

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

test("every turn is a dot in the graph's units, cut at the top", () => {
  assert.deepEqual(dotsOf([[0, 0], [0.5, 50], [1, 200]], 100), [[0, 300], [500, 150], [1000, 0]]);
  assert.deepEqual(dotsOf([], 100), []);
});

test("each dot in its model's shape, in pixels, so a wide graph does not stretch it", () => {
  const at = /** @type {[number, number][]} */ ([[500, 150]]);
  assert.equal(shapePath("square", at, 2000, 300), "M997.0 147.0h6v6h-6Z");
  assert.equal(shapePath("circle", at, 1000, 600), "M497.0 300.0a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z");
  assert.equal(shapePath("triangle", at, 1000, 300), "M500.0 146.4l3.6 6.3h-7.2Z");
  assert.equal(shapePath("diamond", at, 1000, 300), "M500.0 146.1l3.9 3.9l-3.9 3.9l-3.9 -3.9Z");
  assert.equal(shapePath("down", at, 1000, 300), "M500.0 153.6l3.6 -6.3h-7.2Z");
  assert.equal(shapePath("plus", at, 1000, 300), "M498.8 146.5h2.4v2.3h2.3v2.4h-2.3v2.3h-2.4v-2.3h-2.3v-2.4h2.3Z");
  assert.equal(shapePath("pentagon", at, 1000, 300), "M500.0 146.4l3.4 2.5l-1.3 4h-4.2l-1.3 -4Z");
  assert.equal(shapePath("star", at, 1000, 300), "M500.0 146.0l.9 2.7l2.9 .1l-2.3 1.7l.9 2.7l-2.4 -1.6l-2.4 1.6l.9 -2.7l-2.3 -1.7l2.9 -.1Z");
  assert.equal(shapePath("circle", [], 1000, 300), "");
});

test("a line breaks where a point is missing, and a lone point is a dot", () => {
  assert.equal(linePath([[0, 10], [0.1, 20], null, [0.3, 0]], 20), "M0.0 150.0L100.0 0.0M300.0 300.0h0.01");
  assert.equal(linePath([null, [0.2, 10], null], 20), "M200.0 150.0h0.01");
  assert.equal(linePath([null], 20), "");
});

test("a model's colour and shape are its mark, and one with no mark is drawn in ink, not grey", () => {
  const marks = [...MARKS, null];
  assert.deepEqual(marks.map(colourOf), [...MARKS.map((_, i) => `var(--model-${i + 1})`), "var(--ink)"]);
  assert.deepEqual(marks.map(shapeOf), ["circle", "square", "triangle", "diamond", "down", "plus", "pentagon", "star", "circle"]);
});

test("ticks and seconds are written short", () => {
  assert.deepEqual([0, 2.5, 1000].map(tickText), ["0", "2.5", "1,000"]);
  assert.deepEqual([0.34, 4, 12.6, null].map(secondsText), ["0.3 s", "4.0 s", "13 s", "–"]);
});
