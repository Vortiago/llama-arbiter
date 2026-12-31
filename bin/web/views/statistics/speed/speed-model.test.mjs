// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { windowOf } from "../chart/time-model.js";
import { legendOf, speedOf, tipOf } from "./speed-model.js";
import { MARKS } from "../../../lib/model-mark.js";

process.env.TZ = "UTC";
setLocale("en-GB");
const win = windowOf(/** @type {any} */ ({ range: "hour", start: 0, now: 900 }));
const series = (/** @type {string} */ name, /** @type {number} */ index, /** @type {number[]} */ at, /** @type {(number | null)[]} */ write) =>
  ({ name, mark: MARKS[index], at, write, read: write.map((v) => (v == null ? null : 10 * v)), ctx: [], wait: [], k: [] });
const models = [series("model-a", 0, [10, 20, 30, 310, 320, 610, 620, 630], [10, 20, 30, 40, 50, 60, null, 0]),
  series("model-b", 1, [305, 306, 307], [30, 30, 30])];

test("one scale for all models: p99 of every turn in the range, on a nice step", () => {
  const speed = speedOf(models, win, "write");
  assert.equal(speed.top, 80);
  assert.deepEqual(speed.ticks, [0, 20, 40, 60, 80]);
  assert.equal(speedOf(models, win, "read").top, 800);
});

test("every turn with a rate is a dot", () => {
  const [, b] = speedOf(models, win, "write").models;
  assert.deepEqual(b.dots, [[338.9, 187.5], [340, 187.5], [341.1, 187.5]]);
  assert.deepEqual([b.colour, b.shape], ["var(--model-2)", "square"]);
});

test("a median for each bucket, and a bucket of fewer than three turns breaks the line", () => {
  const [a, b] = speedOf(models, win, "write").models;
  assert.deepEqual([a.meds, a.ns], [[20, 50, 60], [3, 2, 1]]);
  assert.equal(a.line, "M166.7 225.0h0.01");
  assert.equal(b.line, "M500.0 187.5h0.01");
  assert.deepEqual([a.median, a.n, b.median, b.n], [40, 6, 30, 3]);
});

test("the legend says each model's median and turns", () => {
  assert.deepEqual(legendOf(speedOf(models, win, "write")), [
    { name: "model-a", colour: "var(--model-1)", shape: "circle", median: "40.0", turns: "6 turns" },
    { name: "model-b", colour: "var(--model-2)", shape: "square", median: "30.0", turns: "3 turns" }]);
});

test("a bucket's tooltip: its time, and each shown model's median and turns", () => {
  const speed = speedOf(models, win, "write");
  assert.deepEqual(tipOf(speed, win, 1, new Set(["model-a"])), { label: "Thu 1 Jan, 00:05–00:10",
    rows: [{ name: "model-b", colour: "var(--model-2)", shape: "square", value: "median 30.0 · 3 turns" }],
    marks: [{ x: 0.5, y: 0.375, colour: "var(--model-2)", shape: "square" }] });
  assert.deepEqual(tipOf(speedOf([models[1]], win, "write"), win, 0, new Set()).rows,
    [{ name: "model-b", colour: "var(--model-2)", shape: "square", value: "–" }]);
});

test("no turns in the range still has a scale", () => {
  const speed = speedOf([series("model-a", 0, [], [])], win, "write");
  assert.equal(speed.top, 1.25);
  assert.deepEqual([speed.models[0].dots, speed.models[0].median], [[], null]);
});
