// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { windowOf } from "../chart/time-model.js";
import { tipOf, waitOf } from "./wait-model.js";

process.env.TZ = "UTC";
setLocale("en-GB");
const win = windowOf(/** @type {any} */ ({ range: "hour", start: 0, now: 900 }));
const series = (/** @type {string} */ name, /** @type {number[]} */ at, /** @type {(number | null)[]} */ wait) =>
  ({ name, mark: null, at, write: [], read: [], ctx: [], wait, k: [] });
const models = [series("model-a", [1, 2, 3, 4, 5, 6, 610], [1, 2, 3, 4, 5, null, 20]),
  series("model-b", [7, 8, 9, 10, 11], [6, 7, 8, 9, 10])];

test("each bucket over all models: median, p90, longest and turns", () => {
  const wait = waitOf(models, win);
  assert.deepEqual(wait.stats, [{ p50: 6, p90: 9, max: 10, n: 10 }, null, { p50: 20, p90: 20, max: 20, n: 1 }]);
  assert.deepEqual([wait.top, wait.ticks], [25, [0, 5, 10, 15, 20, 25]]);
  assert.deepEqual(wait.all, { p50: 6, p90: 10, n: 11 });
});

test("a band from median to p90, broken where a bucket has no turns, and a lone bucket is a dot", () => {
  const wait = waitOf(models, win);
  assert.equal(wait.band, "M166.7 192.0L166.7 228.0ZM833.3 60.0L833.3 60.0Z");
  assert.equal(wait.p50, "M166.7 228.0h0.01M833.3 60.0h0.01");
  assert.equal(wait.p90, "M166.7 192.0h0.01M833.3 60.0h0.01");
});

test("short waits still have a scale of ten seconds", () => {
  assert.equal(waitOf([series("model-a", [1], [0])], win).top, 12.5);
});

test("a bucket's tooltip: its time, median, p90, longest and turns", () => {
  const wait = waitOf(models, win);
  assert.deepEqual(tipOf(wait, win, 0), { label: "Thu 1 Jan, 00:00–00:05",
    rows: [{ name: "Median", value: "6.0 s" }, { name: "p90", value: "9.0 s" }, { name: "Longest", value: "10 s" }, { name: "Turns", value: "10" }],
    marks: [{ x: 1 / 6, y: 6 / 25, colour: "var(--gate)" }, { x: 1 / 6, y: 9 / 25, colour: "var(--p90)" }] });
  assert.deepEqual(tipOf(wait, win, 1).rows, [{ name: "Turns", value: "0" }]);
});
