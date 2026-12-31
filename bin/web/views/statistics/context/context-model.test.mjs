// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { axisOf, contextOf, tipOf } from "./context-model.js";
import { MARKS } from "../../../lib/model-mark.js";

setLocale("en");
const series = (/** @type {string} */ name, /** @type {number} */ index, /** @type {(number | null)[]} */ ctx, /** @type {(number | null)[]} */ write) =>
  ({ name, mark: MARKS[index], at: ctx.map(() => 0), write, read: [], ctx, wait: [], k: ctx.map((_, k) => k) });
const models = [series("model-a", 0, [3000, 3000, 3000, 3000, 3000, null, 3000], [10, 20, 30, 40, 50, 99, null]),
  series("model-b", 1, [100000, 100000, 100000, 100000], [60, 60, 60, 60]), series("model-c", 2, [], [])];
const steps = (/** @type {number} */ step, /** @type {number} */ top) =>
  Array.from({ length: top / step + 1 }, (_, i) => i * step);

test("the axis ends on the tick after the largest context, with 4 to 8 ticks of a power of two in k", () => {
  assert.deepEqual(axisOf(400), { top: 448, width: 16, ticks: steps(64, 448) });
  assert.deepEqual(axisOf(384), { top: 384, width: 16, ticks: steps(64, 384) });
  assert.deepEqual(axisOf(120), { top: 128, width: 8, ticks: steps(16, 128) });
  assert.deepEqual(axisOf(128), { top: 128, width: 8, ticks: [0, 32, 64, 96, 128] });
  assert.deepEqual(axisOf(0.5), { top: 1, width: 1, ticks: [0, 1] });
  assert.deepEqual(axisOf(0), { top: 1, width: 1, ticks: [0, 1] });
});

test("a bucket is a power of two in k, 16 to 31 of them across an axis of 16k or more", () => {
  for (const max of [16, 40, 100, 120, 128, 200, 300, 400, 448, 449, 1000]) {
    const { top, width } = axisOf(max), n = top / width;
    assert.ok(Number.isInteger(Math.log2(width)) && n >= 16 && n < 32, `${max}k: ${n} buckets`);
  }
});

test("a turn's dot is at its context on a linear axis, and a median per bucket is drawn from five turns", () => {
  const ctx = contextOf(models);
  assert.equal(ctx.top, 80);
  assert.equal(ctx.columns.length, 28);
  assert.deepEqual(ctx.columns[1], [1 / 28, 2 / 28]);
  assert.deepEqual(ctx.xticks.map((t) => t.label), ["0", "16k", "32k", "48k", "64k", "80k", "96k", "112k"]);
  assert.deepEqual(ctx.xticks.map((t) => t.x), [0, 1, 2, 3, 4, 5, 6, 7].map((i) => i / 7));
  const [a, b] = ctx.models;
  assert.deepEqual([a.ns[0], a.meds[0], a.n], [5, 30, 5]);
  assert.equal(a.line, "M17.9 187.5h0.01");
  assert.deepEqual(a.dots.slice(0, 2), [[26.2, 262.5], [26.2, 225]]);
  assert.equal(a.dots.length, 5);
  assert.deepEqual([a.shape, b.shape], ["circle", "square"]);
  assert.deepEqual([b.ns[24], b.line], [4, ""]);
});

test("a turn's bucket is its own context, and the largest one is in the last bucket", () => {
  const [a] = contextOf([series("model-a", 0, [4095, 4096, 100000], [10, 20, 30])]).models;
  assert.deepEqual([a.ns[0], a.ns[1], a.ns[24]], [1, 1, 1]);
  const edge = contextOf([series("model-a", 0, [131072, 0], [10, 20])]);
  assert.equal(edge.columns.length, 16);
  assert.deepEqual([edge.models[0].ns[15], edge.models[0].ns[0]], [1, 1]);
  assert.equal(edge.models[0].dots[0][0], 1000);
});

test("a bucket's tooltip names its span of context and each model with turns in the range", () => {
  const ctx = contextOf(models);
  assert.deepEqual(tipOf(ctx, 0), { label: "0–4k context",
    rows: [{ name: "model-a", colour: "var(--model-1)", shape: "circle", value: "median 30.0 · 5 turns" },
      { name: "model-b", colour: "var(--model-2)", shape: "square", value: "–" }],
    marks: [{ x: 0.5 / 28, y: 0.375, colour: "var(--model-1)", shape: "circle" }] });
  assert.equal(tipOf(ctx, 24).label, "96k–100k context");
  assert.deepEqual(tipOf(ctx, 24).marks, []);
  assert.equal(tipOf(contextOf([series("model-a", 0, [409600], [10])]), 16).label, "256k–272k context");
});
