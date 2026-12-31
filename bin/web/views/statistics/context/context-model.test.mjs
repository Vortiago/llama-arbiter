// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { contextOf, jitter, logX, tipOf } from "./context-model.js";

setLocale("en");
const series = (/** @type {string} */ name, /** @type {number} */ index, /** @type {(number | null)[]} */ ctx, /** @type {(number | null)[]} */ write) =>
  ({ name, index, at: ctx.map(() => 0), write, read: [], ctx, wait: [], k: ctx.map((_, k) => k) });
const models = [series("model-a", 0, [3000, 3000, 3000, 3000, 3000, null, 3000], [10, 20, 30, 40, 50, 99, null]),
  series("model-b", 1, [100000, 100000, 100000, 100000], [60, 60, 60, 60]), series("model-c", 2, [], [])];

test("context is on a log scale from half a k to 512k, cut at both ends", () => {
  assert.deepEqual([0.1, 0.5, 1, 4, 256].map(logX), [0, 0, 0.1, 0.3, 0.9]);
  assert.ok(logX(5000) < 1);
});

test("a turn's jitter is its own, the same on every draw, under half a k", () => {
  assert.equal(jitter(0), -0.5);
  assert.equal(jitter(1), 0.261);
  assert.ok([...Array(100).keys()].every((k) => Math.abs(jitter(k)) <= 0.5));
});

test("a median per log2 bucket, drawn from five turns", () => {
  const ctx = contextOf(models);
  assert.equal(ctx.top, 80);
  const [a, b] = ctx.models;
  assert.deepEqual([a.ns[2], a.meds[2], a.n], [5, 30, 5]);
  assert.equal(a.line, "M250.0 187.5h0.01");
  assert.deepEqual([b.ns[7], b.line], [4, ""]);
  assert.equal(a.dots.split("M").length - 1, 5);
  assert.deepEqual(ctx.xticks.map((t) => [t.x, t.label]), [[0.1, "1k"], [0.3, "4k"], [0.5, "16k"], [0.7, "64k"], [0.9, "256k"]]);
});

test("a turn's bucket is its own context, not its jittered dot", () => {
  const [a] = contextOf([series("model-a", 0, [4096, 4096, 4096, 4096, 4096], [10, 20, 30, 40, 50])]).models;
  assert.deepEqual([a.ns[2], a.ns[3], a.meds[3]], [0, 5, 30]);
});

test("a bucket's tooltip names its context and each model with turns in the range", () => {
  const ctx = contextOf(models);
  assert.deepEqual(tipOf(ctx, 2), { label: "2k–4k context",
    rows: [{ name: "model-a", colour: "var(--model-1)", value: "median 30.0 · 5 turns" },
      { name: "model-b", colour: "var(--model-2)", value: "–" }],
    marks: [{ x: 0.25, y: 0.375, colour: "var(--model-1)" }] });
  assert.equal(tipOf(ctx, 0).label, "under 1k context");
  assert.deepEqual(tipOf(ctx, 7).marks, []);
});
