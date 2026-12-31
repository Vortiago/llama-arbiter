// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { heatOf, readoutOf } from "./heat-model.js";

// New York leaves summer time at 02:00 on 1 Nov 2026: UTC-4 before, UTC-5 after.
process.env.TZ = "America/New_York";
setLocale("en-GB");
const HOUR = 3600;
const utc = (/** @type {number} */ m, /** @type {number} */ d, h = 0, min = 0) => Date.UTC(2026, m, d, h, min) / 1000;
const start = utc(9, 20), now = utc(10, 5, 17);
const at = [utc(9, 25, 16), utc(10, 1, 4, 30), utc(10, 1, 5, 30), utc(10, 1, 6, 30), utc(10, 2, 4, 30), utc(10, 2, 5, 30)];
const turns = { start, now, models: [{ name: "model-a", t: at.map((t) => t - start),
  write: at.map(() => 50), read: [], ctx: [], wait: at.map(() => 1) }] };
const heat = heatOf(turns);
const row = (/** @type {number} */ d) => heat.rows[d - 25 + (d < 25 ? 31 : 0)];

test("a turn goes in the hour its own local clock showed", () => {
  assert.equal(row(25).cells[12].n, 1);
  assert.equal(row(1).cells[0].n, 1);
  assert.equal(row(1).cells[1].n, 2);
  assert.equal(row(1).cells[23].n, 1);
  assert.equal(row(2).cells[0].n, 1);
});

test("each row starts at its own local midnight, and the change day is 25 hours", () => {
  assert.equal(heat.rows.length, 12);
  assert.equal(row(25).at, utc(9, 25, 4));
  assert.equal(row(31).at, utc(9, 31, 4));
  assert.equal(row(1).at, utc(10, 1, 4));
  assert.equal(row(2).at, utc(10, 2, 5));
  assert.equal(row(2).at - row(1).at, 25 * HOUR);
});

test("the hours after now are not yet, by the local clock", () => {
  const today = heat.rows[11].cells;
  assert.deepEqual([today[11].out, today[12].out, today[13].out], [false, false, true]);
});

test("a cell's readout names its own local hour", () => {
  assert.match(readoutOf(heat, 0, 12), /^Sun 25 Oct, 12:00 · 1 turns/);
  assert.match(readoutOf(heat, 7, 2), /^Sun 1 Nov, 02:00 · 0 turns/);
});
