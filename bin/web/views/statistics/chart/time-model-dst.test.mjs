// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { bucketOf, localOf, localTime, timeTicks, windowOf } from "./time-model.js";

// New York leaves summer time at 02:00 on 1 Nov 2026: UTC-4 before, UTC-5 after.
process.env.TZ = "America/New_York";
const HOUR = 3600;
const utc = (/** @type {number} */ m, /** @type {number} */ d, h = 0, min = 0) => Date.UTC(2026, m, d, h, min) / 1000;
const stats = (/** @type {string} */ range, /** @type {number} */ start, /** @type {number} */ now) =>
  /** @type {any} */ ({ range, start, now, models: [], swaps: [] });
const windowAt = (/** @type {string} */ range, /** @type {number} */ start, /** @type {number} */ now) =>
  windowOf(stats(range, start, now));

test("a time's local day and hour are the clock's at that time", () => {
  const noon = localOf(utc(9, 25, 16)), late = localOf(utc(10, 1, 6, 30));
  assert.equal(noon.hour, 12);
  assert.equal(localTime(noon.day), utc(9, 25, 4));
  assert.equal(late.hour, 1);
  assert.equal(localTime(late.day), utc(10, 1, 4));
  assert.equal(localTime(late.day + 1) - localTime(late.day), 25 * HOUR);
});

test("a day bucket runs from local midnight to local midnight", () => {
  const win = windowAt("month", utc(9, 25, 16), utc(10, 5, 17));
  assert.equal(win.count, 12);
  assert.equal(bucketOf(win, utc(9, 25, 4)), 0);
  assert.equal(bucketOf(win, utc(10, 1, 4, 30)), 7);
  assert.equal(bucketOf(win, utc(10, 2, 4, 30)), 7);
  assert.equal(bucketOf(win, utc(10, 2, 5, 30)), 8);
});

test("a six-hour bucket starts at a round local hour on each side of the change", () => {
  const win = windowAt("week", utc(9, 31, 16), utc(10, 2, 17));
  assert.equal(bucketOf(win, utc(9, 31, 16)), 0);
  assert.equal(bucketOf(win, utc(10, 1, 10, 30)), 2);
  assert.equal(bucketOf(win, utc(10, 1, 11)), 3);
  assert.equal(bucketOf(win, utc(10, 1, 17)), 4);
});

test("ticks fall on local midnights on each side of the change", () => {
  const ticks = timeTicks(windowAt("week", utc(9, 30, 16), utc(10, 4, 0)));
  assert.deepEqual(ticks.map((t) => t.at), [utc(9, 31, 4), utc(10, 1, 4), utc(10, 2, 5), utc(10, 3, 5)]);
  const day = timeTicks(windowAt("day", utc(9, 31, 17), utc(10, 1, 17)));
  assert.deepEqual(day.map((t) => (t.at - utc(9, 31, 0)) / HOUR), [20, 24, 28, 33, 37, 41]);
});
