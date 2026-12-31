// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { bucketOf, columnsOf, middleOf, seriesOf, timeTicks, windowOf } from "./time-model.js";
import { MARKS, marksOf } from "../../../lib/model-mark.js";

process.env.TZ = "Asia/Kolkata";

// The local clock is 5:30 east of UTC.
const HOUR = 3600, DAY = 86400, EAST = 5.5 * HOUR;
const stats = (/** @type {object} */ over) => /** @type {any} */ ({ range: "day", step: 1800, start: 10 * DAY - EAST,
  end: 11 * DAY - EAST, now: 11 * DAY - EAST - 600, models: [{ name: "model-a" }, { name: "model-b" }], swaps: [], ...over });
const column = (/** @type {object} */ over) => ({ name: "model-a", t: [], write: [], read: [], ctx: [], wait: [], ...over });

test("a range has its own bucket size, on the local clock", () => {
  const win = windowOf(stats({}));
  assert.deepEqual([win.start, win.end, win.step, win.count], [10 * DAY - EAST, 11 * DAY - EAST - 600, HOUR, 24]);
  assert.equal(win.edges[0], 10 * DAY - EAST);
  assert.equal(windowOf(stats({ range: "hour" })).step, 300);
  assert.equal(windowOf(stats({ range: "week" })).step, 6 * HOUR);
  assert.equal(windowOf(stats({ range: "month" })).step, DAY);
  const late = windowOf(stats({ start: 10 * DAY - EAST + 1800 }));
  assert.equal(late.edges[0], 10 * DAY - EAST);
  assert.equal(late.count, 24);
});

test("a turn goes in the bucket that holds it, the last one too", () => {
  const win = windowOf(stats({}));
  assert.equal(bucketOf(win, 10 * DAY - EAST), 0);
  assert.equal(bucketOf(win, 10 * DAY - EAST + HOUR), 1);
  assert.equal(bucketOf(win, win.end), 23);
});

test("a bucket's column is cut to the range, and its point is in the middle of that", () => {
  const win = windowOf(stats({ start: 10 * DAY - EAST + 1800 }));
  const cols = columnsOf(win);
  assert.deepEqual(cols[0], [0, 1800 / (DAY - 2400)]);
  assert.equal(cols[23][1], 1);
  assert.equal(middleOf(win, 0), 900 / (DAY - 2400));
});

test("ticks fall on round local times", () => {
  const ticks = timeTicks(windowOf(stats({})));
  assert.deepEqual(ticks.map((t) => (t.at - 10 * DAY + EAST) / HOUR), [0, 4, 8, 12, 16, 20]);
  assert.equal(ticks[1].x, (4 * HOUR) / (DAY - 600));
  const week = timeTicks(windowOf(stats({ range: "week", start: 10 * DAY - EAST + HOUR, now: 17 * DAY - EAST })));
  assert.deepEqual(week.map((t) => (t.at + EAST) / DAY), [11, 12, 13, 14, 15, 16, 17]);
  const hour = timeTicks(windowOf(stats({ range: "hour", start: 10 * DAY - EAST + 60, now: 10 * DAY - EAST + HOUR })));
  assert.deepEqual(hour.map((t) => (t.at - 10 * DAY + EAST) / 60), [15, 30, 45, 60]);
});

test("the turns of each model in the range", () => {
  const turns = { start: 9 * DAY, now: 11 * DAY - 600, models: [
    column({ name: "model-b", t: [0, DAY, DAY + 5], write: [1, 2, null], read: [3, 4, 5], ctx: [10, 20, 30], wait: [0, 1, 2] }),
    column({ name: "model-c", t: [DAY + 9], write: [9], read: [9], ctx: [9], wait: [9] }),
  ] };
  const series = seriesOf(stats({}), turns);
  const marks = marksOf(stats({}).models);
  assert.deepEqual(series.map((s) => [s.name, s.mark]), [["model-a", marks.get("model-a")], ["model-b", marks.get("model-b")]]);
  assert.deepEqual(series[0].at, []);
  assert.deepEqual(series[1], { name: "model-b", mark: marks.get("model-b"), at: [10 * DAY, 10 * DAY + 5],
    write: [2, null], read: [4, 5], ctx: [20, 30], wait: [1, 2], k: [1, 2] });
});

test("the models by name, each with its mark", () => {
  const turns = { start: 9 * DAY, now: 11 * DAY - 600, models: [] };
  const models = [{ name: "model-c", colour: "red" }, { name: "model-a", colour: null }, { name: "Model-B", colour: null }];
  const series = seriesOf(stats({ models }), turns), marks = marksOf(models);
  assert.deepEqual(series.map((s) => [s.name, s.mark]), [["model-a", marks.get("model-a")], ["Model-B", marks.get("Model-B")], ["model-c", MARKS[7]]]);
});
