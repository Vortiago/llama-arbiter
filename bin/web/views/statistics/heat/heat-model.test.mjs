// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../../lib/format.js";
import { heatOf, rampOf, readoutOf } from "./heat-model.js";

process.env.TZ = "Etc/GMT-1";
setLocale("en-GB");
const HOUR = 3600, DAY = 86400, OFFSET = HOUR;
const start = 10 * DAY - 2 * HOUR;
const turns = { start, now: 12 * DAY + 5 * HOUR, models: [
  { name: "model-a", t: [10 * DAY + 1800, 10 * DAY + 1900].map((t) => t - start), write: [50, null], read: [], ctx: [], wait: [2, 4] },
  { name: "model-b", t: [11 * DAY + 22 * HOUR + 10, 12 * DAY - HOUR + 100].map((t) => t - start), write: [80, 0], read: [], ctx: [], wait: [null, 1] }] };

test("a row for each local day from the first turn to today, a cell for each hour", () => {
  const { rows } = heatOf(turns, OFFSET);
  assert.deepEqual(rows.map((r) => r.at), [10 * DAY - HOUR, 11 * DAY - HOUR, 12 * DAY - HOUR]);
  assert.ok(rows.every((r) => r.cells.length === 24));
  assert.deepEqual(rows[0].cells[1], { n: 2, write: 50, wait: 4, out: false });
  assert.deepEqual(rows[1].cells[23], { n: 1, write: 80, wait: null, out: false });
  assert.deepEqual(rows[2].cells[0], { n: 1, write: null, wait: 1, out: false });
  assert.deepEqual(rows[0].cells[0], { n: 0, write: null, wait: null, out: false });
});

test("the hours after now are not yet", () => {
  const today = heatOf(turns, OFFSET).rows[2].cells;
  assert.deepEqual([today[6].out, today[7].out, today[23].out], [false, true, true]);
});

test("turns and wait shade by square root from none, write from its least to its most", () => {
  const heat = heatOf(turns, OFFSET), [d10, d11, d12] = heat.rows.map((r) => r.cells);
  const turnsRamp = rampOf(heat, "turns");
  assert.deepEqual([turnsRamp.lo, turnsRamp.hi], ["0", "2"]);
  assert.deepEqual([d10[1], d11[23], d10[0]].map(turnsRamp.share), [100, 73, null]);
  const write = rampOf(heat, "write");
  assert.deepEqual([write.lo, write.hi], ["50.0 tok/s", "80.0 tok/s"]);
  assert.deepEqual([d10[1], d11[23], d12[0]].map(write.share), [8, 100, null]);
  const wait = rampOf(heat, "wait");
  assert.deepEqual([wait.lo, wait.hi], ["0.0 s", "4.0 s"]);
  assert.deepEqual([d10[1], d12[0], d11[23]].map(wait.share), [100, 54, null]);
});

test("no turns at all is one empty row for today", () => {
  const heat = heatOf({ start, now: 12 * DAY + 5 * HOUR, models: [] }, OFFSET);
  assert.deepEqual(heat.rows.map((r) => r.at), [12 * DAY - HOUR]);
  assert.deepEqual([rampOf(heat, "write").share(heat.rows[0].cells[0]), rampOf(heat, "turns").hi], [null, "1"]);
});

test("a cell's readout: its hour, turns, write median and wait median", () => {
  const heat = heatOf(turns, OFFSET);
  assert.equal(readoutOf(heat, 0, 1), "Sun 11 Jan, 01:00 · 2 turns · write 50.0 tok/s · wait 4.0 s");
  assert.equal(readoutOf(heat, 0, 0), "Sun 11 Jan, 00:00 · 0 turns · write – · wait –");
});
