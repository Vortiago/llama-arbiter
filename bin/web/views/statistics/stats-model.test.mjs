// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../lib/format.js";
import { bars, cardOf, laneOf, scaleOf, speedOf, summaryOf, swapsOf } from "./stats-model.js";

setLocale("en");
const model = (/** @type {string} */ name, over = {}) => ({ name, last_used: null,
  buckets: { t: [0, 60], requests: [3, 1], tokens_read: [0, 0], tokens_cached: [0, 0], tokens_out: [20000, 500], card_s: [60, 15], gen_tps: [null, null], pre_tps: [null, null] },
  totals: { requests: 4, tokens_read: 100, tokens_cached: 900, tokens_out: 20500, card_s: 75, gen_tps: [20, 30, 40], pre_tps: null, clients: {}, starts: { cold: 1, recalled: 3 } }, ...over });
const swap = (/** @type {string} */ to, /** @type {number} */ seconds, over = {}) => ({ from: "x", to, ok: true, seconds, ts: 5, error: null, ...over });
const stats = (over = {}) => ({ range: "hour", step: 60, start: 0, end: 120, now: 100, models: [model("a"), model("b")], swaps: [swap("a", 90), swap("a", 100), swap("a", 80), swap("b", 7, { ok: false, error: "exited with 1" })], ...over });

test("the range in one line", () => {
  assert.deepEqual(summaryOf(stats()), { turns: 8, written: 41000, cached: 1800, prompt: 2000, swaps: 4 });
});

test("a lane is the share of each bucket the model had the card, or its turns, or its tokens", () => {
  const s = stats();
  assert.deepEqual(laneOf(s.models[0], "card", s), { values: [100, 25], total: "63%", at: ["100%", "25%"] });
  assert.deepEqual(laneOf(s.models[0], "turns", s), { values: [3, 1], total: "4", at: ["3", "1"] });
  assert.deepEqual(laneOf(s.models[0], "written", s), { values: [20000, 500], total: "21K", at: ["20K", "500"] });
});

test("a model's card: its turns, its time on the card, its tokens and who used it", () => {
  const used = model("a");
  used.totals.clients = /** @type {any} */ ({ curl: 2, opencode: 1186, "python-urllib": 102 });
  assert.deepEqual(cardOf(used, stats()), { turns: "4", written: "21K", share: "63%", time: "1 min 15 s",
    read: "100", cached: "900, 90%", clients: "opencode 1,186, python-urllib 102, curl 2" });
});

test("a model that nobody used has a card too", () => {
  const idle = model("a", { totals: { requests: 0, tokens_read: 0, tokens_cached: 0, tokens_out: 0, card_s: 0, gen_tps: null, pre_tps: null, clients: {} } });
  assert.deepEqual(cardOf(idle, stats()), { turns: "0", written: "0", share: "0%", time: "0 s", read: "0", cached: "0", clients: "–" });
});

test("every lane has one scale, and the card's is a whole bucket", () => {
  assert.equal(scaleOf([[1, 5], [9]], "turns"), 9);
  assert.equal(scaleOf([[10]], "card"), 100);
  assert.equal(scaleOf([[0]], "turns"), 1);
});

test("a bucket with anything in it is seen, and an empty one is not drawn", () => {
  assert.equal(bars([0, 10], 10), "M1.1 48V2.0h.8V48Z");
  assert.equal(bars([0.01], 100), "M0.1 48V46.5h.8V48Z");
});

test("a speed is its middle and where eight of ten turns lie", () => {
  assert.deepEqual(speedOf([20, 30, 40], 80), { low: 25, high: 50, middle: 37.5, says: "30.0", between: "20.0 to 40.0" });
  assert.equal(speedOf(null, 80), null);
});

test("the swaps to each model in the order of the models, the failed ones apart", () => {
  const { rows, failed } = swapsOf(stats());
  assert.deepEqual(rows.map((r) => [r.name, r.seconds, r.middle]), [["a", [80, 90, 100], 90], ["b", [], null]]);
  assert.deepEqual(failed.map((f) => [f.to, f.error]), [["b", "exited with 1"]]);
});
