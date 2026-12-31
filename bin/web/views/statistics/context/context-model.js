// @ts-check
// Write speed of every turn in the range by its context, on a log scale. No DOM.
import { count, median, rate } from "../../../lib/units.js";
import { colourOf, dotPath, linePath, p99, scaleOf } from "../chart/chart-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {ReturnType<typeof contextOf>} Context */

const BUCKETS = 10, LINE_TURNS = 5, K = 1024, LOW = 0.5, HIGH = 511;
const TICKS = [1, 4, 16, 64, 256];

/** From 0 to 1 across, for a context in k tokens: a bucket for each doubling.
 * @param {number} k */
export const logX = (k) => (Math.log2(Math.max(LOW, Math.min(HIGH, k))) + 1) / BUCKETS;

/** Up to half a k either way, so that turns of one context do not hide each other.
 * @param {number} k the turn's place among its model's turns */
export const jitter = (k) => (((k * 2654435761) % 1000) - 500) / 1000;

/** @param {Series[]} series */
export function contextOf(series) {
  const turns = series.map((s) => {
    /** @type {[number, number][]} */ const points = [];
    /** @type {number[][]} */ const buckets = Array.from({ length: BUCKETS }, () => []);
    s.write.forEach((v, i) => {
      const ctx = s.ctx[i];
      if (v == null || v <= 0 || ctx == null) return;
      const x = logX(Math.max(LOW, ctx / K + jitter(s.k[i])));
      points.push([x, v]);
      buckets[Math.min(BUCKETS - 1, Math.floor(x * BUCKETS))].push(v);
    });
    return { s, points, buckets };
  });
  const { top, ticks } = scaleOf(p99(turns.flatMap((t) => t.points.map((p) => p[1]))) || 100);
  const models = turns.map(({ s, points, buckets }) => {
    const meds = buckets.map(median), ns = buckets.map((b) => b.length);
    return { name: s.name, colour: colourOf(s.index), dots: dotPath(points, top), meds, ns, n: points.length,
      line: linePath(meds.map((m, j) => (m != null && ns[j] >= LINE_TURNS ? [(j + 0.5) / BUCKETS, m] : null)), top) };
  });
  return { top, ticks, models,
    columns: Array.from({ length: BUCKETS }, (_, j) => /** @type {[number, number]} */ ([j / BUCKETS, (j + 1) / BUCKETS])),
    xticks: TICKS.map((k) => ({ x: logX(k), label: `${k}k` })) };
}

/** @param {Context} context @param {number} j */
export function tipOf({ models, top }, j) {
  const live = models.filter((m) => m.n), x = (j + 0.5) / BUCKETS;
  return { label: `${j ? `${2 ** (j - 1)}k–${2 ** j}k` : "under 1k"} context`,
    rows: live.map(({ name, colour, meds, ns }) =>
      ({ name, colour, value: ns[j] ? `median ${rate(meds[j])} · ${count(ns[j])} turns` : "–" })),
    marks: live.flatMap(({ colour, meds, ns }) => {
      const m = meds[j];
      return m == null || ns[j] < LINE_TURNS ? [] : [{ x, y: Math.min(m, top) / top, colour }];
    }) };
}
