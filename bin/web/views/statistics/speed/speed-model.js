// @ts-check
// Write or read speed of every turn over the range, and its median per bucket. No DOM.
import { count, median, rate } from "../../../lib/units.js";
import { colourOf, dotsOf, linePath, p99, scaleOf, shapeOf } from "../chart/chart-model.js";
import { bucketOf, columnsOf, middleOf, spanText, xOf } from "../chart/time-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {import("../chart/time-model.js").Window} Window */
/** @typedef {"write" | "read"} Measure */
/** @typedef {ReturnType<typeof speedOf>} Speed */

const LINE_TURNS = 3;

/** @param {Series[]} series @param {Window} win @param {Measure} measure */
export function speedOf(series, win, measure) {
  const turns = series.map((s) => {
    /** @type {[number, number][]} */ const points = [];
    /** @type {number[][]} */ const buckets = Array.from({ length: win.count }, () => []);
    s[measure].forEach((v, k) => {
      if (v == null || v <= 0) return;
      points.push([xOf(win, s.at[k]), v]);
      buckets[bucketOf(win, s.at[k])].push(v);
    });
    return { s, points, buckets };
  });
  const { top, ticks } = scaleOf(p99(turns.flatMap((t) => t.points.map((p) => p[1]))) || 1);
  const models = turns.map(({ s, points, buckets }) => {
    const meds = buckets.map(median), ns = buckets.map((b) => b.length);
    return { name: s.name, colour: colourOf(s.index), shape: shapeOf(s.index), dots: dotsOf(points, top), meds, ns,
      line: linePath(meds.map((m, j) => (m != null && ns[j] >= LINE_TURNS ? [middleOf(win, j), m] : null)), top),
      median: median(points.map((p) => p[1])), n: points.length };
  });
  return { top, ticks, columns: columnsOf(win), models };
}

/** @param {Speed} speed */
export const legendOf = ({ models }) =>
  models.map(({ name, colour, shape, median: m, n }) => ({ name, colour, shape, median: rate(m), turns: `${count(n)} turns` }));

/** @param {Speed} speed @param {Window} win @param {number} j @param {Set<string>} hidden */
export function tipOf({ models, top }, win, j, hidden) {
  const shown = models.filter((m) => !hidden.has(m.name)), x = middleOf(win, j);
  return { label: spanText(win, j),
    rows: shown.map(({ name, colour, shape, meds, ns }) =>
      ({ name, colour, shape, value: ns[j] ? `median ${rate(meds[j])} · ${count(ns[j])} turns` : "–" })),
    marks: shown.flatMap(({ colour, shape, meds }) => {
      const m = meds[j];
      return m == null ? [] : [{ x, y: Math.min(m, top) / top, colour, shape }];
    }) };
}
