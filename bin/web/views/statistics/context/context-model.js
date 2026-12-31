// @ts-check
// Write speed of every turn in the range by its context, on a linear axis. No DOM.
import { count, median, rate } from "../../../lib/units.js";
import { colourOf, dotsOf, linePath, p99, scaleOf, shapeOf, tickText } from "../chart/chart-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {ReturnType<typeof contextOf>} Context */

const LINE_TURNS = 5, K = 1024;

/** The largest power of two in k at or under `v`, and 1k at the least. @param {number} v */
const twoUnder = (v) => Math.max(1, 2 ** Math.floor(Math.log2(v)));

/** @param {number} k */
const kText = (k) => (k ? `${tickText(k)}k` : "0");

/** The axis up to `max` k: 4 to 8 ticks, and 16 to 31 buckets from 16k up. Both are a power of two in k.
 * @param {number} max */
export function axisOf(max) {
  const step = twoUnder(max / 4), top = Math.max(1, Math.ceil(max / step)) * step;
  return { top, width: twoUnder(top / 16), ticks: Array.from({ length: top / step + 1 }, (_, i) => i * step) };
}

/** @param {Series[]} series */
export function contextOf(series) {
  const shown = series.map((s) => s.write.flatMap((v, i) => {
    const ctx = s.ctx[i];
    return v == null || v <= 0 || ctx == null ? [] : [{ k: ctx / K, v }];
  }));
  const axis = axisOf(shown.flat().reduce((m, t) => Math.max(m, t.k), 0)), n = axis.top / axis.width;
  const { top, ticks } = scaleOf(p99(shown.flat().map((t) => t.v)) || 100);
  const models = series.map((s, i) => {
    /** @type {number[][]} */ const buckets = Array.from({ length: n }, () => []);
    shown[i].forEach(({ k, v }) => buckets[Math.min(n - 1, Math.floor(k / axis.width))].push(v));
    const meds = buckets.map(median), ns = buckets.map((b) => b.length);
    return { name: s.name, colour: colourOf(s.index), shape: shapeOf(s.index), meds, ns, n: shown[i].length,
      dots: dotsOf(shown[i].map(({ k, v }) => /** @type {[number, number]} */ ([k / axis.top, v])), top),
      line: linePath(meds.map((m, j) => (m != null && ns[j] >= LINE_TURNS ? [(j + 0.5) / n, m] : null)), top) };
  });
  return { top, ticks, models, width: axis.width,
    columns: Array.from({ length: n }, (_, j) => /** @type {[number, number]} */ ([j / n, (j + 1) / n])),
    xticks: axis.ticks.map((k) => ({ x: k / axis.top, label: kText(k) })) };
}

/** @param {Context} context @param {number} j */
export function tipOf({ models, top, width, columns }, j) {
  const live = models.filter((m) => m.n), x = (j + 0.5) / columns.length;
  return { label: `${kText(j * width)}–${kText((j + 1) * width)} context`,
    rows: live.map(({ name, colour, shape, meds, ns }) =>
      ({ name, colour, shape, value: ns[j] ? `median ${rate(meds[j])} · ${count(ns[j])} turns` : "–" })),
    marks: live.flatMap(({ colour, shape, meds, ns }) => {
      const m = meds[j];
      return m == null || ns[j] < LINE_TURNS ? [] : [{ x, y: Math.min(m, top) / top, colour, shape }];
    }) };
}
