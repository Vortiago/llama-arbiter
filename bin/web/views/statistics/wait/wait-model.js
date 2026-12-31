// @ts-check
// How long turns waited before they started, per bucket over all models. No DOM.
import { count } from "../../../lib/units.js";
import { linePath, place, quantile, scaleOf, secondsText } from "../chart/chart-model.js";
import { bucketOf, columnsOf, middleOf, spanText } from "../chart/time-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {import("../chart/time-model.js").Window} Window */
/** @typedef {{ p50: number, p90: number, max: number, n: number }} Bucket */
/** @typedef {ReturnType<typeof waitOf>} Wait */

const LEAST_TOP = 10;
/** The median's colour and the p90's. */
export const P50 = Object.freeze({ colour: "var(--gate)" }), P90 = Object.freeze({ colour: "var(--p90)" });

/** @param {Series[]} series @param {Window} win */
export function waitOf(series, win) {
  /** @type {number[][]} */ const buckets = Array.from({ length: win.count }, () => []);
  for (const s of series) s.wait.forEach((w, k) => { if (w != null) buckets[bucketOf(win, s.at[k])].push(w); });
  const all = buckets.flat().sort((x, y) => x - y);
  const stats = buckets.map((b) => {
    if (!b.length) return null;
    b.sort((x, y) => x - y);
    return /** @type {Bucket} */ ({ p50: quantile(b, 0.5), p90: quantile(b, 0.9), max: b[b.length - 1], n: b.length });
  });
  const { top, ticks } = scaleOf(Math.max(LEAST_TOP, ...stats.map((s) => s?.p90 ?? 0)));
  /** @param {"p50" | "p90"} key */
  const points = (key) => stats.map((s, j) => (s ? /** @type {[number, number]} */ ([middleOf(win, j), s[key]]) : null));
  let band = "";
  /** @type {number[]} */ let run = [];
  const flush = () => {
    const hi = run.map((j) => place(middleOf(win, j), /** @type {Bucket} */ (stats[j]).p90, top));
    const lo = run.map((j) => place(middleOf(win, j), /** @type {Bucket} */ (stats[j]).p50, top)).reverse();
    if (run.length) band += `M${[...hi, ...lo].join("L")}Z`;
    run = [];
  };
  stats.forEach((s, j) => { if (s) run.push(j); else flush(); });
  flush();
  return { top, ticks, stats, columns: columnsOf(win), band, all: { p50: quantile(all, 0.5), p90: quantile(all, 0.9), n: all.length },
    p50: linePath(points("p50"), top), p90: linePath(points("p90"), top) };
}

/** @param {Wait} wait @param {Window} win @param {number} j */
export function tipOf({ stats, top }, win, j) {
  const s = stats[j], x = middleOf(win, j), label = spanText(win, j);
  if (!s) return { label, rows: [{ name: "Turns", value: "0" }], marks: [] };
  return { label,
    rows: [{ name: "Median", value: secondsText(s.p50) }, { name: "p90", value: secondsText(s.p90) },
      { name: "Longest", value: secondsText(s.max) }, { name: "Turns", value: count(s.n) }],
    marks: [{ x, y: Math.min(s.p50, top) / top, mark: P50 }, { x, y: Math.min(s.p90, top) / top, mark: P90 }] };
}
