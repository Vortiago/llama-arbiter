// @ts-check
// What every graph of the Stats view shares: its scale, its paths and its
// colours. No DOM. A graph is 1000 by 300 in its own units.
import { num } from "../../../lib/format.js";
import { markAt } from "../../../lib/model-mark.js";

const WIDE = 1000, HIGH = 300;

/** @typedef {[number, number]} Point a place from 0 to 1 across, and a value */

/** The value at the nearest rank. @param {number[]} sorted @param {number} p */
export const quantile = (sorted, p) => (sorted.length ? sorted[Math.round((sorted.length - 1) * p)] : null);

/** @param {number[]} values */
export const p99 = (values) => quantile([...values].sort((a, b) => a - b), 0.99);

/** @param {number} v */
const round = (v) => Number(v.toPrecision(12));

/** About four steps of 1, 2, 2.5 or 5, up to a twentieth over `max`.
 * @param {number} max more than 0 */
export function scaleOf(max) {
  const raw = max / 4, power = 10 ** Math.floor(Math.log10(raw)), q = raw / power;
  const step = (q <= 1 ? 1 : q <= 2 ? 2 : q <= 2.5 ? 2.5 : q <= 5 ? 5 : 10) * power;
  const steps = Math.ceil(round((max * 1.05) / step));
  return { top: round(steps * step), ticks: Array.from({ length: steps + 1 }, (_, i) => round(i * step)) };
}

/** A point in the graph's units. @param {number} u @param {number} v @param {number} top */
export const place = (u, v, top) => `${(u * WIDE).toFixed(1)} ${(HIGH - (Math.min(v, top) / top) * HIGH).toFixed(1)}`;

/** A round dot for each point. Its size is the stroke's. @param {Point[]} points @param {number} top */
export const dotPath = (points, top) => points.map(([u, v]) => `M${place(u, v, top)}h0.01`).join("");

/** One line through the points, broken at each null; a lone point is a dot. @param {(Point | null)[]} points @param {number} top */
export function linePath(points, top) {
  return points.map((p, i) => {
    if (!p) return "";
    const move = points[i - 1] ? "L" : "M", alone = !points[i - 1] && !points[i + 1];
    return `${move}${place(p[0], p[1], top)}${alone ? "h0.01" : ""}`;
  }).join("");
}

/** A model's colour, from its place in the router's list. @param {number} index */
export const colourOf = (index) => markAt(index)?.colour ?? "var(--ink)";

/** @param {number} index @returns {import("../../../lib/model-mark.js").Shape} */
export const shapeOf = (index) => markAt(index)?.shape ?? "circle";

/** @param {number} v */
export const tickText = (v) => num(v, { maximumFractionDigits: 1 });

/** @param {number | null} v */
export const secondsText = (v) => (v == null ? "–"
  : `${num(v, { minimumFractionDigits: v < 10 ? 1 : 0, maximumFractionDigits: v < 10 ? 1 : 0 })} s`);
