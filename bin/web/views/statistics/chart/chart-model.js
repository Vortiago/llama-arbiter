// @ts-check
// What every graph of the Stats view shares: its scale, its paths and its
// colours. No DOM. A graph is 1000 by 300 in its own units.
import { num } from "../../../lib/format.js";
import { markAt } from "../../../lib/model-mark.js";

const WIDE = 1000, HIGH = 300;

/** @typedef {[number, number]} Point a place from 0 to 1 across, and a value */
/** @typedef {import("../../../lib/model-mark.js").Shape} Shape */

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

/** Each point in the graph's units, to a tenth. @param {Point[]} points @param {number} top
 * @returns {[number, number][]} */
export const dotsOf = (points, top) => points.map(([u, v]) =>
  [Number((u * WIDE).toFixed(1)), Number((HIGH - (Math.min(v, top) / top) * HIGH).toFixed(1))]);

/** @param {number} v */
const tenth = (v) => v.toFixed(1);

/** Each about 6 px across. @type {Record<Shape, (x: number, y: number) => string>} */
const SHAPES = {
  circle: (x, y) => `M${tenth(x - 3)} ${tenth(y)}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0Z`,
  square: (x, y) => `M${tenth(x - 3)} ${tenth(y - 3)}h6v6h-6Z`,
  triangle: (x, y) => `M${tenth(x)} ${tenth(y - 3.6)}l3.6 6.3h-7.2Z`,
  diamond: (x, y) => `M${tenth(x)} ${tenth(y - 3.9)}l3.9 3.9l-3.9 3.9l-3.9 -3.9Z`,
  down: (x, y) => `M${tenth(x)} ${tenth(y + 3.6)}l3.6 -6.3h-7.2Z`,
  plus: (x, y) => `M${tenth(x - 1.2)} ${tenth(y - 3.5)}h2.4v2.3h2.3v2.4h-2.3v2.3h-2.4v-2.3h-2.3v-2.4h2.3Z`,
  pentagon: (x, y) => `M${tenth(x)} ${tenth(y - 3.6)}l3.4 2.5l-1.3 4h-4.2l-1.3 -4Z`,
  star: (x, y) => `M${tenth(x)} ${tenth(y - 4)}l.9 2.7l2.9 .1l-2.3 1.7l.9 2.7l-2.4 -1.6l-2.4 1.6l.9 -2.7l-2.3 -1.7l2.9 -.1Z`,
};

/** The dots as one path in px, each in the model's shape, so a wide graph stretches none.
 * @param {Shape} shape @param {[number, number][]} dots in the graph's units @param {number} width px @param {number} height px */
export const shapePath = (shape, dots, width, height) =>
  dots.map(([x, y]) => SHAPES[shape]((x * width) / WIDE, (y * height) / HIGH)).join("");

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

/** @param {number} index @returns {Shape} */
export const shapeOf = (index) => markAt(index)?.shape ?? "circle";

/** @param {number} v */
export const tickText = (v) => num(v, { maximumFractionDigits: 1 });

/** @param {number | null} v */
export const secondsText = (v) => (v == null ? "–"
  : `${num(v, { minimumFractionDigits: v < 10 ? 1 : 0, maximumFractionDigits: v < 10 ? 1 : 0 })} s`);
