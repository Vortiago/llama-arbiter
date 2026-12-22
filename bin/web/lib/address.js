// @ts-check
// A model's address: seven glyphs of the gate's ring, picked by its name. The
// same seven stand for the model on every view.
import { el } from "./svg.js";

/** @typedef {[number, number]} Point */

/** 39 marks, each three to five joined points around 0,0.
 * @type {Point[][]} */
export const GLYPHS = Array.from({ length: 39 }, (_, i) => {
  let seed = (i + 7) * 7919;
  const next = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  const n = 3 + Math.floor(next() * 3);
  return Array.from({ length: n }, (_, k) =>
    /** @type {Point} */ ([(next() - 0.5) * 15, (k / (n - 1) - 0.5) * 17]));
});

/** One glyph as a stroke, each point put in its place by `place`.
 * @param {number} glyph @param {(p: Point) => Point} place */
export const glyphPath = (glyph, place) =>
  GLYPHS[glyph].map((p, i) => {
    const [x, y] = place(p);
    return `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join("");

/** The glyphs of a name. The whole name goes into the first one, so names that
 * start alike differ from the start.
 * @param {string} name @returns {number[]} */
export function addressOf(name) {
  let h = 2166136261;
  for (const c of name) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
  /** @type {number[]} */ const out = [];
  while (out.length < 7) {
    h = (Math.imul(h ^ (h >>> 15), 2246822519) + 1) >>> 0;
    const glyph = h % GLYPHS.length;
    if (!out.includes(glyph)) out.push(glyph);
  }
  return out;
}

/** The address as one path, 154 by 22. `from` and `to` take part of it.
 * @param {string} name @param {number} [from] @param {number} [to] */
export const addressPath = (name, from = 0, to = 7) =>
  addressOf(name).map((glyph, i) => (i < from || i >= to ? ""
    : glyphPath(glyph, ([x, y]) => [11 + 22 * i + x, 11 + y]))).join("");

/** The address as an svg. Its colour is the text colour around it.
 * @param {string} name @returns {SVGElement} */
export function drawAddress(name) {
  const svg = /** @type {SVGElement} */ (el("svg", { viewBox: "0 0 154 22", class: "address", "aria-hidden": "true" }));
  svg.append(el("path", { d: addressPath(name) }));
  return svg;
}
