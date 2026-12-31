// @ts-check
// The frame of a graph: its grid, its axis, its paths, and a tooltip for the
// bucket under the pointer. The arrow keys move along the buckets too.
import { loadParts } from "../../../lib/load.js";
import { pick, tpl } from "../../../lib/templates.js";
import { reconcileList } from "../../../lib/render.js";
import { el } from "../../../lib/svg.js";
import { shapePath } from "./chart-model.js";
import { colourOf, paintSwatch, shapeOf } from "../../../lib/model-mark.js";

/** @typedef {import("../../../lib/model-mark.js").Paint} Paint */
/** A path in the graph's units. One with no `mark` is in the colour its kind has.
 * @typedef {{ key: string, kind: string, d: string, mark?: Paint | null }} Layer */
/** A model's dots, across and up from 0 to 1, in the colour and shape of its mark.
 * @typedef {{ key: string, dots: [number, number][], mark: Paint | null }} Points */
/** A row with no `mark` has no swatch. @typedef {{ name: string, mark?: Paint | null, value: string }} TipRow */
/** @typedef {{ x: number, y: number, mark: Paint | null }} Dot */
/** @typedef {{ label: string, rows: TipRow[], marks: Dot[] }} Tip */
/** y and x are from 0 to 1.
 * @typedef {{ ticks: { y: number, label: string }[], xticks: { x: number, label: string }[],
 *             columns: [number, number][], layers: Layer[], points: Points[], summary: string,
 *             tipAt: (j: number) => Tip }} Frame */

const FLIP_AT = 0.55;
/** @param {number} u */
const pct = (u) => `${(100 * u).toFixed(3)}%`;
/** @param {Element} node */
const style = (node) => /** @type {HTMLElement} */ (node).style;

/** reconcileList, with one fill for a new node and an old one.
 * @template T @param {Element} host @param {T[]} items @param {(item: T) => string} key
 * @param {() => Element} make @param {(node: Element, item: T) => void} fillIn */
export const list = (host, items, key, make, fillIn) =>
  reconcileList(host, items, key, (item) => { const node = make(); fillIn(node, item); return node; }, fillIn);

const row = () => /** @type {Element} */ (tpl("tpl-plot-row").firstElementChild);
const tick = () => /** @type {Element} */ (tpl("tpl-plot-tick").firstElementChild);
const text = () => /** @type {Element} */ (tpl("tpl-plot-text").firstElementChild);
const dot = () => document.createElement("i");

/** @param {Element} line @param {TipRow} r */
function fillRow(line, r) {
  pick(line, "name").textContent = r.name;
  pick(line, "value").textContent = r.value;
  const swatch = pick(line, "swatch");
  swatch.hidden = r.mark === undefined;
  if (r.mark !== undefined) paintSwatch(swatch, r.mark);
}

/** @param {Element} i @param {Dot} m */
function fillMark(i, m) {
  style(i).setProperty("--x", pct(m.x));
  style(i).setProperty("--y", pct(m.y));
  paintSwatch(i, m.mark);
}

/** @param {string} title @param {AbortSignal} signal */
export async function createPlot(title, signal) {
  await loadParts(import.meta.url, "./plot.html", "./plot.css", signal);
  const root = /** @type {HTMLElement} */ (tpl("tpl-plot").firstElementChild);
  const area = pick(root, "area"), column = pick(root, "column"), tip = pick(root, "tip");
  const marks = pick(root, "marks"), layers = pick(root, "layers"), points = pick(root, "points");
  /** @type {Frame | null} */ let frame = null;
  /** @type {number | null} */ let at = null;
  /** The area's size in px, from the first time it is laid out. @type {{ width: number, height: number } | null} */
  let size = null;

  function hover() {
    const j = frame && at != null && at < frame.columns.length ? at : null;
    column.hidden = tip.hidden = j == null;
    if (!frame || j == null) { list(marks, [], String, dot, () => {}); return; }
    const [a, b] = frame.columns[j], said = frame.tipAt(j), x = (a + b) / 2;
    style(column).setProperty("--left", pct(a));
    style(column).setProperty("--width", pct(b - a));
    style(tip).setProperty("--x", pct(x));
    tip.classList.toggle("flip", x >= FLIP_AT);
    pick(tip, "when").textContent = said.label;
    list(pick(tip, "rows"), said.rows, (r) => r.name, row, fillRow);
    list(marks, said.marks, (m) => `${colourOf(m.mark)} ${m.y}`, dot, fillMark);
  }

  // The dots are drawn in px, so the graph's stretch does not bend their shapes.
  function drawDots() {
    if (!size) return;
    const { width, height } = size;
    list(points, frame?.points ?? [], (p) => p.key, () => el("path", {}), (path, p) => {
      path.setAttribute("d", shapePath(shapeOf(p.mark), p.dots, width, height));
      style(path).setProperty("--colour", colourOf(p.mark));
    });
  }
  const resized = new ResizeObserver(([entry]) => { size = entry.contentRect; drawDots(); });
  resized.observe(area);
  signal.addEventListener("abort", () => resized.disconnect(), { once: true });

  /** @param {number | null} next */
  const point = (next) => { if (next !== at) { at = next; hover(); } };

  area.addEventListener("pointermove", (e) => {
    if (!frame) return;
    const box = area.getBoundingClientRect(), u = (e.clientX - box.left) / box.width;
    const j = frame.columns.findIndex(([a, b]) => u >= a && u < b);
    point(j < 0 ? (u >= 1 ? frame.columns.length - 1 : null) : j);
  }, { signal });
  area.addEventListener("pointerleave", () => point(null), { signal });
  area.addEventListener("blur", () => point(null), { signal });
  area.addEventListener("keydown", (e) => {
    if (!frame) return;
    const last = frame.columns.length - 1;
    /** @type {Record<string, number | null>} */
    const keys = { ArrowLeft: Math.max(0, (at ?? last + 1) - 1), ArrowRight: Math.min(last, (at ?? -1) + 1),
      Home: 0, End: last, Escape: null };
    if (!(e.key in keys)) return;
    e.preventDefault();
    point(keys[e.key]);
  }, { signal });

  /** @param {Frame} next */
  function draw(next) {
    frame = next;
    area.ariaLabel = title;
    layers.setAttribute("aria-label", next.summary);
    list(pick(root, "grid"), next.ticks, (t) => t.label, tick, (line, t) => {
      pick(line, "label").textContent = t.label;
      style(line).setProperty("--y", pct(t.y));
    });
    list(pick(root, "xaxis"), next.xticks, (t) => `${t.label} ${t.x}`, text, (span, t) => {
      span.textContent = t.label;
      style(span).setProperty("--x", pct(t.x));
    });
    list(layers, next.layers, (l) => l.key, () => el("path", {}), (path, l) => {
      path.setAttribute("class", l.kind);
      path.setAttribute("d", l.d);
      if (l.mark !== undefined) style(path).setProperty("--colour", colourOf(l.mark));
    });
    drawDots();
    hover();
  }

  /** @param {string} name */
  const retitle = (name) => { title = name; area.ariaLabel = name; };
  return { el: root, draw, retitle };
}
