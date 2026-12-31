// @ts-check
// A model's own mark: a colour and a shape. A colour the router's table sets is
// the model's. Else its name picks one, so a model keeps its colour on every
// load, in any list on screen, and when other models come or go. No mark is
// used twice: past the eighth model, the last by name has none.
import { inModelOrder } from "./model-order.js";

/** @typedef {"circle" | "square" | "triangle" | "diamond" | "down" | "plus" | "pentagon" | "star"} Shape */
/** @typedef {{ name: string, colour: string, shape: Shape }} Mark */
/** A model as the router lists it, with the colour its table sets, if any.
 * @typedef {{ name: string, colour?: string | null }} Served */

/** The colours a model may have, in the order they are given out, each with its
 * own shape (shell.css --model-N). The router's table names them
 * (router/settings.py COLOURS). No grey: a model with none of these has no mark.
 * @type {readonly Mark[]} */
export const MARKS = Object.freeze([
  { name: "blue", colour: "var(--model-1)", shape: "circle" }, { name: "orange", colour: "var(--model-2)", shape: "square" },
  { name: "aqua", colour: "var(--model-3)", shape: "triangle" }, { name: "yellow", colour: "var(--model-4)", shape: "diamond" },
  { name: "magenta", colour: "var(--model-5)", shape: "down" }, { name: "green", colour: "var(--model-6)", shape: "plus" },
  { name: "violet", colour: "var(--model-7)", shape: "pentagon" }, { name: "red", colour: "var(--model-8)", shape: "star" }]);

/** A name's 32-bit FNV-1a hash, over its UTF-16 code units. @param {string} name */
export function hashOf(name) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < name.length; i++) hash = Math.imul(hash ^ name.charCodeAt(i), 0x01000193) >>> 0;
  return hash;
}

/** Each served model's mark. The colours the table sets go first. Then each other
 * model, by name, takes the colour its name hashes to, or the next free one after it.
 * @param {Served[]} models the router's models, in any order @returns {Map<string, Mark>} */
export function marksOf(models) {
  /** @type {Map<string, Mark>} */ const marks = new Map();
  const taken = new Set();
  for (const { name, colour } of models) {
    const mark = MARKS.find((m) => m.name === colour);
    if (mark && !taken.has(mark)) { marks.set(name, mark); taken.add(mark); }
  }
  for (const { name } of inModelOrder(models.filter((m) => !marks.has(m.name)), (m) => m.name)) {
    const first = hashOf(name) % MARKS.length;
    const mark = MARKS.map((_, i) => MARKS[(first + i) % MARKS.length]).find((m) => !taken.has(m));
    if (!mark) break;
    marks.set(name, mark); taken.add(mark);
  }
  return marks;
}

/** @param {string} name @param {Served[]} models the router's models @returns {Mark | null} */
export const markOf = (name, models) => marksOf(models).get(name) ?? null;

/** The tick before a model's name, in its colour. With no mark the tick hides.
 * @param {Element} el @param {Mark | null} mark */
export function paintMark(el, mark) {
  const node = /** @type {HTMLElement} */ (el);
  node.hidden = !mark;
  if (mark) node.style.setProperty("--colour", mark.colour);
}

/** A model's card or row in its colour (shell.css, `.marked`): its corners, a light
 * that runs along it while the model is on the card, a pulse while it loads.
 * @param {Element} el @param {Mark | null} mark @param {import("./card.js").Place | null} place */
export function markCard(el, mark, place) {
  const node = /** @type {HTMLElement} */ (el);
  node.classList.toggle("marked", Boolean(mark));
  if (mark) node.style.setProperty("--colour", mark.colour); else node.style.removeProperty("--colour");
  node.dataset.place = place ?? "off";
}
