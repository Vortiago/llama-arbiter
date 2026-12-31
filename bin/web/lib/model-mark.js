// @ts-check
// A model's own mark: a colour and a shape. The router gives each model its
// colour (router/colours.py), and the mark is that colour's.
import { pick } from "./templates.js";

/** @typedef {"circle" | "square" | "triangle" | "diamond" | "down" | "plus" | "pentagon" | "star"} Shape */
/** @typedef {{ name: string, colour: string, shape: Shape }} Mark */
/** A model as the page keeps it (lib/status.js nowOf). @typedef {{ name: string, mark: Mark | null }} Marked */

/** The colours the router gives out, each with its own shape (shell.css --model-N).
 * No grey: a model with none of these has no mark.
 * @type {readonly Mark[]} */
export const MARKS = Object.freeze([
  { name: "blue", colour: "var(--model-1)", shape: "circle" }, { name: "orange", colour: "var(--model-2)", shape: "square" },
  { name: "aqua", colour: "var(--model-3)", shape: "triangle" }, { name: "yellow", colour: "var(--model-4)", shape: "diamond" },
  { name: "magenta", colour: "var(--model-5)", shape: "down" }, { name: "green", colour: "var(--model-6)", shape: "plus" },
  { name: "violet", colour: "var(--model-7)", shape: "pentagon" }, { name: "red", colour: "var(--model-8)", shape: "star" }]);

/** @param {string | null | undefined} colour the router's name for it @returns {Mark | null} */
export const markFor = (colour) => MARKS.find((m) => m.name === colour) ?? null;

/** The mark of the model of this name. @param {Marked[]} models @param {string} name @returns {Mark | null} */
export const markIn = (models, name) => models.find((m) => m.name === name)?.mark ?? null;

/** What a swatch or a line is drawn in: a model's mark, or a colour of the page's own.
 * @typedef {{ colour: string, shape?: Shape }} Paint */

/** A model with no mark is drawn in ink. @param {Paint | null} paint */
export const colourOf = (paint) => paint?.colour ?? "var(--ink)";

/** @param {Paint | null} paint @returns {Shape} */
export const shapeOf = (paint) => paint?.shape ?? "circle";

/** A swatch in a chart, in the colour and shape of its model. @param {Element} el @param {Paint | null} paint */
export function paintSwatch(el, paint) {
  const node = /** @type {HTMLElement} */ (el);
  node.style.setProperty("--colour", colourOf(paint));
  node.dataset.shape = shapeOf(paint);
}

/** The tick before a model's name, in its colour. With no mark the tick hides.
 * @param {Element} el @param {Mark | null} mark */
export function paintMark(el, mark) {
  const node = /** @type {HTMLElement} */ (el);
  node.hidden = !mark;
  if (mark) node.style.setProperty("--colour", mark.colour);
}

/** A model's card or row in its colour (shell.css, `.marked`): its corners, its tick, a
 * light that runs along it while the model is on the card, a pulse while it loads.
 * @param {Element} el @param {Mark | null} mark @param {import("./card.js").Place | null} place */
export function markCard(el, mark, place) {
  const node = /** @type {HTMLElement} */ (el);
  node.classList.toggle("marked", Boolean(mark));
  pick(node, "mark").hidden = !mark;
  if (mark) node.style.setProperty("--colour", mark.colour); else node.style.removeProperty("--colour");
  node.dataset.place = place ?? "off";
}
