// @ts-check
// A model's own mark: a colour and a shape. Its place in the router's list of
// served models fixes it, so a sorted, filtered or hidden list repaints no
// model. No mark is used twice: a model past the last one has none.

/** @typedef {"circle" | "square" | "triangle" | "diamond" | "down" | "plus" | "pentagon" | "star"} Shape */
/** @typedef {{ name: string, colour: string, shape: Shape }} Mark */

/** The colours a model may have, each with its own shape (shell.css --model-N). No grey:
 * a model with none of these has no mark.
 * @type {Mark[]} */
const MARKS = [
  { name: "blue", colour: "var(--model-1)", shape: "circle" }, { name: "orange", colour: "var(--model-2)", shape: "square" },
  { name: "aqua", colour: "var(--model-3)", shape: "triangle" }, { name: "yellow", colour: "var(--model-4)", shape: "diamond" },
  { name: "magenta", colour: "var(--model-5)", shape: "down" }, { name: "green", colour: "var(--model-6)", shape: "plus" },
  { name: "violet", colour: "var(--model-7)", shape: "pentagon" }, { name: "red", colour: "var(--model-8)", shape: "star" }];

/** @param {number} place in the router's models @returns {Mark | null} */
export const markAt = (place) => MARKS[place] ?? null;

/** @param {string} name @param {string[]} served the router's models, in its order @returns {Mark | null} */
export const markOf = (name, served) => markAt(served.indexOf(name));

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
