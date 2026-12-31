// @ts-check
// A model's own mark: a colour and a shape. Its place in the router's list of
// served models fixes it, so a sorted, filtered or hidden list repaints no
// model. No mark is used twice: a model past the last one has none.

/** @typedef {"circle" | "square" | "triangle" | "diamond"} Shape */
/** @typedef {{ colour: string, shape: Shape }} Mark */

/** @type {Mark[]} */
const MARKS = [
  { colour: "var(--model-1)", shape: "circle" }, { colour: "var(--model-2)", shape: "square" },
  { colour: "var(--model-3)", shape: "triangle" }, { colour: "var(--model-4)", shape: "diamond" }];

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
