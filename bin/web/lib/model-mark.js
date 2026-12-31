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

/** A model's mark before its name. With no mark the element hides.
 * @param {Element} el @param {Mark | null} mark */
export function paintMark(el, mark) {
  const node = /** @type {HTMLElement} */ (el);
  node.hidden = !mark;
  if (!mark) return;
  node.style.setProperty("--colour", mark.colour);
  node.dataset.shape = mark.shape;
}
