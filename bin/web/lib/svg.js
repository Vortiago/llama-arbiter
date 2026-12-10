// @ts-check
// SVG elements for the views that draw charts.

const SVG = "http://www.w3.org/2000/svg";

/** An SVG element with its attributes.
 * @param {string} name @param {Record<string, string | number>} attrs */
export function el(name, attrs) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/** A text label at (x, y), added to g.
 * @param {Element} g @param {number} x @param {number} y @param {string} text
 * @param {Record<string, string | number>} [attrs] */
export function label(g, x, y, text, attrs = {}) {
  const t = el("text", { x: x.toFixed(1), y: y.toFixed(1), ...attrs });
  t.textContent = text;
  g.appendChild(t);
}
