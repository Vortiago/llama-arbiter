// @ts-check
// One choice out of a few, side by side: radio buttons, so the arrow keys work.
import { loadCSS, loadTemplates, pick, tpl } from "../../lib/templates.js";

/** @type {Promise<unknown> | undefined} */ let ready;
const ensure = () => (ready ??= Promise.all([
  loadTemplates(new URL("./segmented.html", import.meta.url).href),
  loadCSS(import.meta.url, "./segmented.css"),
]));
let made = 0;

/** @template {string} T
 * @param {{ label: string, options: [T, string][], value: T, onPick: (id: T) => void }} props
 * @param {AbortSignal} signal */
export async function createSegmented({ label, options, value, onPick }, signal) {
  await ensure();
  const el = /** @type {HTMLElement} */ (tpl("tpl-segmented").firstElementChild);
  const group = `segmented-${++made}`;
  el.ariaLabel = label;
  for (const [id, name] of options) {
    const option = tpl("tpl-segmented-option");
    const input = /** @type {HTMLInputElement} */ (option.querySelector("input"));
    pick(option, "name").textContent = name;
    input.name = group;
    input.checked = id === value;
    input.addEventListener("change", () => onPick(id), { signal });
    el.append(option);
  }
  return { el };
}
