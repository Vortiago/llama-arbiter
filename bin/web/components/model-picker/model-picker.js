// @ts-check
// Which model gets a request, and what asking for it costs: nothing, or a swap.
import { loadParts } from "../../lib/load.js";
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { cardOf } from "../../lib/card.js";
import { secs } from "../../lib/units.js";
import { markIn, paintMark } from "../../lib/model-mark.js";

/** @typedef {import("../../lib/card.js").CardModel} Model */

/** @param {Model} m */
function labelOf(m) {
  if (m.place !== "off") return `${m.name}, ${m.word.toLowerCase()}`;
  return m.usual == null ? m.name : `${m.name}, ${secs(m.usual)} swap`;
}

/** Until the reader picks one, it is the model on the card.
 * @param {AbortSignal} signal */
export async function createModelPicker(signal) {
  await loadParts(import.meta.url, "./model-picker.html", "./model-picker.css", signal);
  const el = /** @type {HTMLElement} */ (tpl("tpl-model-picker").firstElementChild);
  const select = /** @type {HTMLSelectElement} */ (pick(el, "select"));
  let picked = false;
  /** @type {Model[]} */ let models = [];
  const paint = () => paintMark(pick(el, "mark"), markIn(models, select.value));
  select.addEventListener("change", () => { picked = true; paint(); }, { signal });
  listen(["now"], ({ now }) => {
    const card = cardOf(now, routerNow()), chosen = select.value;
    models = card.models;
    const fill = (/** @type {Element} */ row, /** @type {Model} */ m) => {
      const option = /** @type {HTMLOptionElement} */ (row);
      const label = labelOf(m);
      // Setting the same text again closes an open list in some browsers.
      if (option.textContent !== label) option.textContent = label;
      option.value = m.name;
    };
    reconcileList(select, models, (m) => m.name, (m) => {
      const option = /** @type {Element} */ (tpl("tpl-model-picker-option").firstElementChild);
      fill(option, m);
      return option;
    }, fill);
    select.value = picked ? chosen || models[0].name : card.model;
    paint();
  }, signal);
  return { el, value: () => select.value, models: () => models,
    /** @param {boolean} off */
    disable(off) { select.disabled = off; } };
}
