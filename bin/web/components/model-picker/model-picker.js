// @ts-check
// Which model gets a request, and what asking for it costs: nothing, or a swap.
import { loadTemplates, pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { modelsOf } from "../../lib/status.js";
import { secs } from "../../lib/units.js";
import { usualSwap } from "../../lib/usual.js";

/** @typedef {import("../../lib/status.js").Model} Model */

/** @type {Promise<void> | undefined} */ let ready;
const ensure = () => (ready ??= loadTemplates(new URL("./model-picker.html", import.meta.url).href));

/** @param {Model} m */
function labelOf(m) {
  if (m.on) return `${m.name}, on card`;
  if (m.coming) return `${m.name}, loading`;
  const usual = usualSwap(m.name);
  return usual == null ? m.name : `${m.name}, ${secs(usual)} swap`;
}

/** Until the reader picks one, it is the model on the card.
 * @param {AbortSignal} signal */
export async function createModelPicker(signal) {
  await ensure();
  const el = /** @type {HTMLElement} */ (tpl("tpl-model-picker").firstElementChild);
  const select = /** @type {HTMLSelectElement} */ (pick(el, "select"));
  let picked = false;
  select.addEventListener("change", () => { picked = true; }, { signal });
  listen(["now"], ({ now }) => {
    const models = modelsOf(now), chosen = select.value;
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
    const card = models.find((m) => m.on || m.coming)?.name;
    select.value = picked || !card ? chosen || models[0].name : card;
  }, signal);
  return { el, value: () => select.value,
    /** @param {boolean} off */
    disable(off) { select.disabled = off; } };
}
