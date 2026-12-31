// @ts-check
// The models, and Hold: the card for one of them alone, for a time.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { cardOf } from "../../lib/card.js";
import { ctxOf } from "../../lib/status.js";
import { drawAddress } from "../../lib/address.js";
import { count, secs, span } from "../../lib/units.js";
import { control } from "../../lib/control.js";
import { markCard, paintMark } from "../../lib/model-mark.js";

/** @typedef {import("../../lib/card.js").CardModel} Model */
/** @typedef {import("../../lib/card.js").Reading} Reading */

/** @param {Element} row @param {Model} m @param {Reading} card
 * @param {Record<string, import("../../lib/status.js").Config>} settings */
function fillModel(row, m, card, settings) {
  const held = card.hold?.model === m.name ? card.hold : null;
  /** @type {HTMLElement} */ (row).dataset.mode = m.mode;
  paintMark(pick(row, "mark"), m.mark);
  markCard(row, m.mark, m.place);
  pick(row, "state").textContent = m.word;
  pick(row, "queue").textContent = held?.left != null ? `${span(held.left)} left`
    : m.waiting ? `${m.waiting} waiting` : "";
  pick(row, "ctx").textContent = count(ctxOf(m.backends, settings));
  pick(row, "swap").textContent = secs(m.usual);
  pick(row, "swapPart").hidden = !card.has;
  pick(row, "hold").hidden = !card.has || Boolean(held);
  pick(row, "release").hidden = !held;
  /** @type {HTMLButtonElement} */ (pick(row, "holdButton")).disabled = Boolean(card.swap);
}

/** @param {Model} m @param {AbortSignal} signal */
function buildModel(m, signal) {
  const row = /** @type {HTMLElement} */ (tpl("tpl-now-model").firstElementChild);
  pick(row, "name").textContent = m.name;
  pick(row, "address").append(drawAddress(m.name));
  const said = pick(row, "said");
  for (const [slot, path, label] of [
    ["holdButton", `hold/${encodeURIComponent(m.name)}`, `Hold the card for ${m.name}`],
    ["releaseButton", "release", `Release the card from ${m.name}`],
  ]) {
    const button = pick(row, slot);
    button.ariaLabel = label;
    button.addEventListener("click", async () => { said.textContent = await control(path); }, { signal });
  }
  return row;
}

/** @param {HTMLElement} host @param {AbortSignal} signal */
export function wireModels(host, signal) {
  listen(["now", "clock", "settings"], ({ now, settings }) => {
    const card = cardOf(now, routerNow());
    reconcileList(host, card.models, (m) => m.name, (m) => {
      const row = buildModel(m, signal);
      fillModel(row, m, card, settings);
      return row;
    }, (row, m) => fillModel(row, m, card, settings));
  }, signal);
}
