// @ts-check
// The models, and Hold: the card for one of them alone, for a time.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { modelsOf } from "../../lib/status.js";
import { cardOf } from "../../lib/card.js";
import { drawAddress } from "../../lib/address.js";
import { count, secs, span } from "../../lib/units.js";
import { routerNow } from "../../lib/usual.js";
import { control } from "../../lib/control.js";

/** @typedef {import("../../lib/status.js").Model & { onCard: import("../../lib/card.js").CardModel }} Model */
/** @typedef {import("../../lib/card.js").Reading} Reading */

/** @param {Element} row @param {Model} m @param {Reading} card */
function fillModel(row, m, card) {
  const held = card.hold?.model === m.name ? card.hold : null;
  /** @type {HTMLElement} */ (row).dataset.mode = m.onCard.mode;
  pick(row, "state").textContent = m.onCard.word;
  pick(row, "queue").textContent = held?.left != null ? `${span(held.left)} left`
    : m.onCard.waiting ? `${m.onCard.waiting} waiting` : "";
  pick(row, "ctx").textContent = count(m.ctx);
  pick(row, "swap").textContent = secs(m.onCard.usual);
  pick(row, "swapPart").hidden = !card.has;
  pick(row, "reserve").hidden = !card.has || Boolean(held);
  pick(row, "release").hidden = !held;
  /** @type {HTMLButtonElement} */ (pick(row, "reserveButton")).disabled = Boolean(card.swap);
}

/** @param {Model} m @param {AbortSignal} signal */
function buildModel(m, signal) {
  const row = /** @type {HTMLElement} */ (tpl("tpl-now-model").firstElementChild);
  pick(row, "name").textContent = m.name;
  pick(row, "address").append(drawAddress(m.name));
  const said = pick(row, "said");
  for (const [slot, path, label] of [
    ["reserveButton", `hold/${encodeURIComponent(m.name)}`, `Reserve the card for ${m.name}`],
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
  /** @type {import("../../lib/status.js").Now | null} */ let last = null;
  const draw = () => {
    if (!last) return;
    const card = cardOf(last, routerNow());
    const models = modelsOf(last).map((m, i) => ({ ...m, onCard: card.models[i] }));
    reconcileList(host, models, (m) => m.name, (m) => {
      const row = buildModel(m, signal);
      fillModel(row, m, card);
      return row;
    }, (row, m) => fillModel(row, m, card));
  };
  listen(["now"], ({ now }) => { last = now; draw(); }, signal);
  return draw;
}
