// @ts-check
// The models, and Reserve: the card for one of them, for half an hour.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { modelsOf } from "../../lib/status.js";
import { drawAddress } from "../../lib/address.js";
import { count, secs, span } from "../../lib/units.js";
import { routerNow, usualSwap } from "../../lib/usual.js";
import { control } from "../../lib/control.js";

/** @typedef {import("../../lib/status.js").Model} Model */
/** @typedef {import("../../lib/status.js").Now} Now */

/** @param {Model} m @param {Now} now */
function stateWord(m, now) {
  if (m.coming) return "Loading";
  if (m.reserved) return "Reserved";
  if (!m.on) return "Off";
  if (!m.backends.some((be) => be.up)) return "Down";
  return now.card ? "On card" : "On";
}

/** @param {Element} row @param {Model} m @param {Now} now */
function fillModel(row, m, now) {
  const { card } = now;
  const word = stateWord(m, now);
  const until = m.reserved && card?.hold_until ? card.hold_until - routerNow() : null;
  /** @type {HTMLElement} */ (row).dataset.mode =
    word === "Down" ? "down" : m.on || m.coming ? "reserve" : "idle";
  pick(row, "state").textContent = word;
  pick(row, "queue").textContent = until != null ? `${span(Math.max(0, until))} left`
    : m.waiting ? `${m.waiting} waiting` : "";
  pick(row, "ctx").textContent = count(m.ctx);
  pick(row, "swap").textContent = secs(usualSwap(m.name));
  pick(row, "swapPart").hidden = !card;
  pick(row, "reserve").hidden = !card || m.reserved;
  pick(row, "release").hidden = !m.reserved;
  /** @type {HTMLButtonElement} */ (pick(row, "reserveButton")).disabled = Boolean(card?.swap_to);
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
  /** @type {Now | null} */ let last = null;
  const draw = () => {
    if (!last) return;
    const now = last;
    reconcileList(host, modelsOf(now), (m) => m.name, (m) => {
      const row = buildModel(m, signal);
      fillModel(row, m, now);
      return row;
    }, (row, m) => fillModel(row, m, now));
  };
  listen(["now"], ({ now }) => { last = now; draw(); }, signal);
  return draw;
}
