// @ts-check
// The turns with no slot yet, and the models with turns that wait for the card.
import { loadCSS, loadTemplates, pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { waitingOf } from "../../lib/status.js";
import { count, span } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").Waiting} Waiting */

/** @param {Element} row @param {Waiting} w */
function fill(row, w) {
  pick(row, "what").textContent = w.count > 1 ? `${w.what}, ${w.count}` : w.what;
  pick(row, "waited").textContent = span(w.waited);
  pick(row, "size").textContent = w.tokens == null ? "" : `${count(w.tokens)} tokens`;
  pick(row, "why").textContent = w.why;
}

/** @param {Waiting} w */
function build(w) {
  const row = /** @type {Element} */ (tpl("tpl-waiting-list-row").firstElementChild);
  fill(row, w);
  return row;
}

/** @param {AbortSignal} signal */
export async function createWaitingList(signal) {
  loadCSS(import.meta.url, "./waiting-list.css", signal);
  await loadTemplates(new URL("./waiting-list.html", import.meta.url).href);
  const el = /** @type {HTMLElement} */ (tpl("tpl-waiting-list").firstElementChild);
  const rows = pick(el, "rows");
  listen(["now"], ({ now }) => reconcileList(rows, waitingOf(now), (w) => w.key, build, fill), signal);
  return { el };
}
