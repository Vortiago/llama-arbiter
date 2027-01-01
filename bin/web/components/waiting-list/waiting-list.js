// @ts-check
// The turns with no slot yet, and the models with turns that wait for the card.
import { loadParts } from "../../lib/load.js";
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { waitingOf } from "../../lib/status.js";
import { cardOf } from "../../lib/card.js";
import { count, span } from "../../lib/units.js";
import { shownOf } from "./shown.js";
import { paintMark } from "../../lib/model-mark.js";
import { fillChip } from "../../lib/model-chip.js";

/** @typedef {import("../../lib/status.js").Waiting} Waiting */

/** @param {Element} row @param {Waiting} w */
function fill(row, w) {
  pick(row, "what").textContent = w.count > 1 ? `${w.what}, ${w.count}` : w.what;
  pick(row, "waited").textContent = span(w.waited);
  pick(row, "size").textContent = w.tokens == null ? "" : `${count(w.tokens)} tokens`;
  pick(row, "why").textContent = w.why;
  paintMark(pick(row, "mark"), w.mark);
  fillChip(pick(row, "chip"), w.chip);
}

/** @param {Waiting} w */
function build(w) {
  const row = /** @type {Element} */ (tpl("tpl-waiting-list-row").firstElementChild);
  fill(row, w);
  return row;
}

/** @param {{ limit?: number | null }} props the most rows to show; the rest fold into a count
 * @param {AbortSignal} signal */
export async function createWaitingList({ limit = null }, signal) {
  await loadParts(import.meta.url, "./waiting-list.html", "./waiting-list.css", signal);
  const el = /** @type {HTMLElement} */ (tpl("tpl-waiting-list").firstElementChild);
  const [rows, more, total] = ["rows", "more", "total"].map((s) => pick(el, s));
  listen(["now"], ({ now }) => {
    const shown = shownOf(waitingOf(now, cardOf(now, routerNow())), limit);
    reconcileList(rows, shown.rows, (w) => w.key, build, fill);
    total.textContent = shown.total ? count(shown.total) : "";
    more.textContent = `${count(shown.more)} more`;
    more.hidden = !shown.more;
  }, signal);
  return { el };
}
