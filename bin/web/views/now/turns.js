// @ts-check
// The turns that run.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { turnsOf } from "../../lib/turns.js";
import { count, rate, share, span } from "../../lib/units.js";
import { chipOf, fillChip } from "../../lib/model-chip.js";

/** @typedef {import("../../lib/status.js").Work} Work */
/** @typedef {{ id: number, conv: string, work: Work, chip: import("../../lib/model-chip.js").Chip | null }} Running */

/** @param {Element} row @param {Running} turn */
function fillTurn(row, { conv, work: t, chip }) {
  const el = /** @type {HTMLElement} */ (row);
  const part = (/** @type {number} */ n) => `${t.total ? (100 * n) / t.total : 0}%`;
  el.style.setProperty("--cached", part(t.cached));
  el.style.setProperty("--read", part(t.read));
  el.style.setProperty("--written", t.limit ? `${(100 * t.written) / t.limit}%` : "0%");
  pick(row, "conv").textContent = conv;
  fillChip(pick(row, "chip"), chip);
  pick(row, "total").textContent = count(t.total);
  pick(row, "cached").textContent = `${count(t.cached)} cached`;
  pick(row, "read").textContent = `${count(t.read)} read`;
  pick(row, "left").textContent = t.left ? `${count(t.left)} left` : "";
  // A rate is only of the work the turn does now.
  pick(row, "readRate").textContent = t.writing ? "" : `${rate(t.rate)} tok/s`;
  pick(row, "timeLeft").textContent = !t.writing && t.rate && t.left ? `${span(t.left / t.rate)} left` : "";
  pick(row, "written").textContent = t.limit ? `${count(t.written)} / ${count(t.limit)}` : count(t.written);
  pick(row, "bar").hidden = !t.limit;
  pick(row, "writeRate").textContent = t.writing ? `${rate(t.rate)} tok/s` : "";
  pick(row, "accept").textContent = t.writing && t.accept ? `${share(t.accept, 100)} drafts accepted` : "";
}

/** @param {Running} t */
function buildTurn(t) {
  const row = /** @type {Element} */ (tpl("tpl-now-turn").firstElementChild);
  fillTurn(row, t);
  return row;
}

/** @param {HTMLElement} running @param {AbortSignal} signal */
export function wireTurns(running, signal) {
  listen(["now"], (said) => {
    const at = turnsOf(said).flatMap((turn) => (turn.work
      ? [{ id: turn.id, conv: turn.conv, work: turn.work, chip: chipOf(turn, said.now.models) }] : []));
    reconcileList(running, at, (t) => String(t.id), buildTurn, fillTurn);
  }, signal);
}
