// @ts-check
// What a gate shows, out of the router's status.
import { stateOf, swapOf } from "../../lib/status.js";
import { routerNow, usualSwap } from "../../lib/usual.js";

/** @typedef {import("../../lib/status.js").Now} Now */
/** @typedef {import("../../lib/status.js").State} State */
/** @typedef {import("../../lib/status.js").Swap} Swap */
/** @typedef {{ state: State, swap: Swap | null, arcShare: number }} View */

const HOLD_SECONDS = 1800;        // what Reserve asks for (bin/router/web/handler.py)

/** The share of the outer line: how far a swap or a read is, or what is left of
 * a reservation. @param {Now} now @param {State} state @param {Swap | null} swap @param {number} at */
export function arcShare(now, state, swap, at) {
  if (swap) return swap.share;
  if (state.mode === "read") {
    const reading = state.turns.filter((t) => !t.writing);
    const total = reading.reduce((n, t) => n + t.total, 0);
    return total ? 1 - reading.reduce((n, t) => n + t.left, 0) / total : 0;
  }
  if (state.mode !== "reserve") return 0;
  const until = now.card?.hold_until;
  return until ? Math.min(1, Math.max(0, until - at) / HOLD_SECONDS) : 1;
}

/** @param {Now} now @param {boolean} link whether the stream is open @returns {View} */
export function gateView(now, link) {
  const said = stateOf(now);
  if (!link) {
    const state = { ...said, mode: /** @type {const} */ ("down"), word: "Offline", rate: null, reason: null };
    return { state, swap: null, arcShare: 0 };
  }
  const at = routerNow(), swap = swapOf(now.card, usualSwap(said.model), at);
  return { state: said, swap, arcShare: arcShare(now, said, swap, at) };
}
