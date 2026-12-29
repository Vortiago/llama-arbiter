// @ts-check
// What a gate shows, out of the router's status.
import { stateOf } from "../../lib/status.js";
import { cardOf } from "../../lib/card.js";

/** @typedef {import("../../lib/status.js").Now} Now */
/** @typedef {import("../../lib/status.js").State} State */
/** @typedef {import("../../lib/card.js").Reading} Reading */
/** @typedef {import("../../lib/card.js").Swap} Swap */
/** @typedef {{ state: State, card: Reading, swap: Swap | null, arcShare: number }} View */

/** The share of the outer line: how far a swap or a read is, or what is left of
 * a card hold. @param {State} state @param {Reading} card */
export function arcShare(state, card) {
  if (card.swap) return card.swap.share;
  if (state.mode === "read") {
    const reading = state.turns.filter((t) => !t.writing);
    const total = reading.reduce((n, t) => n + t.total, 0);
    return total ? 1 - reading.reduce((n, t) => n + t.left, 0) / total : 0;
  }
  return state.mode === "hold" ? card.hold?.share ?? 1 : 0;
}

/** @param {Now} now @param {boolean} link whether the stream is open
 * @param {number} at the router's clock, in unix seconds @returns {View} */
export function gateView(now, link, at) {
  const card = cardOf(now, at), said = stateOf(now, card);
  if (!link) {
    const state = { ...said, mode: /** @type {const} */ ("down"), word: "Offline", rate: null, reason: null };
    return { state, card, swap: null, arcShare: 0 };
  }
  return { state: said, card, swap: card.swap, arcShare: arcShare(said, card) };
}
