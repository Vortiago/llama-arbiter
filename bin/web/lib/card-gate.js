// @ts-check
// What the card's gate shows, out of the router's status. Pure.
import { stateOf } from "./status.js";
import { cardOf } from "./card.js";
import { rate, secs } from "./units.js";

/** @typedef {import("./status.js").Now} Now */
/** @typedef {import("./status.js").State} State */
/** @typedef {import("./card.js").Reading} Reading */
/** @typedef {import("../components/gate/gate.js").GateView} GateView */
/** @typedef {{ state: State, card: Reading }} CardRead */

/** The card, and what it does. With no stream the card is down.
 * @param {Now} now @param {boolean} link whether the stream is open
 * @param {number} at the router's clock, in unix seconds @returns {CardRead} */
export function readCard(now, link, at) {
  const card = cardOf(now, at), state = stateOf(now, card);
  if (link) return { state, card };
  return { card, state: { ...state, mode: "down", word: "Offline", rate: null, reason: null } };
}

/** How far a swap or a read is, or what is left of a card hold. @param {CardRead} read */
function arcOf({ state, card }) {
  if (card.swap) return card.swap.share;
  if (state.mode === "read") {
    const reading = state.turns.filter((t) => !t.writing);
    const total = reading.reduce((n, t) => n + t.total, 0);
    return total ? 1 - reading.reduce((n, t) => n + t.left, 0) / total : 0;
  }
  return state.mode === "hold" ? card.hold?.share ?? 1 : 0;
}

/** @param {CardRead} read @returns {GateView} */
export function cardGate({ state, card }) {
  const down = state.mode === "down", swap = down ? null : card.swap;
  const moving = state.mode === "write" || state.mode === "read";
  const [figure, unit] = swap ? [secs(swap.sofar), swap.usual ? `of ${secs(swap.usual)}` : ""]
    : down ? ["–", ""] : [moving ? rate(state.rate) : "0", "tok/s"];
  return { mode: state.mode, model: state.model, figure, unit, turn: 0, swap,
    arc: down ? 0 : arcOf({ state, card }),
    rain: state.mode === "write" ? state.rate ?? 0 : 0 };
}
