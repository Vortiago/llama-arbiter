// @ts-check
// What the card's gate shows, out of the router's status. Pure.
import { stateOf } from "./status.js";
import { cardOf } from "./card.js";
import { progressParts, rate } from "./units.js";
import { dial } from "../components/gate/geometry.js";
import { markIn } from "./model-mark.js";

/** @typedef {import("./status.js").Now} Now */
/** @typedef {import("./status.js").State} State */
/** @typedef {import("./card.js").Reading} Reading */
/** @typedef {import("../components/gate/gate.js").GateView} GateView */
/** @typedef {{ state: State, card: Reading }} CardRead */

/** Slower than this and the ring looks stuck; the usual swap turns it seven times. */
const SLOWEST_SPIN = 6;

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
    const reading = state.work.filter((w) => !w.writing);
    const total = reading.reduce((n, w) => n + w.total, 0);
    return total ? 1 - reading.reduce((n, w) => n + w.left, 0) / total : 0;
  }
  return state.mode === "hold" ? card.hold?.share ?? 1 : 0;
}

/** A down card draws no chevron and no glyph. The chevrons are in the colour of the model
 * on the card, or the one that loads, and in the gate's own with no model colour.
 * @param {CardRead} read @returns {GateView} */
export function cardGate({ state, card }) {
  const down = state.mode === "down", swap = down ? null : card.swap;
  const moving = state.mode === "write" || state.mode === "read";
  const [figure, unit] = swap ? progressParts(swap.sofar, swap.usual)
    : down ? ["–", ""] : [moving ? rate(state.rate) : "0", "tok/s"];
  const { lit, locked } = down ? { lit: 0, locked: 0 } : dial(swap ? swap.share : null);
  const colour = markIn(card.models, state.model)?.colour ?? null;
  return { mode: state.mode, model: state.model, colour, figure, unit, turn: 0,
    arc: down ? 0 : arcOf({ state, card }),
    rain: state.mode === "write" ? state.rate ?? 0 : 0,
    lit, locked, spin: swap?.usual ? Math.min(SLOWEST_SPIN, (0.8 * swap.usual) / 7) : 0.8,
    swapping: swap !== null };
}
