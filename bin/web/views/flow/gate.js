// @ts-check
// What one slot's gate shows: the card's gate, seen from the turn in the slot. Pure.
import { cardWorks, shareOf, workingOf } from "./phase.js";

/** @typedef {import("../../components/gate/gate.js").GateView} GateView */
/** @typedef {Pick<import("./director.js").Scene, "shown" | "move">} Scene */

/** Degrees: the ring turns three glyphs for each step. */
const GLYPHS_A_STEP = 27.7;

/** The slot's own work, else what the card does. The card reads or writes for
 * other slots too, so a slot with no work of its own is idle then.
 * @param {GateView["mode"]} card @param {Scene} scene @returns {GateView["mode"]} */
function modeOf(card, { shown, move }) {
  if (move) return "move";
  return workingOf(shown) ?? (cardWorks(card) ? "idle" : card);
}

/** How far the step is that the turn is in. A write with no limit draws no arc.
 * @param {Scene} scene @param {number} card */
function arcOf({ shown, move }, card) {
  if (move) return move.k;
  return shown && workingOf(shown) ? shareOf(shown, 0) : card;
}

/** @param {GateView} card the card's gate @param {Scene} scene @param {string} model the slot's
 * @param {number} step the step the turn is in, -1 for none @returns {GateView} */
export function slotGate(card, scene, model, step) {
  return { ...card, mode: modeOf(card.mode, scene), model, arc: arcOf(scene, card.arc),
    turn: Math.max(0, step) * GLYPHS_A_STEP, rain: 0 };
}
