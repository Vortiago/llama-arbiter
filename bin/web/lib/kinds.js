// @ts-check
// Each start and file move the router sends, by its word, and what the views
// make of it. A new kind is one row here. No DOM.

/** `step`: the Flow step it plays in. `word`: what the gate says while it plays.
 * `start`: what a turn it puts in the slot started from, null for a move out of the slot.
 * @typedef {{ step: number, word: string, start: string | null }} Move */

/** The file moves the Flow view plays. Another move is not played.
 * @type {Record<string, Move>} */
export const MOVES = {
  recall: { step: 1, word: "Recalling", start: "recall" },
  "recall opening": { step: 1, word: "Recalling", start: "opening" },
  park: { step: 4, word: "Parking", start: null },
};

/** The file moves the router sends that the Flow view does not play. */
export const NOT_PLAYED = ["park opening"];

/** Moves an older router sent, which a row from it can still name. They are not played. */
export const OLD_MOVES = ["handoff"];

/** How a turn started. */
export const STARTS = ["slot", "recall", "opening", "cold"];

/** @param {string} did @returns {Move | undefined} */
export const moveOf = (did) => (Object.hasOwn(MOVES, did) ? MOVES[did] : undefined);

/** The move puts a file into the slot. @param {string} did */
export const toCard = (did) => Boolean(moveOf(did)?.start);
