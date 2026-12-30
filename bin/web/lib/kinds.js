// @ts-check
// Each start and file move the router sends, by its word, and what the views
// make of it. A new kind is one row here. No DOM.

/** `step`: the Flow step it plays in. `word`: what the gate says while it plays.
 * `toCard`: the file goes into the slot, not out of it. `start`: what a turn it
 * puts in the slot started from. `opening`: the file is an opening, not a copy.
 * @typedef {{ step: number, word: string, toCard: boolean, start: string | null, opening: boolean }} Move */

/** The file moves the Flow view plays. Another move is not played.
 * @type {Record<string, Move>} */
export const MOVES = {
  recall: { step: 1, word: "Recalling", toCard: true, start: "recall", opening: false },
  "recall opening": { step: 1, word: "Recalling", toCard: true, start: "opening", opening: true },
  park: { step: 4, word: "Parking", toCard: false, start: null, opening: false },
};

/** How a turn started. `inSlot`: its own cache was in the slot. `readsAll`: it read the whole prompt.
 * @type {Record<string, { inSlot: boolean, readsAll: boolean }>} */
export const STARTS = {
  slot: { inSlot: true, readsAll: false },
  recall: { inSlot: false, readsAll: false },
  opening: { inSlot: false, readsAll: false },
  cold: { inSlot: false, readsAll: true },
};

/** @param {string} did @returns {Move | undefined} */
export const moveOf = (did) => (Object.hasOwn(MOVES, did) ? MOVES[did] : undefined);

/** What a turn in a slot started from: the file a move put there, else its own cache.
 * @param {{ did: string } | undefined} loaded @param {number} cached */
export const startOf = (loaded, cached) =>
  (loaded && moveOf(loaded.did)?.start) || (cached ? "slot" : "cold");
