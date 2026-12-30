// @ts-check
// What a turn does in its slot: one table for the gate and the steps. Pure.

/** @typedef {import("./shown.js").Shown} Shown */
/** `step`: its Flow step. `word`: what the gate says while the turn works in it.
 * @typedef {{ step: number, word: string }} Phase */

/** @type {Record<Shown["phase"], Phase>} */
export const PHASES = { read: { step: 2, word: "Reading" }, write: { step: 3, word: "Writing" }, done: { step: 4, word: "" } };

/** The phase the slot's own turn works in, else null. Read and write are card modes too.
 * @param {Shown | null} shown @returns {"read" | "write" | null} */
export const workingOf = (shown) => (shown && shown.phase !== "done" ? shown.phase : null);

/** The card works in this mode for some slot. A slot with no work of its own is idle then.
 * @param {string} mode */
export const cardWorks = (mode) => mode === "read" || mode === "write";

/** How far the turn's phase is, 0 to 1. A write with no limit has no end, so
 * the caller gives its share. @param {Shown} shown @param {number} unlimited */
export function shareOf(shown, unlimited) {
  if (shown.phase === "read") return shown.toRead ? shown.read / shown.toRead : 1;
  if (shown.phase === "write") return shown.limit ? shown.written / shown.limit : unlimited;
  return 1;
}
