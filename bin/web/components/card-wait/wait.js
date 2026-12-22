// @ts-check
// What a request for a model waits for before it reaches that model. No DOM.
import { swapOf } from "../../lib/status.js";
import { progress, span } from "../../lib/units.js";

/** @typedef {{ word: string, says: string, why: string, lit: number }} Wait
 *  `lit` is how many glyphs of the model's address are lit. */

/** @param {import("../../lib/status.js").Now} now @param {string} model
 * @param {number | null} usual seconds a swap to it takes
 * @param {number} since when the request was sent @param {number} at the time now
 * @returns {Wait | null} null when the model is on the card */
export function waitOf({ card }, model, usual, since, at) {
  if (!card || (card.loaded === model && !card.swap_to)) return null;
  const swap = card.swap_to === model ? swapOf(card, usual, at) : null;
  if (swap) return { word: "Swapping", says: progress(swap.sofar, swap.usual), why: "", lit: Math.floor(7 * swap.share) };
  return { word: "Waiting", says: span(Math.max(0, at - since)), lit: 0,
    why: card.held && card.held !== model ? "card reserved" : "card busy" };
}
