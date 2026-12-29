// @ts-check
// What a request for a model waits for before it reaches that model. No DOM.
import { progress, span } from "../../lib/units.js";

/** @typedef {{ word: string, says: string, why: string, lit: number }} Wait
 *  `lit` is how many glyphs of the model's address are lit. */

/** @param {import("../../lib/card.js").Reading} card @param {string} model
 * @param {number} since when the request was sent @param {number} at the time now
 * @returns {Wait | null} null when the model is on the card */
export function waitOf(card, model, since, at) {
  const m = card.models.find((x) => x.name === model);
  if (!card.has || !m?.why) return null;
  const { swap } = card;
  if (swap && swap.to === model) return { word: "Swapping", says: progress(swap.sofar, swap.usual), why: "", lit: Math.floor(7 * swap.share) };
  return { word: "Waiting", says: span(Math.max(0, at - since)), lit: 0, why: m.why };
}
