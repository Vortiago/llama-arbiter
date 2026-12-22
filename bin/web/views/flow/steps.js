// @ts-check
// The five steps of a turn, each with its number. No DOM.
import { count, gib, rate, span } from "../../lib/units.js";

/** @typedef {import("./director.js").Scene} Scene */
/** @typedef {{ name: string, value: string, note: string, share: number, state: "next" | "now" | "done" }} Step */

/** @type {Record<string, { step: number, word: string }>} */
const MOVES = { recalled: { step: 1, word: "Recalling" }, "loaded opening": { step: 1, word: "Loading" }, parked: { step: 4, word: "Saving" } };
const PHASES = { read: 2, write: 3, done: 4 };

/** @type {Record<string, string>} */ const DOING = { read: "Reading", write: "Writing" };

/** What this gate does. The card's own word is of all its turns.
 * @param {string} card @param {Scene["shown"]} shown @param {Scene["move"]} move */
export function wordOf(card, shown, move) {
  if (move) return MOVES[move.did].word;
  if (shown && shown.phase in DOING) return DOING[shown.phase];
  return Object.values(DOING).includes(card) ? "Idle" : card;
}

/** @param {{ shown: Scene["shown"], move: Scene["move"], swap: import("../../lib/status.js").Swap | null,
 *           waiting: { waited: number, why: string }[] }} scene @returns {Step[]} */
export function stepsOf({ shown, move, swap, waiting }) {
  const oldest = swap && !shown ? [...waiting].sort((a, b) => b.waited - a.waited)[0] : undefined;
  const at = move ? MOVES[move.did].step : shown ? PHASES[shown.phase] : oldest ? 0 : -1;
  const perSecond = `${rate(shown?.rate)} tok/s`;
  /** @type {[string, () => string, string, number][]} name, value, note, how far */
  const all = [
    ["Wait", () => span(oldest ? oldest.waited : shown?.waited), oldest?.why ?? "", 1],
    ["Cache", () => count(shown?.cached), shown?.started ?? "", move?.k ?? 1],
    ["Read", () => count(shown?.read), shown?.phase === "read" ? perSecond : "", shown?.toRead ? shown.read / shown.toRead : 1],
    ["Write", () => count(shown?.written), shown?.rate && shown.phase !== "read" ? perSecond : "", shown?.limit ? shown.written / shown.limit : 1],
    ["Save", () => gib(shown?.saved), "", move?.k ?? 1],
  ];
  return all.map(([name, value, note, share], i) => {
    const done = i < at || (i === 4 && !move && shown?.saved != null);
    const now = i === at && !done && !(i === 4 && !move);
    const state = now ? "now" : done ? "done" : "next";
    return { name, state, value: state === "next" ? "–" : value(), note: state === "next" ? "" : note,
      share: now ? share : done ? 1 : 0 };
  });
}
