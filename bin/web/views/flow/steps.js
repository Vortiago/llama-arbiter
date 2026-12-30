// @ts-check
// The five steps of a turn, each with its number. No DOM.
import { MOVES } from "../../lib/kinds.js";
import { count, gib, rate, span } from "../../lib/units.js";
import { PHASES, cardWorks, shareOf, workingOf } from "./phase.js";

/** @typedef {import("./director.js").Scene} Scene */
/** @typedef {{ name: string, value: string, note: string, share: number, state: "next" | "now" | "done" }} Step */

/** What this gate does. The card's own word is of all its turns.
 * @param {{ mode: string, word: string }} card @param {Scene["shown"]} shown @param {Scene["move"]} move */
export function wordOf(card, shown, move) {
  if (move) return MOVES[move.did].word;
  const own = workingOf(shown);
  if (own) return PHASES[own].word;
  return cardWorks(card.mode) ? "Idle" : card.word;
}

/** @param {{ shown: Scene["shown"], move: Scene["move"], swap: import("../../lib/card.js").Swap | null,
 *           waiting: { waited: number, why: string }[] }} scene @returns {Step[]} */
export function stepsOf({ shown, move, swap, waiting }) {
  const oldest = swap && !shown ? [...waiting].sort((a, b) => b.waited - a.waited)[0] : undefined;
  const at = move ? MOVES[move.did].step : shown ? PHASES[shown.phase].step : oldest ? 0 : -1;
  // A share counts only while its step is on, so in its own phase. A write with no limit is full.
  const share = shown ? shareOf(shown, 1) : 1;
  const perSecond = `${rate(shown?.rate)} tok/s`;
  /** @type {[string, () => string, string, number][]} name, value, note, how far */
  const all = [
    ["Wait", () => span(oldest ? oldest.waited : shown?.waited), oldest?.why ?? "", 1],
    ["Cache", () => count(shown?.cached), shown?.started ?? "", move?.k ?? 1],
    ["Read", () => count(shown?.read), shown?.phase === "read" ? perSecond : "", share],
    ["Write", () => count(shown?.written), shown?.rate && shown.phase !== "read" ? perSecond : "", share],
    ["Park", () => gib(shown?.saved), "", move?.k ?? 1],
  ];
  return all.map(([name, value, note, share], i) => {
    const done = i < at || (i === 4 && !move && shown?.saved != null);
    const now = i === at && !done && !(i === 4 && !move);
    const state = now ? "now" : done ? "done" : "next";
    return { name, state, value: state === "next" ? "–" : value(), note: state === "next" ? "" : note,
      share: now ? share : done ? 1 : 0 };
  });
}
