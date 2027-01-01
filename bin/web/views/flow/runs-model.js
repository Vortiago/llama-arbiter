// @ts-check
// The last turns on one time axis, from each turn record's steps. No DOM.
import { partsOf } from "./run-parts.js";

/** @typedef {import("../../lib/turns.js").Turn} Turn */
/** @typedef {import("../../lib/status.js").Request} Request */
/** @typedef {import("../../lib/status.js").Card} Card */
/** @typedef {import("./run-parts.js").Part} Part */
/** @typedef {import("./run-parts.js").Swap} Swap */
/** `key` is the turn's number. `asked`, `model`, `effort` and `client` are the turn's (lib/turns.js).
 * @typedef {{ key: string, conv: string, from: number, to: number, parts: Part[], request: Request | null,
 *             asked: string | null, model: string | null, effort: string | null, client: string | null }} Run */
/** A conversation's runs, oldest first. @typedef {{ conv: string, runs: Run[] }} Lane */

const LONGEST = 40 * 60, SHORTEST = 60, LANES = 8;       // seconds, seconds, conversations

/** @param {Turn} turn @param {number} at @param {Swap[]} swaps @returns {Run[]} */
function runOf(turn, at, swaps) {
  const parts = partsOf(turn, at, swaps);
  if (!parts.length) return [];
  const { id, conv, request, asked, model, effort, client } = turn;
  return [{ key: String(id), conv, from: parts[0].from, to: parts[parts.length - 1].to, parts, request,
    asked, model, effort, client }];
}

/** The card's swaps, the one that runs until `at`. @param {Card | undefined} card @param {number} at @returns {Swap[]} */
export function swapsOf(card, at) {
  const ended = (card?.swaps ?? []).map((s) => ({ from: s.since, to: s.until }));
  return card?.swap_since != null ? [...ended, { from: card.swap_since, to: at }] : ended;
}

/** @param {Turn[]} turns @param {number} at the router's clock @param {Swap[]} [swaps] the card's
 * @returns {{ from: number, to: number, lanes: Lane[] }} */
export function runsOf(turns, at, swaps = []) {
  const all = turns.flatMap((t) => runOf(t, at, swaps)).sort((a, b) => a.from - b.from);
  const to = Math.max(0, ...all.map((r) => r.to));
  const recent = all.filter((r) => r.to > to - LONGEST);
  const latest = [...new Set(recent.map((r) => r.conv).reverse())].slice(0, LANES);
  const seen = recent.filter((r) => latest.includes(r.conv));
  const from = Math.min(to - SHORTEST, Math.max(to - LONGEST, Math.min(...seen.map((r) => r.from))));
  const lanes = [...new Set(seen.map((r) => r.conv))].map((conv) => ({ conv, runs: seen.filter((r) => r.conv === conv) }));
  return { from, to, lanes };
}

/** What a lane says of its conversation: its last run's model and effort, and its client. A run
 * whose model or effort is another than the run before it in the lane is a change.
 * @param {Lane} lane @returns {{ last: Run, changes: Set<string> }} */
export function aboutLane({ runs }) {
  const changes = new Set(runs.slice(1).flatMap((r, i) =>
    (r.model !== runs[i].model || r.effort !== runs[i].effort || r.asked !== runs[i].asked ? [r.key] : [])));
  return { last: runs[runs.length - 1], changes };
}

/** Seconds of each wait, in the order they first came. @param {Run} run @returns {[string, number][]} */
export function waitsOf({ parts }) {
  /** @type {Map<string, number>} */ const sums = new Map();
  for (const p of parts) if (p.stage === "wait" && p.why) sums.set(p.why, (sums.get(p.why) ?? 0) + p.to - p.from);
  return [...sums];
}
