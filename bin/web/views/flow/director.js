// @ts-check
/**
 * What one gate shows, in the order it happened. The router copies the last
 * conversation to disk when the next one needs the slot, so both are there at
 * once. The page plays them one after the other: the reply is saved, then the
 * next turn's file is loaded, then that turn goes on. No DOM.
 */
import { filesOf, finishedOf, liveOf } from "./shown.js";

/** @typedef {import("./shown.js").Shown} Shown */
/** @typedef {import("../../lib/status.js").FileMove} FileMove */
/** `k` is how far the move is, 0 to 1. `joined`: the turn ran before the page looked.
 * @typedef {{ shown: Shown | null, move: { did: string, name: string, k: number } | null, joined: boolean }} Scene */

export const MOVE_SECONDS = 3.5;
/** A move from longer ago than this is not played: the tab was hidden, or no turn came. */
const STALE_SECONDS = 20;
/** What is played, and whether it goes to the card. @type {Record<string, boolean>} */
const TO_CARD = { recalled: true, "loaded opening": true, parked: false };

/** @param {import("./shown.js").Place} place
 * @returns {(said: import("../../lib/status.js").Said, at: number) => Scene} */
export function createDirector(place) {
  /** @type {FileMove[]} */ const queue = [];
  /** @type {{ did: string, name: string, from: number } | null} */ let playing = null;
  /** @type {Shown | null} */ let shown = null;
  /** @type {string | undefined} */ let first;
  /** @type {number | null} */ let seen = null;

  return (said, at) => {
    const live = liveOf(said, place), finished = finishedOf(said, place);
    const files = filesOf(said, place).filter((f) => f.did in TO_CARD).sort((a, b) => a.at - b.at);
    const opening = seen === null;
    if (!opening) queue.push(...files.filter((f) => f.at > (seen ?? 0)));
    seen = Math.max(seen ?? 0, ...files.map((f) => f.at));

    if (playing && at - playing.from >= MOVE_SECONDS) playing = null;
    while (!playing && queue.length) {
      const next = queue[0];
      if (at - next.at <= STALE_SECONDS) {
        if (TO_CARD[next.did] && !live) break;           // its turn is not in the slot yet
        playing = { did: next.did, name: next.name, from: at };
      }
      queue.shift();
    }
    const saving = playing && !TO_CARD[playing.did];
    if (!saving && live && (playing || !queue.length)) shown = live;
    else if (!shown || (!saving && !live)) shown = finished[0] ?? shown;
    else shown = finished.find((t) => t.key === shown?.key) ?? shown;

    if (opening) first = shown?.key;
    return { shown, joined: shown !== null && shown.key === first,
      move: playing && { did: playing.did, name: playing.name, k: (at - playing.from) / MOVE_SECONDS } };
  };
}
