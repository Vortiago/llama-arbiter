// @ts-check
// How long a swap to each model usually takes, from the last month's swaps, and
// what time it is on the router. Both come from /router/stats.
import { median } from "./units.js";

/** @typedef {{ from: string, to: string, ok: boolean, seconds: number, ts: number, error: string | null }} SwapRow */

/** @type {Map<string, number>} */ let times = new Map();
let ahead = 0;           // seconds the router's clock is ahead of this one

/** @param {SwapRow[]} swaps @returns {Map<string, number>} */
export function usualTimes(swaps) {
  const good = swaps.filter((s) => s.ok);
  return new Map([...new Set(good.map((s) => s.to))].map((model) =>
    [model, median(good.filter((s) => s.to === model).map((s) => s.seconds)) ?? 0]));
}

/** Read the swaps again. Without the event log there are none, and a swap then
 * shows its time alone. */
export async function readUsual() {
  const reply = await fetch("/router/stats?range=month").catch(() => null);
  if (!reply?.ok) return;
  const { swaps, now } = await reply.json();
  times = usualTimes(swaps);
  ahead = now - Date.now() / 1000;
}

/** @param {string | null | undefined} model @returns {number | null} seconds */
export const usualSwap = (model) => (model ? times.get(model) ?? null : null);

/** The router's clock, in unix seconds. */
export const routerNow = () => Date.now() / 1000 + ahead;
