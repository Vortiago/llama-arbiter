// @ts-check
// The router's event log in numbers (bin/router/store/stats.py).

/** @typedef {[number, number, number] | null} Spread tenth, middle and ninetieth percentile */
/** @typedef {{ t: number[], requests: number[], tokens_read: number[], tokens_cached: number[],
 *              tokens_out: number[], card_s: number[], gen_tps: Spread[], pre_tps: Spread[] }} Buckets */
/** @typedef {{ requests: number, tokens_read: number, tokens_cached: number, tokens_out: number,
 *              card_s: number, gen_tps: Spread, pre_tps: Spread, clients: Record<string, number>, starts?: Record<string, number> }} Totals */
/** `last_used` is a unix time in the last month.
 * @typedef {{ name: string, colour?: string | null, last_used: number | null, buckets: Buckets, totals: Totals }} ModelStats */
/** @typedef {{ from: string, to: string, ok: boolean, seconds: number, ts: number, error: string | null }} SwapRow */
/** @typedef {{ range: string, step: number, start: number, end: number, now: number,
 *              models: ModelStats[], swaps: SwapRow[] }} Stats */

/** Every kept turn of a model, as columns. `t` is seconds since the start; a
 * turn too short to measure has no rate.
 * @typedef {{ name: string, t: number[], write: (number | null)[], read: (number | null)[],
 *              ctx: (number | null)[], wait: (number | null)[] }} ModelTurns */
/** @typedef {{ start: number, now: number, models: ModelTurns[] }} Turns */

/** @param {string} url @param {AbortSignal} signal */
async function ask(url, signal) {
  const reply = await fetch(url, { signal });
  const said = await reply.json().catch(() => null);
  if (!reply.ok || !said) throw new Error(said?.error?.message ?? `HTTP ${reply.status}`);
  return said;
}

/** @param {string} range hour, day, week or month @param {AbortSignal} signal @returns {Promise<Stats>} */
export const getStats = (range, signal) => ask(`/router/stats?range=${encodeURIComponent(range)}`, signal);

/** @param {AbortSignal} signal @returns {Promise<Turns>} */
export const getTurns = (signal) => ask("/router/turns", signal);
