// @ts-check
// The router's event log in numbers (bin/router/store/stats.py).

/** @typedef {[number, number, number] | null} Spread tenth, middle and ninetieth percentile */
/** @typedef {{ t: number[], requests: number[], tokens_read: number[], tokens_cached: number[],
 *              tokens_out: number[], card_s: number[], gen_tps: Spread[], pre_tps: Spread[] }} Buckets */
/** @typedef {{ requests: number, tokens_read: number, tokens_cached: number, tokens_out: number,
 *              card_s: number, gen_tps: Spread, pre_tps: Spread, clients: Record<string, number>, starts?: Record<string, number> }} Totals */
/** `last_used` is a unix time in the last month.
 * @typedef {{ name: string, last_used: number | null, buckets: Buckets, totals: Totals }} ModelStats */
/** @typedef {{ from: string, to: string, ok: boolean, seconds: number, ts: number, error: string | null }} SwapRow */
/** @typedef {{ range: string, step: number, start: number, end: number, now: number,
 *              models: ModelStats[], swaps: SwapRow[] }} Stats */

/** @param {string} range hour, day, week or month @param {AbortSignal} signal @returns {Promise<Stats>} */
export async function getStats(range, signal) {
  const reply = await fetch(`/router/stats?range=${encodeURIComponent(range)}`, { signal });
  const said = await reply.json().catch(() => null);
  if (!reply.ok || !said) throw new Error(said?.error?.message ?? `HTTP ${reply.status}`);
  // A router with one model may have no name for it.
  for (const model of said.models) model.name ??= "model";
  return said;
}
