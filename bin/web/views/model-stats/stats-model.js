// @ts-check
// The arithmetic of the models view, apart from the DOM: scales, stacks, the
// runs of a line, the card shares, the time ticks. /router/stats is the
// source (bin/router/store/stats.py).

/** @typedef {[number, number, number] | null} Spread  p10, p50, p90 */
/** @typedef {{ t: number[], requests: number[], tokens_read: number[], tokens_cached: number[],
 *   tokens_out: number[], card_s: number[], gen_tps: Spread[], pre_tps: Spread[] }} Buckets */
/** @typedef {{ requests?: number, tokens_read?: number, tokens_cached?: number, tokens_out?: number,
 *   card_s?: number, gen_tps?: Spread, pre_tps?: Spread, clients?: Record<string, number> }} Totals */
/** @typedef {{ name: string, id: string, buckets: Buckets, totals: Totals, last_used: number | null }} ModelRow */
/** @typedef {{ ts: number, from: string, to: string, ok: boolean, seconds: number,
 *   waiters?: number, oldest_wait?: number, error?: string | null }} SwapRow */
/** @typedef {{ range: string, ranges: string[], step: number, start: number, end: number,
 *   now: number, models: ModelRow[], swaps: SwapRow[] }} Summary */
/** @typedef {"requests" | "tokens_out" | "tokens_read" | "tokens_cached"} CountKey */

/** The smallest 1, 2, 2.5 or 5 times a power of ten at or above v: a
 * y-axis top with round gridlines. @param {number} v */
export function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const step = [1, 2, 2.5, 5, 10].find((s) => s * p >= v - 1e-9) ?? 10;
  return +(step * p).toPrecision(12);
}

/** 950, 1.2k, 34k, 1.3M. @param {number} n */
export function compact(n) {
  const short = (/** @type {number} */ x) => (x < 10 ? x.toFixed(1).replace(/\.0$/, "") : String(Math.round(x)));
  if (n < 1000) return String(Math.round(n));
  if (n < 1e6) return `${short(n / 1e3)}k`;
  return `${short(n / 1e6)}M`;
}

/** The models stacked per bucket in the server's order, which is fixed: a
 * model keeps its place and its colour whatever its numbers.
 * @param {ModelRow[]} models @param {CountKey} key */
export function stack(models, key) {
  const n = models[0]?.buckets.t.length ?? 0;
  let max = 0;
  const columns = Array.from({ length: n }, (_, i) => {
    let base = 0;
    const col = models.map((m) => {
      const v = m.buckets[key][i] || 0;
      const seg = { name: m.name, y0: base, y1: base + v };
      base += v;
      return seg;
    });
    max = Math.max(max, base);
    return col;
  });
  return { columns, max };
}

/** The unbroken runs of a series: a line joins the points of one run, and a
 * gap (null) breaks it. @param {(number | null)[]} values */
export function runs(values) {
  /** @type {{ i: number, v: number }[][]} */
  const out = [];
  /** @type {{ i: number, v: number }[] | null} */
  let cur = null;
  values.forEach((v, i) => {
    if (v === null || v === undefined) { cur = null; return; }
    if (!cur) { cur = []; out.push(cur); }
    cur.push({ i, v });
  });
  return out;
}

/** Per bucket, the share of it each model held the card. The bucket in
 * progress counts up to now only. @param {Summary} s */
export function cardShares(s) {
  const t = s.models[0]?.buckets.t ?? [];
  return t.map((start, i) => {
    const span = Math.min(s.step, Math.max(1, s.now - start));
    /** @type {Record<string, number>} */
    const row = {};
    for (const m of s.models) row[m.name] = Math.min(1, (m.buckets.card_s[i] || 0) / span);
    return row;
  });
}

/** Each swap's place in the range, 0 at its start and 1 at its end.
 * @param {Summary} s */
export function swapMarks(s) {
  const span = s.end - s.start;
  return s.swaps.map((swap) => ({ at: (swap.ts - s.start) / span, swap }));
}

/** @param {Summary} s */
export const rangeSeconds = (s) => s.end - s.start;

/** Three labels: the first bucket, the middle one and now.
 * @param {Summary} s @param {(t: number) => string} label */
export function ticks(s, label) {
  const t = s.models[0]?.buckets.t ?? [];
  if (!t.length) return [];
  const mid = Math.round((t.length - 1) / 2);
  return [{ i: 0, text: label(t[0]) }, { i: mid, text: label(t[mid]) }, { i: t.length - 1, text: "now" }];
}
