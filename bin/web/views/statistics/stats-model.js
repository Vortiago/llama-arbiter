// @ts-check
// What the Stats view draws, out of what the router counted. No DOM.
import { big, count, median, rate, share, span } from "../../lib/units.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../lib/stats.js").ModelStats} ModelStats */
/** @typedef {import("../../lib/stats.js").Spread} Spread */
/** @typedef {"card" | "turns" | "written"} Measure */

const HEIGHT = 48, TALLEST = 46, SHORTEST = 1.5;

/** @param {Stats} stats */
export function summaryOf({ models, swaps }) {
  /** @param {"requests" | "tokens_out" | "tokens_cached" | "tokens_read"} key */
  const sum = (key) => models.reduce((n, m) => n + m.totals[key], 0);
  const cached = sum("tokens_cached");
  return { turns: sum("requests"), written: sum("tokens_out"), cached,
    prompt: cached + sum("tokens_read"), swaps: swaps.length };
}

/** One model over the range: a value for each bucket, and the range's total.
 * @param {ModelStats} model @param {Measure} measure @param {Stats} stats */
export function laneOf({ buckets, totals }, measure, { step, start, end }) {
  if (measure === "card") {
    const values = buckets.card_s.map((s) => (100 * s) / step);
    const percent = (/** @type {number} */ v) => `${Math.round(v)}%`;
    return { values, total: percent((100 * totals.card_s) / (end - start)), at: values.map(percent) };
  }
  if (measure === "turns") {
    return { values: buckets.requests, total: count(totals.requests), at: buckets.requests.map(count) };
  }
  return { values: buckets.tokens_out, total: big(totals.tokens_out), at: buckets.tokens_out.map(big) };
}

/** What a model's card says of the range. @param {ModelStats} model @param {Stats} stats */
export function cardOf(model, stats) {
  const t = model.totals, prompt = t.tokens_cached + t.tokens_read;
  const clients = Object.entries(t.clients).sort((a, b) => b[1] - a[1]);
  return { turns: count(t.requests), written: big(t.tokens_out),
    share: laneOf(model, "card", stats).total, time: span(t.card_s), read: big(t.tokens_read),
    cached: [big(t.tokens_cached), ...(prompt ? [share(t.tokens_cached, prompt)] : [])].join(", "),
    clients: clients.map(([name, n]) => `${name} ${count(n)}`).join(", ") || "–" };
}

/** The top of every lane. @param {number[][]} lanes @param {Measure} measure */
export const scaleOf = (lanes, measure) => (measure === "card" ? 100 : Math.max(1, ...lanes.flat()));

/** A bar for each bucket, one unit wide. @param {number[]} values @param {number} top */
export const bars = (values, top) => values.map((v, i) => (v
  ? `M${i + 0.1} ${HEIGHT}V${(HEIGHT - Math.max(SHORTEST, (TALLEST * v) / top)).toFixed(1)}h.8V${HEIGHT}Z` : "")).join("");

/** Where a speed lies on a line from 0 to `top`, in percent of it.
 * @param {Spread} spread @param {number} top */
export function speedOf(spread, top) {
  if (!spread) return null;
  const [low, middle, high] = spread.map((v) => (100 * v) / top);
  return { low, high, middle, says: rate(spread[1]), between: `${rate(spread[0])} to ${rate(spread[2])}` };
}

/** @param {ModelStats[]} models @param {"gen_tps" | "pre_tps"} key */
export const fastest = (models, key) => Math.max(1, ...models.map((m) => m.totals[key]?.[2] ?? 0));

/** @param {Stats} stats */
export function swapsOf({ models, swaps }) {
  const rows = models.map(({ name }) => {
    const seconds = swaps.filter((s) => s.ok && s.to === name).map((s) => s.seconds).sort((a, b) => a - b);
    return { name, seconds, middle: median(seconds) };
  });
  return { rows, failed: swaps.filter((s) => !s.ok) };
}

/** @param {Stats} stats */
export function summaryLine(stats) {
  const { written, cached, prompt, swaps } = summaryOf(stats);
  return [`${big(written)} written`, ...(prompt ? [`${share(cached, prompt)} cached`] : []),
    `${count(swaps)} swaps`].join(", ");
}
