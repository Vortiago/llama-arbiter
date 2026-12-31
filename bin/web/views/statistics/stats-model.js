// @ts-check
// What the Stats view draws, out of what the router counted. No DOM.
import { big, count, median, rate, share, span } from "../../lib/units.js";
import { inModelOrder } from "../../lib/model-order.js";
import { markOf } from "../../lib/model-mark.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../lib/stats.js").ModelStats} ModelStats */
/** @typedef {import("../../lib/stats.js").Spread} Spread */

/** @param {Stats} stats */
export function summaryOf({ models, swaps }) {
  /** @param {"requests" | "tokens_out" | "tokens_cached" | "tokens_read"} key */
  const sum = (key) => models.reduce((n, m) => n + m.totals[key], 0);
  const cached = sum("tokens_cached");
  return { turns: sum("requests"), written: sum("tokens_out"), cached,
    prompt: cached + sum("tokens_read"), swaps: swaps.length };
}

/** What a model's card says of the range. @param {ModelStats} model @param {Stats} stats */
export function cardOf(model, stats) {
  const t = model.totals, prompt = t.tokens_cached + t.tokens_read;
  const clients = Object.entries(t.clients).sort((a, b) => b[1] - a[1]);
  return { turns: count(t.requests), written: big(t.tokens_out),
    share: `${Math.round((100 * t.card_s) / (stats.end - stats.start))}%`,
    time: span(t.card_s), read: big(t.tokens_read),
    cached: [big(t.tokens_cached), ...(prompt ? [share(t.tokens_cached, prompt)] : [])].join(", "),
    clients: clients.map(([name, n]) => `${name} ${count(n)}`).join(", ") || "–" };
}

/** Where a speed lies on a line from 0 to `top`, in percent of it.
 * @param {Spread} spread @param {number} top */
export function speedOf(spread, top) {
  if (!spread) return null;
  const [low, middle, high] = spread.map((v) => (100 * v) / top);
  return { low, high, middle, says: rate(spread[1]), between: `${rate(spread[0])} to ${rate(spread[2])}` };
}

/** @param {ModelStats[]} models @param {"gen_tps" | "pre_tps"} key */
export const fastest = (models, key) => Math.max(1, ...models.map((m) => m.totals[key]?.[2] ?? 0));

/** The swaps to each model, by name. @param {Stats} stats */
export function swapsOf({ models, swaps }) {
  const served = models.map((m) => m.name);
  const rows = inModelOrder(models, (m) => m.name).map(({ name }) => {
    const seconds = swaps.filter((s) => s.ok && s.to === name).map((s) => s.seconds).sort((a, b) => a - b);
    return { name, seconds, middle: median(seconds), mark: markOf(name, served) };
  });
  return { rows, failed: swaps.filter((s) => !s.ok) };
}

/** @param {Stats} stats */
export function summaryLine(stats) {
  const { written, cached, prompt, swaps } = summaryOf(stats);
  return [`${big(written)} written`, ...(prompt ? [`${share(cached, prompt)} cached`] : []),
    `${count(swaps)} swaps`].join(", ");
}
