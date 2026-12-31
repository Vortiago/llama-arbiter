// @ts-check
// Turns, write speed and wait by local day and hour, over the whole kept log. No DOM.
import { time } from "../../../lib/format.js";
import { count, median, rate } from "../../../lib/units.js";
import { secondsText } from "../chart/chart-model.js";

/** @typedef {import("../../../lib/stats.js").Turns} Turns */
/** `out` is an hour outside the log: before its start, or after now.
 * @typedef {{ n: number, write: number | null, wait: number | null, out: boolean }} Cell */
/** @typedef {{ at: number, cells: Cell[] }} Row at: the local midnight that starts the day */
/** @typedef {{ rows: Row[] }} Heat */
/** @typedef {"turns" | "write" | "wait"} Measure */

const HOUR = 3600, DAY = 86400, HOURS = 24, LEAST = 8;
const WHEN = /** @type {Intl.DateTimeFormatOptions} */ ({ weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** @param {Turns} turns @param {number} offset the local clock's, east of UTC @returns {Heat} */
export function heatOf({ start, now, models }, offset) {
  const day = (/** @type {number} */ t) => Math.floor((t + offset) / DAY);
  const hour = (/** @type {number} */ t) => Math.floor((((t + offset) % DAY) + DAY) % DAY / HOUR);
  const firstTurn = Math.min(...models.flatMap((m) => m.t.slice(0, 1).map((t) => start + t)));
  const first = Math.min(day(Number.isFinite(firstTurn) ? firstTurn : now), day(now)), last = day(now);
  /** @type {{ n: number, writes: number[], waits: number[] }[]} */
  const sums = Array.from({ length: (last - first + 1) * HOURS }, () => ({ n: 0, writes: [], waits: [] }));
  for (const m of models) {
    m.t.forEach((t, k) => {
      const at = start + t, sum = sums[(day(at) - first) * HOURS + hour(at)];
      if (!sum) return;
      sum.n++;
      const write = m.write[k], wait = m.wait[k];
      if (write != null && write > 0) sum.writes.push(write);
      if (wait != null) sum.waits.push(wait);
    });
  }
  return { rows: Array.from({ length: last - first + 1 }, (_, d) => {
    const at = (first + d) * DAY - offset;
    return { at, cells: Array.from({ length: HOURS }, (_, h) => {
      const sum = sums[d * HOURS + h], from = at + h * HOUR;
      return { n: sum.n, write: median(sum.writes), wait: median(sum.waits), out: from + HOUR <= start || from > now };
    }) };
  }) };
}

/** @param {Cell} cell @param {Measure} measure */
const valueOf = (cell, measure) => (measure === "turns" ? cell.n || null : cell[measure]);

/** @param {number | null} v @param {Measure} measure */
const say = (v, measure) => (measure === "turns" ? count(v) : measure === "write" ? `${rate(v)} tok/s` : secondsText(v));

/** How dark each cell is, from 8 to 100 percent of the gate's colour; null for none.
 * @param {Heat} heat @param {Measure} measure */
export function rampOf({ rows }, measure) {
  const values = rows.flatMap((r) => r.cells.map((c) => valueOf(c, measure))).filter((v) => v != null);
  const linear = measure === "write";
  const lo = linear && values.length ? Math.min(...values) : 0, hi = Math.max(1, ...values);
  /** @param {Cell} cell */
  const share = (cell) => {
    const v = valueOf(cell, measure);
    if (v == null) return null;
    const t = linear ? (v - lo) / Math.max(1, hi - lo) : Math.sqrt(v / hi);
    return Math.round(LEAST + Math.max(0, Math.min(1, t)) * (100 - LEAST));
  };
  return { lo: say(lo, measure), hi: say(hi, measure), share };
}

/** @param {Heat} heat @param {number} d a row @param {number} h an hour */
export function readoutOf({ rows }, d, h) {
  const { at, cells } = rows[d], c = cells[h];
  return [time((at + h * HOUR) * 1000, WHEN), `${count(c.n)} turns`,
    `write ${c.write == null ? "–" : `${rate(c.write)} tok/s`}`, `wait ${secondsText(c.wait)}`].join(" · ");
}
