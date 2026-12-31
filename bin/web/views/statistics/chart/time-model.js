// @ts-check
// The range of a graph over time: its buckets, its ticks, and the turns in it.
// No DOM. Times are unix seconds; `offset` is the local clock's, east of UTC.
import { time } from "../../../lib/format.js";

/** @typedef {import("../../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../../lib/stats.js").Turns} Turns */
/** @typedef {{ range: string, start: number, end: number, step: number, first: number, count: number }} Window */
/** `k` is each turn's place among all of the model's turns.
 * @typedef {{ name: string, index: number, at: number[], write: (number | null)[], read: (number | null)[],
 *             ctx: (number | null)[], wait: (number | null)[], k: number[] }} Series */

const MINUTE = 60, HOUR = 3600, DAY = 86400;
/** @type {Record<string, number>} */
const STEPS = { hour: 5 * MINUTE, day: HOUR, week: 6 * HOUR, month: DAY };
/** @type {Record<string, number>} */
const TICKS = { hour: 15 * MINUTE, day: 4 * HOUR, week: DAY, month: 3 * DAY };
/** @type {Record<string, Intl.DateTimeFormatOptions>} */
const TICK_LABELS = { hour: { hour: "2-digit", minute: "2-digit" }, day: { hour: "2-digit", minute: "2-digit" },
  week: { weekday: "short", day: "numeric" }, month: { day: "numeric", month: "short" } };
const CLOCK = /** @type {Intl.DateTimeFormatOptions} */ ({ hour: "2-digit", minute: "2-digit" });
const DATE = /** @type {Intl.DateTimeFormatOptions} */ ({ weekday: "short", day: "numeric", month: "short" });

/** The local clock's offset at a time. @param {number} at */
export const localOffset = (at) => -new Date(at * 1000).getTimezoneOffset() * MINUTE;

/** The range up to now, in buckets that start on the local clock.
 * @param {Stats} stats @param {number} offset @returns {Window} */
export function windowOf({ range, start, now }, offset) {
  const step = STEPS[range] ?? DAY, first = Math.floor((start + offset) / step) * step - offset;
  return { range, start, end: now, step, first, count: Math.max(1, Math.ceil((now - first) / step)) };
}

/** @param {Window} win @param {number} t */
export const bucketOf = ({ first, step, count }, t) =>
  Math.min(count - 1, Math.max(0, Math.floor((t - first) / step)));

/** @param {Window} win @param {number} j @returns {[number, number]} unix seconds */
const spanOf = ({ first, step, start, end }, j) =>
  [Math.max(start, first + j * step), Math.min(end, first + (j + 1) * step)];

/** @param {Window} win @param {number} t */
export const xOf = ({ start, end }, t) => (t - start) / (end - start);

/** Each bucket from 0 to 1 across. @param {Window} win @returns {[number, number][]} */
export const columnsOf = (win) => Array.from({ length: win.count }, (_, j) =>
  /** @type {[number, number]} */ (spanOf(win, j).map((t) => xOf(win, t))));

/** @param {Window} win @param {number} j */
export const middleOf = (win, j) => {
  const [a, b] = spanOf(win, j);
  return xOf(win, (a + b) / 2);
};

/** @param {Window} win @param {number} offset @returns {{ at: number, x: number, label: string }[]} */
export function timeTicks(win, offset) {
  const every = TICKS[win.range] ?? DAY, ticks = [];
  for (let at = Math.ceil((win.start + offset) / every) * every - offset; at <= win.end; at += every) {
    ticks.push({ at, x: xOf(win, at), label: time(at * 1000, TICK_LABELS[win.range]) });
  }
  return ticks;
}

/** What a bucket's tooltip says of when it was. @param {Window} win @param {number} j */
export function spanText(win, j) {
  const [a, b] = spanOf(win, j);
  if (win.step >= DAY) return time(a * 1000, DATE);
  return `${time(a * 1000, { ...DATE, ...CLOCK })}–${time(b * 1000, CLOCK)}`;
}

/** The turns of each model in the stats, in its order, from the start of the range to now.
 * @param {Stats} stats @param {Turns} turns @returns {Series[]} */
export function seriesOf(stats, turns) {
  return stats.models.map(({ name }, index) => {
    /** @type {Series} */
    const s = { name, index, at: [], write: [], read: [], ctx: [], wait: [], k: [] };
    const model = turns.models.find((m) => m.name === name);
    model?.t.forEach((t, k) => {
      const at = turns.start + t;
      if (at < stats.start || at > stats.now) return;
      s.at.push(at); s.write.push(model.write[k]); s.read.push(model.read[k]);
      s.ctx.push(model.ctx[k]); s.wait.push(model.wait[k]); s.k.push(k);
    });
    return s;
  });
}
