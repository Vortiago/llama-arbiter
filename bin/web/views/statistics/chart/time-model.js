// @ts-check
// The range of a graph over time: its buckets, its ticks, and the turns in it.
// No DOM. Times are unix seconds. Days and hours are the local clock's at each time.
import { time } from "../../../lib/format.js";
import { inModelOrder } from "../../../lib/model-order.js";
import { marksOf } from "../../../lib/model-mark.js";

/** @typedef {import("../../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../../lib/stats.js").Turns} Turns */
/** `edges` holds where each bucket starts, and then where the last one ends.
 * @typedef {{ range: string, start: number, end: number, step: number, edges: number[], count: number }} Window */
/** `mark` is the model's colour and shape (lib/model-mark.js). `k` is each turn's place among all of the model's turns.
 * @typedef {{ name: string, mark: import("../../../lib/model-mark.js").Mark | null, at: number[], write: (number | null)[], read: (number | null)[],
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

/** The local day of a time, as a count of days, and its local hour. @param {number} t */
export function localOf(t) {
  const d = new Date(t * 1000);
  return { day: Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / (DAY * 1000), hour: d.getHours() };
}

/** When the local clock shows `hours` past the midnight that starts local day `day`.
 * @param {number} day as localOf gives it @param {number} [hours] */
export function localTime(day, hours = 0) {
  const d = new Date(day * DAY * 1000);
  return new Date(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), hours).getTime() / 1000;
}

/** The k-th time on which the local clock shows a whole number of `every`, counted from the
 * last one at or before `from`. Each zone is a whole number of quarter hours off UTC, so a
 * step under an hour can count from UTC. @param {number} every @param {number} from */
function roundFrom(every, from) {
  if (every < HOUR) return (/** @type {number} */ k) => (Math.floor(from / every) + k) * every;
  const { day, hour } = localOf(from), hours = every / HOUR;
  if (every < DAY) return (/** @type {number} */ k) => localTime(day, (Math.floor(hour / hours) + k) * hours);
  const days = every / DAY;
  return (/** @type {number} */ k) => localTime(Math.floor(day / days) * days, k * hours);
}

/** The round times from the last one at or before `from` to the first one at or after `to`.
 * A time the clock skips, when it goes forward, is the same as the next and is kept once.
 * @param {number} every @param {number} from @param {number} to */
function roundTimes(every, from, to) {
  const at = roundFrom(every, from), times = [at(0)];
  for (let k = 1; times[times.length - 1] < to; k++) {
    const t = at(k);
    if (t > times[times.length - 1]) times.push(t);
  }
  return times;
}

/** The range up to now, in buckets that start on round times of the local clock.
 * @param {Stats} stats @returns {Window} */
export function windowOf({ range, start, now }) {
  const step = STEPS[range] ?? DAY, edges = roundTimes(step, start, Math.max(now, start + 1));
  return { range, start, end: now, step, edges, count: edges.length - 1 };
}

/** @param {Window} win @param {number} t */
export function bucketOf({ edges, count }, t) {
  let lo = 0, hi = count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (edges[mid] <= t) lo = mid; else hi = mid - 1;
  }
  return lo;
}

/** @param {Window} win @param {number} j @returns {[number, number]} unix seconds */
const spanOf = ({ edges, start, end }, j) => [Math.max(start, edges[j]), Math.min(end, edges[j + 1])];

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

/** @param {Window} win @returns {{ at: number, x: number, label: string }[]} */
export const timeTicks = (win) => roundTimes(TICKS[win.range] ?? DAY, win.start, win.end)
  .filter((at) => at >= win.start && at <= win.end)
  .map((at) => ({ at, x: xOf(win, at), label: time(at * 1000, TICK_LABELS[win.range]) }));

/** What a bucket's tooltip says of when it was. @param {Window} win @param {number} j */
export function spanText(win, j) {
  const [a, b] = spanOf(win, j);
  if (win.step >= DAY) return time(a * 1000, DATE);
  return `${time(a * 1000, { ...DATE, ...CLOCK })}–${time(b * 1000, CLOCK)}`;
}

/** The turns of each model in the stats, by name, from the start of the range to now.
 * @param {Stats} stats @param {Turns} turns @returns {Series[]} */
export function seriesOf(stats, turns) {
  const marks = marksOf(stats.models);
  return inModelOrder(stats.models, (m) => m.name).map(({ name }) => {
    /** @type {Series} */
    const s = { name, mark: marks.get(name) ?? null, at: [], write: [], read: [], ctx: [], wait: [], k: [] };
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
