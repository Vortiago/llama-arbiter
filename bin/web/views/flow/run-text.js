// @ts-check
// What the picked run says: labels and values, in one line. No DOM.
import { time } from "../../lib/format.js";
import { count, rate, span } from "../../lib/units.js";
import { chipOf, chipText } from "../../lib/model-chip.js";
import { WAITS } from "./run-parts.js";
import { waitsOf } from "./runs-model.js";

/** @typedef {import("./runs-model.js").Run} Run */
/** @typedef {import("../../lib/model-mark.js").Marked} Marked */

/** @param {number} at @param {boolean} fine */
export const clock = (at, fine) => time(at * 1000, { hour: "2-digit", minute: "2-digit", ...(fine && { second: "2-digit" }) });

/** Seconds, with a tenth under ten. @param {number} s */
const took = (s) => (s < 10 ? `${(Math.round(s * 10) / 10).toFixed(1)} s` : span(s));

/** @param {number | null | undefined} n @param {number | null | undefined} perSecond */
const at = (n, perSecond) => `${count(n)}${perSecond ? ` at ${rate(perSecond)} tok/s` : ""}`;

/** @param {Run} run @param {Marked[]} models */
export function describe(run, models) {
  const { request: r } = run;
  const reused = !r ? [] : r.started === "cold" ? ["cold"] : r.reused == null ? [] : [`reused ${count(r.reused)} from ${r.started}`];
  return [run.conv, chipText(chipOf(run, models)), run.client ?? "", clock(run.from, true),
    ...waitsOf(run).map(([why, s]) => `${WAITS[why] ?? why} ${took(s)}`),
    ...(r?.read == null ? [] : [`read ${at(r.read, r.pre_ms ? r.read / (r.pre_ms / 1000) : null)}`]),
    ...reused,
    ...(r?.gen_n == null ? [] : [`wrote ${at(r.gen_n, r.tg)}`]),
    `took ${took(run.to - run.from)}`].filter(Boolean).join(", ");
}
