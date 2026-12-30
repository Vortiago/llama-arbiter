// @ts-check
// How this page writes its numbers. A value nobody has yet is a dash.
import { num } from "./format.js";

const NONE = "–";
const MIB = 2 ** 20, GIB = 2 ** 30;

/** @typedef {number | null | undefined} Maybe */

/** Seconds, in the two largest units. @param {Maybe} seconds */
export function span(seconds) {
  if (seconds == null) return NONE;
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${s % 60} s`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Seconds as they are, for times that are read against each other.
 * @param {Maybe} seconds */
export const secs = (seconds) => (seconds == null ? NONE : `${Math.round(seconds)} s`);

/** How far a swap is, as a figure and what follows it.
 * @param {number} sofar @param {number | null} usual seconds @returns {[string, string]} */
export const progressParts = (sofar, usual) => [String(Math.round(sofar)), usual ? `of ${secs(usual)}` : "s"];

/** @param {number} sofar @param {number | null} usual seconds */
export const progress = (sofar, usual) => progressParts(sofar, usual).join(" ");

/** Tokens a second. @param {Maybe} perSecond */
export function rate(perSecond) {
  if (perSecond == null) return NONE;
  const digits = perSecond < 100 ? 1 : 0;
  return num(perSecond, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** A count. @param {Maybe} n */
export const count = (n) => (n == null ? NONE : num(n));

/** A large count in few digits. @param {number} n */
export function big(n) {
  if (n >= 1e6) return `${num(n / 1e6, { maximumFractionDigits: 1 })}M`;
  return n >= 1e4 ? `${num(Math.round(n / 1e3))}K` : num(n);
}

/** @param {Maybe} bytes @param {number} [digits] */
export function gib(bytes, digits = 1) {
  if (bytes == null) return NONE;
  return `${num(bytes / GIB, { minimumFractionDigits: digits, maximumFractionDigits: digits })} GiB`;
}

/** What a disk moves. @param {Maybe} perSecond bytes */
export function speed(perSecond) {
  if (perSecond == null) return NONE;
  return perSecond < GIB / 10 ? `${num(Math.round(perSecond / MIB))} MiB/s` : `${gib(perSecond, 2)}/s`;
}

/** @param {number} part @param {number} whole */
export const share = (part, whole) =>
  whole ? `${num((100 * part) / whole, { maximumFractionDigits: 1 })}%` : NONE;

/** @param {number[]} values @returns {number | null} */
export function median(values) {
  if (!values.length) return null;
  return [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
}
