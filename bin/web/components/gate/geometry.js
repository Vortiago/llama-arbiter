// @ts-check
// The gate's shapes, in a square of 480 with its middle at 240,240.
import { GLYPHS, glyphPath } from "../../lib/address.js";

const MIDDLE = 240, RING = 172, GLYPH_STEP = 360 / GLYPHS.length;
/** Degrees from the top, in the order they lock: down the right side, down the
 * left side, the top. The two at the bottom never do. */
const ORDER = [40, 80, 120, 240, 280, 320, 0, 160, 200];
/** @type {[number, number][]} */
const CHEVRON = [[-25, -236], [25, -236], [17, -222], [0, -192], [-17, -222]];

/** @param {[number, number]} p @param {number} degrees @returns {[number, number]} */
function turned([x, y], degrees) {
  const a = (degrees * Math.PI) / 180;
  return [MIDDLE + x * Math.cos(a) - y * Math.sin(a), MIDDLE + x * Math.sin(a) + y * Math.cos(a)];
}

/** How many chevrons the gate has. */
export const CHEVRONS = ORDER.length;

/** Some of the chevrons as one path. @param {number} from @param {number} [to] */
export const chevrons = (from, to = ORDER.length) => ORDER.slice(from, to).map((degrees) =>
  `M${CHEVRON.map((p) => turned(p, degrees).map((v) => v.toFixed(1)).join(" ")).join("L")}Z`).join("");

/** Every glyph in its place on the ring. */
export const ringPath = () => GLYPHS.map((_, i) =>
  glyphPath(i, ([x, y]) => turned([x, y - RING], i * GLYPH_STEP))).join("");

/** How far the ring has turned once `locked` glyphs of the address have stood on
 * top. It turns right for one and left for the next.
 * @param {number[]} glyphs @param {number} locked @returns {number} degrees */
export function ringAngle(glyphs, locked) {
  let at = 0;
  glyphs.slice(0, locked).forEach((glyph, k) => {
    const gap = (((-glyph * GLYPH_STEP - at) % 360) + 360) % 360;
    at += k % 2 ? gap - 360 : gap;
  });
  return at;
}

/** Chevrons lit, and glyphs of the address locked on the ring. The seventh
 * chevron locks when the model is on the card, whatever the clock says.
 * @param {number | null} share how far a swap is, or null for none */
export function dial(share) {
  if (share === null) return { lit: 7, locked: 7 };
  const lit = Math.min(6, Math.floor(share * 7));
  return { lit, locked: lit + 1 };
}

/** The chevrons that sparkle, as chevrons() takes them: the ones that just locked,
 * or every lit one when a swap ends. A down card has none.
 * @param {{ lit: number, swapping: boolean }} was
 * @param {{ lit: number, swapping: boolean, down: boolean }} now @returns {[number, number] | null} */
export function sparkOf(was, now) {
  if (now.down) return null;
  if (was.swapping && !now.swapping) return [0, now.lit];
  return now.lit > was.lit ? [was.lit, now.lit] : null;
}

/** The lit chevron that glints after `last`. @param {number} last -1 for none yet @param {number} lit
 * @returns {number | null} */
export const nextGlint = (last, lit) => (lit > 0 ? (last + 1 < lit ? last + 1 : 0) : null);
