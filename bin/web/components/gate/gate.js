// @ts-check
// The gate is the graphics card: one model can be on it at a time.
import { loadParts } from "../../lib/load.js";
import { pick, tpl } from "../../lib/templates.js";
import { addressOf } from "../../lib/address.js";
import { chevrons, ringAngle, ringPath } from "./geometry.js";
import { createRain } from "./rain.js";

/** `move` is a turn whose cache goes to or from the disk.
 * @typedef {import("../../lib/modes.js").Mode | "move"} GateMode */
/** What one gate draws. `arc` is how much of the outer line is drawn, 0 to 1. `turn` is
 * how far the ring stands from its place, in degrees. `rain` is in marks a second.
 * `lit`: chevrons lit. `locked`: glyphs of the address locked on the ring. `spin`:
 * seconds the ring takes to the next glyph. `swapping`: a swap runs.
 * @typedef {{ mode: GateMode, model: string, figure: string, unit: string, arc: number,
 *             turn: number, rain: number, lit: number, locked: number, spin: number,
 *             swapping: boolean }} GateView */

/** How far behind the face each layer of a tilted gate's rim is, in px. */
const RIM = [-34, -28, -22, -16, -10, -5];

/** Before the first createGate. @param {AbortSignal} signal */
export async function loadGate(signal) {
  await loadParts(import.meta.url, "./gate.html", "./gate.css", signal);
}

/** A tilted gate stands at an angle, with no figures in it.
 * @param {AbortSignal} signal @param {{ tilted?: boolean }} [options] */
export function createGate(signal, { tilted = false } = {}) {
  const el = /** @type {HTMLElement} */ (tpl("tpl-gate").firstElementChild);
  const [ring, lit, unlit, big, unit, name, burst] =
    ["ring", "lit", "unlit", "figure", "unit", "name", "burst"].map((s) => pick(el, s));
  const rain = createRain(/** @type {HTMLCanvasElement} */ (pick(el, "rain")), signal);
  ring.setAttribute("d", ringPath());
  burst.addEventListener("animationend", () => { burst.hidden = true; }, { signal });
  let swapping = false;
  el.classList.toggle("tilted", tilted);
  if (tilted) {
    el.prepend(...RIM.map((z) => {
      const rim = /** @type {SVGElement} */ (tpl("tpl-gate-rim").firstElementChild);
      rim.style.setProperty("--z", `${z}px`);
      return rim;
    }));
  }

  return { el,
    /** @param {GateView} view */
    update({ mode, model, figure, unit: per, arc, turn, rain: marks, lit: on, locked, spin, swapping: swaps }) {
      el.dataset.mode = mode;
      el.style.setProperty("--arc", (100 * arc).toFixed(1));
      el.style.setProperty("--ring", `${(ringAngle(addressOf(model), locked) + turn).toFixed(1)}deg`);
      el.style.setProperty("--spin", `${spin.toFixed(1)}s`);
      lit.setAttribute("d", chevrons(0, on));
      unlit.setAttribute("d", chevrons(on));
      big.textContent = figure;
      unit.textContent = per;
      name.textContent = model;
      rain(marks);
      if (swapping && !swaps && mode !== "down") burst.hidden = false;
      swapping = swaps;
    } };
}
