// @ts-check
// The gate is the graphics card: one model can be on it at a time.
import { loadParts } from "../../lib/load.js";
import { pick, tpl } from "../../lib/templates.js";
import { addressOf } from "../../lib/address.js";
import { el as svg } from "../../lib/svg.js";
import { CHEVRONS, chevrons, nextGlint, ringAngle, ringPath, sparkOf } from "./geometry.js";
import { createRain } from "./rain.js";

/** `move` is a turn whose cache goes to or from the disk.
 * @typedef {import("../../lib/modes.js").Mode | "move"} GateMode */
/** What one gate draws. `arc` is how much of the outer line is drawn, 0 to 1. `turn` is
 * how far the ring stands from its place, in degrees. `rain` is in marks a second.
 * `lit`: chevrons lit. `locked`: glyphs of the address locked on the ring. `spin`:
 * seconds the ring takes to the next glyph. `swapping`: a swap runs. `colour`: the
 * chevrons', null for the gate's own.
 * @typedef {{ mode: GateMode, model: string, colour: string | null, figure: string, unit: string, arc: number,
 *             turn: number, rain: number, lit: number, locked: number, spin: number,
 *             swapping: boolean }} GateView */

/** A glint every few seconds, on one lit chevron, for about a second. */
const GLINT_EVERY_MS = 4000, GLINT_MS = 1000;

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
  const [ring, lit, glow, unlit, glints, spark, big, unit, name, burst] =
    ["ring", "lit", "glow", "unlit", "glints", "spark", "figure", "unit", "name", "burst"].map((s) => pick(el, s));
  const rain = createRain(/** @type {HTMLCanvasElement} */ (pick(el, "rain")), signal);
  ring.setAttribute("d", ringPath());
  burst.addEventListener("animationend", () => { burst.hidden = true; }, { signal });
  spark.addEventListener("animationend", () => spark.toggleAttribute("hidden", true), { signal });
  // One glint for each chevron, made once. While a chevron is lit, a timer lights one lit chevron's glint at a time.
  const shines = Array.from({ length: CHEVRONS }, (_, i) => svg("path", { class: "glint", fill: "url(#gate-glint)", d: chevrons(i, i + 1) }));
  glints.append(...shines);
  let swapping = false, wasLit = -1;     // -1 until the first update: a page that opens does not sparkle
  let lastGlint = -1;
  /** @type {ReturnType<typeof setTimeout> | undefined} */
  let timer;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const wait = () => {
    clearTimeout(timer);
    if (!signal.aborted && !document.hidden && !still.matches && wasLit > 0) timer = setTimeout(glint, GLINT_EVERY_MS);
  };
  function glint() {
    const next = nextGlint(lastGlint, Math.max(0, wasLit));
    if (next !== null) {
      lastGlint = next;
      shines[next].classList.add("on");
      setTimeout(() => shines[next].classList.remove("on"), GLINT_MS);
    }
    wait();
  }
  document.addEventListener("visibilitychange", wait, { signal });
  signal.addEventListener("abort", () => clearTimeout(timer), { once: true });
  wait();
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
    update({ mode, model, colour, figure, unit: per, arc, turn, rain: marks, lit: on, locked, spin, swapping: swaps }) {
      el.dataset.mode = mode;
      if (colour) el.style.setProperty("--chevron", colour); else el.style.removeProperty("--chevron");
      el.style.setProperty("--arc", (100 * arc).toFixed(1));
      el.style.setProperty("--ring", `${(ringAngle(addressOf(model), locked) + turn).toFixed(1)}deg`);
      el.style.setProperty("--spin", `${spin.toFixed(1)}s`);
      const sparks = wasLit < 0 ? null : sparkOf({ lit: wasLit, swapping }, { lit: on, swapping: swaps, down: mode === "down" });
      if (sparks) {
        spark.setAttribute("d", chevrons(...sparks));
        spark.toggleAttribute("hidden", false);
      }
      if (on !== wasLit) {
        const shown = chevrons(0, on);
        lit.setAttribute("d", shown);
        glow.setAttribute("d", shown);
        unlit.setAttribute("d", chevrons(on));
        const woke = on > 0 && wasLit <= 0;
        wasLit = on;
        if (woke) wait();
      }
      big.textContent = figure;
      unit.textContent = per;
      name.textContent = model;
      rain(marks);
      if (swapping && !swaps && mode !== "down") burst.hidden = false;
      swapping = swaps;
    } };
}
