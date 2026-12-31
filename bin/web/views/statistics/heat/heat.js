// @ts-check
// Turns, write speed or wait for each hour of each day the router kept.
// Pointing at an hour, or moving to it with the arrow keys, reads it out.
import { loadParts } from "../../../lib/load.js";
import { pick, tpl } from "../../../lib/templates.js";
import { time } from "../../../lib/format.js";
import { count } from "../../../lib/units.js";
import { createSegmented } from "../../../components/segmented/segmented.js";
import { list } from "../chart/plot.js";
import { heatOf, rampOf, readoutOf } from "./heat-model.js";

/** @typedef {import("../../../lib/stats.js").Turns} Turns */
/** @typedef {import("./heat-model.js").Measure} Measure */
/** @typedef {import("./heat-model.js").Heat} Heat */
/** @typedef {import("./heat-model.js").Row} Row */

/** @type {[Measure, string][]} */
const MEASURES = [["turns", "Turns"], ["write", "Write"], ["wait", "Wait"]];
const HOURS = 24, LABEL_EVERY = 3;
const DAY = /** @type {Intl.DateTimeFormatOptions} */ ({ weekday: "short", day: "numeric" });

/** @param {AbortSignal} signal */
export async function createHeat(signal) {
  await loadParts(import.meta.url, "./heat.html", "./heat.css", signal);
  const root = /** @type {HTMLElement} */ (tpl("tpl-heat").firstElementChild);
  const grid = pick(root, "grid"), days = pick(root, "rows"), readout = pick(root, "readout");
  /** @type {Measure} */ let measure = "turns";
  /** @type {Heat | null} */ let heat = null;
  /** @type {{ d: number, h: number } | null} */ let at = null;

  for (let h = 0; h < HOURS; h++) {
    const label = document.createElement("span");
    label.textContent = h % LABEL_EVERY ? "" : String(h).padStart(2, "0");
    pick(root, "hours").append(label);
  }
  const row = () => {
    const el = /** @type {Element} */ (tpl("tpl-heat-row").firstElementChild);
    for (let h = 0; h < HOURS; h++) el.append(document.createElement("i"));
    return el;
  };

  function point() {
    days.querySelectorAll(".at").forEach((i) => i.classList.remove("at"));
    days.querySelectorAll(".on").forEach((r) => r.classList.remove("on"));
    readout.textContent = heat && at ? readoutOf(heat, at.d, at.h) : "";
    if (!at) return;
    const line = days.children[at.d];
    line?.classList.add("on");
    line?.children[at.h + 1]?.classList.add("at");
  }

  function draw() {
    if (!heat) return;
    const ramp = rampOf(heat, measure);
    pick(root, "lo").textContent = ramp.lo;
    pick(root, "hi").textContent = ramp.hi;
    list(days, heat.rows, (r) => String(r.at), row, (line, /** @type {Row} */ r) => {
      pick(line, "day").textContent = time(r.at * 1000, DAY);
      r.cells.forEach((c, h) => {
        const cell = /** @type {HTMLElement} */ (line.children[h + 1]), share = ramp.share(c);
        cell.classList.toggle("out", c.out);
        cell.classList.toggle("lit", !c.out && share != null);
        if (share != null) cell.style.setProperty("--p", `${share}%`);
      });
    });
    const turns = heat.rows.reduce((n, r) => n + r.cells.reduce((m, c) => m + c.n, 0), 0);
    grid.ariaLabel = `Turns by hour: ${count(turns)} turns, ${count(heat.rows.length)} days`;
    if (at && at.d >= heat.rows.length) at = null;
    point();
  }

  /** @param {{ d: number, h: number } | null} next */
  const move = (next) => { at = next; point(); };
  days.addEventListener("pointerover", (e) => {
    const cell = /** @type {Element} */ (e.target).closest(".row > i"), line = cell?.parentElement;
    if (!cell || !line) return;
    move({ d: [...days.children].indexOf(line), h: [...line.children].indexOf(cell) - 1 });
  }, { signal });
  grid.addEventListener("pointerleave", () => move(null), { signal });
  grid.addEventListener("blur", () => move(null), { signal });
  grid.addEventListener("keydown", (e) => {
    if (!heat) return;
    const last = heat.rows.length - 1, now = at ?? { d: last, h: new Date().getHours() };
    /** @type {Record<string, { d: number, h: number } | null>} */
    const keys = { ArrowLeft: { d: now.d, h: Math.max(0, now.h - 1) }, ArrowRight: { d: now.d, h: Math.min(HOURS - 1, now.h + 1) },
      ArrowUp: { d: Math.max(0, now.d - 1), h: now.h }, ArrowDown: { d: Math.min(last, now.d + 1), h: now.h }, Escape: null };
    if (!(e.key in keys)) return;
    e.preventDefault();
    move(at || e.key === "Escape" ? keys[e.key] : now);
  }, { signal });

  const picker = await createSegmented({ label: "Measure", options: MEASURES, value: measure,
    onPick: (id) => { measure = id; draw(); } }, signal);
  pick(root, "measures").append(picker.el);

  return { el: root,
    /** @param {Turns} turns @param {number} offset */
    draw: (turns, offset) => { heat = heatOf(turns, offset); draw(); } };
}
