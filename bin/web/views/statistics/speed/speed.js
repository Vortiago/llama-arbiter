// @ts-check
// Write or read speed over the range: every turn a dot, a median line per
// model. A model's key in the legend hides it and keeps the scale.
import { loadParts } from "../../../lib/load.js";
import { pick, tpl } from "../../../lib/templates.js";
import { createSegmented } from "../../../components/segmented/segmented.js";
import { tickText } from "../chart/chart-model.js";
import { timeTicks } from "../chart/time-model.js";
import { createPlot, list } from "../chart/plot.js";
import { legendOf, speedOf, tipOf } from "./speed-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {import("../chart/time-model.js").Window} Window */
/** @typedef {import("./speed-model.js").Measure} Measure */

/** @type {[Measure, string][]} */
const MEASURES = [["write", "Write"], ["read", "Read"]];
/** @type {Record<Measure, string>} */
const TITLES = { write: "Write tok/s", read: "Read tok/s" };

/** @param {AbortSignal} signal */
export async function createSpeed(signal) {
  await loadParts(import.meta.url, "./speed.html", "./speed.css", signal);
  const root = /** @type {HTMLElement} */ (tpl("tpl-speed").firstElementChild);
  /** @type {Measure} */ let measure = "write";
  /** @type {Set<string>} */ const hidden = new Set();
  /** @type {{ series: Series[], win: Window } | null} */ let last = null;
  const plot = await createPlot(TITLES[measure], signal);
  pick(root, "plot").append(plot.el);

  function draw() {
    if (!last) return;
    const { series, win } = last, speed = speedOf(series, win, measure), keys = legendOf(speed);
    pick(root, "title").textContent = TITLES[measure];
    plot.retitle(TITLES[measure]);
    const key = () => /** @type {Element} */ (tpl("tpl-speed-key").firstElementChild);
    list(pick(root, "legend"), keys, (k) => k.name, key, (button, k) => {
      button.ariaPressed = String(!hidden.has(k.name));
      pick(button, "name").textContent = k.name;
      pick(button, "median").textContent = k.median;
      pick(button, "turns").textContent = k.turns;
      pick(button, "swatch").style.setProperty("--colour", k.colour);
      pick(button, "swatch").dataset.shape = k.shape;
      /** @type {HTMLElement} */ (button).dataset.name = k.name;
    });
    const shown = speed.models.filter((m) => !hidden.has(m.name));
    plot.draw({
      ticks: speed.ticks.map((v) => ({ y: v / speed.top, label: tickText(v) })),
      xticks: timeTicks(win), columns: speed.columns,
      layers: [...shown.map((m) => ({ key: `dots ${m.name}`, kind: "dots", dots: m.dots, shape: m.shape, colour: m.colour })),
        ...shown.flatMap((m) => [{ key: `under ${m.name}`, kind: "under", d: m.line },
          { key: `line ${m.name}`, kind: "line", d: m.line, colour: m.colour }])],
      summary: `${TITLES[measure]}: ${keys.map((k) => `${k.name} ${k.median}, ${k.turns}`).join("; ")}`,
      tipAt: (j) => tipOf(speed, win, j, hidden),
    });
  }

  pick(root, "legend").addEventListener("click", (e) => {
    const name = /** @type {HTMLElement | null} */ (/** @type {Element} */ (e.target).closest(".key"))?.dataset.name;
    if (name == null) return;
    if (!hidden.delete(name)) hidden.add(name);
    draw();
  }, { signal });
  const picker = await createSegmented({ label: "Measure", options: MEASURES, value: measure,
    onPick: (id) => { measure = id; draw(); } }, signal);
  pick(root, "measures").append(picker.el);

  return { el: root,
    /** @param {Series[]} series @param {Window} win */
    draw: (series, win) => { last = { series, win }; draw(); } };
}
