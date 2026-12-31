// @ts-check
// How long turns waited before they started, over the range.
import { loadParts } from "../../../lib/load.js";
import { pick, tpl } from "../../../lib/templates.js";
import { count } from "../../../lib/units.js";
import { secondsText, tickText } from "../chart/chart-model.js";
import { timeTicks } from "../chart/time-model.js";
import { createPlot } from "../chart/plot.js";
import { tipOf, waitOf } from "./wait-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */
/** @typedef {import("../chart/time-model.js").Window} Window */

const TITLE = "Wait";

/** @param {AbortSignal} signal */
export async function createWait(signal) {
  await loadParts(import.meta.url, "./wait.html", "./wait.css", signal);
  const root = /** @type {HTMLElement} */ (tpl("tpl-wait").firstElementChild);
  const plot = await createPlot(TITLE, signal);
  pick(root, "plot").append(plot.el);

  /** @param {Series[]} series @param {Window} win @param {number} offset */
  function draw(series, win, offset) {
    const wait = waitOf(series, win), { p50, p90, n } = wait.all;
    plot.draw({
      ticks: wait.ticks.map((v) => ({ y: v / wait.top, label: `${tickText(v)} s` })),
      xticks: timeTicks(win, offset), columns: wait.columns,
      layers: [{ key: "band", kind: "band", d: wait.band }, { key: "p90", kind: "p90", d: wait.p90 },
        { key: "p50", kind: "line", d: wait.p50, colour: "var(--gate)" }],
      summary: `${TITLE}: median ${secondsText(p50)}, p90 ${secondsText(p90)}, ${count(n)} turns`,
      tipAt: (j) => tipOf(wait, win, j),
    });
  }
  return { el: root, draw };
}
