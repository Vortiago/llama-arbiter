// @ts-check
// Write speed of every turn in the range by its context.
import { loadParts } from "../../../lib/load.js";
import { pick, tpl } from "../../../lib/templates.js";
import { count } from "../../../lib/units.js";
import { tickText } from "../chart/chart-model.js";
import { createPlot, list } from "../chart/plot.js";
import { contextOf, tipOf } from "./context-model.js";

/** @typedef {import("../chart/time-model.js").Series} Series */

const TITLE = "Write tok/s by context";

/** @param {AbortSignal} signal */
export async function createContext(signal) {
  await loadParts(import.meta.url, "./context.html", "./context.css", signal);
  const root = /** @type {HTMLElement} */ (tpl("tpl-context").firstElementChild);
  const plot = await createPlot(TITLE, signal);
  pick(root, "plot").append(plot.el);
  const key = () => /** @type {Element} */ (tpl("tpl-context-key").firstElementChild);

  /** @param {Series[]} series */
  function draw(series) {
    const ctx = contextOf(series), live = ctx.models.filter((m) => m.n);
    list(pick(root, "legend"), live, (m) => m.name, key, (span, m) => {
      pick(span, "name").textContent = m.name;
      pick(span, "swatch").style.setProperty("--colour", m.colour);
      pick(span, "swatch").dataset.shape = m.shape;
    });
    plot.draw({
      ticks: ctx.ticks.map((v) => ({ y: v / ctx.top, label: tickText(v) })),
      xticks: ctx.xticks, columns: ctx.columns,
      layers: [...live.map((m) => ({ key: `dots ${m.name}`, kind: "dots", dots: m.dots, shape: m.shape, colour: m.colour })),
        ...live.flatMap((m) => [{ key: `under ${m.name}`, kind: "under", d: m.line },
          { key: `line ${m.name}`, kind: "line", d: m.line, colour: m.colour }])],
      summary: `${TITLE}: ${live.map((m) => `${m.name}, ${count(m.n)} turns`).join("; ")}`,
      tipAt: (j) => tipOf(ctx, j),
    });
  }
  return { el: root, draw };
}
