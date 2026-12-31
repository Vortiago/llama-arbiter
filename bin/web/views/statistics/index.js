// @ts-check
// Each model over an hour, a day, a week or a month.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl, withPending } from "../../lib/templates.js";
import { getStats, getTurns } from "../../lib/stats.js";
import { count } from "../../lib/units.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { summaryLine, summaryOf } from "./stats-model.js";
import { localOffset, seriesOf, windowOf } from "./chart/time-model.js";
import { createCards } from "./cards.js";
import { drawSwaps } from "./swaps.js";
import { createSpeed } from "./speed/speed.js";
import { createContext } from "./context/context.js";
import { createWait } from "./wait/wait.js";
import { createHeat } from "./heat/heat.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../lib/stats.js").Turns} Turns */

/** @type {[string, string][]} */
const RANGES = [["hour", "Hour"], ["day", "Day"], ["week", "Week"], ["month", "Month"]];
const REFRESH_MS = 30000;

export default {
  id: "statistics",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { every, signal }) {
    await loadParts(import.meta.url, "./statistics.html", "./style.css", signal);
    const root = /** @type {HTMLElement} */ (tpl("tpl-stats").firstElementChild);
    const drawCards = createCards(pick(root, "models"), signal);
    const [speed, context, wait, heat] = await Promise.all([createSpeed(signal), createContext(signal),
      createWait(signal), createHeat(signal)]);
    const graphs = pick(root, "graphs"), error = pick(root, "error");
    pick(root, "pair").append(context.el, wait.el);
    graphs.prepend(speed.el);
    graphs.append(heat.el);
    let range = "week";
    /** @type {Turns | null} */ let turns = null;

    /** @param {Stats} stats @param {Turns} all */
    function drawGraphs(stats, all) {
      const offset = localOffset(stats.now), win = windowOf(stats, offset), series = seriesOf(stats, all);
      graphs.hidden = false;
      speed.draw(series, win, offset);
      context.draw(series);
      wait.draw(series, win, offset);
      heat.draw(all, offset);
    }

    /** @param {boolean} fresh read the turns again too */
    async function read(fresh) {
      const asked = range;
      try {
        const [stats, all] = await Promise.all([getStats(asked, signal), fresh || !turns ? getTurns(signal) : turns]);
        if (asked !== range) return;           // another range was picked meanwhile
        error.hidden = true;
        turns = all;
        pick(root, "turns").textContent = `${count(summaryOf(stats).turns)} turns`;
        pick(root, "summary").textContent = summaryLine(stats);
        drawCards(stats);
        drawGraphs(stats, all);
        drawSwaps(root, stats);
      } catch (err) {
        if (signal.aborted) return;
        error.textContent = String(/** @type {Error} */ (err).message);
        error.hidden = false;
      }
    }

    const picker = await createSegmented({ label: "Range", options: RANGES, value: range,
      onPick: (id) => { range = id; void withPending(root, read(false)); } }, signal);
    pick(root, "ranges").append(picker.el);
    mount(container, root);
    void withPending(root, read(true));
    every(() => { if (!document.hidden) void read(true); }, REFRESH_MS, signal);
  },
  unmount() {},
};
