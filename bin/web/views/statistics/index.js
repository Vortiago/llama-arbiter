// @ts-check
// Each model over an hour, a day, a week or a month.
import { loadTemplates, mount, pick, tpl, withPending } from "../../lib/templates.js";
import { getStats } from "../../lib/stats.js";
import { count } from "../../lib/units.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { summaryLine, summaryOf } from "./stats-model.js";
import { createCards } from "./cards.js";
import { drawSwaps } from "./swaps.js";
import { createTimeline } from "./timeline.js";

/** @type {[string, string][]} */
const RANGES = [["hour", "Hour"], ["day", "Day"], ["week", "Week"], ["month", "Month"]];
const REFRESH_MS = 30000;

export default {
  id: "statistics",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { loadCSS, every, signal }) {
    loadCSS(import.meta.url, "./style.css", signal);
    await loadTemplates(new URL("./statistics.html", import.meta.url).href);
    const root = /** @type {HTMLElement} */ (tpl("tpl-stats").firstElementChild);
    const drawTimeline = await createTimeline(root, signal), drawCards = createCards(pick(root, "models"), signal);
    const error = pick(root, "error");
    let range = "week";

    async function read() {
      const asked = range;
      try {
        const stats = await getStats(asked, signal);
        if (asked !== range) return;           // another range was picked meanwhile
        error.hidden = true;
        pick(root, "turns").textContent = `${count(summaryOf(stats).turns)} turns`;
        pick(root, "summary").textContent = summaryLine(stats);
        drawTimeline(stats);
        drawCards(stats);
        drawSwaps(root, stats);
      } catch (err) {
        if (signal.aborted) return;
        error.textContent = String(/** @type {Error} */ (err).message);
        error.hidden = false;
      }
    }

    const picker = await createSegmented({ label: "Range", options: RANGES, value: range,
      onPick: (id) => { range = id; void withPending(root, read()); } }, signal);
    pick(root, "ranges").append(picker.el);
    mount(container, root);
    void withPending(root, read());
    every(() => { if (!document.hidden) void read(); }, REFRESH_MS, signal);
  },
  unmount() {},
};
