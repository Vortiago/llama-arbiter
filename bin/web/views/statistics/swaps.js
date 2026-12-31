// @ts-check
// How long the swaps to each model took.
import { pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { time } from "../../lib/format.js";
import { count, secs } from "../../lib/units.js";
import { swapsOf } from "./stats-model.js";
import { paintMark } from "../../lib/model-mark.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */

const MINUTE = 60, DOT_ROWS = 3;

/** @param {string} klass @param {number} at percent @param {number} row */
function dot(klass, at, row) {
  const el = /** @type {HTMLElement} */ (tpl("tpl-stats-dot").firstElementChild);
  el.className = klass;
  el.style.setProperty("--at", `${at}%`);
  el.style.setProperty("--row", String(row));
  return el;
}

/** @param {ParentNode} root @param {Stats} stats @param {import("../../lib/model-mark.js").Marked[]} models */
export function drawSwaps(root, stats, models) {
  const { rows, failed } = swapsOf(stats, models);
  pick(root, "swapPanel").hidden = !stats.swaps.length;
  const top = MINUTE * Math.max(1, Math.ceil(Math.max(0, ...rows.flatMap((r) => r.seconds)) / MINUTE));
  pick(root, "swapHalf").textContent = secs(top / 2);
  pick(root, "swapTop").textContent = secs(top);
  const sig = JSON.stringify([stats.swaps, rows.map((r) => r.mark)]);
  renderRegion(pick(root, "swaps"), () => {
    const all = new DocumentFragment();
    for (const { name, seconds, middle, mark } of rows) {
      const row = tpl("tpl-stats-swaps");
      pick(row, "name").textContent = name;
      paintMark(pick(row, "mark"), mark);
      pick(row, "middle").textContent = secs(middle);
      const dots = pick(row, "dots");
      dots.ariaLabel = seconds.length ? `${count(seconds.length)} swaps, ${secs(seconds[0])} to ${secs(seconds[seconds.length - 1])}` : "No swaps";
      dots.append(...seconds.map((s, i) => {
        const one = dot("", (100 * s) / top, i % DOT_ROWS);
        one.dataset.shape = mark?.shape ?? "circle";
        if (mark) one.style.setProperty("--colour", mark.colour);
        return one;
      }));
      if (middle != null) dots.append(dot("middle", (100 * middle) / top, 0));
      all.append(row);
    }
    return all;
  }, { sig });
  renderRegion(pick(root, "failed"), () => {
    const all = new DocumentFragment();
    for (const f of failed) {
      const line = tpl("tpl-stats-failed");
      const at = time(f.ts * 1000, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
      /** @type {Element} */ (line.firstElementChild).textContent = `Failed: ${f.to}, ${at}, ${f.error ?? ""}`;
      all.append(line);
    }
    return all;
  }, { sig });
}
