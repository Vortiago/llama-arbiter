// @ts-check
// The models' numbers and speeds, and how long the swaps to each one took.
import { pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { time } from "../../lib/format.js";
import { big, count, secs, share, span } from "../../lib/units.js";
import { fastest, speedOf, swapsOf } from "./stats-model.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */

const MINUTE = 60, DOT_ROWS = 3;

/** @param {ReturnType<typeof speedOf>} speed @returns {Node | string} */
function buildSpeed(speed) {
  if (!speed) return "–";
  const el = /** @type {HTMLElement} */ (tpl("tpl-stats-speed").firstElementChild);
  el.style.setProperty("--low", `${speed.low}%`);
  el.style.setProperty("--high", `${speed.high}%`);
  el.style.setProperty("--middle", `${speed.middle}%`);
  pick(el, "says").textContent = speed.says;
  return el;
}

/** @param {HTMLElement} host @param {Stats} stats */
export function drawModels(host, { models }) {
  const top = { gen: fastest(models, "gen_tps"), pre: fastest(models, "pre_tps") };
  renderRegion(host, () => {
    const rows = new DocumentFragment();
    for (const { name, totals } of models) {
      const row = tpl("tpl-stats-model");
      pick(row, "name").textContent = name;
      pick(row, "turns").textContent = count(totals.requests);
      pick(row, "written").textContent = big(totals.tokens_out);
      pick(row, "cached").textContent = share(totals.tokens_cached, totals.tokens_cached + totals.tokens_read);
      pick(row, "card").textContent = span(totals.card_s);
      pick(row, "gen").append(buildSpeed(speedOf(totals.gen_tps, top.gen)));
      pick(row, "pre").append(buildSpeed(speedOf(totals.pre_tps, top.pre)));
      rows.append(row);
    }
    return rows;
  }, { sig: JSON.stringify(models.map((m) => [m.name, m.totals])) });
}

/** @param {string} klass @param {number} at percent @param {number} row */
function dot(klass, at, row) {
  const el = /** @type {HTMLElement} */ (tpl("tpl-stats-dot").firstElementChild);
  el.className = klass;
  el.style.setProperty("--at", `${at}%`);
  el.style.setProperty("--row", String(row));
  return el;
}

/** @param {ParentNode} root @param {Stats} stats */
export function drawSwaps(root, stats) {
  const { rows, failed } = swapsOf(stats);
  pick(root, "swapPanel").hidden = !stats.swaps.length;
  const top = MINUTE * Math.max(1, Math.ceil(Math.max(0, ...rows.flatMap((r) => r.seconds)) / MINUTE));
  pick(root, "swapHalf").textContent = secs(top / 2);
  pick(root, "swapTop").textContent = secs(top);
  const sig = JSON.stringify(stats.swaps);
  renderRegion(pick(root, "swaps"), () => {
    const all = new DocumentFragment();
    for (const { name, seconds, middle } of rows) {
      const row = tpl("tpl-stats-swaps");
      pick(row, "name").textContent = name;
      pick(row, "middle").textContent = secs(middle);
      const dots = pick(row, "dots");
      dots.ariaLabel = seconds.length ? `${count(seconds.length)} swaps, ${secs(seconds[0])} to ${secs(seconds[seconds.length - 1])}` : "No swaps";
      dots.append(...seconds.map((s, i) => dot("", (100 * s) / top, i % DOT_ROWS)));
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
