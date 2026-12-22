// @ts-check
// The turns that finished, newest first.
import { pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { startName } from "../../lib/status.js";
import { time } from "../../lib/format.js";
import { count, span } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").Request} Request */

const ROWS = 12;

/** @param {Request} r */
function buildRow(r) {
  const row = tpl("tpl-now-finished");
  pick(row, "at").textContent = time(r.at * 1000, { weekday: "short", hour: "2-digit", minute: "2-digit" });
  pick(row, "conv").textContent = r.conv;
  pick(row, "started").textContent = startName(r.started);
  pick(row, "cached").textContent = count(r.reused);
  pick(row, "read").textContent = count(r.read);
  pick(row, "written").textContent = count(r.gen_n);
  pick(row, "waited").textContent = span(r.waited);
  pick(row, "took").textContent = span(r.took);
  return row;
}

/** @param {{ rows: HTMLElement, table: HTMLElement, none: HTMLElement }} hosts @param {AbortSignal} signal */
export function wireFinished({ rows, table, none }, signal) {
  listen(["turns"], ({ turns }) => {
    const requests = (turns.recent_requests ?? []).slice(0, ROWS);
    table.hidden = !requests.length;
    none.hidden = Boolean(requests.length);
    renderRegion(rows, () => {
      const all = new DocumentFragment();
      all.append(...requests.map(buildRow));
      return all;
    }, { sig: requests.map((r) => `${r.conv} ${r.at}`).join() });
  }, signal);
}
