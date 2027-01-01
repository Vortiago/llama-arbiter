// @ts-check
// The turns that finished, newest first.
import { pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { time } from "../../lib/format.js";
import { count, span } from "../../lib/units.js";
import { endedOf } from "../../lib/turns.js";
import { chipOf, fillChip } from "../../lib/model-chip.js";

/** @typedef {import("../../lib/turns.js").Turn} Turn */
/** @typedef {import("../../lib/model-mark.js").Marked} Marked */

const ROWS = 12;

/** @param {Turn & { request: import("../../lib/status.js").Request }} turn @param {Marked[]} models */
function buildRow(turn, models) {
  const row = tpl("tpl-now-finished"), r = turn.request;
  pick(row, "at").textContent = time(r.at * 1000, { weekday: "short", hour: "2-digit", minute: "2-digit" });
  pick(row, "conv").textContent = r.conv;
  fillChip(pick(row, "chip"), chipOf(turn, models));
  pick(row, "started").textContent = r.started;
  pick(row, "cached").textContent = count(r.reused);
  pick(row, "read").textContent = count(r.read);
  pick(row, "written").textContent = count(r.gen_n);
  pick(row, "waited").textContent = span(r.waited);
  pick(row, "took").textContent = span(r.took);
  return row;
}

/** @param {{ rows: HTMLElement, table: HTMLElement, none: HTMLElement }} hosts @param {AbortSignal} signal */
export function wireFinished({ rows, table, none }, signal) {
  listen(["turns", "now"], (said) => {
    const ended = endedOf(said).slice(0, ROWS), models = said.now.models;
    table.hidden = !ended.length;
    none.hidden = Boolean(ended.length);
    renderRegion(rows, () => {
      const all = new DocumentFragment();
      all.append(...ended.map((t) => buildRow(t, models)));
      return all;
    }, { sig: JSON.stringify([ended.map((t) => t.id), models.map((m) => m.mark?.name)]) });
  }, signal);
}
