// @ts-check
// A lane for each model over the range. Pointing at a bucket, or moving the
// slider to it, shows what it held.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { drawAddress } from "../../lib/address.js";
import { time } from "../../lib/format.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { bars, laneOf, scaleOf } from "./stats-model.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("./stats-model.js").Measure} Measure */

/** @type {[Measure, string][]} */
const MEASURES = [["card", "Card time"], ["turns", "Turns"], ["written", "Written"]];
const DAY = 86400;

/** @param {number} at unix seconds @param {number} step */
const moment = (at, step) => time(at * 1000, step >= DAY ? { day: "numeric", month: "short" }
  : { weekday: "short", hour: "2-digit", minute: "2-digit" });

/** @param {ParentNode} root @param {AbortSignal} signal */
export async function createTimeline(root, signal) {
  const panel = pick(root, "timeline"), lanes = pick(root, "lanes"), readout = pick(root, "readout");
  const scrub = /** @type {HTMLInputElement} */ (pick(root, "scrub"));
  /** @type {Measure} */ let measure = "card";
  /** @type {Stats | null} */ let stats = null;
  /** @type {number | null} */ let at = null;

  function draw() {
    if (!stats) return;
    const { models, start, end, step } = stats, buckets = Math.round((end - start) / step);
    const rows = models.map((m) => ({ name: m.name, ...laneOf(m, measure, /** @type {Stats} */ (stats)) }));
    const top = scaleOf(rows.map((r) => r.values), measure);
    panel.dataset.measure = measure;
    const fill = (/** @type {Element} */ row, /** @type {typeof rows[number]} */ lane) => {
      pick(row, "value").textContent = at == null ? lane.total : lane.at[at];
      pick(row, "bars").setAttribute("d", bars(lane.values, top));
      pick(row, "cursor").setAttribute("d", at == null ? "" : `M${at} 0h1v48h-1Z`);
      const chart = pick(row, "chart");
      chart.setAttribute("viewBox", `0 0 ${buckets} 48`);
      chart.setAttribute("aria-label", `${lane.name}, ${MEASURES.find(([id]) => id === measure)?.[1]}: ${lane.total}`);
    };
    reconcileList(lanes, rows, (r) => r.name, (lane) => {
      const row = /** @type {Element} */ (tpl("tpl-stats-lane").firstElementChild);
      pick(row, "name").textContent = lane.name;
      pick(row, "address").append(drawAddress(lane.name));
      fill(row, lane);
      return row;
    }, fill);
    scrub.max = String(buckets - 1);
    scrub.value = String(at ?? buckets - 1);
    const from = start + (at ?? 0) * step;
    readout.textContent = at == null ? "" : `${moment(from, step)} – ${moment(from + step, step)}`;
    scrub.ariaValueText = readout.textContent;
    pick(root, "from").textContent = moment(start, step);
    pick(root, "middle").textContent = moment((start + end) / 2, step);
    pick(root, "to").textContent = moment(end, step);
  }

  lanes.addEventListener("pointermove", (e) => {
    const chart = /** @type {Element} */ (e.target).closest("svg.bars");
    if (!chart || !stats) return;
    const box = chart.getBoundingClientRect(), last = Number(scrub.max);
    at = Math.max(0, Math.min(last, Math.floor(((e.clientX - box.left) / box.width) * (last + 1))));
    draw();
  }, { signal });
  lanes.addEventListener("pointerleave", () => { at = null; draw(); }, { signal });
  scrub.addEventListener("input", () => { at = Number(scrub.value); draw(); }, { signal });
  scrub.addEventListener("blur", () => { at = null; draw(); }, { signal });

  const picker = await createSegmented({ label: "Lanes", options: MEASURES, value: measure,
    onPick: (id) => { measure = id; draw(); } }, signal);
  pick(root, "measures").append(picker.el);
  return (/** @type {Stats} */ next) => {
    if (stats?.range !== next.range) at = null;
    stats = next;
    draw();
  };
}
