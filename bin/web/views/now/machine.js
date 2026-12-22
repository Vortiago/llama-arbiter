// @ts-check
// The machine: the gpu, its memory and each processor over ten minutes.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { num } from "../../lib/format.js";
import { gib } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").Machine} Machine */
/** @typedef {import("../../lib/status.js").History} History */
/** @typedef {{ name: string, now: string, note: string, bad: boolean, line: string }} Gauge */

const WIDTH = 240, FLOOR = 43, HEIGHT = 41;

/** @param {(number | null)[]} values @param {number} full */
export function spark(values, full) {
  let pen = "M";
  return values.map((v, i) => {
    if (v == null) { pen = "M"; return ""; }
    const x = (i * WIDTH) / Math.max(1, values.length - 1);
    const point = `${pen}${x.toFixed(1)} ${(FLOOR - (HEIGHT * Math.min(v, full)) / full).toFixed(1)}`;
    pen = "L";
    return point;
  }).join("");
}

/** @param {Machine} machine @param {History} history @returns {Gauge[]} */
export function gaugesOf({ gpu, nodes = [] }, { load = {} }) {
  /** @param {string} key @param {number} full */
  const line = (key, full) => spark([...(load[key]?.done ?? []), load[key]?.cur ?? null], full);
  const percent = (/** @type {number | null} */ v) => (v == null ? "–" : `${num(Math.round(v))}%`);
  /** @type {Gauge[]} */ const card = gpu ? [
    { name: "GPU", now: percent(gpu.util), note: "", bad: false, line: line("gpu.util", 100) },
    { name: "VRAM", now: gib(gpu.vram_used), note: `of ${gib(gpu.vram_total)}`, bad: false, line: line("gpu.vram", gpu.vram_total) },
  ] : [];
  return [...card, ...nodes.map((node) => ({
    name: `CPU ${node.id}`, now: percent(node.cpu),
    note: node.cache == null ? "" : `cache ${gib(node.cache).replace(" GiB", "")} of ${gib(node.total)}`,
    // The weights are read through the page cache: what does not fit comes from disk.
    bad: node.cache != null && node.resident_bytes > 0 && node.cache < node.resident_bytes,
    line: line(`node${node.id}.cpu`, 100) }))];
}

/** @param {Element} row @param {Gauge} gauge */
function fillGauge(row, gauge) {
  pick(row, "name").textContent = gauge.name;
  pick(row, "value").textContent = gauge.now;
  pick(row, "note").textContent = gauge.note;
  pick(row, "note").classList.toggle("bad", gauge.bad);
  pick(row, "line").setAttribute("d", gauge.line);
  pick(row, "chart").setAttribute("aria-label", `${gauge.name}, 10 min`);
}

/** @param {HTMLElement} host @param {AbortSignal} signal */
export function wireMachine(host, signal) {
  listen(["machine", "history"], ({ machine, history }) => {
    reconcileList(host, gaugesOf(machine, history), (g) => g.name, (gauge) => {
      const row = /** @type {Element} */ (tpl("tpl-now-gauge").firstElementChild);
      fillGauge(row, gauge);
      return row;
    }, fillGauge);
  }, signal);
}
