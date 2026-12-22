// @ts-check
// The machine: the gpu, the processors, their memory and the disks over ten minutes.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { num } from "../../lib/format.js";
import { gib, speed } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").Machine} Machine */
/** @typedef {import("../../lib/status.js").History} History */
/** @typedef {{ name: string, now: string, note: string, bad?: boolean, line: string,
 *              read?: string, write?: string, second?: string }} Gauge */

const WIDTH = 240, FLOOR = 43, HEIGHT = 41;
// A disk that hardly works draws a low line, not a full one.
const BUSY = 100 * 2 ** 20;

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
export function gaugesOf({ gpu, nodes = [], disks = [] }, { load = {} }) {
  /** @param {string} key */
  const values = (key) => [...(load[key]?.done ?? []), load[key]?.cur ?? null];
  /** @param {string} key @param {number} full */
  const line = (key, full) => spark(values(key), full);
  const percent = (/** @type {number | null} */ v) => (v == null ? "–" : `${num(Math.round(v))}%`);
  /** @type {Gauge[]} */ const card = gpu ? [
    { name: "GPU", now: percent(gpu.util), note: "", line: line("gpu.util", 100) },
    { name: "VRAM", now: gib(gpu.vram_used), note: `of ${gib(gpu.vram_total)}`, line: line("gpu.vram", gpu.vram_total) },
  ] : [];
  const drives = disks.map(({ path, read, write }) => {
    const moved = [values(`disk.${path}.read`), values(`disk.${path}.write`)];
    const full = Math.max(BUSY, ...moved.flat().map((v) => v ?? 0));
    return { name: `Disk ${path.split("/").pop() || path}`, note: "",
      now: speed(read == null || write == null ? null : read + write),
      read: speed(read), write: speed(write), line: spark(moved[0], full), second: spark(moved[1], full) };
  });
  return [...card, ...nodes.flatMap(({ id, cpu, total, free, cache, resident_bytes }) => {
    const work = { name: `CPU ${id}`, now: percent(cpu), note: "", line: line(`node${id}.cpu`, 100) };
    if (total == null || free == null) return [work];
    return [work, { name: `Memory ${id}`, now: gib(total - free),
      note: `of ${gib(total)}${cache == null ? "" : `, ${gib(cache).replace(" GiB", "")} cache`}`,
      // The weights are read through the page cache: what does not fit comes from disk.
      bad: cache != null && resident_bytes > 0 && cache < resident_bytes,
      line: spark(values(`node${id}.free`).map((v) => (v == null ? null : total - v)), total) }];
  }), ...drives];
}

/** @param {Element} row @param {Gauge} gauge */
function fillGauge(row, gauge) {
  pick(row, "name").textContent = gauge.name;
  pick(row, "value").textContent = gauge.now;
  pick(row, "note").textContent = gauge.note;
  pick(row, "note").classList.toggle("bad", Boolean(gauge.bad));
  pick(row, "ways").hidden = gauge.read == null;
  pick(row, "read").textContent = gauge.read ?? "";
  pick(row, "write").textContent = gauge.write ?? "";
  pick(row, "line").setAttribute("d", gauge.line);
  pick(row, "second").setAttribute("d", gauge.second ?? "");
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
