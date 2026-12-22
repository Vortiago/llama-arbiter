// @ts-check
// The machine: the gpu, the processors, their memory and the disks over ten minutes.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { num } from "../../lib/format.js";
import { gib, speed } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").Machine} Machine */
/** @typedef {import("../../lib/status.js").History} History */
/** `ways` is a disk's: what it reads and writes, and a second line for the writes.
 * @typedef {{ name: string, now: string, note: string, bad?: boolean, line: string,
 *             ways?: { read: string, write: string, line: string } }} Gauge */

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
  const percent = (/** @type {number | null} */ v) => (v == null ? "–" : `${num(Math.round(v))}%`);
  const card = gpu ? [
    { name: "GPU", now: percent(gpu.util), note: "", line: spark(values("gpu.util"), 100) },
    { name: "VRAM", now: gib(gpu.vram_used), note: `of ${gib(gpu.vram_total)}`, line: spark(values("gpu.vram"), gpu.vram_total) },
  ] : [];
  const processors = nodes.flatMap(({ id, cpu, total, free, cache }) => {
    const work = { name: `CPU ${id}`, now: percent(cpu), note: "", line: spark(values(`node${id}.cpu`), 100) };
    if (total == null || free == null) return [work];
    return [work, { name: `Memory ${id}`, now: gib(total - free),
      note: `of ${gib(total)}${cache == null ? "" : `, ${gib(cache).replace(" GiB", "")} cache`}`,
      // The weights are read through the page cache: what does not fit comes from disk.
      bad: (load[`node${id}.short`]?.cur ?? 0) > 0,
      line: spark(values(`node${id}.free`).map((v) => (v == null ? null : total - v)), total) }];
  });
  const drives = disks.map(({ path, read, write }) => {
    const reads = values(`disk.${path}.read`), writes = values(`disk.${path}.write`);
    const full = Math.max(BUSY, ...[...reads, ...writes].map((v) => v ?? 0));
    return { name: `Disk ${path.split("/").pop() || path}`, note: "",
      now: speed(read == null || write == null ? null : read + write), line: spark(reads, full),
      ways: { read: speed(read), write: speed(write), line: spark(writes, full) } };
  });
  return [...card, ...processors, ...drives];
}

/** @param {Element} row @param {Gauge} gauge */
function fillGauge(row, gauge) {
  pick(row, "name").textContent = gauge.name;
  pick(row, "value").textContent = gauge.now;
  pick(row, "note").textContent = gauge.note;
  pick(row, "note").classList.toggle("bad", Boolean(gauge.bad));
  pick(row, "line").setAttribute("d", gauge.line);
  pick(row, "ways").hidden = !gauge.ways;
  if (gauge.ways) {
    pick(row, "read").textContent = gauge.ways.read;
    pick(row, "write").textContent = gauge.ways.write;
    pick(row, "second").setAttribute("d", gauge.ways.line);
  }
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
