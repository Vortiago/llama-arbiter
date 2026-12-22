// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../lib/format.js";
import { gaugesOf, spark } from "./machine.js";

setLocale("en");
const GIB = 2 ** 30;
const series = (/** @type {(number | null)[]} */ done, /** @type {number | null} */ cur) => ({ done, cur });
const node = (over = {}) => ({ id: 0, cpu: 45.9, total: 188 * GIB, free: 4 * GIB, cache: 179.4 * GIB, ...over });
const machine = (over = {}) => ({ gpu: { util: 35, vram_used: 14 * GIB, vram_total: 16 * GIB }, nodes: [node()], mounts: {}, ...over });
const history = { load: { "gpu.util": series([10, 20], 35), "gpu.vram": series([14 * GIB], 14 * GIB), "node0.cpu": series([40], 45.9), "node0.free": series([94 * GIB, null], 0) } };

test("the gpu and each node have a gauge for their work and one for their memory", () => {
  assert.deepEqual(gaugesOf(machine(), history).map((g) => [g.name, g.now, g.note]), [
    ["GPU", "35%", ""], ["VRAM", "14.0 GiB", "of 16.0 GiB"], ["CPU 0", "46%", ""],
    ["Memory 0", "184.0 GiB", "of 188.0 GiB, 179.4 cache"]]);
});

test("the line of a node's memory is what is in use, and a gap stays a gap", () => {
  assert.equal(gaugesOf(machine(), history)[3].line, "M0.0 22.5M240.0 2.0");
});

test("a node that does not say its memory has only its work", () => {
  const silent = machine({ gpu: null, nodes: [node({ total: null, free: null, cache: null })] });
  assert.deepEqual(gaugesOf(silent, history).map((g) => g.name), ["CPU 0"]);
});

test("a node whose cache is smaller than its models' weights is a fault", () => {
  const short = { load: { ...history.load, "node0.short": series([], 30 * GIB) } };
  assert.deepEqual(gaugesOf(machine(), short).map((g) => Boolean(g.bad)), [false, false, false, true]);
});

test("a machine with no gpu has no gpu gauges", () => {
  assert.deepEqual(gaugesOf(machine({ gpu: null }), history).map((g) => g.name), ["CPU 0", "Memory 0"]);
});

test("a line is the share of the full height, and a gap is a gap", () => {
  assert.equal(spark([0, 100], 100), "M0.0 43.0L240.0 2.0");
  assert.equal(spark([0, null, 100], 100), "M0.0 43.0M240.0 2.0");
  assert.equal(spark([], 100), "");
});

test("each disk has a gauge, with a line for what is read and one for what is written", () => {
  const disks = [{ path: "/mnt/fast", read: 1.5 * GIB, write: 0 }, { path: "/", read: null, write: null }];
  const moved = { load: { "disk./mnt/fast.read": series([0], 1.5 * GIB), "disk./mnt/fast.write": series([0.75 * GIB], 0) } };
  const [fast, root] = gaugesOf(machine({ gpu: null, nodes: [], disks }), moved);
  assert.deepEqual([fast.name, fast.now, fast.ways?.read, fast.ways?.write], ["Disk fast", "1.50 GiB/s", "1.50 GiB/s", "0 MiB/s"]);
  assert.deepEqual([fast.line, fast.ways?.line], ["M0.0 43.0L240.0 2.0", "M0.0 22.5L240.0 43.0"]);
  assert.deepEqual([root.name, root.now, root.ways?.read], ["Disk /", "–", "–"]);
});

test("a slow trickle does not fill a disk's gauge", () => {
  const disks = [{ path: "/mnt/fast", read: 1024, write: 0 }];
  const moved = { load: { "disk./mnt/fast.read": series([1024], 1024) } };
  assert.equal(gaugesOf(machine({ gpu: null, nodes: [], disks }), moved)[0].line, "M0.0 43.0L240.0 43.0");
});
