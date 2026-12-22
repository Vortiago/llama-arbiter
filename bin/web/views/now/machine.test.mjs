// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../lib/format.js";
import { gaugesOf, spark } from "./machine.js";

setLocale("en");
const GIB = 2 ** 30;
const series = (/** @type {(number | null)[]} */ done, /** @type {number | null} */ cur) => ({ done, cur });
const node = (over = {}) => ({ id: 0, cpu: 45.9, total: 188 * GIB, cache: 179.4 * GIB, resident_bytes: 120 * GIB, ...over });
const machine = (over = {}) => ({ gpu: { util: 35, vram_used: 14 * GIB, vram_total: 16 * GIB }, nodes: [node()], mounts: {}, ...over });
const history = { load: { "gpu.util": series([10, 20], 35), "gpu.vram": series([14 * GIB], 14 * GIB), "node0.cpu": series([40], 45.9) } };

test("one gauge for the gpu's work, one for its memory and one for each node", () => {
  assert.deepEqual(gaugesOf(machine(), history).map((g) => [g.name, g.now, g.note]), [
    ["GPU", "35%", ""], ["VRAM", "14.0 GiB", "of 16.0 GiB"], ["CPU 0", "46%", "cache 179.4 of 188.0 GiB"]]);
});

test("a node whose cache is smaller than its models' weights is a fault", () => {
  const short = machine({ nodes: [node({ cache: 90 * GIB })] });
  assert.deepEqual(gaugesOf(short, history).map((g) => g.bad), [false, false, true]);
});

test("a machine with no gpu has no gpu gauges", () => {
  assert.deepEqual(gaugesOf(machine({ gpu: null }), history).map((g) => g.name), ["CPU 0"]);
});

test("a line is the share of the full height, and a gap is a gap", () => {
  assert.equal(spark([0, 100], 100), "M0.0 43.0L240.0 2.0");
  assert.equal(spark([0, null, 100], 100), "M0.0 43.0M240.0 2.0");
  assert.equal(spark([], 100), "");
});
