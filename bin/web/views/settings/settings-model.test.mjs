// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../lib/format.js";
import { count } from "../../lib/units.js";
import { feed } from "../../testing/feed.mjs";
import { backendRow, backendsInOrder, settingsTable, threadsOf } from "./settings-model.js";

setLocale("en");
const sample = feed();
const backend = (over = {}) => ({ ...sample.now.backends[0], ...over });
const config = (over = {}) => ({ ...sample.settings.gpu_a, ...over });

test("the value most backends share is plain, and another one stands out", () => {
  const backends = [backend(), backend({ name: "gpu_b" }), backend({ name: "gpu_c" })];
  const rows = settingsTable(backends, { gpu_a: config(), gpu_b: config(), gpu_c: config({ n_batch: 2048 }) });
  const batch = rows.find((r) => r.name === "Batch");
  assert.deepEqual(batch?.cells, [{ says: "512", odd: false }, { says: "512", odd: false }, { says: "2,048", odd: true }]);
});

test("with no value that most share, none stands out", () => {
  const rows = settingsTable([backend(), backend({ name: "gpu_b" })], { gpu_a: config(), gpu_b: config({ n_batch: 2048 }) });
  assert.ok(rows.every((r) => r.cells.every((c) => !c.odd)));
});

test("each model has its own context, so none of them is odd", () => {
  const backends = [backend(), backend({ name: "b" }), backend({ name: "c", n_ctx: 1000 })];
  const ctx = settingsTable(backends, {}).find((r) => r.name === "Context");
  assert.deepEqual(ctx?.cells.map((c) => c.odd), [false, false, false]);
});

test("a backend off the card keeps the context it last ran with", () => {
  const ctx = settingsTable([backend({ up: false, n_ctx: 0 })], { gpu_a: config({ n_ctx: 133120 }) })
    .find((r) => r.name === "Context");
  assert.equal(ctx?.cells[0].says, count(133120));
});

test("a backend that never answered has dashes", () => {
  const batch = settingsTable([backend()], {}).find((r) => r.name === "Batch");
  assert.deepEqual(batch?.cells, [{ says: "–", odd: false }]);
});

test("threads", () => {
  assert.equal(threadsOf(config()), 8);
  assert.equal(threadsOf({}), null);
});

test("the engine sits after the backend, and never stands out", () => {
  const backends = [backend({ engine: "llama.cpp" }), backend({ name: "b", engine: "llama.cpp" }), backend({ name: "c", engine: "arbiter-engine" })];
  const rows = settingsTable(backends, {});
  assert.deepEqual(rows.slice(0, 2).map((r) => r.name), ["Backend", "Engine"]);
  assert.deepEqual(rows[1].cells, [{ says: "llama.cpp", odd: false }, { says: "llama.cpp", odd: false }, { says: "arbiter-engine", odd: false }]);
});

test("each model's copy minimums, which never stand out", () => {
  const backends = [backend({ park_min_tokens: 1024, park_min_new_tokens: 0 }), backend({ name: "b", park_min_tokens: 1024, park_min_new_tokens: 0 }),
    backend({ name: "c", model: "b", park_min_tokens: 4096, park_min_new_tokens: 2048 })];
  const rows = settingsTable(backends, {});
  const cells = (/** @type {string} */ name) => rows.find((r) => r.name === name)?.cells;
  assert.deepEqual(cells("Save from"), [{ says: "1,024", odd: false }, { says: "1,024", odd: false }, { says: "4,096", odd: false }]);
  assert.deepEqual(cells("Save again after"), [{ says: "0", odd: false }, { says: "0", odd: false }, { says: "2,048", odd: false }]);
  assert.deepEqual(settingsTable([backend({ park_min_tokens: undefined })], {}).find((r) => r.name === "Save from")?.cells, [{ says: "–", odd: false }]);
});

test("a backend's state, and what its button does", () => {
  const at = (/** @type {string} */ place, word = "", mode = "idle") => /** @type {any} */ ({ place, word, mode });
  const row = (over = {}, /** @type {any} */ m = at("on", "On card", "hold")) => { const r = backendRow(backend(over), m); return [r.state, r.mode, r.action]; };
  assert.deepEqual(row(), ["On card", "write", "drain"]);
  assert.deepEqual(row({ draining: true }), ["Drained", "drain", "resume"]);
  assert.deepEqual(row({ draining: true, active: 1 }), ["Draining", "drain", "resume"]);
  assert.deepEqual(row({ up: false, model: "b" }, at("off", "Off", "idle")), ["Off", "idle", "drain"]);
  assert.deepEqual(row({ up: false, model: "b" }, at("loading", "Loading", "swap")), ["Loading", "swap", "drain"]);
  assert.deepEqual(row({ up: false }, at("held", "Held", "hold")), ["Down", "down", "drain"]);
  assert.deepEqual(row({ up: false }, null), ["Down", "down", "drain"]);
  assert.deepEqual(row({ up: false }, at("on", "Down", "down")), ["Down", "down", "drain"]);
  assert.deepEqual(row({ up: false, draining: true }), ["Drained", "drain", "resume"]);
});

test("the nodes are the ones the backend's process runs on, and none is not known", () => {
  const rows = settingsTable([backend({ nodes: [0, 1] }), backend({ name: "b", nodes: null })], {});
  assert.deepEqual(rows.find((r) => r.name === "Nodes")?.cells.map((c) => c.says), ["0, 1", count(null)]);
});

test("the backends by their model's name, then by their own", () => {
  const models = [{ name: "qwen", backends: [backend({ name: "gpu_b" }), backend({ name: "gpu_a" })] },
    { name: "Bonsai", backends: [backend({ name: "cpu" })] }, { name: "nano", backends: [backend({ name: "gpu_c" })] }];
  assert.deepEqual(backendsInOrder(models).map(({ be, m }) => [m.name, be.name]),
    [["Bonsai", "cpu"], ["nano", "gpu_c"], ["qwen", "gpu_a"], ["qwen", "gpu_b"]]);
});

test("a backend that was never up goes by its model's name, not the empty one it reports", () => {
  const models = [{ name: "alpha", backends: [backend({ name: "a0", model: "alpha" })] },
    { name: "beta", backends: [backend({ name: "b0", model: "", up: false })] }];
  assert.deepEqual(backendsInOrder(models).map(({ be, m }) => [m.name, be.name]), [["alpha", "a0"], ["beta", "b0"]]);
});
