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
  const batch = settingsTable([backend(), backend({ name: "b" })], { gpu_a: config() }).find((r) => r.name === "Batch");
  assert.deepEqual(batch?.cells, [{ says: "512", odd: false }, { says: "–", odd: false }]);
  assert.deepEqual(settingsTable([backend()], {}).find((r) => r.name === "Slots")?.cells, [{ says: "2", odd: false }]);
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

test("a backend away from the card says what its engine does", () => {
  const off = /** @type {any} */ ({ place: "off", word: "Off", mode: "idle" });
  const on = /** @type {any} */ ({ place: "on", word: "Down", mode: "down" });
  const row = (/** @type {string | null} */ state, m = off) => {
    const r = backendRow(backend({ up: false, state }), m);
    return [r.state, r.mode];
  };
  assert.deepEqual(row("released"), ["In RAM", "idle"]);
  assert.deepEqual(row("releasing"), ["Unloading", "swap"]);
  assert.deepEqual(row("taking", /** @type {any} */ ({ place: "loading", word: "Loading", mode: "swap" })), ["Loading", "swap"]);
  assert.deepEqual(row(null), ["Off", "idle"]);
  assert.deepEqual(row("released", on), ["Down", "down"]);
});

const engineRows = () => {
  const arbiter = backend({ name: "gpu_b", engine: "arbiter-engine" });
  return settingsTable([backend(), arbiter], { gpu_a: config(), gpu_b: sample.settings.gpu_b });
};
const cellsOf = (/** @type {string} */ name) => engineRows().find((r) => r.name === name)?.cells.map((c) => c.says);

test("an engine's own settings, and a dash where the other backend has none", () => {
  assert.deepEqual(cellsOf("Build"), ["1", "1.0.0 abc"]);
  assert.deepEqual(cellsOf("Batch"), ["512", count(null)]);
  assert.deepEqual(cellsOf("Device"), [count(null), "cuda (card)"]);
  assert.deepEqual(cellsOf("Model file"), [count(null), "8.0 GiB"]);
  assert.deepEqual(cellsOf("Card memory"), [count(null), "4.0 GiB"]);
  assert.deepEqual(cellsOf("RAM"), [count(null), "1.0 GiB"]);
  assert.deepEqual(cellsOf("Experts on card"), [count(null), "100 · 2.0 GiB"]);
  assert.deepEqual(cellsOf("Experts in RAM"), [count(null), "1.0 GiB, 1.0 GiB"]);
  assert.deepEqual(cellsOf("Workers per node"), [count(null), "4, 4"]);
  assert.deepEqual(cellsOf("Layers in RAM"), [count(null), "20"]);
  assert.deepEqual(cellsOf("Prompt part"), [count(null), "512"]);
  assert.deepEqual(cellsOf("Parts at once"), [count(null), "2"]);
  assert.deepEqual(cellsOf("Halves from"), [count(null), "never"]);
  assert.deepEqual(cellsOf("Options"), [count(null), "--ctx 1000 --threads 8"]);
});

test("no nodes row, and no row that no backend knows", () => {
  const names = settingsTable([backend()], { gpu_a: config() }).map((r) => r.name);
  assert.ok(!names.includes("Nodes"));
  assert.ok(!names.includes("Device"));
  assert.ok(names.includes("Batch"));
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
