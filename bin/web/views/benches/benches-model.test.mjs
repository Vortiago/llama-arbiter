// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { benchKey, benchesOf, comparedOf, firstPicked, modelsOfRun, outcomeOf, promptNames, stepShares, vramOf } from "./benches-model.js";

/** @param {Partial<import("./benches-model.js").Config>} more @returns {import("./benches-model.js").Config} */
const config = (more) => ({ name: "c", model: "m", build: "b", result: "survived", why: null,
  vram_mib: 14000, changes: [], benches: [], ...more });

/** A gen bench at temp 0, or another with more.
 * @param {Partial<import("./benches-model.js").Bench>} more @returns {import("./benches-model.js").Bench} */
const at = (more = {}) => ({ bench: "gen", temp: 0, depth: null, tps: 10, ms_step: 100, tok_step: 2,
  acceptance: 0.5, parts: { decode: 80, draft: 10 }, prompts: [["code", 10]],
  prefill: { tokens: 8048, tps: 270 }, ...more });

/** @param {string} id @param {import("./benches-model.js").Config[]} configs */
const run = (id, configs) => ({ id, started: 1000, ended: 2000, configs });

test("a run's outcome counts its configs by result, the worst first", () => {
  assert.deepEqual(outcomeOf([config({}), config({}), config({})]), { text: "3 survived", tone: "var(--reply)" });
  assert.deepEqual(outcomeOf([config({}), config({ result: "did not start" }), config({ result: null })]),
    { text: "1 did not start, 1 no result, 1 survived", tone: "var(--fault)" });
  assert.deepEqual(outcomeOf([config({ result: null })]), { text: "1 no result", tone: "var(--dim)" });
  assert.deepEqual(outcomeOf([config({ result: "crashed" })]), { text: "1 crashed", tone: "var(--fault)" });
  assert.deepEqual(outcomeOf([]), { text: "no configs", tone: "var(--dim)" });
});

test("the card memory of a run is the range over its configs that started", () => {
  assert.deepEqual(vramOf([config({ vram_mib: 15753 }), config({ vram_mib: 15521 }), config({ vram_mib: null })]), [15521, 15753]);
  assert.equal(vramOf([config({ vram_mib: null })]), null);
});

test("the page opens on the newest run that has bench numbers", () => {
  const runs = [run("new", [config({})]), run("mid", [config({ benches: [at({ bench: "real", temp: null })] })]),
    run("old", [config({ benches: [at()] })])];
  assert.deepEqual([...firstPicked(runs)], ["mid"]);
  assert.deepEqual([...firstPicked([run("only", [config({})])])], ["only"]);
  assert.deepEqual([...firstPicked([])], []);
});

test("the compared configs are those of the picked runs, in the runs' order", () => {
  const runs = [run("b", [config({ name: "b1" })]), run("a", [config({ name: "a1" }), config({ name: "a2" })])];
  assert.deepEqual(comparedOf(runs, new Set(["a", "b"])).map((c) => [c.run, c.name]), [["b", "b1"], ["a", "a1"], ["a", "a2"]]);
  assert.deepEqual(comparedOf(runs, new Set(["a"])).map((c) => c.name), ["a1", "a2"]);
});

test("the benches are every one a run has: gen, real, then each depth, coldest first", () => {
  const deep = (/** @type {number} */ depth, /** @type {number} */ temp) => at({ bench: "depth", depth, temp, prefill: null });
  const runs = [run("a", [config({ benches: [at({ temp: 1 }), deep(32768, 1)] }), config({})]),
    run("b", [config({ benches: [at(), at({ temp: 1 }), at({ bench: "real", temp: null }), deep(4096, 1), deep(4096, 0)] })])];
  assert.deepEqual(benchesOf(runs).map(benchKey),
    ["gen//0", "gen//1", "real//", "depth/4096/0", "depth/4096/1", "depth/32768/1"]);
  assert.deepEqual(benchesOf([]), []);
});

test("a step is the model's step, the draft and the rest, on one scale", () => {
  assert.deepEqual(stepShares(at({ ms_step: 100, parts: { decode: 80, draft: 10, sync: 4 } }), 200),
    { decode: 40, draft: 5, rest: 5 });
  // Parts that add up to more than the step leave no rest.
  assert.deepEqual(stepShares(at({ ms_step: 50, parts: { decode: 50, draft: 5 } }), 50),
    { decode: 100, draft: 10, rest: 0 });
  assert.deepEqual(stepShares(at({ ms_step: null, parts: {} }), 50), { decode: 0, draft: 0, rest: 0 });
});

test("the prompts are every one benched, in the order first seen", () => {
  const benches = [at({ prompts: [["code", 1], ["edit", 2]] }), at({ prompts: [["code", 1], ["json", 3]] })];
  assert.deepEqual(promptNames(benches), ["code", "edit", "json"]);
});

test("the models a run benched, each once, by name", () => {
  const configs = ["qwen", "Bonsai", "qwen", "nano"].map((model) => config({ model }));
  assert.deepEqual(modelsOfRun(configs), ["Bonsai", "nano", "qwen"]);
});
