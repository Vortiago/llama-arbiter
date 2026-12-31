// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { shelvesOf } from "./shelves.js";
import { MARKS } from "./model-mark.js";

const GIB = 2 ** 30;
const copy = (/** @type {string} */ conv, /** @type {number} */ used, bytes = GIB) => ({ name: `${conv}.park`, kind: "copy", conv, bytes, used, parked_at: used + 1 });
const opening = (/** @type {string} */ name, loads = 0, bytes = GIB) => ({ name, kind: "system prompt", bytes, loads });
/** The page's models, by name. @returns {any[]} */
const served = (/** @type {string[]} */ ...names) => names.map((name) => ({ name, mark: null }));
const disk = (/** @type {any[]} */ files) => ({ files, copies: { count: 2, bytes: 3 * GIB, budget: 144 * GIB }, openings: { count: 1, bytes: GIB, budget: 16 * GIB } });

test("copies from the oldest use, openings from the largest", () => {
  const [shelf] = shelvesOf({ models: [{ name: "a", disk: disk([opening("o1", 2), opening("o2", 0, 3 * GIB), copy("new", 20), copy("old", 10)]) }] }, served("a"));
  assert.equal(shelf.name, "a");
  assert.deepEqual(shelf.copies.map((f) => f.conv), ["old", "new"]);
  assert.deepEqual(shelf.openings.map((f) => [f.name, f.loads]), [["o2", 0], ["o1", 2]]);
});

test("a model the router has no disk for has no shelf", () => {
  assert.deepEqual(shelvesOf({ models: [{ name: "a" }] }, served("a")), []);
});

test("the shelves in the order of the models, each with its model's mark", () => {
  const caches = { models: ["qwen", "Bonsai", "nano"].map((name) => ({ name, disk: disk([]) })) };
  const models = [{ name: "Bonsai", mark: MARKS[6] }, { name: "nano", mark: null }, { name: "qwen", mark: MARKS[0] }];
  assert.deepEqual(shelvesOf(caches, /** @type {any} */ (models)).map((s) => [s.name, s.mark]),
    [["Bonsai", MARKS[6]], ["nano", null], ["qwen", MARKS[0]]]);
});
