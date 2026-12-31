// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { shelvesOf } from "./shelves.js";
import { markAt } from "./model-mark.js";

const GIB = 2 ** 30;
const copy = (/** @type {string} */ conv, /** @type {number} */ used, bytes = GIB) => ({ name: `${conv}.park`, kind: "copy", conv, bytes, used, parked_at: used + 1 });
const opening = (/** @type {string} */ name, loads = 0, bytes = GIB) => ({ name, kind: "system prompt", bytes, loads });
const disk = (/** @type {any[]} */ files) => ({ files, copies: { count: 2, bytes: 3 * GIB, budget: 144 * GIB }, openings: { count: 1, bytes: GIB, budget: 16 * GIB } });

test("copies from the oldest use, openings from the largest", () => {
  const [shelf] = shelvesOf({ models: [{ name: "a", disk: disk([opening("o1", 2), opening("o2", 0, 3 * GIB), copy("new", 20), copy("old", 10)]) }] });
  assert.equal(shelf.name, "a");
  assert.deepEqual(shelf.copies.map((f) => f.conv), ["old", "new"]);
  assert.deepEqual(shelf.openings.map((f) => [f.name, f.loads]), [["o2", 0], ["o1", 2]]);
});

test("a model the router has no disk for has no shelf", () => {
  assert.deepEqual(shelvesOf({ models: [{ name: "a" }] }), []);
});

test("the shelves by model name", () => {
  const shelves = shelvesOf({ models: ["qwen", "Bonsai", "nano"].map((name) => ({ name, disk: disk([]) })) });
  assert.deepEqual(shelves.map((s) => s.name), ["Bonsai", "nano", "qwen"]);
});

test("each shelf carries the mark of its model's place in the router's list", () => {
  const shelves = shelvesOf({ models: ["qwen", "Bonsai"].map((name) => ({ name, disk: disk([]) })) });
  assert.deepEqual(shelves.map((s) => [s.name, s.mark]), [["Bonsai", markAt(1)], ["qwen", markAt(0)]]);
});
