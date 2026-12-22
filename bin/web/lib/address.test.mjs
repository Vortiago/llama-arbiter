// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { GLYPHS, addressOf, addressPath } from "./address.js";

const NAMES = ["qwen3.8-flash-next-mtp", "qwen4-35b-a3b-mtp", "bonsai-2.5-27b-mtp", "mistral5-nano-mtp"];

test("an address is seven different glyphs of the ring", () => {
  for (const name of NAMES) {
    const a = addressOf(name);
    assert.equal(a.length, 7);
    assert.equal(new Set(a).size, 7);
    assert.ok(a.every((g) => g >= 0 && g < GLYPHS.length));
  }
});

test("a name keeps its address", () => {
  assert.deepEqual(addressOf(NAMES[0]), addressOf(NAMES[0]));
});

test("names that start alike do not get addresses that start alike", () => {
  const [a, b] = [addressOf("qwen3.8-flash-next-mtp"), addressOf("qwen4-35b-a3b-mtp")];
  assert.ok(a.filter((g, i) => g === b[i]).length <= 2, `${a} and ${b}`);
});

test("a path has one stroke for each glyph asked for", () => {
  const strokes = (/** @type {string} */ d) => d.split("M").length - 1;
  assert.equal(strokes(addressPath(NAMES[0])), 7);
  assert.equal(strokes(addressPath(NAMES[0], 0, 3)), 3);
  assert.equal(addressPath(NAMES[0], 0, 3) + addressPath(NAMES[0], 3), addressPath(NAMES[0]));
});
