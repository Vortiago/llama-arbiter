// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { addressOf } from "../../lib/address.js";
import { chevrons, dial, nextGlint, ringAngle, sparkOf } from "./geometry.js";

const drawn = (/** @type {string} */ d) => d.split("Z").length - 1;

test("nine chevrons, and the lit ones are not drawn unlit too", () => {
  for (const lit of [0, 3, 7]) {
    assert.equal(drawn(chevrons(0, lit)), lit);
    assert.equal(drawn(chevrons(lit)), 9 - lit);
  }
});

test("the ring stands with the locked glyph on top", () => {
  const glyphs = addressOf("some-model");
  for (let k = 1; k <= 7; k++) {
    const at = ringAngle(glyphs, k) + (glyphs[k - 1] * 360) / 39;
    assert.ok(Math.abs(at - Math.round(at / 360) * 360) < 1e-6, `glyph ${k} is at ${at}`);
  }
});

test("the ring turns the other way for each glyph, under one turn", () => {
  const glyphs = addressOf("some-model");
  for (let k = 1; k <= 7; k++) {
    const step = ringAngle(glyphs, k) - ringAngle(glyphs, k - 1);
    assert.ok(k % 2 ? step >= 0 : step <= 0, `step ${k} is ${step}`);
    assert.ok(Math.abs(step) <= 360);
  }
});

test("a swap locks a chevron each seventh of its usual time, the last one when it is done", () => {
  const lit = (/** @type {number} */ share) => dial(share).lit;
  assert.deepEqual([0, 0.14, 0.15, 0.5, 0.99, 1].map(lit), [0, 0, 1, 3, 6, 6]);
  assert.equal(dial(null).lit, 7);
});

test("the ring is on its way to the next glyph while a swap runs", () => {
  assert.equal(dial(0.5).locked, 4);
  assert.equal(dial(null).locked, 7);
});

test("a sparkle on the chevrons that just locked, and on every lit one when a swap ends", () => {
  assert.deepEqual(sparkOf({ lit: 2, swapping: true }, { lit: 3, swapping: true, down: false }), [2, 3]);
  assert.deepEqual(sparkOf({ lit: 6, swapping: true }, { lit: 7, swapping: false, down: false }), [0, 7]);
  assert.equal(sparkOf({ lit: 7, swapping: false }, { lit: 7, swapping: false, down: false }), null);
  assert.equal(sparkOf({ lit: 3, swapping: true }, { lit: 0, swapping: false, down: true }), null);
});

test("the glint takes the lit chevrons in turn, and none glints with none lit", () => {
  assert.deepEqual([-1, 0, 5, 6].map((last) => nextGlint(last, 7)), [0, 1, 6, 0]);
  assert.equal(nextGlint(6, 3), 0);
  assert.equal(nextGlint(2, 0), null);
});
