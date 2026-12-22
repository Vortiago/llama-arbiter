// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { addressOf } from "../../lib/address.js";
import { chevrons, dial, ringAngle } from "./geometry.js";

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
  const lit = (/** @type {number} */ share) => dial({ sofar: 1, usual: 70, share }).lit;
  assert.deepEqual([0, 0.14, 0.15, 0.5, 0.99, 1].map(lit), [0, 0, 1, 3, 6, 6]);
  assert.equal(dial(null).lit, 7);
});

test("the ring is on its way to the next glyph while a swap runs", () => {
  assert.equal(dial({ sofar: 1, usual: 70, share: 0.5 }).turned, 4);
  assert.equal(dial(null).turned, 7);
});
