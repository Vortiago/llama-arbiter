// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { createJourney, goalOf, marksOf } from "./journey.js";

const goal = (over = {}) => ({ key: "a", joined: false, old: 10, fresh: 4, load: 1, pass: 1, read: 0, written: 0, saved: 0, ...over });
/** @param {any} j @param {any} g @param {number} seconds */
const run = (j, g, seconds) => { for (let t = 0; t < seconds; t += 0.03) j.step(0.03, g, 400); };

test("one mark is as few tokens as fit the block, for the whole prompt at one scale", () => {
  assert.deepEqual(marksOf(190669, 10976, 330), { each: 1000, old: 191, fresh: 11 });
  assert.deepEqual(marksOf(0, 29, 330), { each: 1, old: 0, fresh: 29 });
  assert.deepEqual(marksOf(202368, 28, 330), { each: 1000, old: 202, fresh: 1 });
  assert.deepEqual(marksOf(500, 0, 330), { each: 2, old: 250, fresh: 0 });
});

test("a turn that was running when the page opened is where it is, with nothing in the air", () => {
  const j = createJourney();
  j.step(0.03, goal({ joined: true, read: 4, written: 5184 }), 400);
  assert.deepEqual([j.air.length, j.sent.pass, j.sent.read, j.sent.write], [0, 10, 4, 5184]);
});

test("every token of a reply becomes one mark that lands", () => {
  const j = createJourney();
  for (let n = 0; n <= 60; n++) { run(j, goal({ read: 4, written: n }), 0.04); }
  assert.ok(j.air.some((a) => a.kind === "write"));
  run(j, goal({ read: 4, written: 60 }), 1.2);
  assert.deepEqual([j.sent.write, j.air.length], [60, 0]);
});

test("a reply far ahead of the page is not flown mark by mark", () => {
  const j = createJourney();
  j.step(0.03, goal({ written: 0 }), 400);
  j.step(0.03, goal({ written: 4000 }), 400);
  assert.equal(j.sent.write, 4000);
  assert.ok(j.air.filter((a) => a.kind === "write").length < 20);
});

test("the next turn starts with an empty reply", () => {
  const j = createJourney();
  run(j, goal({ read: 4, written: 30 }), 2);
  j.step(0.03, goal({ key: "b" }), 400);
  assert.equal(j.sent.write, 0);
});

test("a save takes the marks that are on the screen", () => {
  const j = createJourney();
  j.step(0.03, goal({ joined: true, read: 4, written: 1000 }), 400);
  run(j, goal({ read: 4, written: 1000, saved: 1 }), 0.1);
  assert.equal(j.sent.save, 400);
});

const shown = (over = {}) => /** @type {any} */ ({ key: "a", phase: "read", started: "recalled", since: 0, cached: 1000, read: 40, toRead: 100, written: 0, rate: 20, saved: null, ...over });
const scene = (/** @type {any} */ s, /** @type {any} */ move = null) => ({ shown: s, move, joined: false });
const marks = { each: 10, old: 100, fresh: 10 };

test("while the file loads nothing is read: it fills the prompt first, then goes into the gate", () => {
  const at = (/** @type {number} */ k) => goalOf(scene(shown(), { did: "recalled", k }), marks, 5, 0);
  assert.deepEqual([at(0.25).load, at(0.25).pass, at(0.25).read], [0.5, 0, 0]);
  assert.deepEqual([at(0.6).load, at(0.6).pass], [1, 0]);
  assert.deepEqual([at(1).load, at(1).pass], [1, 1]);
});

test("between two reports the marks go on at the reported rate, and never past the end", () => {
  assert.equal(goalOf(scene(shown()), marks, 5, 0).read, 4);
  assert.equal(goalOf(scene(shown()), marks, 5, 1).read, 6);
  assert.equal(goalOf(scene(shown({ read: 99 })), marks, 5, 1.4).read, 10);
  assert.equal(goalOf(scene(shown({ phase: "write", written: 50, rate: 30 })), marks, 5, 1).written, 80);
  assert.equal(goalOf(scene(shown({ phase: "write", written: 50, rate: 30 })), marks, 5, 60).written, 95);
  assert.equal(goalOf(scene(shown({ phase: "done", written: 50 })), marks, 5, 1).written, 50);
});

test("a cache in the slot goes straight into the gate when the turn begins", () => {
  const warm = shown({ started: "warm slot", since: 100 });
  assert.deepEqual([goalOf(scene(warm), marks, 100.5, 0).load, goalOf(scene(warm), marks, 100.5, 0).pass], [1, 0.5]);
  assert.equal(goalOf(scene(warm), marks, 150, 0).pass, 1);
});

test("a reply that was saved is not on the screen", () => {
  assert.equal(goalOf(scene(shown({ phase: "done", saved: 9 })), marks, 5, 0).saved, 1);
  assert.equal(goalOf(scene(shown({ phase: "done" })), marks, 5, 0).saved, 0);
  assert.ok(goalOf(scene(shown({ phase: "done", saved: 9 }), { did: "parked", k: 0.33 }), marks, 5, 0).saved < 1);
});
