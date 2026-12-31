// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { slotGate } from "./gate.js";

const card = (over = {}) => /** @type {import("../../components/gate/gate.js").GateView} */ ({ mode: "idle", model: "a", colour: null,
  figure: "0", unit: "tok/s", arc: 0, turn: 0, rain: 0, lit: 7, locked: 7, spin: 0.8, swapping: false, ...over });
const shown = (over = {}) => /** @type {any} */ ({ phase: "read", read: 40, toRead: 100, written: 0, limit: 50, ...over });
const move = (k = 0.5) => /** @type {any} */ ({ did: "recall", name: "c1", k });
const scene = (over = {}) => ({ shown: null, move: null, ...over });
const modeOf = (/** @type {any} */ c, /** @type {any} */ s) => slotGate(card(c), scene(s), "b", 0).mode;

test("a slot that reads or writes says so", () => {
  assert.equal(modeOf({ mode: "write" }, { shown: shown() }), "read");
  assert.equal(modeOf({ mode: "read" }, { shown: shown({ phase: "write" }) }), "write");
  assert.equal(modeOf({ mode: "idle" }, { shown: shown({ phase: "write" }) }), "write");
});

test("a move is a move, whatever the slot does", () => {
  assert.equal(modeOf({ mode: "write" }, { shown: shown(), move: move() }), "move");
  assert.equal(modeOf({ mode: "hold" }, { shown: shown({ phase: "done" }), move: move() }), "move");
});

test("a slot with no work is idle while other slots read or write", () => {
  assert.equal(modeOf({ mode: "write" }, {}), "idle");
  assert.equal(modeOf({ mode: "read" }, { shown: shown({ phase: "done" }) }), "idle");
});

test("a slot with no work takes the card's other modes", () => {
  for (const mode of ["swap", "hold", "drain", "down", "idle"]) assert.equal(modeOf({ mode }, {}), mode);
  assert.equal(modeOf({ mode: "hold" }, { shown: shown({ phase: "done" }) }), "hold");
});

test("the arc is how far the step is, else the card's", () => {
  const arcOf = (/** @type {any} */ s) => slotGate(card({ arc: 0.9 }), scene(s), "b", 0).arc;
  assert.equal(arcOf({ shown: shown(), move: move(0.3) }), 0.3);
  assert.equal(arcOf({ shown: shown() }), 0.4);
  assert.equal(arcOf({ shown: shown({ toRead: 0 }) }), 1);
  assert.equal(arcOf({ shown: shown({ phase: "write", written: 10 }) }), 0.2);
  assert.equal(arcOf({ shown: shown({ phase: "write", limit: null }) }), 0);
  assert.equal(arcOf({ shown: shown({ phase: "done" }) }), 0.9);
  assert.equal(arcOf({}), 0.9);
});

test("the slot's gate shows the slot's model, turns three glyphs a step and has no rain", () => {
  const g = slotGate(card({ mode: "write", rain: 27, lit: 3, locked: 4, spin: 2, swapping: true }), scene({ shown: shown() }), "b", 2);
  assert.deepEqual([g.model, g.turn, g.rain, g.lit, g.locked, g.spin, g.swapping], ["b", 55.4, 0, 3, 4, 2, true]);
  assert.equal(slotGate(card(), scene(), "b", -1).turn, 0);
});
