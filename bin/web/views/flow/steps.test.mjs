// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { stepsOf, wordOf } from "./steps.js";

const shown = (over = {}) => /** @type {any} */ ({ phase: "read", waited: 2, started: "recall", cached: 1000, read: 40, toRead: 100, written: 0, limit: 50, rate: 126, saved: null, ...over });
const move = (/** @type {string} */ did, k = 0.5) => /** @type {any} */ ({ did, k });
const states = (/** @type {any} */ s) => stepsOf(s).map((x) => x.state).join(" ");
const card = (/** @type {string} */ mode, /** @type {string} */ word) => ({ mode, word });

test("one step is on, those before it are done", () => {
  assert.equal(states({ shown: shown(), move: null, swap: null, waiting: [] }), "done done now next next");
  assert.equal(states({ shown: shown({ phase: "write", read: 100 }), move: null, swap: null, waiting: [] }), "done done done now next");
  assert.equal(states({ shown: shown(), move: move("recall"), swap: null, waiting: [] }), "done now next next next");
  assert.equal(states({ shown: shown({ phase: "done" }), move: move("park"), swap: null, waiting: [] }), "done done done done now");
});

test("the steps are named in the glossary words", () => {
  assert.deepEqual(stepsOf({ shown: shown(), move: null, swap: null, waiting: [] }).map((s) => s.name), ["Wait", "Cache", "Read", "Write", "Park"]);
});

test("a finished turn has no copy until the router saved one", () => {
  assert.equal(states({ shown: shown({ phase: "done" }), move: null, swap: null, waiting: [] }), "done done done done next");
  assert.equal(states({ shown: shown({ phase: "done", saved: 2 ** 30 }), move: null, swap: null, waiting: [] }), "done done done done done");
});

test("each step has its number, and a step to come has a dash", () => {
  const [wait, cache, read, write, save] = stepsOf({ shown: shown(), move: null, swap: null, waiting: [] });
  assert.deepEqual([wait.value, cache.value, cache.note, read.value, read.note, read.share], ["2 s", "1,000", "recall", "40", "126 tok/s", 0.4]);
  assert.deepEqual([write.value, write.note, save.value], ["–", "", "–"]);
});

test("a write with no limit fills its step", () => {
  const [, , , write] = stepsOf({ shown: shown({ phase: "write", read: 100, written: 5, limit: null }), move: null, swap: null, waiting: [] });
  assert.deepEqual([write.state, write.share], ["now", 1]);
});

test("a rate is of the work the turn does now, and a finished turn keeps its write rate", () => {
  const notes = (/** @type {any} */ over) => stepsOf({ shown: shown(over), move: null, swap: null, waiting: [] }).slice(2, 4).map((s) => s.note);
  assert.deepEqual(notes({ phase: "write", rate: 27, written: 5 }), ["", "27.0 tok/s"]);
  assert.deepEqual(notes({ phase: "done", rate: 27, written: 5 }), ["", "27.0 tok/s"]);
});

test("in a swap the turn waits, however long the oldest one has", () => {
  const steps = stepsOf({ shown: null, move: null, swap: { to: "b", sofar: 57, usual: 99, share: 0.57 }, waiting: [{ waited: 78, why: "loading" }, { waited: 5, why: "loading" }] });
  assert.deepEqual([steps[0].state, steps[0].value, steps[0].note, steps[1].value], ["now", "1 min 18 s", "loading", "–"]);
  assert.equal(stepsOf({ shown: null, move: null, swap: null, waiting: [] }).map((s) => s.state).join(" "), "next next next next next");
});

test("a gate says what its own turn does, not what another one does", () => {
  assert.equal(wordOf(card("write", "Writing"), shown(), null), "Reading");
  assert.equal(wordOf(card("write", "Writing"), shown({ phase: "done" }), null), "Idle");
  assert.equal(wordOf(card("hold", "Held"), shown({ phase: "done" }), null), "Held");
  assert.equal(wordOf(card("swap", "Swapping"), null, null), "Swapping");
});

test("the word is the move while one plays", () => {
  assert.equal(wordOf(card("read", "Reading"), shown(), move("recall")), "Recalling");
  assert.equal(wordOf(card("read", "Reading"), shown(), move("recall opening")), "Recalling");
  assert.equal(wordOf(card("read", "Reading"), shown({ phase: "done" }), move("park")), "Parking");
});
