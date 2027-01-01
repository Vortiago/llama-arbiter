// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { partsOf } from "./run-parts.js";

const step = (/** @type {string} */ stage, /** @type {number} */ at, /** @type {any} */ why) =>
  (why === undefined ? { stage, at } : { stage, at, why });
/** @param {any} over */
const turn = (over) => ({ stage: "done", request: null, ...over });
const shown = (/** @type {any[]} */ parts) => parts.map((p) => [p.why ?? p.stage, p.from, p.to]);

test("each wait says why, as the log noted each change", () => {
  const steps = [step("queued", 10, null), step("queued", 11, "turn"), step("queued", 14, "prefill"),
    step("prefill", 20, null), step("generate", 30, null), step("done", 40, null)];
  assert.deepEqual(shown(partsOf(turn({ steps }), 90, [])),
    [["gap", 10, 11], ["turn", 11, 14], ["prefill", 14, 20], ["read", 20, 30], ["write", 30, 40]]);
});

test("a log of an older router that names no reason takes the one its request gave", () => {
  const steps = [step("queued", 10), step("prefill", 20), step("done", 30)];
  assert.deepEqual(shown(partsOf(turn({ steps, request: { waited_on: "card" } }), 90, [])),
    [["card", 10, 20], ["read", 20, 30]]);
});

test("the time from its coming to its first step is not recorded, but a wait for the card in it is", () => {
  const steps = [step("queued", 10, null), step("prefill", 10, null), step("done", 20, null)];
  const request = { arrived: 2, spans: [["card", 3, 8]] };
  assert.deepEqual(shown(partsOf(turn({ steps, request }), 90, [])),
    [["gap", 2, 3], ["card", 3, 8], ["gap", 8, 10], ["gap", 10, 10], ["read", 10, 20]]);
});

test("a swap in a wait for the card is a swap", () => {
  const steps = [step("queued", 10, "card"), step("prefill", 30, null), step("done", 40, null)];
  assert.deepEqual(shown(partsOf(turn({ steps }), 90, [{ from: 15, to: 25 }, { from: 32, to: 35 }])),
    [["card", 10, 15], ["swap", 15, 25], ["card", 25, 30], ["read", 30, 40]]);
});

test("a save and a recall before the read are parts of their own", () => {
  const steps = [step("queued", 10, null), step("prefill", 10, null), step("generate", 30, null), step("done", 40, null)];
  const request = { spans: [["save", 10, 14], ["recall", 14, 16]] };
  assert.deepEqual(shown(partsOf(turn({ steps, request }), 90, [])),
    [["gap", 10, 10], ["save", 10, 14], ["recall", 14, 16], ["read", 16, 30], ["write", 30, 40]]);
});

test("what the read and the write took past the engine's own times is not recorded", () => {
  const steps = [step("queued", 10, null), step("prefill", 10, null), step("generate", 30, null), step("done", 40, null)];
  const request = { spans: [["recall", 10, 12]], pre_ms: 15000, gen_ms: 8000 };
  assert.deepEqual(shown(partsOf(turn({ steps, request }), 90, [])),
    [["gap", 10, 10], ["recall", 10, 12], ["gap", 12, 15], ["read", 15, 30], ["write", 30, 38], ["gap", 38, 40]]);
});

test("a turn that runs goes on until now, and its engine times are not known yet", () => {
  const steps = [step("queued", 10, "prefill"), step("prefill", 12, null)];
  assert.deepEqual(shown(partsOf(turn({ stage: "prefill", steps }), 90, [])), [["prefill", 10, 12], ["read", 12, 90]]);
});
