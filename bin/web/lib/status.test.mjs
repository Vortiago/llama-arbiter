// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { modelState, modelsOf, startName, stateOf, swapOf, turnsOf, waitingOf } from "./status.js";

const slot = (over = {}) => ({ id: 0, busy: false, phase: "idle", prompt: 0, done: 0, cached: 0,
  decoded: 0, whole: null, limit: null, pp_rate: null, tg_rate: null, ...over });
const backend = (over = {}) => ({ name: "gpu_a", url: "", model: "a", slots: 1, n_ctx: 1000, busy: 0,
  up: true, served: 0, active: 0, draining: false, down_reason: null, prefill: true, generate: true,
  node: 0, stats: { accept: 54.1 }, slots_detail: [slot()], ...over });
const card = (over = {}) => ({ models: ["a", "b"], loaded: "a", swap_to: null, held: null,
  swap_since: null, hold_until: null, running: 0, turn: 900, idle: 60, next: null, closes_in: null,
  waiting: { a: 0, b: 0 }, oldest_wait: { a: 0, b: 0 }, ...over });
const now = (over = {}) => ({ backends: [backend(), backend({ name: "gpu_b", model: "b", up: false })],
  models: [{ name: "a", default: true, backends: ["gpu_a"], up: true }, { name: "b", default: false, backends: ["gpu_b"], up: false }],
  card: card(), flow: { live: [], log: [] }, waiting_detail: [], ...over });
const writing = slot({ busy: true, phase: "generating", whole: 200, cached: 190, done: 10, decoded: 50, limit: 8192, tg_rate: 27, pp_rate: 300 });
const reading = slot({ busy: true, phase: "reading", whole: 200, cached: 100, done: 40, prompt: 60, pp_rate: 300, tg_rate: 27 });

test("idle: a model on the card and nothing to do", () => {
  const s = stateOf(now());
  assert.deepEqual([s.mode, s.word, s.model], ["idle", "Idle", "a"]);
});

test("writing: the rate is the slot's write rate", () => {
  const s = stateOf(now({ backends: [backend({ slots_detail: [writing] })] }));
  assert.deepEqual([s.mode, s.rate], ["write", 27]);
});

test("reading: the rate is the slot's read rate", () => {
  const s = stateOf(now({ backends: [backend({ slots_detail: [reading] })] }));
  assert.deepEqual([s.mode, s.rate], ["read", 300]);
});

test("writing comes before reading, and the rates of the writers add up", () => {
  const s = stateOf(now({ backends: [backend({ slots_detail: [reading, { ...writing, id: 1 }, { ...writing, id: 2, tg_rate: 10 }] })] }));
  assert.deepEqual([s.mode, s.rate], ["write", 37]);
});

test("a rate nobody knows yet is null, not zero", () => {
  const s = stateOf(now({ backends: [backend({ slots_detail: [{ ...writing, tg_rate: null }] })] }));
  assert.deepEqual([s.mode, s.rate], ["write", null]);
});

test("a swap comes before everything, and names the model that comes", () => {
  const s = stateOf(now({ card: card({ swap_to: "b", held: "b" }), backends: [backend({ slots_detail: [writing] })] }));
  assert.deepEqual([s.mode, s.model], ["swap", "b"]);
});

test("a reserved card with its backend away is reserved, not down", () => {
  const s = stateOf(now({ card: card({ held: "a" }), backends: [backend({ up: false, slots_detail: [reading] })] }));
  assert.equal(s.mode, "reserve");
});

test("down: the card's model does not answer, and the reason is given", () => {
  const s = stateOf(now({ backends: [backend({ up: false, down_reason: "wrong model" })] }));
  assert.deepEqual([s.mode, s.reason], ["down", "wrong model"]);
});

test("a model that is off the card is not down", () => {
  assert.equal(stateOf(now()).mode, "idle");
});

test("a backend that stopped answering keeps its last slots: they are not running", () => {
  assert.deepEqual(turnsOf(now({ backends: [backend({ up: false, slots_detail: [reading] })] })), []);
});

test("a running turn has its conversation, its prompt in parts and its limit", () => {
  const n = now({ backends: [backend({ slots_detail: [writing] })],
    flow: { live: [{ conv: "20bf/98a5", stage: "generate", backend: "gpu_a", slot: 0 }], log: [] } });
  const [t] = turnsOf(n);
  assert.deepEqual([t.conv, t.total, t.cached, t.read, t.left, t.written, t.limit, t.accept],
    ["20bf/98a5", 200, 190, 10, 0, 50, 8192, 54.1]);
});

test("a backend that does not report the prompt's size: the parts add up to it", () => {
  const [t] = turnsOf(now({ backends: [backend({ slots_detail: [{ ...reading, whole: null }] })] }));
  assert.equal(t.total, 200);
});

test("waiting: turns with no slot, then the models that wait for the card", () => {
  const rows = waitingOf(now({
    waiting_detail: [{ conv: "7bda/064c", since: 1, waited: 507, tokens: 204008, waiting_on: "prefill", backend: null }],
    card: card({ waiting: { a: 0, b: 2 }, oldest_wait: { a: 0, b: 78 } }) }));
  assert.deepEqual(rows.map((r) => [r.what, r.count, r.waited, r.tokens, r.why]),
    [["7bda/064c", 1, 507, 204008, "slot busy"], ["b", 2, 78, null, "card busy"]]);
});

test("waiting for the model that is being loaded says so", () => {
  const [row] = waitingOf(now({ card: card({ swap_to: "b", waiting: { a: 0, b: 1 }, oldest_wait: { a: 0, b: 5 } }) }));
  assert.equal(row.why, "loading");
});

test("how far a swap is, against its usual time", () => {
  const c = card({ swap_to: "b", swap_since: 1000 });
  assert.deepEqual(swapOf(c, 100, 1057), { sofar: 57, usual: 100, share: 0.57 });
  assert.equal(swapOf(c, 100, 1300)?.share, 1);
  assert.deepEqual(swapOf(c, null, 1057), { sofar: 57, usual: null, share: 0 });
  assert.equal(swapOf(card(), 100, 1057), null);
});

test("a clock a little behind the router's does not count below zero", () => {
  assert.equal(swapOf(card({ swap_to: "b", swap_since: 1000 }), 100, 998)?.sofar, 0);
});

test("one model with no models list and no card", () => {
  const n = now({ models: undefined, card: undefined, backends: [backend({ model: "solo" }), backend({ name: "cpu", model: "solo", up: false })] });
  assert.deepEqual(modelsOf(n).map((m) => [m.name, m.backends.length, m.on]), [["solo", 2, true]]);
  assert.equal(stateOf(n).mode, "idle");
});

test("which model is on the card", () => {
  assert.deepEqual(modelsOf(now()).map((m) => [m.name, m.on, m.coming, m.reserved]), [["a", true, false, false], ["b", false, false, false]]);
  const swap = modelsOf(now({ card: card({ swap_to: "b", held: "b" }) }));
  assert.deepEqual(swap.map((m) => [m.on, m.coming, m.reserved]), [[false, false, false], [false, true, true]]);
});

test("a turn that began from an opening says so, whatever the router calls it", () => {
  assert.deepEqual(["saved prompt", "recalled", "cold"].map(startName), ["opening", "recalled", "cold"]);
});

test("what a model does with the card, in a word", () => {
  const states = (/** @type {any} */ over, /** @type {any} */ backends = undefined) => {
    const at = now({ card: card(over), ...(backends && { backends }) });
    return modelsOf(at).map((m) => modelState(m, at));
  };
  assert.deepEqual(states({}), [{ word: "On card", mode: "reserve" }, { word: "Off", mode: "idle" }]);
  assert.deepEqual(states({ swap_to: "b" }), [{ word: "Off", mode: "idle" }, { word: "Loading", mode: "reserve" }]);
  assert.deepEqual(states({ held: "a" })[0], { word: "Reserved", mode: "reserve" });
  assert.deepEqual(states({}, [backend({ up: false })])[0], { word: "Down", mode: "down" });
  const alone = now({ card: null });
  assert.deepEqual(modelState(modelsOf(alone)[0], alone), { word: "On", mode: "reserve" });
});
