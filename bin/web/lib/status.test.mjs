// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { ctxOf, modelsOf, nowOf, stateOf as stateWith, waitingOf as waitingWith, workOf } from "./status.js";
import { cardOf } from "./card.js";
import { MARKS } from "./model-mark.js";
import { feed } from "../testing/feed.mjs";

const sample = feed().now;
const slot = (over = {}) => ({ ...sample.backends[0].slots_detail[0], ...over });
const backend = (over = {}) => ({ ...sample.backends[0], slots_detail: [slot()], ...over });
const card = (over = {}) => ({ ...sample.card, ...over });
const now = (over = {}) => /** @type {any} */ ({ ...sample,
  backends: [backend(), backend({ name: "gpu_b", model: "b", up: false })], ...over });
const stateOf = (/** @type {any} */ n) => stateWith(n, cardOf(n, 0));
const waitingOf = (/** @type {any} */ n) => waitingWith(n, cardOf(n, 0));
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

test("a held card with its backend away is held, not down", () => {
  const s = stateOf(now({ card: card({ held: "a" }), backends: [backend({ up: false, slots_detail: [reading] })] }));
  assert.deepEqual([s.mode, s.word], ["hold", "Held"]);
});

test("down: the card's model does not answer, and the reason is given", () => {
  const s = stateOf(now({ backends: [backend({ up: false, down_reason: "wrong model" })] }));
  assert.deepEqual([s.mode, s.reason], ["down", "wrong model"]);
});

test("a model that is off the card is not down", () => {
  assert.equal(stateOf(now()).mode, "idle");
});

test("a backend that stopped answering keeps its last slots: they are not at work", () => {
  assert.deepEqual(workOf(now({ backends: [backend({ up: false, slots_detail: [reading] })] })), []);
});

test("a busy slot: its place, its turn, its prompt in parts and its limit", () => {
  const [w] = workOf(now({ backends: [backend({ slots_detail: [{ ...writing, turn: 7 }] })] }));
  assert.deepEqual([w.backend, w.slot, w.turn, w.total, w.cached, w.read, w.left, w.written, w.limit, w.accept],
    ["gpu_a", 0, 7, 200, 190, 10, 0, 50, 8192, 54.1]);
});

test("a backend that does not report the prompt's size: the parts add up to it", () => {
  const [w] = workOf(now({ backends: [backend({ slots_detail: [{ ...reading, whole: null }] })] }));
  assert.equal(w.total, 200);
});

test("waiting: turns with no slot, then the models that wait for the card", () => {
  const rows = waitingOf(now({
    waiting_detail: [{ conv: "7bda/064c", turn: 3, since: 1, waited: 507, tokens: 204008, waiting_on: "prefill" }],
    card: card({ waiting: { a: 0, b: 2 }, oldest_wait: { a: 0, b: 78 } }) }));
  assert.deepEqual(rows.map((r) => [r.what, r.count, r.waited, r.tokens, r.why]),
    [["7bda/064c", 1, 507, 204008, "slot busy"], ["b", 2, 78, null, "card busy"]]);
  assert.notEqual(rows[0].key, rows[1].key);
  assert.equal(rows[0].key, waitingOf(now({ waiting_detail: [{ conv: "other", turn: 3, since: 9, waited: 0, tokens: 1,
    waiting_on: "prefill" }] })).find((r) => r.what === "other")?.key, "a waiter is known by its turn");
});

test("a turn that waits while its backends are down says so", () => {
  const [row] = waitingOf(now({ waiting_detail: [{ conv: "c", turn: 4, since: 1, waited: 3, tokens: 9,
    waiting_on: "down" }] }));
  assert.equal(row.why, "backend down");
});

test("a turn back in the card's queue waits for the card", () => {
  const [row] = waitingOf(now({ waiting_detail: [{ conv: "c", turn: 4, since: 1, waited: 3, tokens: 9,
    waiting_on: "card" }] }));
  assert.equal(row.why, "card busy");
});

test("waiting for the model that is being loaded says so", () => {
  const [row] = waitingOf(now({ card: card({ swap_to: "b", waiting: { a: 0, b: 1 }, oldest_wait: { a: 0, b: 5 } }) }));
  assert.equal(row.why, "loading");
});

test("waiting while another model holds the card says so", () => {
  const [row] = waitingOf(now({ card: card({ held: "a", waiting: { a: 0, b: 1 }, oldest_wait: { a: 0, b: 5 } }) }));
  assert.equal(row.why, "card held");
});

test("one model the table does not name, and no card", () => {
  const n = now({ models: [{ name: "model", default: true, backends: ["gpu_a", "cpu"], up: true }], card: undefined,
    backends: [backend({ model: "model" }), backend({ name: "cpu", model: "model", up: false })] });
  assert.deepEqual(modelsOf(n).map((m) => [m.name, m.backends.length, "on" in m]), [["model", 2, false]]);
  assert.equal(stateOf(n).mode, "idle");
});

test("the models by name, whatever order the router gives them in", () => {
  const n = nowOf(now({ models: [...sample.models].reverse() }));
  assert.deepEqual(modelsOf(n).map((m) => m.name), ["a", "b"]);
  assert.deepEqual(cardOf(n, 0).models.map((m) => m.name), ["a", "b"]);
});

test("each model has the mark of the colour the router gives it, and none past the eighth", () => {
  const n = nowOf(now({ models: sample.models.map((m) => ({ ...m, colour: m.name === "a" ? "red" : null })) }));
  assert.deepEqual(modelsOf(n).map((m) => [m.name, m.mark]), [["a", MARKS[7]], ["b", null]]);
});

test("a model that waits carries its mark, and a turn that waits has none", () => {
  const rows = waitingOf(now({ waiting_detail: [{ conv: "c", turn: 4, since: 1, waited: 3, tokens: 9, waiting_on: "prefill" }],
    card: card({ waiting: { a: 0, b: 2 }, oldest_wait: { a: 0, b: 78 } }) }));
  assert.deepEqual(rows.map((r) => r.mark), [null, MARKS[5]]);
});

test("the models that wait for the card, by name", () => {
  const n = nowOf(now({ models: [...sample.models, { name: "B2", default: false, colour: null, backends: [], up: false }].reverse(),
    card: card({ models: ["b", "a", "B2"], waiting: { a: 1, b: 1, B2: 1 }, oldest_wait: { a: 9, b: 5, B2: 7 } }) }));
  assert.deepEqual(waitingOf(n).map((r) => r.what), ["a", "b", "B2"]);
});

test("a model off the card keeps the context its backends last ran with", () => {
  const be = (/** @type {any} */ over) => ({ name: "gpu_a", n_ctx: 0, ...over });
  assert.equal(ctxOf([be({})], { gpu_a: { n_ctx: 133120 } }), 133120);
  assert.equal(ctxOf([be({ n_ctx: 262144 })], { gpu_a: { n_ctx: 133120 } }), 262144);
  assert.equal(ctxOf([be({})], {}), null);
});

test("an engine that says its settings gives the context of its last take", () => {
  const be = (/** @type {any} */ over) => ({ name: "gpu_b", n_ctx: 0, ...over });
  assert.equal(ctxOf([be({})], { gpu_b: { engine: { context: 262144 } } }), 262144);
});

test("a waiting turn names the model it asked for, in the colour of its pool's model", () => {
  const [row] = waitingOf(now({ waiting_detail: [{ conv: "c", turn: 4, since: 1, waited: 3, tokens: 9,
    waiting_on: "card", asked: "current", model: "b" }] }));
  assert.deepEqual([row.chip?.label, row.chip?.ran, row.chip?.mark?.name], ["current", "b", "green"]);
});
