// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { cardOf } from "./card.js";
import { feed } from "../testing/feed.mjs";

const sample = feed().now;
const backend = (over = {}) => ({ ...sample.backends[0], ...over });
const card = (over = {}) => ({ ...sample.card, models: ["a", "b", "c"], usual_swap: { b: 100 },
  waiting: { a: 0, b: 0, c: 0 }, oldest_wait: { a: 0, b: 0, c: 0 }, ...over });
const now = (over = {}) => /** @type {import("./status.js").Now} */ ({ ...sample,
  backends: [backend(), backend({ name: "gpu_b", model: "b", up: false }), backend({ name: "gpu_c", model: "c", up: false })],
  models: [...sample.models, { name: "c", default: false, backends: ["gpu_c"], up: false }],
  card: card(), ...over });
const places = (/** @type {any} */ over, at = 0) =>
  cardOf(now({ card: card(over) }), at).models.map((m) => [m.name, m.place, m.word]);

test("the model on the card is on card, the others are off", () => {
  assert.deepEqual(places({}), [["a", "on", "On card"], ["b", "off", "Off"], ["c", "off", "Off"]]);
});

test("in a swap the model that comes is loading, and none is on the card", () => {
  assert.deepEqual(places({ swap_to: "b", swap_since: 10 }), [["a", "off", "Off"], ["b", "loading", "Loading"], ["c", "off", "Off"]]);
});

test("the model on the card under a card hold is held", () => {
  assert.deepEqual(places({ held: "a", hold_since: 0, hold_until: 1800 })[0], ["a", "held", "Held"]);
});

test("a swap to the held model is loading", () => {
  assert.deepEqual(places({ swap_to: "b", swap_since: 0, held: "b", hold_since: 0, hold_until: 1800 })[1], ["b", "loading", "Loading"]);
});

test("each place has its mode", () => {
  const modes = (/** @type {any} */ over) => cardOf(now({ card: card(over) }), 0).models.map((m) => m.mode);
  assert.deepEqual(modes({}), ["hold", "idle", "idle"]);
  assert.deepEqual(modes({ swap_to: "b", swap_since: 0 }), ["idle", "swap", "idle"]);
  assert.deepEqual(modes({ held: "a", hold_until: 10 }), ["hold", "idle", "idle"]);
});

test("a model off the card says what its engine does, and off only when nothing answers", () => {
  const away = (/** @type {string | null} */ state) => {
    const n = now();
    n.backends[1] = { ...n.backends[1], state };
    return cardOf(n, 0).models[1];
  };
  assert.deepEqual([away("released").word, away("released").mode], ["In RAM", "idle"]);
  assert.deepEqual([away("releasing").word, away("releasing").mode], ["Unloading", "swap"]);
  assert.deepEqual([away("taking").word, away("taking").mode], ["Loading", "swap"]);
  assert.deepEqual([away(null).word, away(null).mode], ["Off", "idle"]);
  assert.equal(away("released").place, "off");
});

test("the model that has or gets the card", () => {
  assert.equal(cardOf(now(), 0).model, "a");
  assert.equal(cardOf(now({ card: card({ swap_to: "b", swap_since: 0 }) }), 0).model, "b");
});

test("how far a swap is, against its usual time", () => {
  const swap = (/** @type {any} */ over, /** @type {number} */ at) => cardOf(now({ card: card({ swap_since: 1000, ...over }) }), at).swap;
  assert.deepEqual(swap({ swap_to: "b" }, 1057), { sofar: 57, usual: 100, share: 0.57 });
  assert.equal(swap({ swap_to: "b" }, 1300)?.share, 1);
  assert.deepEqual(swap({ swap_to: "c" }, 1057), { sofar: 57, usual: null, share: 0 });
  assert.equal(swap({}, 1057), null);
});

test("a clock a little behind the router's does not count below zero", () => {
  assert.equal(cardOf(now({ card: card({ swap_to: "b", swap_since: 1000 }) }), 998).swap?.sofar, 0);
});

test("a router with no usual swap times yet", () => {
  const reading = cardOf(now({ card: card({ swap_to: "b", swap_since: 1000, usual_swap: {} }) }), 1010);
  assert.deepEqual(reading.swap, { sofar: 10, usual: null, share: 0 });
  assert.deepEqual(reading.models.map((m) => m.usual), [null, null, null]);
});

test("the usual swap of each model", () => {
  assert.deepEqual(cardOf(now(), 0).models.map((m) => m.usual), [null, 100, null]);
});

test("a card hold: its time left, and the share of its length that is left", () => {
  const hold = (/** @type {any} */ over, /** @type {number} */ at) => cardOf(now({ card: card({ held: "a", ...over }) }), at).hold;
  assert.deepEqual(hold({ hold_since: 1000, hold_until: 1600 }, 1150), { model: "a", left: 450, share: 0.75 });
  assert.deepEqual(hold({ hold_since: 1000, hold_until: 1600 }, 1700), { model: "a", left: 0, share: 0 });
  assert.deepEqual(hold({ hold_since: 1000, hold_until: 1600 }, 900), { model: "a", left: 700, share: 1 });
  assert.equal(cardOf(now(), 0).hold, null);
});

test("a card hold with no start is a share of the default length", () => {
  const reading = cardOf(now({ card: card({ held: "a", hold_until: 1900, hold_seconds: 1800 }) }), 1000);
  assert.deepEqual(reading.hold, { model: "a", left: 900, share: 0.5 });
});

test("a card hold with no end has no time left, and all of its share", () => {
  assert.deepEqual(cardOf(now({ card: card({ held: "a" }) }), 1000).hold, { model: "a", left: null, share: 1 });
});

test("why each model waits", () => {
  const why = (/** @type {any} */ over) => cardOf(now({ card: card(over) }), 0).models.map((m) => m.why);
  assert.deepEqual(why({}), [null, "card busy", "card busy"]);
  assert.deepEqual(why({ swap_to: "b", swap_since: 0 }), ["card busy", "loading", "card busy"]);
  assert.deepEqual(why({ held: "a", hold_until: 10 }), [null, "card held", "card held"]);
  assert.deepEqual(why({ swap_to: "b", swap_since: 0, held: "b" }), ["card held", "loading", "card held"]);
});

test("how many wait for each model, and the oldest wait", () => {
  const reading = cardOf(now({ card: card({ waiting: { a: 0, b: 2 }, oldest_wait: { b: 78 } }) }), 0);
  assert.deepEqual(reading.models.map((m) => [m.waiting, m.waited]), [[0, 0], [2, 78], [0, 0]]);
});

test("the reading has only what it derives from the card", () => {
  assert.deepEqual(Object.keys(cardOf(now(), 0)).sort(), ["has", "hold", "model", "models", "swap"]);
});

test("a router with one model and no card: the model is on, and down while no backend answers", () => {
  const one = [{ name: "solo", default: true, backends: ["gpu_a"], up: true }];
  const solo = now({ models: one, card: undefined, backends: [backend({ model: "solo" })] });
  const reading = cardOf(solo, 0);
  assert.deepEqual([reading.has, reading.model, reading.swap, reading.hold], [false, "solo", null, null]);
  assert.deepEqual(reading.models.map((m) => [m.name, m.place, m.word, m.why]), [["solo", "on", "On", null]]);
  const down = cardOf(now({ models: one, card: undefined, backends: [backend({ model: "solo", up: false })] }), 0);
  assert.deepEqual(down.models.map((m) => [m.place, m.word, m.mode]), [["on", "Down", "down"]]);
});

test("each model on the card carries its backends and context", () => {
  assert.deepEqual(cardOf(now(), 0).models.map((m) => [m.name, m.backends.map((be) => be.name), m.ctx]),
    [["a", ["gpu_a"], 1000], ["b", ["gpu_b"], 1000], ["c", ["gpu_c"], 1000]]);
});

test("the model on the card is down while no backend answers; a held one stays held", () => {
  const away = (/** @type {any} */ over) => cardOf(now({ card: card(over),
    backends: [backend({ up: false }), backend({ name: "gpu_b", model: "b", up: false })] }), 0).models.map((m) => [m.place, m.word, m.mode]);
  assert.deepEqual(away({})[0], ["on", "Down", "down"]);
  assert.deepEqual(away({ held: "a", hold_until: 10 })[0], ["held", "Held", "hold"]);
  assert.deepEqual(away({})[1], ["off", "Off", "idle"]);
});

test("several models and no card: the reading's model is the first with a backend up", () => {
  const two = now({ card: undefined, models: sample.models,
    backends: [backend({ name: "gpu_a", model: "a", up: false }), backend({ name: "gpu_b", model: "b" })] });
  assert.equal(cardOf(two, 0).model, "b");
  const none = now({ card: undefined, models: sample.models,
    backends: [backend({ name: "gpu_a", model: "a", up: false }), backend({ name: "gpu_b", model: "b", up: false })] });
  assert.equal(cardOf(none, 0).model, "a");
});
