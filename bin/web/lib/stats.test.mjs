// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { getStats } from "./stats.js";

const answer = (/** @type {boolean} */ ok, /** @type {any} */ body) => {
  globalThis.fetch = /** @type {any} */ (async () => ({ ok, status: 404, json: async () => body }));
};

test("the router's stats come as the router sent them", async () => {
  answer(true, { models: [{ name: "model" }] });
  assert.deepEqual((await getStats("week", new AbortController().signal)).models, [{ name: "model" }]);
});

test("a refusal throws the router's message", async () => {
  answer(false, { error: { message: "the event log is off" } });
  await assert.rejects(getStats("week", new AbortController().signal), /the event log is off/);
});
