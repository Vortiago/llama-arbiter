// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { getStats } from "./stats.js";

test("a model that the router has no name for is called model", async () => {
  const models = [{ name: null }, { name: "a" }];
  globalThis.fetch = /** @type {any} */ (async () => ({ ok: true, json: async () => ({ models }) }));
  const stats = await getStats("week", new AbortController().signal);
  assert.deepEqual(stats.models.map((m) => m.name), ["model", "a"]);
});
