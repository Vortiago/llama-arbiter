// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { disksOf, startsOf } from "./caches-model.js";

test("a disk is listed once, with the paths of the first model on it", () => {
  const mounts = { a: [{ path: "/s", total: 100, free: 40 }, { path: "/n", total: 10, free: 1 }], b: [{ path: "/s/b", total: 100, free: 40 }, { path: "/n/b", total: 10, free: 1 }] };
  assert.deepEqual(disksOf(mounts), [{ path: "/s", free: 40, used: 60 }, { path: "/n", free: 1, used: 90 }]);
});

test("how the turns of all models started, the most common first", () => {
  const model = (/** @type {Record<string, number> | undefined} */ starts) => ({ totals: { starts } });
  const stats = (/** @type {any[]} */ ...models) => /** @type {any} */ ({ models });
  assert.deepEqual(startsOf(stats(model({ cold: 1, recalled: 3 }), model({ cold: 1, recalled: 3 }))), [["recalled", 6], ["cold", 2]]);
  assert.deepEqual(startsOf(stats(model({ "saved prompt": 2 }))), [["opening", 2]]);
  assert.deepEqual(startsOf(stats(model(undefined))), []);
});
