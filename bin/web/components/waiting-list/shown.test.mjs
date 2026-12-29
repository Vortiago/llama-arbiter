// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { shownOf } from "./shown.js";

const list = (n) => Array.from({ length: n }, (_, i) => ({ key: `k${i}`, count: 1 }));

test("with no limit, every row shows", () => {
  assert.deepEqual(shownOf(list(30), null), { rows: list(30), more: 0, total: 30 });
});

test("at or under the limit, every row shows", () => {
  assert.deepEqual(shownOf(list(4), 4), { rows: list(4), more: 0, total: 4 });
});

test("over the limit, the first rows show and the rest fold into one count", () => {
  assert.deepEqual(shownOf(list(30), 4), { rows: list(4), more: 26, total: 30 });
});

test("a model row counts each turn it holds", () => {
  const rows = [...list(5), { key: "m", count: 6 }];
  assert.deepEqual(shownOf(rows, 4), { rows: list(4), more: 7, total: 11 });
});
