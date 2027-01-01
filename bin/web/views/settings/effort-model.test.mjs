// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { feed } from "../../testing/feed.mjs";
import { effortTable } from "./effort-model.js";

const sample = feed();
const b = sample.now.models[1];

test("only the models that say their effort levels", () => {
  const table = effortTable(sample.now.models);
  assert.deepEqual(table?.models.map((m) => m.name), ["b"]);
  assert.equal(effortTable([sample.now.models[0]]), null);
});

test("the levels rise, and the default is marked", () => {
  assert.deepEqual(effortTable([b])?.levels, [[{ level: "low", isDefault: false }, { level: "high", isDefault: true },
    { level: "max", isDefault: false }]]);
});

test("one row for each level a client asks for, with what it ends as", () => {
  const rows = effortTable([b])?.rows.map((r) => [r.asked, ...r.cells]);
  assert.deepEqual(rows, [["none", "low"], ["minimal", "high"], ["low", "low"], ["medium", "high"], ["high", "high"],
    ["xhigh", "high"], ["max", "high"]]);
});

test("a refused level, and one that a model does not name", () => {
  const c = { ...b, name: "c", effort: { levels: ["low"], default: "low", ends: [["low", "low"], ["turbo", null]] } };
  const rows = effortTable([b, c])?.rows.map((r) => [r.asked, ...r.cells]);
  assert.deepEqual(rows?.find((r) => r[0] === "turbo"), ["turbo", "–", "refused"]);
  assert.deepEqual(rows?.find((r) => r[0] === "max"), ["max", "high", "–"]);
});
