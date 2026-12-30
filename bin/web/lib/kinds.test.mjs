// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { MOVES, NOT_PLAYED, STARTS, moveOf, startOf } from "./kinds.js";
import { feed } from "../testing/feed.mjs";

test("the feed sample has each start of the table, and each move the table plays or does not play", () => {
  const { turns } = feed();
  assert.deepEqual(new Set(turns.recent_requests.map((/** @type {any} */ r) => r.started)), new Set(STARTS));
  assert.deepEqual(new Set(turns.recent_files.map((/** @type {any} */ f) => f.did)),
    new Set([...Object.keys(MOVES), ...NOT_PLAYED]));
});

test("a move to the card names a start of the table", () => {
  for (const move of Object.values(MOVES)) if (move.start !== null) assert.ok(STARTS.includes(move.start));
});

test("a word the table does not hold is no move", () => {
  assert.equal(moveOf("handoff"), undefined);
  assert.equal(moveOf("constructor"), undefined);
});

test("a turn starts from the file put in its slot, else from its own cache, else from nothing", () => {
  assert.deepEqual([startOf({ did: "recall opening" }, 100), startOf(undefined, 100), startOf(undefined, 0)], ["opening", "slot", "cold"]);
});
