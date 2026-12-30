// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { MOVES, STARTS, moveOf, startOf } from "./kinds.js";
import { feed } from "../testing/feed.mjs";

test("the feed sample names its start and its move by a row of the table", () => {
  const { turns } = feed();
  assert.ok(Object.hasOwn(STARTS, turns.recent_requests[0].started));
  assert.ok(moveOf(turns.recent_files[0].did));
});

test("a move to the card names a start of the table, and a park names none", () => {
  for (const move of Object.values(MOVES)) {
    assert.equal(move.toCard, move.start !== null);
    if (move.start !== null) assert.ok(Object.hasOwn(STARTS, move.start));
  }
});

test("a word the table does not hold is no move", () => {
  assert.equal(moveOf("handoff"), undefined);
  assert.equal(moveOf("constructor"), undefined);
});

test("a turn starts from the file put in its slot, else from its own cache, else from nothing", () => {
  assert.deepEqual([startOf({ did: "recall opening" }, 100), startOf(undefined, 100), startOf(undefined, 0)], ["opening", "slot", "cold"]);
  assert.deepEqual([STARTS[startOf(undefined, 100)].inSlot, STARTS[startOf(undefined, 0)].readsAll], [true, true]);
});
