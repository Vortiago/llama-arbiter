// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { MOVES, NOT_PLAYED, OLD_MOVES, STARTS, moveOf, toCard } from "./kinds.js";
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
  assert.equal(moveOf("constructor"), undefined);
});

test("a move an older router sent is not played", () => {
  for (const did of OLD_MOVES) {
    assert.equal(moveOf(did), undefined);
    assert.equal(toCard(did), false);
  }
});
