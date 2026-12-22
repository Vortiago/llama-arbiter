// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { faultOf } from "./control.js";

test("what went wrong, in the router's words when it has any", () => {
  assert.equal(faultOf(409, { error: { message: "the card is held" } }), "the card is held");
  assert.equal(faultOf(502, null), "HTTP 502");
});

test("a drain that gave up says what is left", () => {
  assert.equal(faultOf(409, { backend: "cpu", quiet: false, parked: 0, left: 2 }), "still busy");
  assert.equal(faultOf(409, { backend: "cpu", quiet: true, parked: 1, left: 2 }), "2 caches not saved");
});
