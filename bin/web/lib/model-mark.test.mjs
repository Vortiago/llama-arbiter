// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { markAt, markOf } from "./model-mark.js";

test("four models, four colours and four shapes, none of them grey", () => {
  const served = ["qwen", "nano", "bonsai", "mistral"];
  assert.deepEqual(served.map((name) => markOf(name, served)), [
    { colour: "var(--model-1)", shape: "circle" }, { colour: "var(--model-2)", shape: "square" },
    { colour: "var(--model-3)", shape: "triangle" }, { colour: "var(--model-4)", shape: "diamond" }]);
});

test("a model's mark is its place in the router's list, whatever list is on screen", () => {
  const served = ["qwen", "nano", "bonsai"];
  assert.deepEqual(markOf("bonsai", served), markAt(2));
  assert.deepEqual(markOf("bonsai", served.filter((n) => n !== "nano")), markAt(1), "a list without one is another list");
});

test("no mark is used twice: a fifth model and an unknown one have none", () => {
  assert.equal(markAt(4), null);
  assert.equal(markOf("other", ["qwen"]), null);
});
