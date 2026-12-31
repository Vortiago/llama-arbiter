// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { markAt, markOf } from "./model-mark.js";

test("eight colours, each with its own shape, none of them grey", () => {
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 7].map(markAt), [
    { name: "blue", colour: "var(--model-1)", shape: "circle" }, { name: "orange", colour: "var(--model-2)", shape: "square" },
    { name: "aqua", colour: "var(--model-3)", shape: "triangle" }, { name: "yellow", colour: "var(--model-4)", shape: "diamond" },
    { name: "magenta", colour: "var(--model-5)", shape: "down" }, { name: "green", colour: "var(--model-6)", shape: "plus" },
    { name: "violet", colour: "var(--model-7)", shape: "pentagon" }, { name: "red", colour: "var(--model-8)", shape: "star" }]);
});

test("a model's mark is its place in the router's list, whatever list is on screen", () => {
  const served = ["qwen", "nano", "bonsai"];
  assert.deepEqual(markOf("bonsai", served), markAt(2));
  assert.deepEqual(markOf("bonsai", served.filter((n) => n !== "nano")), markAt(1), "a list without one is another list");
});

test("no mark is used twice: a ninth model and an unknown one have none", () => {
  assert.equal(markAt(8), null);
  assert.equal(markOf("other", ["qwen"]), null);
});
