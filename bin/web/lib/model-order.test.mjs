// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { byName, inModelOrder } from "./model-order.js";

const names = (/** @type {string[]} */ list) => inModelOrder(list, (n) => n);

test("models by name, with case ignored", () => {
  assert.deepEqual(names(["qwen", "Bonsai", "nano", "Mistral"]), ["Bonsai", "Mistral", "nano", "qwen"]);
});

test("numbers in a name in their order", () => {
  assert.deepEqual(names(["qwen-10b", "qwen-9b", "qwen-2.5"]), ["qwen-2.5", "qwen-9b", "qwen-10b"]);
});

test("names that differ in case alone keep one order, whatever order they came in", () => {
  assert.deepEqual(names(["nano", "Nano"]), names(["Nano", "nano"]));
  assert.equal(byName("nano", "nano"), 0);
});

test("items by the name that nameOf reads, in a new list", () => {
  const items = [{ name: "b" }, { name: "a" }];
  assert.deepEqual(inModelOrder(items, (m) => m.name).map((m) => m.name), ["a", "b"]);
  assert.deepEqual(items.map((m) => m.name), ["b", "a"]);
});
