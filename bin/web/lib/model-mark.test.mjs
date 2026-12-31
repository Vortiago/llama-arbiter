// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { MARKS, hashOf, markOf, marksOf } from "./model-mark.js";

const served = (/** @type {string[]} */ ...names) => names.map((name) => ({ name, colour: null }));

test("eight colours, each with its own shape, none of them grey", () => {
  assert.deepEqual(MARKS, [
    { name: "blue", colour: "var(--model-1)", shape: "circle" }, { name: "orange", colour: "var(--model-2)", shape: "square" },
    { name: "aqua", colour: "var(--model-3)", shape: "triangle" }, { name: "yellow", colour: "var(--model-4)", shape: "diamond" },
    { name: "magenta", colour: "var(--model-5)", shape: "down" }, { name: "green", colour: "var(--model-6)", shape: "plus" },
    { name: "violet", colour: "var(--model-7)", shape: "pentagon" }, { name: "red", colour: "var(--model-8)", shape: "star" }]);
});

test("the router's table names the same colours, in the same order", () => {
  const settings = readFileSync(new URL("../../router/settings.py", import.meta.url), "utf8");
  const listed = /^COLOURS = \(([^)]*)\)/m.exec(settings)?.[1] ?? "";
  assert.deepEqual([...listed.matchAll(/"(\w+)"/g)].map((m) => m[1]), MARKS.map((m) => m.name));
});

test("a name's hash is 32-bit FNV-1a, the same on every load", () => {
  assert.equal(hashOf(""), 0x811c9dc5);
  assert.equal(hashOf("a"), 0xe40c292c);
});

test("a model's colour comes from its name, and stays when other models come or go", () => {
  assert.equal(marksOf(served("alpha")).get("alpha"), MARKS[hashOf("alpha") % MARKS.length]);
  const three = marksOf(served("kappa", "alpha", "gamma"));
  assert.deepEqual(["alpha", "gamma", "kappa"].map((n) => three.get(n)), [MARKS[3], MARKS[2], MARKS[0]]);
  assert.equal(marksOf(served("gamma", "alpha")).get("alpha"), MARKS[3]);
});

test("two names on one colour: the one that sorts first keeps it, the other takes the next free one", () => {
  assert.deepEqual(["beta", "eta", "zeta"].map((n) => hashOf(n) % MARKS.length), [7, 7, 7]);
  const marks = marksOf(served("zeta", "eta", "beta"));
  assert.deepEqual(["beta", "eta", "zeta"].map((n) => marks.get(n)), [MARKS[7], MARKS[0], MARKS[1]]);
});

test("a colour the table sets is taken first, and a name that hashes to it moves on", () => {
  const marks = marksOf([{ name: "beta", colour: null }, { name: "zeta", colour: "red" }, { name: "alpha", colour: "aqua" }]);
  assert.deepEqual(["alpha", "beta", "zeta"].map((n) => marks.get(n)), [MARKS[2], MARKS[0], MARKS[7]]);
});

test("no colour is used twice: past the eighth model, the last by name has none", () => {
  const marks = marksOf(served(..."abcdefghi"));
  assert.equal(marks.size, 8);
  assert.equal(new Set(marks.values()).size, 8);
  assert.equal(marks.has("i"), false);
});

test("a model the router does not serve has no mark", () => {
  assert.equal(markOf("other", served("alpha")), null);
  assert.equal(markOf("alpha", served("alpha")), MARKS[3]);
});
