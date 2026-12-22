// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "../../lib/format.js";
import { bodyOf, readReply } from "./question.js";

setLocale("en");
const router = { backend: "cpu", read: 12, reused: 76, took: 1.9 };
const reply = (/** @type {object} */ answer) => readReply(200, { answers: { it: { mass: 0.88, confidence: 0.7, ...answer } }, router });

test("a yes or no needs no list", () => {
  assert.deepEqual(bodyOf({ model: "a", state: "s", question: "Well?", kind: "noul", list: "ignored" }),
    { model: "a", state: "s", questions: { it: { type: "noul", instructions: "Well?" } } });
});

test("a choice names each answer and what it means", () => {
  const { questions } = bodyOf({ model: "a", state: "", question: "q", kind: "choice", list: "warm: it reused a cache\n\n cold = it read all\nlost" });
  assert.deepEqual(questions.it.criteria, { warm: "it reused a cache", cold: "it read all", lost: "lost" });
});

test("a score has levels, lowest first", () => {
  assert.deepEqual(bodyOf({ model: "a", state: "", question: "q", kind: "score", list: "fast\nslow" }).questions.it.criteria, ["fast", "slow"]);
});

test("the answer in a word, and the odds from the likeliest", () => {
  const said = reply({ type: "choice", choice: "cold", probabilities: { warm: 0.04, cold: 0.93, lost: 0.03 } });
  assert.deepEqual([said.word, said.weak], ["cold", false]);
  assert.deepEqual(said.odds, [["cold", 0.93], ["warm", 0.04], ["lost", 0.03]]);
  assert.equal(said.cost, "mass 0.88, 1.9 s, 12 read, 76 cached");
});

test("yes, no and a score between two levels", () => {
  assert.equal(reply({ type: "noul", noul: 0.7, probabilities: { yes: 0.7, no: 0.3 } }).word, "yes");
  assert.equal(reply({ type: "noul", noul: 0.2, probabilities: { yes: 0.2, no: 0.8 } }).word, "no");
  const score = reply({ type: "score", score: 1.6, probabilities: { fast: 0.1, normal: 0.2, slow: 0.7 } });
  assert.deepEqual([score.word, score.odds.map(([name]) => name)], ["1.60 of 2", ["fast", "normal", "slow"]]);
});

test("an answer the model did not want to give is weak", () => {
  assert.equal(reply({ type: "choice", choice: "a", mass: 0.04, probabilities: { a: 1 } }).weak, true);
});

test("a refusal, and a 200 from something that is not the router", () => {
  assert.throws(() => readReply(502, { error: { message: "no backend is up" } }), /no backend is up/);
  assert.throws(() => readReply(401, "not json"), /HTTP 401/);
  for (const foreign of [null, [], "ok", {}, { answers: {} }, { answers: { it: {} } }]) {
    assert.throws(() => readReply(200, foreign), /no answer/);
  }
});
