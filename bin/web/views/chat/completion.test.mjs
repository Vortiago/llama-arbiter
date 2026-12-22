// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { complete, readEvents } from "./completion.js";

/** A stream that hands the text over in pieces of `size` bytes. */
const streamOf = (/** @type {string} */ text, size = 7) => {
  const bytes = new TextEncoder().encode(text);
  return new ReadableStream({ start(c) {
    for (let i = 0; i < bytes.length; i += size) c.enqueue(bytes.slice(i, i + size));
    c.close();
  } });
};
const event = (/** @type {unknown} */ data) => `data: ${typeof data === "string" ? data : JSON.stringify(data)}\n\n`;
const delta = (/** @type {object} */ d) => event({ choices: [{ delta: d }] });
const answer = (/** @type {string} */ text, status = 200) => async () => new Response(streamOf(text), { status });
const ask = (/** @type {any} */ fetch_, heard = /** @type {string[]} */ ([])) => complete({ model: "a", messages: [], signal: new AbortController().signal,
  onThinking: () => heard.push("thinking"), onText: (t) => heard.push(t), fetch: fetch_ });

test("events cut anywhere come out whole, and comments are no events", async () => {
  const text = `: ping\n\n${event({ a: "blåbær" })}: ping\n\n${event("[DONE]")}`;
  for (const size of [1, 3, 1000]) {
    const got = [];
    for await (const data of readEvents(streamOf(text, size))) got.push(data);
    assert.deepEqual(got, ['{"a":"blåbær"}', "[DONE]"]);
  }
});

test("thinking first, then the text as it grows, then the numbers", async () => {
  const heard = /** @type {string[]} */ ([]);
  const said = await ask(answer(delta({ role: "assistant", content: null }) + delta({ reasoning_content: "hm" }) + delta({ content: "Hel" }) + delta({ content: "lo" })
    + event({ choices: [{ delta: {}, finish_reason: "stop" }], timings: { predicted_n: 21, predicted_per_second: 27.04 } }) + event("[DONE]")), heard);
  assert.deepEqual(heard, ["thinking", "Hel", "Hello"]);
  assert.deepEqual(said, { text: "Hello", rate: 27.04, written: 21 });
});

test("usage alone still gives the count", async () => {
  const said = await ask(answer(delta({ content: "x" }) + event({ choices: [], usage: { completion_tokens: 3 } })));
  assert.deepEqual(said, { text: "x", rate: null, written: 3 });
});

test("a refusal says why, before the stream and in it", async () => {
  await assert.rejects(ask(answer(JSON.stringify({ error: { message: "no backend is up" } }), 503)), /no backend is up/);
  await assert.rejects(ask(answer("<html>", 502)), /HTTP 502/);
  await assert.rejects(ask(answer(delta({ content: "x" }) + event({ error: { message: "the swap failed" } }))), /the swap failed/);
});
