// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { keepThread, readThread } from "./thread.js";

/** @param {Partial<Storage>} storage */
const use = (storage) => Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
/** @type {any} */ const line = { role: "user", content: "hello" };

test("a chat is there again after a reload", () => {
  /** @type {Map<string, string>} */ const kept = new Map();
  use({ getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => { kept.set(key, value); } });
  assert.deepEqual(readThread(), []);
  keepThread([line]);
  assert.deepEqual(readThread(), [line]);
});

test("what is kept is no chat: the chat starts empty", () => {
  for (const text of ["{ not json", "null", "\"text\"", "{}"]) {
    use({ getItem: () => text });
    assert.deepEqual(readThread(), [], text);
  }
});

test("a browser that keeps nothing still shows the reply", (t) => {
  t.mock.method(console, "warn", () => {});
  use({ setItem: () => { throw new Error("full"); } });
  assert.doesNotThrow(() => keepThread([line]));
});
