// @ts-check
// withTransition must not leak "InvalidStateError: Transition was aborted
// because of invalid state. Document hidden" to the error bar: browsers skip
// or abort a view transition while the tab is hidden, and reject its `ready`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { withTransition } from "./render.js";

const aborted = () => new DOMException("Transition was aborted because of invalid state. Document hidden", "InvalidStateError");

/** A document whose startViewTransition runs the update, then aborts the way a
 * browser does when the tab is hidden. */
function fakeDocument() {
  const doc = {
    started: 0,
    /** @param {() => void} cb */
    startViewTransition(cb) {
      doc.started++;
      cb();
      const ready = Promise.reject(aborted());
      return { ready, updateCallbackDone: Promise.resolve(), finished: Promise.resolve() };
    },
  };
  return doc;
}

/** Run fn and collect the unhandled rejections it leaves after a few ticks. */
async function unhandledFrom(fn) {
  const seen = [];
  const on = (/** @type {unknown} */ r) => seen.push(r);
  process.on("unhandledRejection", on);
  try {
    await fn();
    await new Promise((r) => setTimeout(r, 20));
  } finally {
    process.off("unhandledRejection", on);
  }
  return seen;
}

test("a transition aborted after it starts leaves no unhandled rejection", async () => {
  const doc = fakeDocument();
  /** @type {any} */ (globalThis).document = doc;
  let ran = 0;
  const seen = await unhandledFrom(() => withTransition(() => ran++).finished);
  assert.equal(ran, 1);
  assert.equal(doc.started, 1);
  assert.deepEqual(seen, []);
});
