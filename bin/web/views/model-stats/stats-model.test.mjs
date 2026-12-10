// @ts-check
// The models view's arithmetic: scales, stacks, runs of a line, card shares,
// labels. The drawing in index.js only places what these return.
import { test } from "node:test";
import assert from "node:assert/strict";
import { niceMax, compact, stack, runs, cardShares, swapMarks, ticks, rangeSeconds } from "./stats-model.js";

const STEP = 60;
/** A summary as /router/stats answers it, cut to what these functions read. */
function summary(over = {}) {
  const t = [0, 60, 120, 180].map((x) => 6000 + x);
  return {
    range: "hour", ranges: ["hour", "day", "week", "month"], step: STEP, start: 6000, end: 6240, now: 6210,
    models: [
      { name: "qwen4", id: "qwen4-35b-a3b-mtp", last_used: 6200,
        buckets: { t, requests: [1, 0, 2, 3], tokens_out: [10, 0, 0, 5], card_s: [60, 60, 0, 0],
                   gen_tps: [[40, 50, 60], null, null, [45, 52, 61]], pre_tps: [null, null, null, null],
                   tokens_read: [0, 0, 0, 0], tokens_cached: [0, 0, 0, 0] },
        totals: {} },
      { name: "qwen38", id: "qwen3.8-flash-next-mtp", last_used: null,
        buckets: { t, requests: [0, 1, 0, 1], tokens_out: [0, 0, 0, 0], card_s: [0, 0, 60, 15],
                   gen_tps: [null, null, null, null], pre_tps: [null, null, null, null],
                   tokens_read: [0, 0, 0, 0], tokens_cached: [0, 0, 0, 0] },
        totals: {} },
    ],
    swaps: [{ ts: 6120, from: "qwen4", to: "qwen38", ok: true, seconds: 21.7, waiters: 1 }],
    ...over,
  };
}

test("niceMax rounds up to 1, 2, 2.5 or 5 times a power of ten", () => {
  assert.deepEqual([0, 0.4, 3, 7, 23, 51, 240, 999].map(niceMax), [1, 0.5, 5, 10, 25, 100, 250, 1000]);
});

test("compact keeps counts short", () => {
  assert.deepEqual([0, 950, 1200, 34_000, 1_250_000].map(compact), ["0", "950", "1.2k", "34k", "1.3M"]);
});

test("stack puts each model on the ones before it, in the server's order", () => {
  const { columns, max } = stack(summary().models, "requests");
  assert.equal(max, 4);
  assert.deepEqual(columns[3], [{ name: "qwen4", y0: 0, y1: 3 }, { name: "qwen38", y0: 3, y1: 4 }]);
  assert.deepEqual(columns[1], [{ name: "qwen4", y0: 0, y1: 0 }, { name: "qwen38", y0: 0, y1: 1 }]);
});

test("runs split a series at its gaps, and keep a lone point", () => {
  assert.deepEqual(runs([5, 6, null, 7, null, null, 8, 9]),
    [[{ i: 0, v: 5 }, { i: 1, v: 6 }], [{ i: 3, v: 7 }], [{ i: 6, v: 8 }, { i: 7, v: 9 }]]);
  assert.deepEqual(runs([null, null]), []);
});

test("card shares count the bucket in progress up to now only", () => {
  const shares = cardShares(summary());
  assert.deepEqual(shares[0], { qwen4: 1, qwen38: 0 });
  assert.deepEqual(shares[2], { qwen4: 0, qwen38: 1 });
  // The last bucket began 30 s before now and qwen38 held the card for 15 s of it.
  assert.deepEqual(shares[3], { qwen4: 0, qwen38: 0.5 });
});

test("swap marks sit where the swap happened, as a share of the range", () => {
  assert.deepEqual(swapMarks(summary()).map((m) => m.at), [0.5]);
});

test("the range in seconds", () => {
  assert.equal(rangeSeconds(summary()), 240);
});

test("ticks: the first bucket, the middle and now", () => {
  const got = ticks(summary(), (t) => `t${t}`);
  assert.deepEqual(got, [{ i: 0, text: "t6000" }, { i: 2, text: "t6120" }, { i: 3, text: "now" }]);
});
