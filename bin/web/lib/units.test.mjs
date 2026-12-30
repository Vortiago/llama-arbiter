// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { setLocale } from "./format.js";
import { big, gib, median, progress, progressParts, rate, secs, share, speed, span } from "./units.js";

setLocale("en");

test("a span of time in its two largest units", () => {
  assert.deepEqual([0, 57.4, 78, 1631, 3600, 9000].map((s) => span(s)),
    ["0 s", "57 s", "1 min 18 s", "27 min 11 s", "1 h 0 min", "2 h 30 min"]);
});

test("a swap stays in seconds", () => {
  assert.deepEqual([secs(99.4), secs(null)], ["99 s", "–"]);
  assert.deepEqual([progress(57.2, 99), progress(57.2, null)], ["57 of 99 s", "57 s"]);
  assert.deepEqual([progressParts(57.2, 99), progressParts(57.2, null)], [["57", "of 99 s"], ["57", "s"]]);
});

test("a value nobody has is a dash", () => {
  assert.deepEqual([span(null), rate(null), gib(undefined), share(1, 0)], ["–", "–", "–", "–"]);
});

test("tokens in few digits", () => {
  assert.deepEqual([0, 9999, 45678, 4_412_000].map((n) => big(n)), ["0", "9,999", "46K", "4.4M"]);
});

test("rates keep a decimal below 100", () => {
  assert.deepEqual([rate(27), rate(6.26), rate(412.4)], ["27.0", "6.3", "412"]);
});

test("a disk's speed, in MiB until it is a tenth of a GiB", () => {
  assert.deepEqual([speed(0), speed(52428800), speed(107374183), speed(1610612736), speed(null)],
    ["0 MiB/s", "50 MiB/s", "0.10 GiB/s", "1.50 GiB/s", "–"]);
});

test("bytes in GiB, and shares in percent", () => {
  assert.equal(gib(15209594880), "14.2 GiB");
  assert.equal(share(937, 1000), "93.7%");
});

test("the median of the times", () => {
  assert.equal(median([]), null);
  assert.equal(median([90, 10, 50]), 50);
  assert.equal(median([10, 20]), 20);
});
