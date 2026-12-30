// @ts-check
// The feed sample, for the tests. bin/router/web/test_feed.py checks that the
// router sends its shape.
import { readFileSync } from "node:fs";

const TEXT = readFileSync(new URL("./feed.json", import.meta.url), "utf8");

/** A new copy of the sample's parts, for a test to change. @returns {any} */
export const feed = () => JSON.parse(TEXT);
