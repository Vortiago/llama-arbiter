// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { views } from "./registry.js";

test("the menu has every view, in the order of the registry", () => {
  const page = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const nav = page.slice(page.indexOf("<nav"), page.indexOf("</nav>"));
  assert.deepEqual([...nav.matchAll(/href="\.\/([a-z]+)"[^>]*>([^<]+)</g)].map((m) => [m[1], m[2]]),
    views.map((v) => [v.id, v.title]));
});
