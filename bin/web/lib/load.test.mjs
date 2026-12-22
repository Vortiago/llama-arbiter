// @ts-check
import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { loadParts } from "./load.js";

const node = () => ({ children: [], append() {}, appendChild() {}, remove() {} });
Object.assign(globalThis, { document: { createElement: node, body: node(), head: node() } });

/** @param {(() => Promise<unknown>)[]} answers one for each fetch */
function answer(...answers) {
  /** @type {string[]} */ const asked = [];
  globalThis.fetch = /** @type {any} */ ((/** @type {string} */ url) => { asked.push(url); return answers.shift()?.(); });
  return asked;
}
const page = async () => ({ ok: true, text: async () => "" });

test("a view that is left while its files load goes no further", async () => {
  const left = new AbortController();
  answer(async () => { left.abort(); return page(); });
  await assert.rejects(loadParts("http://host/left/index.js", "./left.html", "./style.css", left.signal), { name: "AbortError" });
});

test("files that failed to load are asked for again", async () => {
  const asked = answer(async () => ({ ok: false, status: 503 }), page);
  const load = () => loadParts("http://host/again/index.js", "./again.html", null, new AbortController().signal);
  await assert.rejects(load(), /503/);
  await load();
  assert.deepEqual(asked, ["http://host/again/again.html", "http://host/again/again.html"]);
});

test("every view and component loads its files this way", () => {
  const root = new URL("../", import.meta.url);
  const others = ["views", "components"].flatMap((dir) => readdirSync(new URL(dir, root), { recursive: true })
    .map((file) => `${dir}/${file}`).filter((file) => file.endsWith(".js"))
    .filter((file) => readFileSync(new URL(file, root), "utf8").includes("loadTemplates(")));
  assert.deepEqual(others, []);
});
