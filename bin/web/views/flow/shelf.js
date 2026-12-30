// @ts-check
// The files of the model on the card, under its gate.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { count, gib } from "../../lib/units.js";
import { moveOf } from "../../lib/kinds.js";

/** @typedef {import("../../lib/shelves.js").Shelf} Shelf */
/** @typedef {import("../../lib/status.js").CacheFile} CacheFile */

const MOST_FADED = 68, TALLEST = 92;       // percent

/** @param {CacheFile} f */
const tipOf = (f) => `${f.conv ?? f.name}, ${gib(f.bytes)}`;

/** @param {HTMLElement} host @param {CacheFile[]} files @param {(el: HTMLElement, file: CacheFile, i: number) => void} fill */
function drawFiles(host, files, fill) {
  const set = (/** @type {Element} */ el, /** @type {CacheFile} */ file) => fill(/** @type {HTMLElement} */ (el), file, files.indexOf(file));
  reconcileList(host, files, (f) => f.name, (file) => {
    const el = /** @type {Element} */ (tpl("tpl-flow-file").firstElementChild);
    set(el, file);
    return el;
  }, set);
}

/** @param {HTMLElement} root */
export function createShelf(root) {
  const copies = pick(root, "copies"), openings = pick(root, "openings");
  let conv = "", opening = "";

  /** @param {HTMLElement} host @param {boolean} moving @param {(f: CacheFile) => boolean} isHot @param {CacheFile[]} files */
  const heat = (host, moving, isHot, files) => files.forEach((f, i) => {
    const el = /** @type {HTMLElement} */ (host.children[i]);
    if (isHot(f)) el.dataset.hot = moving ? "moving" : ""; else delete el.dataset.hot;
  });
  /** @type {Shelf | undefined} */ let shelf;

  return {
    /** @param {Shelf | undefined} next */
    update(next) {
      shelf = next;
      const all = shelf ?? { copies: [], openings: [] };
      drawFiles(copies, all.copies, (el, f, i) => {
        el.title = tipOf(f);
        el.style.setProperty("--size", String(f.bytes));
        el.style.setProperty("--faded", `${Math.round(MOST_FADED * (1 - (i + 1) / all.copies.length))}%`);
      });
      const largest = Math.max(1, ...all.openings.map((f) => f.bytes));
      drawFiles(openings, all.openings, (el, f) => {
        el.title = tipOf(f);
        el.style.setProperty("--tall", `${(TALLEST * f.bytes) / largest}%`);
      });
      pick(root, "copiesSay").textContent = copies.ariaLabel = `${count(all.copies.length)}, ${gib(shelf?.copyBudget.bytes ?? 0)}`;
      pick(root, "openingsSay").textContent = openings.ariaLabel = `${count(all.openings.length)}, ${gib(shelf?.openingBudget.bytes ?? 0)}`;
    },
    /** Light the files of the turn that is shown.
     * @param {string} turn its conversation @param {{ did: string, name: string } | null} move */
    light(turn, move) {
      conv = turn;
      opening = move && moveOf(move.did)?.start === "opening" ? move.name : "";
      heat(copies, move !== null && !opening, (f) => f.conv === conv, shelf?.copies ?? []);
      heat(openings, true, (f) => opening !== "" && f.name.startsWith(opening), shelf?.openings ?? []);
    },
    /** Where the marks go to and come from. A copy that is not listed yet will be the newest. */
    spot() {
      const host = opening ? openings : copies;
      return /** @type {HTMLElement} */ (host.querySelector("[data-hot]") ?? host.lastElementChild ?? host);
    },
  };
}
