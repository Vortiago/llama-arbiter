// @ts-check
// The copies of conversations and the openings each model keeps on disk.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { time } from "../../lib/format.js";
import { count, gib, share } from "../../lib/units.js";
import { getStats } from "../../lib/stats.js";
import { shelvesOf } from "../../lib/shelves.js";
import { paintMark } from "../../lib/model-mark.js";
import { wirePicks } from "../../lib/picks.js";
import { disksOf, startsOf } from "./caches-model.js";

/** @typedef {import("../../lib/shelves.js").Shelf} Shelf */
/** @typedef {import("../../lib/status.js").CacheFile} CacheFile */

const MOST_FADED = 68;            // percent, for the oldest copy

/** @param {CacheFile} f @param {string} model */
const describe = (f, model) => [f.conv, model, gib(f.bytes), time((f.used ?? 0) * 1000,
  { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })].join(", ");

/** @param {string} id */
const clone = (id) => /** @type {HTMLElement} */ (tpl(id).firstElementChild);

/** @typedef {{ file: CacheFile, model: string }} Copy */

/** @param {Shelf} shelf @param {WeakMap<Element, Copy>} files */
function buildCopies({ name, mark, copies, copyBudget }, files) {
  const row = clone("tpl-caches-copies"), strip = pick(row, "strip");
  pick(row, "name").textContent = name;
  paintMark(pick(row, "mark"), mark);
  pick(row, "says").textContent = `${gib(copyBudget.bytes)}, ${count(copies.length)} copies`;
  strip.ariaLabel = `Copies of ${name}, oldest first`;
  const blocks = copies.map((file, i) => {
    const block = /** @type {HTMLButtonElement} */ (clone("tpl-caches-copy"));
    block.style.setProperty("--size", `${(100 * file.bytes) / copyBudget.budget}%`);
    block.style.setProperty("--faded", `${Math.round(MOST_FADED * (1 - (i + 1) / copies.length))}%`);
    block.ariaLabel = describe(file, name);
    block.tabIndex = i === copies.length - 1 ? 0 : -1;
    files.set(block, { file, model: name });
    return block;
  });
  strip.append(...blocks);
  return row;
}

/** @param {Shelf} shelf @param {number} largest bytes, of any model's openings */
function buildRack({ name, mark, openings, openingBudget }, largest) {
  const rack = clone("tpl-caches-rack");
  const used = openings.filter((o) => o.loads).length;
  const says = `${count(used)} of ${count(openings.length)} used`;
  pick(rack, "name").textContent = name;
  paintMark(pick(rack, "mark"), mark);
  pick(rack, "says").textContent = `${gib(openingBudget.bytes)}, ${says}`;
  pick(rack, "crystals").ariaLabel = says;
  pick(rack, "crystals").append(...openings.map((o) => {
    const crystal = clone("tpl-caches-crystal");
    crystal.style.setProperty("--tall", `${(90 * o.bytes) / largest}%`);
    crystal.classList.toggle("used", Boolean(o.loads));
    crystal.title = `${o.name}, ${gib(o.bytes)}, used ${o.loads ?? 0}`;
    return crystal;
  }));
  return rack;
}

/** @param {string} name @param {string} says @param {number} percent */
function buildMeter(name, says, percent) {
  const row = clone("tpl-caches-meter");
  pick(row, "name").textContent = name;
  pick(row, "says").textContent = says;
  row.style.setProperty("--share", `${percent}%`);
  return row;
}

/** @param {HTMLElement} root @param {[string, number][]} starts */
function drawStarts(root, starts) {
  const turns = starts.reduce((n, [, times]) => n + times, 0);
  pick(root, "noStarts").hidden = Boolean(turns);
  renderRegion(pick(root, "starts"), () => together(starts.map(([how, times]) => {
    const row = buildMeter(how, `${count(times)}, ${share(times, turns)}`, (100 * times) / starts[0][1]);
    if (how === "cold") row.style.setProperty("--fill", "var(--prompt)");
    return row;
  })));
}

/** @param {Node[]} nodes */
function together(nodes) {
  const all = new DocumentFragment();
  all.append(...nodes);
  return all;
}

export default {
  id: "caches",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    await loadParts(import.meta.url, "./caches.html", "./style.css", signal);
    const root = /** @type {HTMLElement} */ (tpl("tpl-caches").firstElementChild);
    const picked = pick(root, "picked");
    /** @type {WeakMap<Element, Copy>} */ const files = new WeakMap();
    wirePicks(pick(root, "copies"), (block) => {
      const copy = files.get(block);
      if (copy) picked.textContent = describe(copy.file, copy.model);
    }, signal);

    listen(["now", "caches"], ({ now, caches }) => {
      const shelves = shelvesOf(caches, now.models);
      const all = (/** @type {"copies" | "openings"} */ key) => shelves.reduce((n, s) => n + s[key].length, 0);
      pick(root, "title").textContent = `${count(all("copies"))} copies, ${count(all("openings"))} openings`;
      if (shelves[0]) {
        const each = shelves.length > 1 ? " per model" : "";
        pick(root, "copyBudget").textContent = gib(shelves[0].copyBudget.budget, 0) + each;
        pick(root, "openingBudget").textContent = gib(shelves[0].openingBudget.budget, 0) + each;
      }
      renderRegion(pick(root, "copies"), () => {
        picked.textContent = "";
        return together(shelves.map((s) => buildCopies(s, files)));
      }, { sig: JSON.stringify(shelves.map((s) => [s.name, s.mark?.name, s.copies.map((f) => [f.conv, f.bytes, f.used])])) });
      const largest = Math.max(1, ...shelves.flatMap((s) => s.openings.map((o) => o.bytes)));
      renderRegion(pick(root, "racks"), () => together(shelves.map((s) => buildRack(s, largest))),
        { sig: JSON.stringify(shelves.map((s) => [s.name, s.mark?.name, s.openings])) });
    }, signal);

    listen(["machine"], ({ machine }) => {
      const disks = disksOf(machine.mounts);
      renderRegion(pick(root, "disks"), () => together(disks.map((d) => {
        const row = buildMeter(d.path, `${gib(d.free, 0)} free`, d.used);
        pick(row, "name").classList.add("mono");
        return row;
      })), { sig: JSON.stringify(disks) });
    }, signal);

    // Not awaited: the page is swapped in when mount() returns. The router can
    // run without its event log, and then nobody counted the starts.
    void getStats("week", signal).then(startsOf, () => []).then((starts) => {
      if (!signal.aborted) drawStarts(root, starts);
    });
    mount(container, root);
  },
  unmount() {},
};
