// @ts-check
// The last turns on one time axis: what each waited for, read and wrote, and on which model.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { wirePicks } from "../../lib/picks.js";
import { turnsOf } from "../../lib/turns.js";
import { markIn } from "../../lib/model-mark.js";
import { chipOf, fillChip } from "../../lib/model-chip.js";
import { aboutLane, runsOf, swapsOf } from "./runs-model.js";
import { WAITS } from "./run-parts.js";
import { clock, describe } from "./run-text.js";

/** @typedef {import("./runs-model.js").Run} Run */
/** @typedef {import("./runs-model.js").Lane} Lane */
/** @typedef {import("./run-parts.js").Part} Part */
/** @typedef {import("../../lib/model-mark.js").Marked} Marked */

const LABELS = 4, FINE_SECONDS = 240;

/** @template T @param {string} id @param {(el: HTMLElement, item: T) => void} fill @returns {(item: T) => Element} */
const maker = (id, fill) => (item) => {
  const el = /** @type {HTMLElement} */ (tpl(id).firstElementChild);
  fill(el, item);
  return el;
};

/** The keys of what the lanes show: the waits there are, in the order of WAITS, then read and write.
 * @param {Lane[]} lanes @returns {{ key: string, says: string }[]} */
function keysOf(lanes) {
  const seen = new Set(lanes.flatMap((l) => l.runs.flatMap((r) => r.parts.map((p) => p.why ?? p.stage))));
  return [...Object.entries(WAITS), ["read", "Read"], ["write", "Write"]]
    .filter(([key]) => seen.has(key)).map(([key, says]) => ({ key, says }));
}

/** @param {HTMLElement} root @param {AbortSignal} signal */
export function wireRuns(root, signal) {
  const [lanes, picked, axis, none, keys] = ["lanes", "picked", "axis", "noRuns", "keys"].map((s) => pick(root, s));
  /** @type {WeakMap<Element, Run>} */ const runs = new WeakMap();
  /** @type {import("../../lib/status.js").Said | null} */ let last = null;
  /** @type {Marked[]} */ let models = [];
  const tellPicked = (/** @type {Element | null} */ button) => {
    const run = button && runs.get(button);
    picked.textContent = run ? describe(run, models) : "";
  };

  function draw() {
    if (!last) return;
    const now = routerNow();
    models = last.now.models;
    const { from, to, lanes: rows } = runsOf(turnsOf(last), now, swapsOf(last.now.card, now), last.turns.turns_keep);
    const at = (/** @type {number} */ when) => (100 * (when - from)) / (to - from);
    none.hidden = Boolean(rows.length);
    axis.hidden = !rows.length;

    const fillPart = (/** @type {Element} */ el, /** @type {Part} */ part) => {
      const i = /** @type {HTMLElement} */ (el);
      i.dataset.stage = part.stage;
      if (part.why) i.dataset.why = part.why; else delete i.dataset.why;
      i.style.setProperty("--size", String(Math.max(0, part.to - part.from)));
    };
    /** @param {Set<string>} changes */
    const fillRun = (changes) => (/** @type {Element} */ el, /** @type {Run} */ run) => {
      const button = /** @type {HTMLButtonElement} */ (el);
      runs.set(button, run);
      button.style.setProperty("--from", `${at(run.from)}%`);
      button.style.setProperty("--long", `${at(run.to) - at(run.from)}%`);
      const mark = run.model ? markIn(models, run.model) : null;
      if (mark) button.style.setProperty("--colour", mark.colour); else button.style.removeProperty("--colour");
      button.toggleAttribute("data-changed", changes.has(run.key));
      button.ariaLabel = describe(run, models);
      reconcileList(button, run.parts, (p) => `${p.why ?? p.stage} ${p.from}`, maker("tpl-flow-part", fillPart), fillPart);
    };
    const fillLane = (/** @type {Element} */ el, /** @type {Lane} */ lane) => {
      const { last: latest, changes } = aboutLane(lane);
      pick(el, "conv").textContent = lane.conv;
      fillChip(pick(el, "chip"), chipOf(latest, models));
      pick(el, "client").textContent = latest.client ?? "";
      const host = pick(el, "runs");
      host.ariaLabel = lane.conv;
      const fill = fillRun(changes);
      reconcileList(host, lane.runs, (r) => r.key, maker("tpl-flow-run", fill), fill);
      // One tab stop for a lane: the one that was picked in it, or the last.
      const buttons = [...host.querySelectorAll("button")];
      const stop = buttons.find((b) => b.ariaCurrent === "true") ?? buttons[buttons.length - 1];
      for (const b of buttons) b.tabIndex = b === stop ? 0 : -1;
    };
    reconcileList(lanes, rows, (l) => l.conv, maker("tpl-flow-lane", fillLane), fillLane);
    const fillKey = (/** @type {Element} */ el, /** @type {{ key: string, says: string }} */ k) => {
      /** @type {HTMLElement} */ (el).dataset.key = k.key;
      el.textContent = k.says;
    };
    reconcileList(keys, keysOf(rows), (k) => k.key, maker("tpl-flow-key", fillKey), fillKey);
    const times = rows.length ? Array.from({ length: LABELS }, (_, i) => from + (i * (to - from)) / (LABELS - 1)) : [];
    reconcileList(axis, times.map((t, i) => ({ i, says: clock(t, to - from < FINE_SECONDS) })), (t) => String(t.i),
      maker("tpl-flow-label", (el, t) => { el.textContent = t.says; }), (el, t) => { el.textContent = t.says; });
    tellPicked(lanes.querySelector("[aria-current]"));
  }

  wirePicks(lanes, tellPicked, signal);
  listen(["now", "turns", "clock"], (said) => { last = said; draw(); }, signal);
}
