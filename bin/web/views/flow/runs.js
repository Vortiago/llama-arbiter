// @ts-check
// The last turns on one time axis: what each waited, read and wrote.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen } from "../../lib/feed.js";
import { time } from "../../lib/format.js";
import { count, span } from "../../lib/units.js";
import { routerNow } from "../../lib/usual.js";
import { wirePicks } from "../../lib/picks.js";
import { requestOf, runsOf } from "./runs-model.js";

/** @typedef {import("./runs-model.js").Run} Run */
/** @typedef {import("../../lib/status.js").Request} Request */

const LABELS = 4, FINE_SECONDS = 240;

/** @param {number} at @param {boolean} fine */
const clock = (at, fine) => time(at * 1000, { hour: "2-digit", minute: "2-digit", ...(fine && { second: "2-digit" }) });

/** @param {Run} run @param {Request[]} requests */
function describe(run, requests) {
  const request = requestOf(run, requests);
  const waited = run.parts.filter((p) => p.stage === "wait").reduce((n, p) => n + p.to - p.from, 0);
  return [run.conv, clock(run.from, true), `waited ${span(waited)}`,
    ...(request?.read == null ? [] : [`read ${count(request.read)}`]),
    ...(request?.gen_n == null ? [] : [`wrote ${count(request.gen_n)}`]),
    `took ${span(run.to - run.from)}`].join(", ");
}

/** @template T @param {string} id @param {(el: HTMLElement, item: T) => void} fill @returns {(item: T) => Element} */
const maker = (id, fill) => (item) => {
  const el = /** @type {HTMLElement} */ (tpl(id).firstElementChild);
  fill(el, item);
  return el;
};

/** @param {HTMLElement} root @param {import("../../shell.js").Helpers["every"]} every @param {AbortSignal} signal */
export function wireRuns(root, every, signal) {
  const [lanes, picked, axis, none] = ["lanes", "picked", "axis", "noRuns"].map((s) => pick(root, s));
  /** @type {WeakMap<Element, Run>} */ const runs = new WeakMap();
  /** @type {import("../../lib/status.js").Said | null} */ let last = null;
  const tellPicked = (/** @type {Element | null} */ button) => {
    const run = button && runs.get(button);
    picked.textContent = run ? describe(run, last?.turns.recent_requests ?? []) : "";
  };

  function draw() {
    if (!last) return;
    const requests = last.turns.recent_requests ?? [];
    const { from, to, lanes: rows } = runsOf(last.now.flow ?? { live: [], log: [] }, routerNow());
    const at = (/** @type {number} */ when) => (100 * (when - from)) / (to - from);
    none.hidden = Boolean(rows.length);
    axis.hidden = !rows.length;

    const fillPart = (/** @type {Element} */ el, /** @type {Run["parts"][0]} */ part) => {
      const i = /** @type {HTMLElement} */ (el);
      i.dataset.stage = part.stage;
      i.style.setProperty("--size", String(Math.max(0, part.to - part.from)));
    };
    const fillRun = (/** @type {Element} */ el, /** @type {Run} */ run) => {
      const button = /** @type {HTMLButtonElement} */ (el);
      runs.set(button, run);
      button.style.setProperty("--from", `${at(run.from)}%`);
      button.style.setProperty("--long", `${at(run.to) - at(run.from)}%`);
      button.ariaLabel = describe(run, requests);
      reconcileList(button, run.parts, (p) => `${p.stage} ${p.from}`, maker("tpl-flow-part", fillPart), fillPart);
    };
    const fillLane = (/** @type {Element} */ el, /** @type {{ conv: string, runs: Run[] }} */ lane) => {
      pick(el, "conv").textContent = lane.conv;
      const host = pick(el, "runs");
      host.ariaLabel = lane.conv;
      reconcileList(host, lane.runs, (r) => r.key, maker("tpl-flow-run", fillRun), fillRun);
      // One tab stop for a lane: the one that was picked in it, or the last.
      const buttons = [...host.querySelectorAll("button")];
      const stop = buttons.find((b) => b.ariaCurrent === "true") ?? buttons[buttons.length - 1];
      for (const b of buttons) b.tabIndex = b === stop ? 0 : -1;
    };
    reconcileList(lanes, rows, (l) => l.conv, maker("tpl-flow-lane", fillLane), fillLane);
    const times = rows.length ? Array.from({ length: LABELS }, (_, i) => from + (i * (to - from)) / (LABELS - 1)) : [];
    reconcileList(axis, times.map((t, i) => ({ i, says: clock(t, to - from < FINE_SECONDS) })), (t) => String(t.i),
      maker("tpl-flow-label", (el, t) => { el.textContent = t.says; }), (el, t) => { el.textContent = t.says; });
    tellPicked(lanes.querySelector("[aria-current]"));
  }

  wirePicks(lanes, tellPicked, signal);
  listen(["now", "turns"], (said) => { last = said; draw(); }, signal);
  every(() => { if (last?.now.flow?.live.length) draw(); }, 1000, signal);
}
