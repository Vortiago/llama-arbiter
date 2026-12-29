// @ts-check
// One gate, with the turn that goes through it.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { shelvesOf } from "../../lib/shelves.js";
import { waitingOf } from "../../lib/status.js";
import { count, progress } from "../../lib/units.js";
import { createGate } from "../../components/gate/gate.js";
import { gateView } from "../../components/gate/view.js";
import { createDirector } from "./director.js";
import { createJourney, goalOf, marksOf } from "./journey.js";
import { createPainter } from "./paint.js";
import { createShelf } from "./shelf.js";
import { stepsOf, wordOf } from "./steps.js";
import { routerNow } from "../../lib/feed.js";

/** @typedef {import("../../lib/status.js").Said} Said */
/** @typedef {import("./steps.js").Step} Step */
/** @typedef {import("./director.js").Scene} Scene */

const FRAME_MS = 30, WORDS_MS = 100;
const GLYPHS_A_STEP = 27.7;        // degrees: the ring turns three glyphs for each step

/** @param {Element} el @param {string} text */
function say(el, text) { if (el.textContent !== text) el.textContent = text; }

/** @param {Element} li @param {Step} step */
function fillStep(li, step) {
  const el = /** @type {HTMLElement} */ (li);
  el.dataset.state = step.state;
  el.ariaCurrent = step.state === "now" ? "step" : null;
  el.style.setProperty("--share", `${(100 * step.share).toFixed(1)}%`);
  say(pick(el, "name"), step.name);
  say(pick(el, "value"), step.value);
  say(pick(el, "note"), step.note);
}

/** @param {Step} step */
function buildStep(step) {
  const li = /** @type {Element} */ (tpl("tpl-flow-step").firstElementChild);
  fillStep(li, step);
  return li;
}

/** How far the step is that the turn is in. @param {Scene} scene @param {number} otherwise */
function shareOf({ shown, move }, otherwise) {
  if (move) return move.k;
  if (shown?.phase === "read") return shown.toRead ? shown.read / shown.toRead : 1;
  if (shown?.phase === "write") return shown.limit ? shown.written / shown.limit : 0;
  return otherwise;
}

/** @param {{ backend: string, slot: number, model: string }} place @param {AbortSignal} signal */
export function createStage(place, signal) {
  const el = /** @type {HTMLElement} */ (tpl("tpl-flow-stage").firstElementChild);
  const [word, steps, wait, scale, model, conv] = ["word", "steps", "wait", "scale", "model", "conv"].map((s) => pick(el, s));
  const gate = createGate(signal, { tilted: true }), shelf = createShelf(pick(el, "shelf"));
  pick(el, "gate").append(gate.el);
  const canvas = (/** @type {string} */ slot) => /** @type {HTMLCanvasElement} */ (pick(el, slot));
  const painter = createPainter({ field: pick(el, "field"), back: canvas("back"), front: canvas("front"),
    prompt: pick(el, "prompt"), reply: pick(el, "reply"), gate: gate.el, shelf: pick(el, "shelf") });
  const direct = createDirector(place), journey = createJourney();
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  /** @type {Said | null} */ let said = null;
  let heard = 0, frame = 0, last = 0, told = 0;

  /** @returns {Scene & { view: import("../../components/gate/view.js").View }} */
  function look() {
    const now = /** @type {Said} */ (said), at = routerNow(), view = gateView(now.now, now.link, at), scene = direct(now, at);
    return view.swap || !now.link ? { shown: null, move: null, joined: false, view } : { ...scene, view };
  }

  /** @param {ReturnType<typeof look>} scene @param {number} each */
  function tell(scene, each) {
    const { shown, move, view } = scene, { swap, state } = view;
    const rows = stepsOf({ shown, move, swap, waiting: waitingOf(/** @type {Said} */ (said).now, view.card) });
    const doing = shown && shown.phase !== "done" ? shown.phase : null;
    const mode = move ? "move" : doing ?? (state.mode === "read" || state.mode === "write" ? "idle" : state.mode);
    el.dataset.mode = mode;
    say(word, wordOf(state.word, shown, move));
    reconcileList(steps, rows, (s) => s.name, buildStep, fillStep);
    const at = rows.findIndex((s) => s.state === "now");
    gate.update({ state: { ...state, mode, model: place.model }, swap, turn: Math.max(0, at) * GLYPHS_A_STEP,
      arcShare: shareOf(scene, view.arcShare) });
    say(model, place.model);
    say(conv, swap ? progress(swap.sofar, swap.usual) : shown?.conv ?? "");
    say(scale, each && doing === "read" ? `1 mark = ${count(each)} ${each === 1 ? "token" : "tokens"}` : "");
    shelf.light(shown?.conv ?? "", move);
  }

  /** @param {number} now @param {number} dt seconds, 0 for no motion */
  function draw(now, dt) {
    if (!said) return false;
    const scene = look(), { shown, move } = scene, room = painter.room();
    const marks = shown && marksOf(shown.cached, shown.toRead, room.prompt);
    if (!dt || now - told >= WORDS_MS) { told = now; tell(scene, marks?.each ?? 0); }
    if (shown && marks) {
      const goal = goalOf({ ...scene, shown }, marks, routerNow(), (now - heard) / 1000);
      if (dt) journey.step(dt, goal, room.screen); else journey.settle(goal, room.screen);
    }
    painter.paint(journey, marks, shelf.spot());
    return shown !== null && (move !== null || shown.phase !== "done" || journey.air.length > 0);
  }

  /** Runs while something moves. @param {number} now */
  function run(now) {
    frame = requestAnimationFrame(run);
    if (now - last < FRAME_MS) return;
    const moves = draw(now, Math.min(0.1, (now - last) / 1000));
    last = now;
    if (!moves) { cancelAnimationFrame(frame); frame = 0; tell(look(), 0); }
  }

  function start() {
    if (still.matches) { cancelAnimationFrame(frame); frame = 0; draw(performance.now(), 0); return; }
    if (frame) return;
    last = performance.now() - FRAME_MS;
    frame = requestAnimationFrame(run);
  }
  still.addEventListener("change", start, { signal });
  // The page's size changes with no clock tick.
  const resized = new ResizeObserver(() => start());
  resized.observe(el);
  signal.addEventListener("abort", () => { cancelAnimationFrame(frame); resized.disconnect(); }, { once: true });

  return { el, wait,
    /** @param {Said} next */
    update(next) {
      said = next;
      heard = performance.now();
      const name = place.model;
      shelf.update(shelvesOf(next.caches, name).find((s) => s.name === name));
      start();
    },
    /** What changes with the clock alone: a swap, and a move that plays. */
    tick: start };
}
