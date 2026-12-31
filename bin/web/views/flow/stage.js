// @ts-check
// One gate, with the turn that goes through it.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { shelvesOf } from "../../lib/shelves.js";
import { waitingOf } from "../../lib/status.js";
import { count, progress } from "../../lib/units.js";
import { createGate } from "../../components/gate/gate.js";
import { createDirector } from "./director.js";
import { createJourney, goalOf, marksOf } from "./journey.js";
import { createPainter } from "./paint.js";
import { createShelf } from "./shelf.js";
import { stepsOf, wordOf } from "./steps.js";
import { routerNow } from "../../lib/feed.js";
import { paintMark } from "../../lib/model-mark.js";
import { cardGate, readCard } from "../../lib/card-gate.js";
import { slotGate } from "./gate.js";

/** @typedef {import("../../lib/status.js").Said} Said */
/** @typedef {import("./steps.js").Step} Step */
/** @typedef {import("./director.js").Scene} Scene */

const FRAME_MS = 30, WORDS_MS = 100;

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

/** @param {{ backend: string, slot: number, model: string }} place @param {AbortSignal} signal */
export function createStage(place, signal) {
  const el = /** @type {HTMLElement} */ (tpl("tpl-flow-stage").firstElementChild);
  const [word, steps, wait, scale, model, conv, mark] = ["word", "steps", "wait", "scale", "model", "conv", "mark"].map((s) => pick(el, s));
  const gate = createGate(signal, { tilted: true }), shelf = createShelf(pick(el, "shelf"));
  pick(el, "gate").append(gate.el);
  const canvas = (/** @type {string} */ slot) => /** @type {HTMLCanvasElement} */ (pick(el, slot));
  const painter = createPainter({ field: pick(el, "field"), back: canvas("back"), front: canvas("front"),
    prompt: pick(el, "prompt"), reply: pick(el, "reply"), gate: gate.el, shelf: pick(el, "shelf") });
  const direct = createDirector(place), journey = createJourney();
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  /** @type {Said | null} */ let said = null;
  let heard = 0, frame = 0, last = 0, told = 0;

  /** @returns {Scene & { read: import("../../lib/card-gate.js").CardRead }} */
  function look() {
    const now = /** @type {Said} */ (said), at = routerNow(), read = readCard(now.now, now.link, at), scene = direct(now, at);
    return read.card.swap || !now.link ? { shown: null, move: null, joined: false, read } : { ...scene, read };
  }

  /** @param {ReturnType<typeof look>} scene @param {number} each */
  function tell(scene, each) {
    const { shown, move, read } = scene, card = cardGate(read), { swap } = read.card;
    const rows = stepsOf({ shown, move, swap, waiting: waitingOf(/** @type {Said} */ (said).now, read.card) });
    const view = slotGate(card, scene, place.model, rows.findIndex((s) => s.state === "now"));
    el.dataset.mode = view.mode;
    say(word, wordOf(read.state, shown, move));
    reconcileList(steps, rows, (s) => s.name, buildStep, fillStep);
    gate.update(view);
    say(model, place.model);
    paintMark(mark, read.card.models.find((m) => m.name === place.model)?.mark ?? null);
    say(conv, swap ? progress(swap.sofar, swap.usual) : shown?.conv ?? "");
    say(scale, each && view.mode === "read" ? `1 mark = ${count(each)} ${each === 1 ? "token" : "tokens"}` : "");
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
      shelf.update(shelvesOf(next.caches).find((s) => s.name === name));
      start();
    },
    /** What changes with the clock alone: a swap, and a move that plays. */
    tick: start };
}
