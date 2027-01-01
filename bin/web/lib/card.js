// @ts-check
/**
 * The card part of the router's status, read once: where each model is, how
 * far a swap is, what is left of a card hold, and why a model waits. Every
 * question about the card is answered here. Pure.
 */
import { modelsOf } from "./status.js";
import { awayOf } from "./away.js";

/** @typedef {import("./status.js").Now} Now */
/** @typedef {import("./status.js").Mode} Mode */
/** @typedef {"on" | "loading" | "held" | "off"} Place */
/** @typedef {"loading" | "card held" | "card busy"} Why */
/** `usual` is the median swap to this model, in seconds. `why` is null for a model on the card.
 * @typedef {import("./status.js").Model & { place: Place, word: string, mode: Mode, why: Why | null,
 *             waiting: number, waited: number, usual: number | null }} CardModel */
/** @typedef {{ sofar: number, usual: number | null, share: number }} Swap */
/** `left` is null for a card hold with no end. `share` is the part of its length that is left.
 * @typedef {{ model: string, left: number | null, share: number }} CardHold */
/** `has` is false for a router with one model and no card. `model` has the card or gets it.
 * @typedef {{ has: boolean, model: string, models: CardModel[], swap: Swap | null, hold: CardHold | null }} Reading */

/** @type {Record<Place, string>} */
const WORDS = { on: "On card", loading: "Loading", held: "Held", off: "Off" };
/** @type {Record<Place, Mode>} */
const MODES = { on: "hold", loading: "swap", held: "hold", off: "idle" };

const clamp = (/** @type {number} */ x) => Math.min(1, Math.max(0, x));

/** A model on the card with no backend up is down. Off the card it says what its engine does, and
 * it is off only when no engine answers. `on` is the word for a model on the card.
 * @param {import("./status.js").Model} m @param {Place} place @param {string} on
 * @returns {{ word: string, mode: Mode }} */
const looksOf = (m, place, on) => place === "on" && !m.backends.some((be) => be.up) ? { word: "Down", mode: "down" }
  : place === "off" ? awayOf(m.backends) ?? { word: WORDS.off, mode: MODES.off }
  : { word: place === "on" ? on : WORDS[place], mode: MODES[place] };

/** @param {Now} now @param {number} at the router's clock, in unix seconds @returns {Reading} */
export function cardOf(now, at) {
  const { card } = now, models = modelsOf(now);
  if (!card) {
    const all = models.map((m) => ({ ...m, place: /** @type {Place} */ ("on"), ...looksOf(m, "on", "On"),
      why: null, waiting: 0, waited: 0, usual: null }));
    const up = all.find((m) => m.backends.some((be) => be.up)) ?? all[0];
    return { has: false, model: up.name, models: all, swap: null, hold: null };
  }
  const usual = (/** @type {string} */ name) => card.usual_swap?.[name] ?? null;
  /** @param {string} name @returns {Place} */
  const placeOf = (name) => card.swap_to === name ? "loading"
    : card.swap_to || card.loaded !== name ? "off"
    : card.held === name ? "held" : "on";
  /** @param {string} name @param {Place} place @returns {Why | null} */
  const whyOf = (name, place) => place === "loading" ? "loading"
    : place !== "off" ? null
    : card.held && card.held !== name ? "card held" : "card busy";
  const all = models.map((m) => {
    const { name } = m, place = placeOf(name);
    return { ...m, place, ...looksOf(m, place, WORDS.on), why: whyOf(name, place),
      waiting: card.waiting[name] ?? 0, waited: card.oldest_wait[name] ?? 0, usual: usual(name) };
  });
  return { has: true, model: card.swap_to ?? card.loaded, models: all,
    swap: swapOf(card, usual(card.swap_to ?? ""), at), hold: holdOf(card, at) };
}

/** @param {import("./status.js").Card} card @param {number | null} usual @param {number} at @returns {Swap | null} */
function swapOf(card, usual, at) {
  if (!card.swap_to) return null;
  const sofar = Math.max(0, at - (card.swap_since ?? at));
  return { sofar, usual, share: usual ? clamp(sofar / usual) : 0 };
}

/** @param {import("./status.js").Card} card @param {number} at @returns {CardHold | null} */
function holdOf({ held, hold_since, hold_until, hold_seconds }, at) {
  if (!held) return null;
  if (hold_until == null) return { model: held, left: null, share: 1 };
  const left = Math.max(0, hold_until - at);
  const length = hold_since != null ? hold_until - hold_since : hold_seconds;
  return { model: held, left, share: length ? clamp(left / length) : 1 };
}
