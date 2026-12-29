// @ts-check
/**
 * The card part of the router's status, read once: where each model is, how
 * far a swap is, what is left of a card hold, and why a model waits. Every
 * question about the card is answered here. Pure.
 */
import { modelsOf } from "./status.js";

/** @typedef {import("./status.js").Now} Now */
/** @typedef {import("./status.js").Mode} Mode */
/** @typedef {"on" | "loading" | "held" | "off"} Place */
/** @typedef {"loading" | "card held" | "card busy"} Why */
/** `usual` is the median swap to this model, in seconds. `why` is null for a model on the card.
 * @typedef {import("./status.js").Model & { place: Place, word: string, mode: Mode, why: Why | null,
 *             waiting: number, waited: number, usual: number | null }} CardModel */
/** @typedef {{ to: string, sofar: number, usual: number | null, share: number }} Swap */
/** `left` is null for a card hold with no end. `share` is the part of its length that is left.
 * @typedef {{ model: string, left: number | null, share: number }} CardHold */
/** `has` is false for a router with one model and no card. `model` has the card or gets it.
 * @typedef {{ has: boolean, model: string, models: CardModel[], swap: Swap | null, hold: CardHold | null,
 *             cardTime: number | null, idle: number | null, holdSeconds: number | null }} Reading */

/** @type {Record<Place, string>} */
const WORDS = { on: "On card", loading: "Loading", held: "Held", off: "Off" };
/** @type {Record<Place, Mode>} */
const MODES = { on: "hold", loading: "swap", held: "hold", off: "idle" };

const clamp = (/** @type {number} */ x) => Math.min(1, Math.max(0, x));

/** @param {Now} now @param {number} at the router's clock, in unix seconds @returns {Reading} */
export function cardOf(now, at) {
  const { card } = now, models = modelsOf(now);
  if (!card) {
    const all = models.map((m) => {
      const on = m.backends.some((be) => be.up);
      return { ...m, place: /** @type {Place} */ (on ? "on" : "off"), word: on ? "On" : "Off",
        mode: /** @type {Mode} */ (on ? "hold" : "idle"), why: null, waiting: 0, waited: 0, usual: null };
    });
    return { has: false, model: (all.find((m) => m.place === "on") ?? all[0]).name, models: all,
      swap: null, hold: null, cardTime: null, idle: null, holdSeconds: null };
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
    return { ...m, place, word: WORDS[place], mode: MODES[place], why: whyOf(name, place),
      waiting: card.waiting[name] ?? 0, waited: card.oldest_wait[name] ?? 0, usual: usual(name) };
  });
  return { has: true, model: card.swap_to ?? card.loaded, models: all,
    swap: swapOf(card, usual(card.swap_to ?? ""), at), hold: holdOf(card, at),
    cardTime: card.card_time, idle: card.idle, holdSeconds: card.hold_seconds };
}

/** @param {import("./status.js").Card} card @param {number | null} usual @param {number} at @returns {Swap | null} */
function swapOf(card, usual, at) {
  if (!card.swap_to) return null;
  const sofar = Math.max(0, at - (card.swap_since ?? at));
  return { to: card.swap_to, sofar, usual, share: usual ? Math.min(1, sofar / usual) : 0 };
}

/** @param {import("./status.js").Card} card @param {number} at @returns {CardHold | null} */
function holdOf({ held, hold_since, hold_until, hold_seconds }, at) {
  if (!held) return null;
  if (hold_until == null) return { model: held, left: null, share: 1 };
  const left = Math.max(0, hold_until - at);
  const length = hold_since != null ? hold_until - hold_since : hold_seconds;
  return { model: held, left, share: length ? clamp(left / length) : 1 };
}
