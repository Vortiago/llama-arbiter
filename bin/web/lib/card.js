// @ts-check
// The header line for models that take turns on one card (router/card.py):
// the model that holds the card, the requests waiting for another one, a swap
// in progress. The router sends `card` in its status only with CARD_TURNS=1,
// and the line stays hidden without it.
import { subscribe } from "../views/feed.js";

/** @typedef {import("../views/status.js").Card} Card */

/** @param {Card | undefined} card
 * @returns {{ text: string, busy: boolean } | null} */
export function cardLine(card) {
  if (!card) return null;
  if (card.swap_to) return { text: `swapping: ${card.loaded} → ${card.swap_to}`, busy: true };
  const waits = card.models
    .filter((m) => m !== card.loaded && (card.waiting[m] ?? 0) > 0)
    .map((m) => `${m} ${card.waiting[m]} (${Math.round(card.oldest_wait[m] ?? 0)} s)`);
  return { text: `model: ${card.loaded}` + (waits.length ? ` · waiting: ${waits.join(", ")}` : ""),
           busy: false };
}

/** @typedef {{ model: string, state: string, queued: number, oldest: number }} QueueRow */

/** The queue for the models that take turns on the card: a row per model,
 * and one line on when the card goes to which model (card.next, closes_in).
 * @param {Card | undefined} card
 * @returns {{ rows: QueueRow[], plan: string } | null} */
export function cardQueue(card) {
  if (!card) return null;
  const rows = card.models.map((model) => ({
    model,
    state: model === card.swap_to ? "swapping in"
      : model !== card.loaded ? "swapped out"
      : card.held === model ? "on the card, held" : "on the card",
    queued: card.waiting[model] ?? 0,
    oldest: card.oldest_wait[model] ?? 0,
  }));
  /** @type {string} */
  let plan;
  if (card.swap_to) plan = `swapping ${card.loaded} → ${card.swap_to}`;
  else if (card.held) plan = `held for ${card.held} (a benchmark): the others wait for its release`;
  else if (!card.next) plan = `no other model waits: ${card.loaded} keeps the card`;
  else if (card.closes_in) {
    plan = `next: ${card.next}, once ${card.loaded} has had nothing running for ${card.idle} s `
      + `(${card.running} running now), `
      + `or when its turn ends in ${Math.round(card.closes_in)} s`;
  } else {
    plan = `next: ${card.next}, ${card.loaded}'s turn is over: it takes no new request and swaps when its `
      + `${card.running} running end`;
  }
  return { rows, plan };
}

/** Fill `<span id="card">` from the live feed. */
export function wireCard() {
  const el = document.getElementById("card");
  if (!el) return;
  subscribe((status) => {
    const line = cardLine(status.card);
    el.hidden = !line;
    if (!line) return;
    el.textContent = line.text;
    el.classList.toggle("busy", line.busy);
  }, new AbortController().signal);
}
