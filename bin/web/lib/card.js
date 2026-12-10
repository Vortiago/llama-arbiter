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
