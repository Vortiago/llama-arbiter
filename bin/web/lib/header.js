// @ts-check
// The header's line on what the card does. shell.css hides it on the Now view,
// which says the same in full.
import { listen, routerNow } from "./feed.js";
import { stateOf, waitingOf } from "./status.js";
import { cardOf } from "./card.js";
import { progress, rate } from "./units.js";

/** @param {string} id */
const byId = (id) => /** @type {HTMLElement} */ (document.getElementById(id));

/** What is said after the word: a rate, or how far a swap is.
 * @param {import("./card.js").Reading} card @param {import("./status.js").State} state */
function detail(card, state) {
  if (state.rate != null) return `${rate(state.rate)} tok/s`;
  return card.swap ? progress(card.swap.sofar, card.swap.usual) : state.reason ?? "";
}

export function wireState() {
  const life = new AbortController();     // the header stays as long as the page
  const [line, word, more, queue] = ["state", "state-word", "state-detail", "state-queue"].map(byId);
  listen(["link", "now", "clock"], ({ link, now }) => {
    const card = cardOf(now, routerNow()), state = stateOf(now, card);
    line.hidden = false;
    line.dataset.mode = link ? state.mode : "down";
    // role="status" speaks when its text is set, so set it only when it differs.
    const says = link ? state.word : "Offline";
    if (word.textContent !== says) word.textContent = says;
    more.textContent = link ? detail(card, state) : "";
    const waiting = link ? waitingOf(now, card).reduce((n, w) => n + w.count, 0) : 0;
    queue.textContent = waiting ? `${waiting} waiting` : "";
  }, life.signal);
}
