// @ts-check
// The header's line on what the card does. shell.css hides it on the Now view,
// which says the same in full.
import { listen } from "./feed.js";
import { stateOf, swapOf, waitingOf } from "./status.js";
import { progress, rate } from "./units.js";
import { readUsual, routerNow, usualSwap } from "./usual.js";

/** @typedef {import("./status.js").Said} Said */

/** @param {string} id */
const byId = (id) => /** @type {HTMLElement} */ (document.getElementById(id));

/** What is said after the word: a rate, or how far a swap is.
 * @param {Said["now"]} now @param {import("./status.js").State} state */
function detail(now, state) {
  if (state.rate != null) return `${rate(state.rate)} tok/s`;
  const swap = swapOf(now.card, usualSwap(state.model), routerNow());
  return swap ? progress(swap.sofar, swap.usual) : state.reason ?? "";
}

export function wireState() {
  const life = new AbortController();     // the header stays as long as the page
  const [line, word, more, queue] = ["state", "state-word", "state-detail", "state-queue"].map(byId);
  /** @type {Said | null} */ let last = null;
  let loaded = "";

  const draw = () => {
    if (!last) return;
    const { link, now } = last;
    const state = stateOf(now);
    line.hidden = false;
    line.dataset.mode = link ? state.mode : "down";
    // role="status" speaks when its text is set, so set it only when it differs.
    const says = link ? state.word : "Offline";
    if (word.textContent !== says) word.textContent = says;
    more.textContent = link ? detail(now, state) : "";
    const waiting = link ? waitingOf(now).reduce((n, w) => n + w.count, 0) : 0;
    queue.textContent = waiting ? `${waiting} waiting` : "";
  };

  listen(["link", "now"], (said) => {
    last = said;
    const card = said.now.card;
    if (card && !card.swap_to && card.loaded !== loaded) {
      if (loaded) readUsual();              // a swap ended: it counts from now on
      loaded = card.loaded;
    }
    draw();
  }, life.signal);
  // The router sends when a swap began, not how long ago that was.
  setInterval(() => { if (last?.now.card?.swap_to) draw(); }, 1000);
}
