// @ts-check
// A request on its way to a model that is not on the card: how long it has
// waited, then how far the swap is. The model's address lights up with it.
import { every, loadCSS, loadTemplates, pick, tpl } from "../../lib/templates.js";
import { addressPath } from "../../lib/address.js";
import { listen } from "../../lib/feed.js";
import { routerNow, usualSwap } from "../../lib/usual.js";
import { waitOf } from "./wait.js";

/** @type {Promise<unknown> | undefined} */ let ready;
const ensure = () => (ready ??= Promise.all([
  loadTemplates(new URL("./card-wait.html", import.meta.url).href),
  loadCSS(import.meta.url, "./card-wait.css"),
]));

/** @param {{ onChange: (waiting: boolean) => void }} props called when a wait begins or ends
 * @param {AbortSignal} signal */
export async function createCardWait({ onChange }, signal) {
  await ensure();
  const el = /** @type {HTMLElement} */ (tpl("tpl-card-wait").firstElementChild);
  const [word, says, why, lit, unlit] = ["word", "says", "why", "lit", "unlit"].map((s) => pick(el, s));
  /** @type {{ model: string, since: number } | null} */ let request = null;
  /** @type {import("../../lib/status.js").Now | null} */ let now = null;

  function draw() {
    const wait = request && now
      ? waitOf(now, request.model, usualSwap(request.model), request.since, routerNow()) : null;
    if (wait && request) {
      if (word.textContent !== wait.word) word.textContent = wait.word;   // spoken once
      says.textContent = wait.says;
      why.textContent = wait.why;
      lit.setAttribute("d", addressPath(request.model, 0, wait.lit));
      unlit.setAttribute("d", addressPath(request.model, wait.lit));
    }
    if (el.hidden === !wait) return;
    el.hidden = !wait;
    onChange(Boolean(wait));
  }
  listen(["now"], (said) => { now = said.now; draw(); }, signal);
  every(() => { if (request) draw(); }, 1000, signal);

  return { el,
    /** @param {string} model */
    start(model) { request = { model, since: routerNow() }; draw(); },
    stop() { request = null; draw(); } };
}
