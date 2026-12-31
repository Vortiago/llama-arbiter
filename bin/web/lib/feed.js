// @ts-check
/**
 * The router's status, live. One EventSource serves the whole page, and each
 * part comes when it changes. A view names the parts it reads, so a second of
 * machine load does not draw the caches again.
 */

import { moves } from "./moves.js";
import { nowOf } from "./status.js";

/** @typedef {import("./status.js").Said} Said */
/** @typedef {keyof Said} Part */

const PARTS = /** @type {const} */ (["now", "turns", "machine", "history", "caches", "settings"]);
const RETRY_MS = 5000, TICK_MS = 1000;

/** @type {Partial<Said>} */ const said = {};
/** @type {Set<{ parts: Part[], fn: (said: Said) => void }>} */ const listeners = new Set();
/** @type {Set<Part>} */ const changed = new Set();
/** @type {EventSource | null} */ let stream = null;
/** @type {ReturnType<typeof setTimeout> | undefined} */ let ticker;
let ahead = 0;           // seconds the router's clock is ahead of this one

/** The router's clock, in unix seconds. */
export const routerNow = () => Date.now() / 1000 + ahead;

/** While something moves, the `clock` part comes after a second with no other news. */
function pace() {
  clearTimeout(ticker);
  if (said.link && said.now && moves(said.now)) ticker = setTimeout(() => take("clock", routerNow()), TICK_MS);
}

/** @param {{ parts: Part[], fn: (said: Said) => void }} listener */
function tell({ parts, fn }) {
  if (!parts.every((part) => part in said)) return;
  try { fn(/** @type {Said} */ (said)); } catch (err) { window.reportError(err); }
}

/** Parts that come together are told together, once a frame. A hidden tab has no
 * frames, so it draws nothing until it is seen.
 * @template {Part} P @param {P} part @param {Said[P]} value */
function take(part, value) {
  if (part === "link" && said.link === value) return;
  said[part] = value;
  if (part === "now" || part === "link" || part === "clock") pace();
  if (!changed.size) {
    requestAnimationFrame(() => {
      const news = new Set(changed);
      changed.clear();
      for (const l of listeners) if (l.parts.some((p) => news.has(p))) tell(l);
    });
  }
  changed.add(part);
}

function open() {
  const es = stream = new EventSource("/router/live");
  es.addEventListener("open", () => take("link", true));
  es.addEventListener("error", () => {
    take("link", false);
    // The browser comes back by itself from a lost connection, and not from an
    // answer that is no stream: a proxy's 502 while the router restarts.
    if (es.readyState === EventSource.CLOSED) setTimeout(open, RETRY_MS);
  });
  for (const part of PARTS) es.addEventListener(part, (e) => take(part, part === "now" ? nowOf(JSON.parse(e.data)) : JSON.parse(e.data)));
  es.addEventListener("clock", (e) => {
    ahead = JSON.parse(e.data).at - Date.now() / 1000;
    take("clock", routerNow());
  });
}

/** Call `fn` when all of `parts` are here, and again when one of them changes.
 * @param {Part[]} parts @param {(said: Said) => void} fn @param {AbortSignal} signal */
export function listen(parts, fn, signal) {
  const listener = { parts, fn };
  listeners.add(listener);
  signal.addEventListener("abort", () => listeners.delete(listener), { once: true });
  if (!stream) open();
  tell(listener);
}
