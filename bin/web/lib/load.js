// @ts-check
// The files of a view or a component: its templates and its styles.
import { loadCSS, loadTemplates } from "./templates.js";

/** Rejects with the signal's AbortError when the view was left meanwhile, so that
 * nothing after it runs: the page shows another view by then.
 * @param {string} module import.meta.url @param {string} html @param {string | null} css
 * @param {AbortSignal} signal */
export async function loadParts(module, html, css, signal) {
  if (css) loadCSS(module, css, signal);
  await loadTemplates(new URL(html, module).href);
  signal.throwIfAborted();
}
