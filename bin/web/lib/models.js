// @ts-check
// The header line for several models (bin/router/models.py): the model that
// holds the card, the requests waiting for another one, a swap in progress.
// A router with one model answers /router/models with 404, and the line
// stays hidden.

/** @typedef {{ from: string, to: string, ok: boolean, seconds: number, at: string, error: string | null }} Swap */
/** @typedef {{ loaded: string, models: Record<string, string>, swapping: boolean,
 *   swap_to: string | null, waiting: Record<string, number>,
 *   oldest_wait: Record<string, number>, running: number, max_wait: number,
 *   swaps: Swap[] }} ModelStatus */

/** @param {ModelStatus | null} s
 * @returns {{ text: string, title: string, busy: boolean } | null} */
export function modelLine(s) {
  if (!s) return null;
  const id = (/** @type {string} */ name) => s.models[name] ?? name;
  const waits = Object.keys(s.models)
    .filter((m) => m !== s.loaded && (s.waiting[m] ?? 0) > 0)
    .map((m) => `${id(m)} ${s.waiting[m]} (${Math.round(s.oldest_wait[m] ?? 0)} s)`);
  const text = s.swapping && s.swap_to
    ? `swapping: ${id(s.loaded)} → ${id(s.swap_to)}`
    : `model: ${id(s.loaded)}` + (waits.length ? ` · waiting: ${waits.join(", ")}` : "");
  const swaps = [...s.swaps].reverse().map((w) =>
    `${w.at} ${w.from} → ${w.to} ` +
    (w.ok ? `in ${Math.round(w.seconds)} s` : `failed after ${Math.round(w.seconds)} s: ${w.error}`));
  const title = swaps.length ? `last swaps:\n${swaps.join("\n")}` : "no swap yet";
  return { text, title, busy: s.swapping };
}

/** Fill `<span id="model">` from /router/models every two seconds. */
export function wireModels() {
  const el = document.getElementById("model");
  if (!el) return;
  const tick = async () => {
    /** @type {ModelStatus | null} */
    let s = null;
    try {
      const r = await fetch("/router/models", { cache: "no-store" });
      if (r.ok) s = await r.json();
    } catch { /* the router is down: hide the line */ }
    const line = modelLine(s);
    el.hidden = !line;
    if (line) {
      el.textContent = line.text;
      el.title = line.title;
      el.classList.toggle("busy", line.busy);
    }
  };
  tick();
  setInterval(tick, 2000);
}
