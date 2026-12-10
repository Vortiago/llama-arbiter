// @ts-check
// The model gate's line in the header: the model that holds the card, the
// requests waiting for the other one, a swap in progress. The gate (bin/gate)
// answers /gate/json; a router without a gate answers 404 and the line stays
// hidden.

/** @typedef {{ from: string, to: string, ok: boolean, seconds: number, at: string, error: string | null }} Swap */
/** @typedef {{ loaded: string, models: Record<string, string>, swapping: boolean,
 *   swap_to: string | null, waiting: Record<string, number>,
 *   oldest_wait: Record<string, number>, running: number, max_wait: number,
 *   swaps: Swap[] }} GateStatus */

/** @param {GateStatus | null} s
 * @returns {{ text: string, title: string, busy: boolean } | null} */
export function gateLine(s) {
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

/** Fill `<span id="model">` from /gate/json every two seconds. */
export function wireGate() {
  const el = document.getElementById("model");
  if (!el) return;
  const tick = async () => {
    /** @type {GateStatus | null} */
    let s = null;
    try {
      const r = await fetch("/gate/json", { cache: "no-store" });
      if (r.ok) s = await r.json();
    } catch { /* the gate is down or absent: hide the line */ }
    const line = gateLine(s);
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
