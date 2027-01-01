// @ts-check
// The chat's messages, kept in this browser alone.

/** `model`: the one it asked for, on a reply. Older replies name it in `stats`.
 * @typedef {import("./completion.js").Message & { stats?: string, model?: string }} Line */

const KEY = "arbiter-chat";

/** @returns {Line[]} */
export function readThread() {
  try {
    const kept = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(kept) ? kept : [];
  } catch {
    return [];
  }
}

/** A full or forbidden storage costs the chat its memory, not its reply.
 * @param {Line[]} thread */
export function keepThread(thread) {
  try { localStorage.setItem(KEY, JSON.stringify(thread)); } catch (err) { console.warn(err); }
}
