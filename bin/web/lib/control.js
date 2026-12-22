// @ts-check
// The router's switches: hold, release, drain, resume.

/** Why a switch was refused. A drain answers with its report instead of an error.
 * @param {number} status @param {any} said the reply's body, or null */
export function faultOf(status, said) {
  if (said && "quiet" in said) return said.quiet ? `${said.left} caches not saved` : "still busy";
  return said?.error?.message ?? `HTTP ${status}`;
}

/** Throw a switch, and say what was wrong. The router answers when the work is
 * done: a hold after its swap, a drain after the last turn. The live stream shows
 * the change before that. No signal: leaving the view does not call the work off.
 * @param {string} path under /router/ @returns {Promise<string>} "" when it went well */
export async function control(path) {
  try {
    const reply = await fetch(`/router/${path}`, { method: "POST" });
    return reply.ok ? "" : faultOf(reply.status, await reply.json().catch(() => null));
  } catch (err) {
    return String(/** @type {Error} */ (err).message);
  }
}
