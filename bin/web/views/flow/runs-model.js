// @ts-check
// The last turns on one time axis, from each turn record's steps. No DOM.

/** @typedef {import("../../lib/turns.js").Turn} Turn */
/** @typedef {import("../../lib/status.js").Request} Request */
/** @typedef {{ stage: "wait" | "read" | "write", from: number, to: number }} Part */
/** `key` is the turn's number. @typedef {{ key: string, conv: string, from: number, to: number, parts: Part[],
 *             request: Request | null }} Run */

/** @type {Record<string, Part["stage"]>} */
const STAGES = { queued: "wait", prefill: "read", "generate-queue": "wait", generate: "write" };
const LONGEST = 40 * 60, SHORTEST = 60, LANES = 8;       // seconds, seconds, conversations

/** A turn that runs goes on until `at`. @param {Turn} turn @param {number} at @returns {Run[]} */
function runOf({ id, conv, stage, steps, request }, at) {
  /** @type {Part[]} */ const parts = [];
  for (const { stage: step, at: when } of steps) {
    const last = parts[parts.length - 1];
    if (step !== "done" && !(step in STAGES)) continue;
    if (last) last.to = when;
    if (step === "done") break;
    parts.push({ stage: STAGES[step], from: when, to: when });
  }
  if (!parts.length) return [];
  if (stage !== "done") parts[parts.length - 1].to = at;
  return [{ key: String(id), conv, from: parts[0].from, to: parts[parts.length - 1].to, parts, request }];
}

/** @param {Turn[]} turns @param {number} at the router's clock
 * @returns {{ from: number, to: number, lanes: { conv: string, runs: Run[] }[] }} */
export function runsOf(turns, at) {
  const all = turns.flatMap((t) => runOf(t, at)).sort((a, b) => a.from - b.from);
  const to = Math.max(0, ...all.map((r) => r.to));
  const recent = all.filter((r) => r.to > to - LONGEST);
  const latest = [...new Set(recent.map((r) => r.conv).reverse())].slice(0, LANES);
  const seen = recent.filter((r) => latest.includes(r.conv));
  const from = Math.min(to - SHORTEST, Math.max(to - LONGEST, Math.min(...seen.map((r) => r.from))));
  const lanes = [...new Set(seen.map((r) => r.conv))].map((conv) => ({ conv, runs: seen.filter((r) => r.conv === conv) }));
  return { from, to, lanes };
}
