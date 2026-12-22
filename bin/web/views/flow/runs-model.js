// @ts-check
// The last turns on one time axis, from the router's log of stages. No DOM.

/** @typedef {import("../../lib/status.js").FlowEvent} FlowEvent */
/** @typedef {import("../../lib/status.js").Request} Request */
/** @typedef {{ stage: "wait" | "read" | "write", from: number, to: number }} Part */
/** @typedef {{ key: string, conv: string, from: number, to: number, parts: Part[] }} Run */

/** @type {Record<string, Part["stage"]>} */
const STAGES = { queued: "wait", prefill: "read", "generate-queue": "wait", generate: "write" };
const LONGEST = 40 * 60, SHORTEST = 60, LANES = 8;       // seconds, seconds, conversations
const SAME_END = 2;                                      // seconds between the log's end and the request's

/** @param {FlowEvent[]} log @param {Set<string>} live @param {number} at @returns {Run[]} from the oldest */
function allRuns(log, live, at) {
  /** @type {Map<string, Run>} */ const open = new Map();
  /** @type {Run[]} */ const runs = [];
  /** @param {string} conv @param {number} to */
  const close = (conv, to) => {
    const run = open.get(conv);
    if (!run) return;
    run.to = run.parts[run.parts.length - 1].to = to;
    open.delete(conv);
  };
  for (const { conv, stage, at: when } of [...log].reverse().sort((a, b) => a.at - b.at)) {
    if (stage === "done" || stage === "queued") close(conv, when);
    if (!(stage in STAGES)) continue;
    let run = open.get(conv);
    if (!run) {
      run = { key: `${conv} ${when}`, conv, from: when, to: when, parts: [] };
      open.set(conv, run);
      runs.push(run);
    }
    const last = run.parts[run.parts.length - 1];
    if (last) last.to = when;
    run.parts.push({ stage: STAGES[stage], from: when, to: when });
    run.to = when;
  }
  for (const conv of [...open.keys()]) if (live.has(conv)) close(conv, at);
  return runs;
}

/** @param {{ live: { conv: string }[], log: FlowEvent[] }} flow @param {number} at the router's clock
 * @returns {{ from: number, to: number, lanes: { conv: string, runs: Run[] }[] }} */
export function runsOf({ live, log }, at) {
  const all = allRuns(log, new Set(live.map((r) => r.conv)), at);
  const to = Math.max(0, ...all.map((r) => r.to));
  const recent = all.filter((r) => r.to > to - LONGEST);
  const latest = [...new Set(recent.map((r) => r.conv).reverse())].slice(0, LANES);
  const seen = recent.filter((r) => latest.includes(r.conv));
  const from = Math.min(to - SHORTEST, Math.max(to - LONGEST, Math.min(...seen.map((r) => r.from))));
  const lanes = [...new Set(seen.map((r) => r.conv))].map((conv) => ({ conv, runs: seen.filter((r) => r.conv === conv) }));
  return { from, to, lanes };
}

/** @param {Run} run @param {Request[]} requests @returns {Request | null} */
export const requestOf = (run, requests) =>
  requests.find((r) => r.conv === run.conv && Math.abs(r.at - run.to) < SAME_END) ?? null;
