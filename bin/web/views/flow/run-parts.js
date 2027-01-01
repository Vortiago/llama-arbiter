// @ts-check
// What each stretch of one turn was, on the time axis: its waits, each with its
// reason, its read and its write. A stretch no step names is "gap". No DOM.

/** @typedef {import("../../lib/turns.js").Turn} Turn */
/** `why` is a key of WAITS for a wait, and null for a read or a write.
 * @typedef {{ stage: "wait" | "read" | "write", why: string | null, from: number, to: number }} Part */
/** A swap of the card, on the router's clock. @typedef {{ from: number, to: number }} Swap */

/** What each wait was, in the router's words. @type {Readonly<Record<string, string>>} */
export const WAITS = Object.freeze({ turn: "previous turn", prefill: "slot busy", card: "card busy", swap: "swap",
  down: "backend down", big: "too large", copy: "copy", save: "save", recall: "recall", opening: "opening",
  gap: "not recorded" });

/** @type {Record<string, Part["stage"]>} */
const STAGES = { queued: "wait", prefill: "read", generate: "write" };

/** The steps, each until the next. A queued step of an older router names no reason: its
 * request's reason stands in. @param {Turn} turn @param {number} at @returns {Part[]} */
function stepped({ stage, steps, request }, at) {
  /** @type {Part[]} */ const parts = [];
  for (const { stage: step, at: when, why } of steps) {
    const last = parts[parts.length - 1];
    if (step !== "done" && !(step in STAGES)) continue;
    if (last) last.to = when;
    if (step === "done") break;
    const kind = STAGES[step];
    const reason = kind !== "wait" ? null : why === undefined ? request?.waited_on ?? "gap" : why ?? "gap";
    // A new reason is a new part. The log notes one only when it changes.
    parts.push({ stage: kind, why: reason, from: when, to: when });
  }
  if (parts.length && stage !== "done") parts[parts.length - 1].to = at;
  return parts;
}

/** [from, to) of each part `where` takes becomes a wait of `why`.
 * @param {Part[]} parts @param {number} from @param {number} to @param {string} why
 * @param {(p: Part) => boolean} where @returns {Part[]} */
function paint(parts, from, to, why, where) {
  return parts.flatMap((p) => {
    if (!where(p) || to <= p.from || from >= p.to) return [p];
    const a = Math.max(from, p.from), b = Math.min(to, p.to);
    return [...(a > p.from ? [{ ...p, to: a }] : []), { stage: /** @type {const} */ ("wait"), why, from: a, to: b },
      ...(b < p.to ? [{ ...p, from: b }] : [])];
  });
}

/** The time of a stage past what the engine says it took is a gap: before the read, after the write.
 * @param {Part[]} parts @param {"read" | "write"} stage @param {number | null | undefined} ms @returns {Part[]} */
function beyond(parts, stage, ms) {
  const own = parts.filter((p) => p.stage === stage);
  let left = own.reduce((n, p) => n + p.to - p.from, 0) - (ms ?? Infinity) / 1000;
  for (const p of stage === "read" ? own : [...own].reverse()) {
    if (left <= 0) break;
    const take = Math.min(left, p.to - p.from);
    parts = stage === "read" ? paint(parts, p.from, p.from + take, "gap", (q) => q === p)
      : paint(parts, p.to - take, p.to, "gap", (q) => q === p);
    left -= take;
  }
  return parts;
}

/** The parts of one turn. `swaps` are the card's. @param {Turn} turn @param {number} at the router's clock
 * @param {Swap[]} swaps @returns {Part[]} */
export function partsOf(turn, at, swaps) {
  const { request } = turn;
  let parts = stepped(turn, at);
  if (!parts.length) return parts;
  const arrived = request?.arrived;
  if (arrived != null && arrived < parts[0].from) parts.unshift({ stage: "wait", why: "gap", from: arrived, to: parts[0].from });
  for (const [why, from, to] of request?.spans ?? []) parts = paint(parts, from, to, why, (p) => p.stage !== "write");
  for (const s of swaps) parts = paint(parts, s.from, s.to, "swap", (p) => p.why === "card");
  if (turn.stage !== "done") return parts;
  return beyond(beyond(parts, "read", request?.pre_ms), "write", request?.gen_ms);
}
