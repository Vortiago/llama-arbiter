// @ts-check
/**
 * One record for each turn. The router names each turn's number on its slot,
 * its flow rows, its request row and its file moves, and this joins them by
 * that number. It is the only join of those parts. Pure.
 */
import { moveOf, startOf } from "./kinds.js";
import { workOf } from "./status.js";

/** @typedef {import("./status.js").Said} Said */
/** @typedef {import("./status.js").Work} Work */
/** @typedef {import("./status.js").Request} Request */
/** @typedef {import("./status.js").FileMove} FileMove */
/** @typedef {import("./status.js").FlowEvent} FlowEvent */
/** @typedef {"waiting" | "prefill" | "generate" | "done"} Stage */
/** @typedef {{ backend: string, slot: number }} Place */
/** @typedef {{ stage: string, at: number }} Step */
/** `since`: when it got its first slot. `waited`: how long before that. `started`:
 * what it extended instead of reading, or null while it has no slot. `places`: the
 * slots it ran in, in order. `steps`: its flow log, oldest first. `work`: its busy
 * slot now. `files`: its file moves, newest first. `saved`: the bytes of its copy.
 * @typedef {{ id: number, conv: string, kind: string | null, stage: Stage, since: number | null,
 *             waited: number | null, started: string | null, places: Place[], steps: Step[],
 *             work: Work | null, request: Request | null, files: FileMove[], saved: number | null }} Turn */

/** @type {Record<string, Stage>} */
const STAGES = { queued: "waiting", prefill: "prefill", "generate-queue": "waiting", generate: "generate" };

/** @param {Place[]} places @param {{ backend: string | null, slot: number | null }} row */
function addPlace(places, { backend, slot }) {
  if (backend == null || slot == null) return;
  if (!places.some((p) => p.backend === backend && p.slot === slot)) places.push({ backend, slot });
}

/** Every turn the feed names, newest first.
 * @param {{ now: Said["now"], turns?: Said["turns"] }} said @returns {Turn[]} */
export function turnsOf({ now, turns = {} }) {
  const live = now.flow?.live ?? [], log = now.flow?.log ?? [], work = workOf(now);
  const requests = turns.recent_requests ?? [], files = turns.recent_files ?? [];
  const ids = new Set([...live, ...log, ...work, ...requests, ...files].flatMap((p) => (p.turn == null ? [] : [p.turn])));
  return [...ids].sort((a, b) => b - a).map((id) => {
    const row = live.find((r) => r.turn === id);
    // The log is newest first. Reversed, a stable sort keeps two steps of one moment in order.
    const events = log.filter((r) => r.turn === id).reverse().sort((a, b) => a.at - b.at);
    const request = requests.find((r) => r.turn === id) ?? null;
    const own = files.filter((f) => f.turn === id);
    const slot = work.find((w) => w.turn === id) ?? null;
    const first = (/** @type {string} */ stage) => events.find((e) => e.stage === stage)?.at ?? null;
    const since = first("prefill"), queued = first("queued");
    /** @type {Place[]} */ const places = [];
    for (const e of events) addPlace(places, e);
    if (row) addPlace(places, row);
    if (request) addPlace(places, { backend: request.serving ?? null, slot: request.slot ?? null });
    return { id, conv: row?.conv ?? request?.conv ?? events[0]?.conv ?? "",
      kind: row?.kind ?? events.find((e) => e.kind)?.kind ?? null,
      stage: row ? STAGES[row.stage] ?? "waiting" : "done",
      since, waited: request?.waited ?? (since != null && queued != null ? since - queued : null),
      started: request?.started ?? (slot && startOf(own.find((f) => moveOf(f.did)?.toCard), slot.cached)),
      places, steps: events.map(({ stage, at }) => ({ stage, at })), work: slot, request, files: own,
      saved: own.find((f) => moveOf(f.did)?.toCard === false)?.bytes ?? null };
  });
}

/** The turns that ended, the last to end first. A turn's request row is written when it ends.
 * @param {{ now: Said["now"], turns?: Said["turns"] }} said @returns {(Turn & { request: Request })[]} */
export const endedOf = (said) => turnsOf(said)
  .flatMap((t) => (t.request ? [{ ...t, request: t.request }] : []))
  .sort((a, b) => b.request.at - a.request.at);
