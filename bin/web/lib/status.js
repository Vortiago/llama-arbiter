// @ts-check
/**
 * What the router says of itself, and what the page reads out of it. The parts
 * are bin/router/web/live.py's. Every function is pure.
 */

/** `turn` is the router's number for the turn in the slot, or null.
 * @typedef {{ id: number, busy: boolean, phase: "idle" | "reading" | "generating", turn?: number | null,
 *              prompt: number, done: number, cached: number, decoded: number,
 *              whole: number | null, limit?: number | null,
 *              pp_rate: number | null, tg_rate: number | null }} Slot */
/** @typedef {{ name: string, url: string, model: string | null, slots: number, n_ctx: number | null,
 *              busy: number, up: boolean, served: number, active: number, draining: boolean,
 *              down_reason: string | null, prefill: boolean | string[], generate: boolean | string[],
 *              node: number | null, engine?: string, stats?: { accept?: number }, slots_detail?: Slot[],
 *              park_min_tokens?: number, park_min_new_tokens?: number }} Backend */
/** Times are unix seconds on the router's clock. `hold_seconds` is the default card hold
 * length. `usual_swap` is the median swap to each model, in seconds.
 * @typedef {{ models: string[], loaded: string, swap_to: string | null, held: string | null,
 *              swap_since: number | null, hold_since: number | null, hold_until: number | null,
 *              hold_seconds: number, usual_swap: Record<string, number>, running: number,
 *              card_time: number, idle: number, next: string | null, closes_in: number | null,
 *              waiting: Record<string, number>, oldest_wait: Record<string, number> }} Card */
/** Each part of a turn names `turn`, the router's number for it. The number is
 * unique while the router runs, and counts from 1 again after a restart.
 * @typedef {{ conv: string, turn: number, since: number, waited: number, tokens: number, waiting_on: string,
 *              backend: string | null }} Waiter */
/** @typedef {{ conv: string, turn: number | null, stage: string, kind?: string | null,
 *              backend: string | null, slot: number | null }} FlowRow */
/** @typedef {FlowRow & { at: number }} FlowEvent */
/** `backends` names the model's backends.
 * @typedef {{ name: string, default: boolean, backends: string[], up: boolean }} ModelEntry */
/** @typedef {{ backends: Backend[], models: ModelEntry[], card?: Card,
 *              flow?: { live: FlowRow[], log: FlowEvent[] }, waiting?: number,
 *              waiting_detail?: Waiter[] }} Now */
/** @typedef {{ conv: string, turn: number | null, at: number, started: string, took: number, waited: number,
 *              read: number | null, reused: number | null, gen_n?: number, tg?: number,
 *              backend: string, serving?: string, slot?: number, model?: string }} Request */
/** @typedef {{ did: string, name: string, turn: number | null, at: number, backend: string, slot: number,
 *              bytes: number }} FileMove */
/** @typedef {{ done: (number | null)[], cur: number | null }} Series */
/** @typedef {{ load?: Record<string, Series> }} History */
/** @typedef {{ path: string, total: number, free: number }} Mount */
/** @typedef {{ id: number, cpu: number | null, total?: number | null, free?: number | null,
 *              cache?: number | null }} Node */
/** Bytes a second. @typedef {{ path: string, read: number | null, write: number | null }} Disk */
/** @typedef {{ nodes?: Node[], disks?: Disk[], gpu?: { util: number, vram_used: number, vram_total: number } | null,
 *              mounts: Record<string, Mount[]> }} Machine */
/** @typedef {{ name: string, kind: string, bytes: number, loads?: number, conv?: string,
 *              used?: number | null, parked_at?: number | null }} CacheFile */
/** @typedef {{ count: number, bytes: number, budget: number }} Budget */
/** @typedef {{ name: string, disk?: { copies: Budget, openings: Budget, files: CacheFile[] } }} Kept */
/** @typedef {{ models: Kept[] }} Caches */
/** @typedef {{ build?: string, system_info?: string, n_ctx?: number, n_batch?: number,
 *              n_ubatch?: number, n_slots?: number }} Config */
/** `link` and `clock` are the page's own: whether the stream is open, and a
 * redraw for the clock alone. Listeners read the time from `routerNow()` (lib/feed.js).
 * @typedef {{ link: boolean, clock: number, now: Now, turns: { recent_requests?: Request[], recent_files?: FileMove[] }, machine: Machine,
 *             history: History, caches: Caches, settings: Record<string, Config> }} Said */

/** @typedef {{ name: string, backends: Backend[], ctx: number | null }} Model */

/** The models and their backends. Where each model is on the card is lib/card.js's.
 * @param {Now} now @returns {Model[]} */
export function modelsOf({ models, backends }) {
  return models.map(({ name, backends: names }) => {
    const own = backends.filter((be) => names.includes(be.name));
    return { name, backends: own, ctx: ctxOf(own) };
  });
}

/** A model's context. A stopped backend says 0, so the settings it last ran
 * with stand in for it.
 * @param {Backend[]} backends @param {Record<string, Config>} [settings] @returns {number | null} */
export function ctxOf(backends, settings = {}) {
  return Math.max(0, ...backends.map((be) => be.n_ctx || settings[be.name]?.n_ctx || 0)) || null;
}

/** What one busy slot does. `turn` is the router's number for the turn in it, or null.
 * @typedef {{ backend: string, slot: number, turn: number | null, model: string | null, writing: boolean,
 *              total: number, cached: number, read: number, left: number, written: number,
 *              limit: number | null, rate: number | null, accept: number | null }} Work */

/** The busy slots. A backend that stopped answering keeps the slots of its
 * last answer, so only one that is up counts.
 * @param {Now} now @returns {Work[]} */
export function workOf({ backends }) {
  return backends.filter((be) => be.up).flatMap((be) =>
    (be.slots_detail ?? []).filter((slot) => slot.busy).map((slot) => {
      const writing = slot.phase === "generating";
      return { backend: be.name, slot: slot.id, turn: slot.turn ?? null, model: be.model, writing,
        total: slot.whole ?? slot.cached + slot.done + slot.prompt,
        cached: slot.cached, read: slot.done, left: slot.prompt,
        written: slot.decoded, limit: slot.limit ?? null,
        rate: writing ? slot.tg_rate : slot.pp_rate,
        accept: be.stats?.accept || null };
    }));
}

/** @typedef {{ key: string, conv: string, model: string | null, writing: boolean, total: number,
 *              cached: number, read: number, left: number, written: number, limit: number | null,
 *              rate: number | null, accept: number | null }} Turn */

/** The turns in a slot. A backend that stopped answering keeps the slots of its
 * last answer, so only one that is up counts.
 * @param {Now} now @returns {Turn[]} */
export function turnsOf({ backends, flow }) {
  return backends.filter((be) => be.up).flatMap((be) =>
    (be.slots_detail ?? []).filter((slot) => slot.busy).map((slot) => {
      const writing = slot.phase === "generating";
      const row = flow?.live.find((r) => r.backend === be.name && r.slot === slot.id);
      return { key: `${be.name}:${slot.id}`, conv: row?.conv ?? "", model: be.model, writing,
        total: slot.whole ?? slot.cached + slot.done + slot.prompt,
        cached: slot.cached, read: slot.done, left: slot.prompt,
        written: slot.decoded, limit: slot.limit ?? null,
        rate: writing ? slot.tg_rate : slot.pp_rate,
        accept: be.stats?.accept || null };
    }));
}

/** @param {Turn[]} turns @returns {number | null} */
function sumRates(turns) {
  const known = turns.flatMap((t) => (t.rate == null ? [] : [t.rate]));
  return known.length ? known.reduce((a, b) => a + b, 0) : null;
}

/** @typedef {"swap" | "write" | "read" | "hold" | "drain" | "down" | "idle"} Mode */
/** @typedef {{ mode: Mode, word: string, model: string, rate: number | null,
 *              reason: string | null, turns: Turn[] }} State */

const WORDS = { swap: "Swapping", write: "Writing", read: "Reading", hold: "Held", down: "Down", idle: "Idle" };

/** What the card does now, in one word. A held card is not down while its
 * backends are away: a benchmark stops and starts them.
 * @param {Now} now @param {import("./card.js").Reading} card @returns {State} */
export function stateOf(now, card) {
  const turns = turnsOf(now);
  const writers = turns.filter((t) => t.writing), readers = turns.filter((t) => !t.writing);
  const own = card.models.find((m) => m.name === card.model);
  /** @type {Mode} */
  const mode = card.swap ? "swap"
    : writers.length ? "write"
    : readers.length ? "read"
    : card.hold ? "hold"
    : own && own.mode !== "down" ? "idle" : "down";
  return { mode, word: WORDS[mode], model: card.model, turns,
    rate: mode === "write" ? sumRates(writers) : mode === "read" ? sumRates(readers) : null,
    reason: mode === "down" ? own?.backends.find((be) => be.down_reason)?.down_reason ?? null : null };
}

/** @typedef {{ key: string, what: string, count: number, waited: number, tokens: number | null, why: string }} Waiting */

/** @type {Record<string, string>} */
const WHY = { turn: "previous turn", big: "too large", pinned: "slot busy", prefill: "slot busy" };

/** The turns with no slot yet, then the models with turns that wait for the card.
 * @param {Now} now @param {import("./card.js").Reading} card @returns {Waiting[]} */
export function waitingOf({ waiting_detail = [] }, card) {
  const turns = waiting_detail.map((w) => ({ key: `${w.conv} ${w.since}`, what: w.conv, count: 1,
    waited: w.waited, tokens: w.tokens, why: WHY[w.waiting_on] ?? w.waiting_on }));
  const models = card.models.filter((m) => m.waiting).map((m) => ({ key: m.name, what: m.name,
    count: m.waiting, waited: m.waited, tokens: null, why: m.why ?? "" }));
  return [...turns, ...models];
}
