// @ts-check
/**
 * What the router says of itself, and what the page reads out of it. The parts
 * are bin/router/web/live.py's. Every function is pure.
 */

/** @typedef {{ id: number, busy: boolean, phase: "idle" | "reading" | "generating",
 *              prompt: number, done: number, cached: number, decoded: number,
 *              whole: number | null, limit?: number | null,
 *              pp_rate: number | null, tg_rate: number | null }} Slot */
/** @typedef {{ name: string, url: string, model: string | null, slots: number, n_ctx: number | null,
 *              busy: number, up: boolean, served: number, active: number, draining: boolean,
 *              down_reason: string | null, prefill: boolean | string[], generate: boolean | string[],
 *              node: number | null, stats?: { accept?: number }, slots_detail?: Slot[] }} Backend */
/** Times are unix seconds on the router's clock. `hold_seconds` is the default card hold
 * length. `usual_swap` is the median swap to each model, in seconds.
 * @typedef {{ models: string[], loaded: string, swap_to: string | null, held: string | null,
 *              swap_since: number | null, hold_since: number | null, hold_until: number | null,
 *              hold_seconds: number, usual_swap: Record<string, number>, running: number,
 *              card_time: number, idle: number, next: string | null, closes_in: number | null,
 *              waiting: Record<string, number>, oldest_wait: Record<string, number> }} Card */
/** @typedef {{ conv: string, since: number, waited: number, tokens: number, waiting_on: string,
 *              backend: string | null }} Waiter */
/** @typedef {{ conv: string, stage: string, backend: string | null, slot: number | null }} FlowRow */
/** @typedef {FlowRow & { at: number }} FlowEvent */
/** @typedef {{ backends: Backend[], models?: { name: string, default: boolean }[], card?: Card,
 *              flow?: { live: FlowRow[], log: FlowEvent[] }, waiting?: number,
 *              waiting_detail?: Waiter[] }} Now */
/** @typedef {{ conv: string, at: number, started: string, took: number, waited: number,
 *              read: number | null, reused: number | null, gen_n?: number, tg?: number,
 *              backend: string, serving?: string, slot?: number, model?: string }} Request */
/** @typedef {{ did: string, name: string, at: number, backend: string, slot: number, bytes: number }} FileMove */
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
/** @typedef {{ name?: string, disk?: { copies: Budget, openings: Budget, files: CacheFile[] } }} Kept */
/** @typedef {Kept & { models?: Kept[] }} Caches */
/** @typedef {{ build?: string, system_info?: string, n_ctx?: number, n_batch?: number,
 *              n_ubatch?: number, n_slots?: number }} Config */
/** `link` is the page's own: whether the stream is open.
 * @typedef {{ link: boolean, now: Now, turns: { recent_requests?: Request[], recent_files?: FileMove[] }, machine: Machine,
 *             history: History, caches: Caches, settings: Record<string, Config> }} Said */

/** @typedef {{ name: string, backends: Backend[], ctx: number | null, on: boolean,
 *              coming: boolean, reserved: boolean, waiting: number }} Model */

/** The models, and which one has the card. A router with one model lists none:
 * then the backends are its own, and it is always on.
 * @param {Now} now @returns {Model[]} */
export function modelsOf({ models, backends, card }) {
  const names = models?.map((m) => m.name) ?? [backends.find((be) => be.model)?.model ?? "model"];
  return names.map((name) => {
    const own = models ? backends.filter((be) => be.model === name) : backends;
    return { name, backends: own,
      ctx: Math.max(0, ...own.map((be) => be.n_ctx ?? 0)) || null,
      on: card ? card.loaded === name && !card.swap_to : own.some((be) => be.up),
      coming: card?.swap_to === name,
      reserved: card?.held === name,
      waiting: card?.waiting[name] ?? 0 };
  });
}

/** What a model does with the card, and the mode that gives the word its colour.
 * @param {Model} m @param {Now} now */
export function modelState(m, now) {
  const down = m.on && !m.reserved && !m.backends.some((be) => be.up);
  const word = m.coming ? "Loading" : m.reserved ? "Reserved" : !m.on ? "Off" : down ? "Down" : now.card ? "On card" : "On";
  return { word, mode: down ? "down" : m.on || m.coming ? "hold" : "idle" };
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

const WORDS = { swap: "Swapping", write: "Writing", read: "Reading", hold: "Reserved", down: "Down", idle: "Idle" };

/** What the card does now, in one word. A reserved card is not down while its
 * backends are away: a benchmark stops and starts them.
 * @param {Now} now @returns {State} */
export function stateOf(now) {
  const { card } = now;
  const models = modelsOf(now), turns = turnsOf(now);
  const writers = turns.filter((t) => t.writing), readers = turns.filter((t) => !t.writing);
  const model = card ? models.find((m) => m.name === (card.swap_to ?? card.loaded)) : models.find((m) => m.on);
  const own = (model ?? models[0]).backends;
  /** @type {Mode} */
  const mode = card?.swap_to ? "swap"
    : writers.length ? "write"
    : readers.length ? "read"
    : card?.held ? "hold"
    : own.some((be) => be.up) ? "idle" : "down";
  return { mode, word: WORDS[mode], model: (model ?? models[0]).name, turns,
    rate: mode === "write" ? sumRates(writers) : mode === "read" ? sumRates(readers) : null,
    reason: mode === "down" ? own.find((be) => be.down_reason)?.down_reason ?? null : null };
}

/** @typedef {{ key: string, what: string, count: number, waited: number, tokens: number | null, why: string }} Waiting */

/** @type {Record<string, string>} */
const WHY = { turn: "previous turn", big: "too large", pinned: "slot busy", prefill: "slot busy" };

/** The turns with no slot yet, then the models with turns that wait for the card.
 * @param {Now} now @returns {Waiting[]} */
export function waitingOf({ waiting_detail = [], card }) {
  const turns = waiting_detail.map((w) => ({ key: `${w.conv} ${w.since}`, what: w.conv, count: 1,
    waited: w.waited, tokens: w.tokens, why: WHY[w.waiting_on] ?? w.waiting_on }));
  const models = (card?.models ?? []).filter((m) => card?.waiting[m]).map((m) => ({ key: m, what: m,
    count: card?.waiting[m] ?? 0, waited: card?.oldest_wait[m] ?? 0, tokens: null,
    why: card?.swap_to === m ? "loading" : "card busy" }));
  return [...turns, ...models];
}

/** @typedef {{ sofar: number, usual: number | null, share: number }} Swap */

/** How far the swap is, against the time one to that model usually takes.
 * @param {Card | undefined} card @param {number | null} usual seconds
 * @param {number} at the router's clock, in unix seconds @returns {Swap | null} */
export function swapOf(card, usual, at) {
  if (!card?.swap_to) return null;
  const sofar = Math.max(0, at - (card.swap_since ?? at));
  return { sofar, usual, share: usual ? Math.min(1, sofar / usual) : 0 };
}

/** How a turn started. The router and its event log call an opening a saved prompt.
 * @param {string} started */
export const startName = (started) => (started === "saved prompt" ? "opening" : started);
