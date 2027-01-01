// @ts-check
/**
 * What the router says of itself, and what the page reads out of it. The parts
 * are bin/router/web/live.py's. Every function is pure.
 */
import { inModelOrder } from "./model-order.js";
import { markFor } from "./model-mark.js";
import { chipOf } from "./model-chip.js";

/** `turn` is the router's number for the turn in the slot, or null.
 * @typedef {{ id: number, busy: boolean, phase: "idle" | "reading" | "generating", turn?: number | null,
 *              prompt: number, done: number, cached: number, decoded: number,
 *              whole: number | null, limit?: number | null,
 *              pp_rate: number | null, tg_rate: number | null }} Slot */
/** `model` names the model as `models` does. `state` is what the engine says of itself
 * (ready, working, failed, releasing, released, taking), null when it did not answer.
 * @typedef {{ name: string, url: string, model: string, slots: number, n_ctx: number | null,
 *              busy: number, up: boolean, served: number, active: number, draining: boolean,
 *              down_reason: string | null, engine?: string, state?: string | null, stats?: { accept?: number },
 *              slots_detail?: Slot[], park_min_tokens?: number, park_min_new_tokens?: number }} Backend */
/** Times are unix seconds on the router's clock. `hold_seconds` is the default card hold
 * length. `usual_swap` is the median swap to each model, in seconds. `swaps`: the last
 * ones that ended, oldest first.
 * @typedef {{ models: string[], loaded: string, swap_to: string | null, held: string | null,
 *              swap_since: number | null, hold_since: number | null, hold_until: number | null,
 *              hold_seconds: number, usual_swap: Record<string, number>, running: number,
 *              card_time: number, next: string | null, closes_in: number | null,
 *              waiting: Record<string, number>, oldest_wait: Record<string, number>,
              swaps?: { from: string, to: string, since: number, until: number, ok: boolean }[] }} Card */
/** Each part of a turn names `turn`, the router's number for it. The number is
 * unique while the router runs, and counts from 1 again after a restart. `asked` is the
 * model it asked for: a served model's name, or "current". `model` is the one it runs on.
 * @typedef {{ conv: string, turn: number, since: number, waited: number, tokens: number,
 *              waiting_on: string, asked?: string | null, model?: string }} Waiter */
/** `started` is on a live row alone: how its turn started, null until its cache is in its slot.
 * `conv` is null for a turn that names no conversation. `why` is why a queued turn waits
 * (lib/status.js WHY), null before the router knows. `client` is the client program.
 * @typedef {{ conv: string | null, turn: number | null, stage: string, kind?: string | null,
 *              backend: string | null, slot: number | null, started?: string | null,
 *              asked?: string | null, model?: string, effort?: string | null, client?: string | null,
 *              why?: string | null }} FlowRow */
/** @typedef {FlowRow & { at: number }} FlowEvent */
/** The engine's effort levels, rising, its default, and the level each client level ends as
 * after the router and the engine. A null level is refused.
 * @typedef {{ levels: string[], default: string | null, ends: [string, string | null][] }} Effort */
/** `backends` names the model's backends. `colour` is the router's name for it, null past the eighth model.
 * `effort` is null when no engine of the model says its levels.
 * @typedef {{ name: string, default: boolean, colour: string | null, backends: string[], up: boolean,
 *             effort?: Effort | null }} SentModel */
/** As the page keeps it: with the mark of its colour (lib/model-mark.js).
 * @typedef {SentModel & { mark: import("./model-mark.js").Mark | null }} ModelEntry */
/** @typedef {{ backends: Backend[], card?: Card, flow?: { live: FlowRow[] }, waiting?: number,
 *              waiting_detail?: Waiter[] }} NowFields */
/** @typedef {NowFields & { models: SentModel[] }} SentNow */
/** The models are by name, each with its mark. @typedef {NowFields & { models: ModelEntry[] }} Now */
/** `arrived`: when the request came. `spans`: the named parts before its read, [why, from, to].
 * `pre_ms` and `gen_ms`: what the engine says its read and its write took.
 * @typedef {{ conv: string, turn: number | null, at: number, started: string, took: number, waited: number,
 *              read: number | null, reused: number | null, gen_n?: number, tg?: number,
 *              pre_ms?: number, gen_ms?: number, waited_on?: string | null,
 *              backend: string, slot?: number, model?: string, asked?: string | null,
 *              reasoning_effort?: string | null, client?: string | null,
 *              arrived?: number, spans?: [string, number, number][] }} Request */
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
/** What arbiter-engine says it runs with, from its last take. Bytes are bytes.
 * @typedef {{ build?: { version: string, commit?: string }, last_failure?: { text: string, time: number },
 *              model?: string, context?: number, backend?: string,
 *              memory?: { card_bytes?: number, ram_bytes?: number, computer_ram_bytes?: number },
 *              model_file?: { bytes?: number, files?: number }, options?: [string, string][],
 *              layers?: number, prompt_part?: number, parts_at_once?: number, halves_from?: number | null,
 *              workers_per_node?: number[], experts_on_card?: { count: number, bytes: number },
 *              expert_bytes_per_node?: number[] }} EngineSettings */
/** From the backend's log, and `engine` from the engine itself.
 * @typedef {{ build?: string, system_info?: string, n_ctx?: number, n_batch?: number,
 *              n_ubatch?: number, n_slots?: number, engine?: EngineSettings }} Config */
/** The turns of the last `turns_keep` seconds, each whole. `flow_log` is their steps, newest first.
 * @typedef {{ recent_requests?: Request[], recent_files?: FileMove[], flow_log?: FlowEvent[],
 *             turns_keep: number }} Turns */
/** `link` and `clock` are the page's own: whether the stream is open, and a
 * redraw for the clock alone. Listeners read the time from `routerNow()` (lib/feed.js).
 * @typedef {{ link: boolean, clock: number, now: Now, turns: Turns, machine: Machine,
 *             history: History, caches: Caches, settings: Record<string, Config> }} Said */

/** @typedef {{ name: string, backends: Backend[], ctx: number | null, mark: import("./model-mark.js").Mark | null }} Model */

/** `now` as the page keeps it, read once as it comes: its models by name, each with its mark.
 * @param {SentNow} now @returns {Now} */
export const nowOf = (now) => ({ ...now,
  models: inModelOrder(now.models, (m) => m.name).map((m) => ({ ...m, mark: markFor(m.colour) })) });

/** The models, their backends and marks. Where each model is on the card is lib/card.js's.
 * @param {Now} now @returns {Model[]} */
export function modelsOf({ models, backends }) {
  return models.map(({ name, backends: names, mark }) => {
    const own = backends.filter((be) => names.includes(be.name));
    return { name, backends: own, ctx: ctxOf(own), mark };
  });
}

/** A model's context. A stopped backend says 0, so the settings it last ran
 * with stand in for it.
 * @param {Backend[]} backends @param {Record<string, Config>} [settings] @returns {number | null} */
export function ctxOf(backends, settings = {}) {
  const last = (/** @type {Backend} */ be) => settings[be.name]?.engine?.context || settings[be.name]?.n_ctx || 0;
  return Math.max(0, ...backends.map((be) => be.n_ctx || last(be))) || null;
}

/** What one busy slot does. `turn` is the router's number for the turn in it, or null.
 * @typedef {{ backend: string, slot: number, turn: number | null, model: string, writing: boolean,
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

/** @param {Work[]} work @returns {number | null} */
function sumRates(work) {
  const known = work.flatMap((w) => (w.rate == null ? [] : [w.rate]));
  return known.length ? known.reduce((a, b) => a + b, 0) : null;
}

/** @typedef {import("./modes.js").Mode} Mode */
/** @typedef {{ mode: Mode, word: string, model: string, rate: number | null,
 *              reason: string | null, work: Work[] }} State */

const WORDS = { swap: "Swapping", write: "Writing", read: "Reading", hold: "Held", down: "Down", idle: "Idle" };

/** What the card does now, in one word. A held card is not down while its
 * backends are away: a benchmark stops and starts them.
 * @param {Now} now @param {import("./card.js").Reading} card @returns {State} */
export function stateOf(now, card) {
  const work = workOf(now);
  const writers = work.filter((w) => w.writing), readers = work.filter((w) => !w.writing);
  const own = card.models.find((m) => m.name === card.model);
  /** @type {Mode} */
  const mode = card.swap ? "swap"
    : writers.length ? "write"
    : readers.length ? "read"
    : card.hold ? "hold"
    : own && own.mode !== "down" ? "idle" : "down";
  return { mode, word: WORDS[mode], model: card.model, work,
    rate: mode === "write" ? sumRates(writers) : mode === "read" ? sumRates(readers) : null,
    reason: mode === "down" ? own?.backends.find((be) => be.down_reason)?.down_reason ?? null : null };
}

/** `mark` is the model's, and null for a turn. `chip` is a turn's model (lib/model-chip.js), null for a model.
 * @typedef {{ key: string, what: string, count: number, waited: number, tokens: number | null, why: string,
 *             mark: import("./model-mark.js").Mark | null, chip: import("./model-chip.js").Chip | null }} Waiting */

/** Why a turn waits, in the router's words. @type {Record<string, string>} */
export const WHY = { card: "card busy", turn: "previous turn", big: "too large", prefill: "slot busy", down: "backend down" };

/** The turns with no slot yet, then the models, by name, with turns that wait for the card.
 * @param {Now} now @param {import("./card.js").Reading} card @returns {Waiting[]} */
export function waitingOf({ waiting_detail = [], models: marked }, card) {
  const turns = waiting_detail.map((w) => ({ key: `turn ${w.turn}`, what: w.conv, count: 1,
    waited: w.waited, tokens: w.tokens, why: WHY[w.waiting_on] ?? w.waiting_on, mark: null, chip: chipOf(w, marked) }));
  const models = card.models.filter((m) => m.waiting).map((m) => ({ key: m.name, what: m.name,
    count: m.waiting, waited: m.waited, tokens: null, why: m.why ?? "", mark: m.mark, chip: null }));
  return [...turns, ...models];
}
