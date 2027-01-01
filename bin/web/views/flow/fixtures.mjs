// @ts-check
// The feed sample (testing/feed.json), with the changes the tests of this view make.
import { feed } from "../../testing/feed.mjs";

const sample = feed();
/** Each conversation's turn has a number of its own, as the router gives it. */
const NUMBERS = new Map([["x/1", 1], ["y/2", 2]]);
/** @param {string} conv @returns {number} */
export const numberOf = (conv) => {
  if (!NUMBERS.has(conv)) NUMBERS.set(conv, NUMBERS.size + 1);
  return /** @type {number} */ (NUMBERS.get(conv));
};
export const slot = (over = {}) => ({ ...sample.now.backends[0].slots_detail[0], ...over });
export const backend = (over = {}) => ({ ...sample.now.backends[0], slots_detail: [slot()], ...over });
export const card = (over = {}) => ({ ...sample.now.card, ...over });
export const row = (/** @type {string} */ stage, /** @type {number} */ at, conv = "x/1", turn = numberOf(conv)) =>
  ({ ...sample.turns.flow_log[0], conv, turn, stage, at, backend: stage === "queued" ? null : "gpu_a", slot: stage === "queued" ? null : 0 });
export const file = (/** @type {string} */ did, /** @type {number} */ at, over = {}) =>
  ({ ...sample.turns.recent_files.find((/** @type {any} */ f) => f.slot === 0), did, at, ...over });
export const reads = slot({ busy: true, phase: "reading", cached: 100, done: 40, prompt: 60, whole: 200, pp_rate: 20 });
export const writes = slot({ busy: true, phase: "generating", cached: 100, done: 100, whole: 200, decoded: 7, limit: 50, tg_rate: 27 });

/** A slot names the turn the flow has in it, as the router does.
 * @param {any} over @returns {any} */
export const said = ({ slots = [slot()], live = [], log = [], files = [], requests = [], ...now } = {}) => {
  const { now: base, turns, ...parts } = feed();
  const named = slots.map((/** @type {any} */ s) =>
    ({ ...s, turn: s.turn ?? live.find((/** @type {any} */ r) => r.backend === "gpu_a" && r.slot === s.id)?.turn ?? null }));
  return { ...parts, link: true, clock: 0,
    now: { ...base, backends: [backend({ slots_detail: named }), base.backends[1]], card: card(), flow: { live }, ...now },
    turns: { ...turns, flow_log: log, recent_requests: requests, recent_files: files } };
};
export const on = (conv = "x/1", turn = numberOf(conv), started = "slot") =>
  [{ conv, turn, stage: "prefill", kind: null, backend: "gpu_a", slot: 0, started }];
export const request = (over = {}) => ({ ...sample.turns.recent_requests[0], ...over });
