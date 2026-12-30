// @ts-check
// The feed sample (testing/feed.json), with the changes the tests of this view make.
import { feed } from "../../testing/feed.mjs";

const sample = feed();
export const slot = (over = {}) => ({ ...sample.now.backends[0].slots_detail[0], ...over });
export const backend = (over = {}) => ({ ...sample.now.backends[0], slots_detail: [slot()], ...over });
export const card = (over = {}) => ({ ...sample.now.card, ...over });
export const row = (/** @type {string} */ stage, /** @type {number} */ at, conv = "x/1") =>
  ({ ...sample.now.flow.log[0], conv, stage, at, backend: stage === "queued" ? null : "gpu_a", slot: stage === "queued" ? null : 0 });
export const file = (/** @type {string} */ did, /** @type {number} */ at, over = {}) =>
  ({ ...sample.turns.recent_files.find((/** @type {any} */ f) => f.slot === 0), did, at, ...over });
export const reads = slot({ busy: true, phase: "reading", cached: 100, done: 40, prompt: 60, whole: 200, pp_rate: 20 });
export const writes = slot({ busy: true, phase: "generating", cached: 100, done: 100, whole: 200, decoded: 7, limit: 50, tg_rate: 27 });

/** @param {any} over @returns {any} */
export const said = ({ slots = [slot()], live = [], log = [], files = [], requests = [], ...now } = {}) => {
  const { now: base, turns, ...parts } = feed();
  return { ...parts, link: true, clock: 0,
    now: { ...base, backends: [backend({ slots_detail: slots }), base.backends[1]], card: card(), flow: { live, log }, ...now },
    turns: { ...turns, recent_requests: requests, recent_files: files } };
};
export const on = (conv = "x/1") => [{ conv, stage: "prefill", backend: "gpu_a", slot: 0 }];
export const request = (over = {}) => ({ ...sample.turns.recent_requests[0], ...over });
