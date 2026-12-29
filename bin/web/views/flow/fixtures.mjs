// @ts-check
// A router with one instance that reads and writes, for the tests of this view.

export const slot = (over = {}) => ({ id: 0, busy: false, phase: "idle", prompt: 0, done: 0, cached: 0,
  decoded: 0, whole: null, limit: null, pp_rate: null, tg_rate: null, ...over });
export const backend = (over = {}) => ({ name: "gpu_a", model: "a", up: true, slots_detail: [slot()], ...over });
export const card = (over = {}) => ({ models: ["a", "b"], loaded: "a", swap_to: null, swap_since: null, held: null,
  hold_since: null, hold_until: null, hold_seconds: 1800, usual_swap: {}, waiting: {}, oldest_wait: {}, ...over });
export const row = (/** @type {string} */ stage, /** @type {number} */ at, conv = "x/1") =>
  ({ conv, stage, at, backend: stage === "queued" ? null : "gpu_a", slot: stage === "queued" ? null : 0 });
export const file = (/** @type {string} */ did, /** @type {number} */ at, over = {}) =>
  ({ did, at, name: "x", backend: "gpu_a", slot: 0, bytes: 5, ...over });
export const reads = slot({ busy: true, phase: "reading", cached: 100, done: 40, prompt: 60, whole: 200, pp_rate: 20 });
export const writes = slot({ busy: true, phase: "generating", cached: 100, done: 100, whole: 200, decoded: 7, limit: 50, tg_rate: 27 });

/** @param {any} over @returns {any} */
export const said = ({ slots = [slot()], live = [], log = [], files = [], requests = [], ...now } = {}) => ({ link: true,
  now: { backends: [backend({ slots_detail: slots }), backend({ name: "gpu_b", model: "b", up: false })],
    models: [{ name: "a", default: true }, { name: "b", default: false }], card: card(), flow: { live, log }, ...now },
  turns: { recent_requests: requests, recent_files: files } });
export const on = (conv = "x/1") => [{ conv, stage: "prefill", backend: "gpu_a", slot: 0 }];
export const request = (over = {}) => ({ conv: "x/1", at: 50, started: "warm slot", took: 9, waited: 2, read: 100, reused: 100,
  gen_n: 30, tg: 27.5, backend: "gpu_a", slot: 0, ...over });
