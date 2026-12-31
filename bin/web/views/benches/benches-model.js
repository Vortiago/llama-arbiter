// @ts-check
// The bench runs of card holds (bin/router/store/benches.py), for the view. No DOM.
import { inModelOrder } from "../../lib/model-order.js";

/** One bench of a config, with gen-bench's step numbers (tools/gen-bench.py): gen-bench at
 * a temperature, real-bench (the model's own sampling, so no temperature), or depth-bench at
 * a depth and a temperature. A depth bench has no prompts and no prefill.
 * @typedef {{ bench: "gen" | "real" | "depth", temp: number | null, depth: number | null,
 *              tps: number | null, ms_step: number | null, tok_step: number | null,
 *              acceptance: number | null, parts: Record<string, number>, prompts: [string, number | null][],
 *              prefill: { tokens: number, tps: number } | null }} Bench */
/** @typedef {{ name: string, model: string, build: string, result: string | null, why: string | null,
 *              vram_mib: number | null, changes: string[] | null, benches: Bench[] }} Config */
/** `started` and `ended` are unix times.
 * @typedef {{ id: string, started: number, ended: number, configs: Config[] }} Run */
/** @typedef {Config & { run: string }} Compared */

// The worst result first. null is a config with no result: still running, or stopped.
const RESULTS = /** @type {const} */ ([["crashed", "var(--fault)"], ["did not start", "var(--fault)"],
  [null, "var(--dim)"], ["survived", "var(--reply)"]]);

/** Each result of a run's configs with how many had it, and the colour of the worst.
 * @param {Config[]} configs @returns {{ text: string, tone: string }} */
export function outcomeOf(configs) {
  const said = RESULTS.map(([result, tone]) => ({ result, tone, n: configs.filter((c) => c.result === result).length }))
    .filter((r) => r.n);
  if (!said.length) return { text: "no configs", tone: "var(--dim)" };
  return { text: said.map((r) => `${r.n} ${r.result ?? "no result"}`).join(", "), tone: said[0].tone };
}

/** The lowest and highest card memory of the configs that started, in MiB.
 * @param {Config[]} configs @returns {[number, number] | null} */
export function vramOf(configs) {
  const used = configs.flatMap((c) => (c.vram_mib == null ? [] : [c.vram_mib]));
  return used.length ? [Math.min(...used), Math.max(...used)] : null;
}

/** @param {Config[]} configs @returns {string[]} each model once, by name */
export const modelsOfRun = (configs) => inModelOrder([...new Set(configs.map((c) => c.model))], (m) => m);

/** The run the page opens on: the newest with bench numbers, else the newest.
 * @param {Run[]} runs @returns {Set<string>} */
export function firstPicked(runs) {
  const run = runs.find((r) => r.configs.some((c) => c.benches.length)) ?? runs[0];
  return new Set(run ? [run.id] : []);
}

/** @param {Run[]} runs @param {Set<string>} picked @returns {Compared[]} */
export function comparedOf(runs, picked) {
  return runs.filter((r) => picked.has(r.id)).flatMap((r) => r.configs.map((c) => ({ ...c, run: r.id })));
}

const KINDS = ["gen", "real", "depth"];

/** @param {Pick<Bench, "bench" | "temp" | "depth">} b */
export const benchKey = (b) => `${b.bench}/${b.depth ?? ""}/${b.temp ?? ""}`;

/** Each bench that the runs have, once: gen, real, then depth, each by depth and temperature.
 * @param {Run[]} runs @returns {Bench[]} */
export function benchesOf(runs) {
  const each = /** @type {[string, Bench][]} */ (runs.flatMap((r) => r.configs.flatMap((c) =>
    c.benches.map((b) => [benchKey(b), b]))));
  return [...new Map(each).values()].sort((a, b) => KINDS.indexOf(a.bench) - KINDS.indexOf(b.bench)
    || (a.depth ?? 0) - (b.depth ?? 0) || (a.temp ?? 0) - (b.temp ?? 0));
}

/** A step in percent of the longest step shown: the model's own step (decode),
 * the draft, and the rest (sync, checkpoints, sampling and the like).
 * @param {Bench} at @param {number} longest ms */
export function stepShares({ ms_step, parts }, longest) {
  const pct = (/** @type {number} */ ms) => (100 * ms) / longest;
  const decode = parts.decode ?? 0, draft = parts.draft ?? 0;
  return { decode: pct(decode), draft: pct(draft), rest: pct(Math.max(0, (ms_step ?? 0) - decode - draft)) };
}

/** @param {Bench[]} benches @returns {string[]} */
export function promptNames(benches) {
  return [...new Set(benches.flatMap((b) => b.prompts.map(([name]) => name)))];
}
