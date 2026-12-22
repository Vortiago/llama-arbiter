// @ts-check
// A typed question, as /v1/systemone takes it and answers it. No DOM.
import { count, secs } from "../../lib/units.js";
import { num } from "../../lib/format.js";

/** @typedef {"noul" | "choice" | "score"} Kind */
/** @typedef {{ type: Kind, probabilities: Record<string, number>, mass: number,
 *              choice?: string, score?: number, noul?: number }} Answer */

/** Below this, the model was about to write something else than an answer. */
const WEAK = 0.1;

/** @param {string} list */
const lines = (list) => list.split("\n").map((l) => l.trim()).filter(Boolean);

/** An answer a line: a name, and after `:` or `=` what it means.
 * @param {string} list @returns {Record<string, string>} */
const named = (list) => Object.fromEntries(lines(list).map((line) => {
  const [, name, means] = /^([^:=]+)[:=]?(.*)$/.exec(line) ?? [line, line, ""];
  return [name.trim(), means.trim() || name.trim()];
}));

/** @param {{ model: string, state: string, question: string, kind: Kind, list: string }} asked */
export function bodyOf({ model, state, question, kind, list }) {
  /** @type {{ type: Kind, instructions: string, criteria?: unknown }} */
  const it = { type: kind, instructions: question };
  if (kind === "choice") it.criteria = named(list);
  if (kind === "score") it.criteria = lines(list);
  return { model, state, questions: { it } };
}

/** @param {Answer} answer */
function wordOf({ type, choice, score = 0, noul = 0, probabilities }) {
  if (type === "noul") return noul >= 0.5 ? "yes" : "no";
  if (type === "score") {
    const two = { minimumFractionDigits: 2, maximumFractionDigits: 2 };
    return `${num(score, two)} of ${Object.keys(probabilities).length - 1}`;
  }
  return choice ?? "";
}

/** @typedef {{ word: string, odds: [string, number][], cost: string, weak: boolean }} Said */

/** Throws what went wrong. A proxy in front of the router can answer 200 with
 * a page of its own, so the shape is looked at first.
 * @param {number} status @param {any} body @returns {Said} */
export function readReply(status, body) {
  if (status !== 200) throw new Error(body?.error?.message ?? `HTTP ${status}`);
  const answer = /** @type {Answer | undefined} */ (body?.answers?.it), cost = body?.router;
  if (!answer?.probabilities || !cost) throw new Error("no answer in the reply");
  const odds = Object.entries(answer.probabilities);
  if (answer.type !== "score") odds.sort((a, b) => b[1] - a[1]);   // levels stay in their order
  return { word: wordOf(answer), odds, weak: answer.mass < WEAK,
    cost: `mass ${num(answer.mass, { maximumFractionDigits: 2 })}, ${cost.took < 10 ? `${num(cost.took, { maximumFractionDigits: 1 })} s` : secs(cost.took)}, `
      + `${count(cost.read)} read, ${count(cost.reused)} cached` };
}
