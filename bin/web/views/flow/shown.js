// @ts-check
/**
 * Which slots have a gate, and what each shows of the turns in it. A slot has
 * the gate, not a backend: so one instance that reads and writes is one gate,
 * and a router with separate readers needs no other rule. No DOM.
 */
import { workOf } from "../../lib/status.js";
import { turnsOf } from "../../lib/turns.js";

/** @typedef {import("../../lib/status.js").Said} Said */
/** @typedef {import("../../lib/status.js").Now} Now */
/** @typedef {import("../../lib/status.js").FileMove} FileMove */
/** @typedef {import("../../lib/turns.js").Place} Place */
/** `key` is the turn's number. `since` is when it got the slot, on the router's clock.
 * @typedef {{ key: string, conv: string, phase: "read" | "write" | "done", since: number,
 *             waited: number | null, started: string, cached: number, read: number, toRead: number,
 *             written: number, limit: number | null, rate: number | null, saved: number | null }} Shown */

/** @param {Place} a @param {Place} b */
const same = (a, b) => a.backend === b.backend && a.slot === b.slot;

/** The slots that have a gate. `kept` are the places shown until now: a slot
 * that went quiet keeps its gate, or its last reply would go with the turn.
 * `key` names the place for the page's list of gates.
 * @param {Now} now @param {import("../../lib/card.js").Reading} card @param {Place[]} kept
 * @returns {(Place & { key: string, model: string })[]} */
export function placesOf(now, card, kept) {
  const { models } = card;
  const running = card.swap ? [] : workOf(now).map(({ backend, slot }) => ({ backend, slot }));
  const own = models.find((m) => m.name === card.model) ?? models[0];
  const names = own.backends.map((be) => be.name);
  const idle = kept.find((p) => names.includes(p.backend)) ?? { backend: names[0], slot: 0 };
  return (running.length ? running : [idle]).map(({ backend, slot }) => ({ backend, slot, key: `${backend} ${slot}`,
    model: now.backends.find((be) => be.name === backend)?.model ?? own.name }));
}

/** @param {Said} said @param {Place} place @returns {FileMove[]} newest first */
export const filesOf = ({ turns }, place) => (turns.recent_files ?? []).filter((f) => same(f, place));

/** The turn that is in this slot now. @param {Said} said @param {Place} place @returns {Shown | null} */
export function liveOf(said, place) {
  const turn = turnsOf(said).find((t) => t.work && same(t.work, place));
  const work = turn?.work;
  if (!turn || !work) return null;
  return { key: String(turn.id), conv: turn.conv, phase: work.writing ? "write" : "read",
    since: turn.since ?? 0, waited: turn.waited, started: turn.started ?? "cold",
    cached: work.cached, read: work.read, toRead: work.read + work.left,
    written: work.written, limit: work.limit, rate: work.rate, saved: null };
}

/** The turns that ended in this slot, newest first: the slot they were written in.
 * @param {Said} said @param {Place} place @returns {Shown[]} */
export function finishedOf(said, place) {
  return turnsOf(said).flatMap(({ id, conv, stage, since, waited, places, request: r, saved }) =>
    (stage === "done" && r && places.length && same(places[places.length - 1], place) ? [{ at: r.at,
      shown: /** @type {Shown} */ ({ key: String(id), since: since ?? 0, conv, phase: "done", waited, started: r.started,
        cached: r.reused ?? 0, read: r.read ?? 0, toRead: r.read ?? 0,
        written: r.gen_n ?? 0, limit: null, rate: r.tg ?? null, saved }) }] : []))
    .sort((a, b) => b.at - a.at).map((t) => t.shown);
}
