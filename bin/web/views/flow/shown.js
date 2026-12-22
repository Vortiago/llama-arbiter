// @ts-check
/**
 * Which turns have a gate, and what is known of each one. A turn has the gate,
 * not a backend: so one instance that reads and writes is one gate, and a
 * router with separate readers needs no other rule. No DOM.
 */
import { modelsOf, startName, turnsOf } from "../../lib/status.js";

/** @typedef {import("../../lib/status.js").Said} Said */
/** @typedef {import("../../lib/status.js").Now} Now */
/** @typedef {import("../../lib/status.js").FileMove} FileMove */
/** @typedef {{ backend: string, slot: number }} Place */
/** `since` is when it got the slot, on the router's clock.
 * @typedef {{ key: string, conv: string, phase: "read" | "write" | "done", since: number,
 *             waited: number | null, started: string, cached: number, read: number, toRead: number,
 *             written: number, limit: number | null, rate: number | null, saved: number | null }} Shown */

/** @type {Record<string, string>} what a loaded file makes of the start, in the router's words */
const STARTS = { recalled: "recalled", "loaded opening": "opening" };

/** @param {string} key @returns {Place} */
function placeOf(key) {
  const at = key.lastIndexOf(":");
  return { backend: key.slice(0, at), slot: Number(key.slice(at + 1)) };
}

/** The slots that have a gate. `kept` are the keys shown until now: a slot that
 * went quiet keeps its gate, or its last reply would go with the turn.
 * @param {Now} now @param {string[]} kept @returns {(Place & { key: string, model: string })[]} */
export function placesOf(now, kept) {
  const models = modelsOf(now), coming = models.find((m) => m.coming);
  const running = coming ? [] : turnsOf(now).map((t) => t.key);
  const own = coming ?? models.find((m) => m.name === now.card?.loaded) ?? models.find((m) => m.on) ?? models[0];
  const names = own.backends.map((be) => be.name);
  const idle = kept.find((key) => names.includes(placeOf(key).backend)) ?? `${names[0]}:0`;
  return (running.length ? running : [idle]).map((key) => ({ key, ...placeOf(key),
    model: now.backends.find((be) => be.name === placeOf(key).backend)?.model ?? own.name }));
}

/** @param {Said} said @param {string} conv @param {number} [before] */
function beganOf({ now }, conv, before = Infinity) {
  const rows = (now.flow?.log ?? []).filter((r) => r.conv === conv && r.at <= before);
  const latest = (/** @type {string} */ stage, until = Infinity) =>
    rows.filter((r) => r.stage === stage && r.at <= until).reduce((n, r) => Math.max(n, r.at), 0);
  const since = latest("prefill"), queued = latest("queued", since);
  return { key: `${conv} ${since}`, since, waited: since && queued ? since - queued : null };
}

/** @param {Said} said @param {Place} place @returns {FileMove[]} newest first */
export const filesOf = ({ turns }, { backend, slot }) =>
  (turns.recent_files ?? []).filter((f) => f.backend === backend && f.slot === slot);

/** The turn that is in this slot now. @param {Said} said @param {Place} place @returns {Shown | null} */
export function liveOf(said, place) {
  const turn = turnsOf(said.now).find((t) => t.key === `${place.backend}:${place.slot}`);
  if (!turn) return null;
  const began = beganOf(said, turn.conv);
  const loaded = filesOf(said, place).find((f) => f.did in STARTS && f.at >= began.since);
  return { ...began, conv: turn.conv, phase: turn.writing ? "write" : "read",
    started: loaded ? STARTS[loaded.did] : turn.cached ? "warm slot" : "cold",
    cached: turn.cached, read: turn.read, toRead: turn.read + turn.left,
    written: turn.written, limit: turn.limit, rate: turn.rate, saved: null };
}

/** The turns that ended in this slot, newest first. A copy is of the last one of
 * its conversation: the router makes it when another turn needs the slot.
 * @param {Said} said @param {Place} place @returns {Shown[]} */
export function finishedOf(said, place) {
  const copies = filesOf(said, place).filter((f) => f.did === "parked");
  return (said.turns.recent_requests ?? [])
    .filter((r) => (r.serving ?? r.backend) === place.backend && (r.slot ?? 0) === place.slot)
    .map((r) => {
      const { key, since } = beganOf(said, r.conv, r.at);
      return { key, since, conv: r.conv, phase: "done", waited: r.waited, started: startName(r.started),
        cached: r.reused ?? 0, read: r.read ?? 0, toRead: r.read ?? 0,
        written: r.gen_n ?? 0, limit: null, rate: r.tg ?? null,
        saved: copies.find((f) => f.at >= r.at && r.conv.startsWith(f.name))?.bytes ?? null };
    });
}
