// @ts-check
/**
 * The marks of one turn: how many are due, and the ones in the air. A mark of
 * the reply is one token. A mark of the prompt is as many as make it fit. No DOM.
 */

import { STARTS, moveOf } from "../../lib/kinds.js";

/** @typedef {"load" | "pass" | "read" | "write" | "save"} Kind */
/** @typedef {{ kind: Kind, n: number, u: number, r: number }} Flight `u` goes 0 to 1, `r` is its own chance */
/** @typedef {{ each: number, old: number, fresh: number }} Marks */
/** How much is due: `load`, `pass` and `saved` as a share, `read` in marks, `written` in tokens.
 * @typedef {{ key: string, joined: boolean, old: number, fresh: number, load: number, pass: number,
 *             read: number, written: number, saved: number }} Goal */

const STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000];
/** @type {Record<Kind, number>} seconds in the air */
const LONG = { load: 0.9, pass: 0.85, read: 0.85, write: 0.75, save: 0.9 };
const WARM_SECONDS = 1;            // a cache in the slot goes into the gate in this time
const AHEAD_SECONDS = 1.5;         // how long a reported rate is trusted without a new report
const LEAP = 120;                  // marks behind; more than this and they are not flown
const FASTEST = 240;               // marks a second, to catch up
const WAVE_GAP = 0.16, WAVE_SPEED = 0.9;

/** @param {number} cached @param {number} toRead tokens @param {number} room marks that fit @returns {Marks} */
export function marksOf(cached, toRead, room) {
  const each = STEPS.find((n) => (cached + toRead) / n + 2 <= room) ?? STEPS[STEPS.length - 1];
  return { each, old: Math.round(cached / each), fresh: Math.ceil(toRead / each) };
}

/** @param {number} x */
const unit = (x) => Math.min(1, Math.max(0, x));

/** @param {import("./director.js").Scene & { shown: import("./shown.js").Shown }} scene @param {Marks} marks
 * @param {number} at the router's clock @param {number} ahead seconds since the last report @returns {Goal} */
export function goalOf({ shown, move, joined }, { each, old, fresh }, at, ahead) {
  const loading = move !== null && Boolean(moveOf(move.did)?.toCard), saving = move !== null && !loading;
  const more = (shown.rate ?? 0) * Math.min(AHEAD_SECONDS, ahead);
  const warm = STARTS[shown.started]?.inSlot ? unit((at - shown.since) / WARM_SECONDS) : 1;
  const read = shown.phase === "read" ? Math.min(shown.toRead, shown.read + more) : shown.toRead;
  return { key: shown.key, joined, old, fresh,
    load: loading ? unit(move.k / 0.5) : 1,
    pass: loading ? unit((move.k - 0.7) / 0.3) : warm,
    read: loading ? 0 : read >= shown.toRead ? fresh : Math.floor(read / each),
    written: loading || shown.phase === "read" ? 0 : Math.floor(shown.written + (shown.phase === "write" ? more : 0)),
    saved: saving ? unit(move.k / 0.7) : shown.saved === null ? 0 : 1 };
}

export function createJourney() {
  const journey = {
    /** @type {Record<Kind, number>} how many have left */ sent: { load: 0, pass: 0, read: 0, write: 0, save: 0 },
    /** @type {Flight[]} */ air: [],
    /** @type {number[]} the waves on the horizon, 0 to 1 */ waves: [],
    /** @param {Kind} kind how many have left and not landed */
    flying: (kind) => journey.air.reduce((n, a) => n + Number(a.kind === kind), 0),
    /** @param {number} dt seconds @param {Goal} goal @param {number} screen marks of the reply that are seen */
    step,
    settle,
  };
  let key = "";

  /** @param {Goal} g @param {number} screen @returns {Record<Kind, number>} */
  const dueOf = (g, screen) => ({ load: Math.ceil(g.old * g.load), pass: Math.ceil(g.old * g.pass), read: g.read,
    write: g.written, save: Math.ceil(Math.min(g.written, screen) * g.saved) });

  /** Everything where it ends up, with nothing in the air. @param {Goal} goal @param {number} screen */
  function settle(goal, screen) {
    key = goal.key;
    journey.sent = dueOf(goal, screen);
    journey.air = [];
    journey.waves = [];
  }

  /** @param {number} dt @param {Goal} goal @param {number} screen */
  function step(dt, goal, screen) {
    if (goal.key !== key) {
      settle(goal, screen);
      if (!goal.joined) journey.sent = { load: 0, pass: 0, read: 0, write: 0, save: 0 };
    }
    const due = dueOf(goal, screen);
    for (const kind of /** @type {Kind[]} */ (Object.keys(due))) {
      const rated = kind === "read" || kind === "write";
      if (rated && due[kind] - journey.sent[kind] > LEAP) journey.sent[kind] = due[kind];
      const until = rated ? Math.min(due[kind], journey.sent[kind] + Math.ceil(FASTEST * dt)) : due[kind];
      for (; journey.sent[kind] < until; journey.sent[kind]++) {
        journey.air.push({ kind, n: journey.sent[kind], u: 0, r: Math.random() });
      }
    }
    for (const a of journey.air) a.u += dt / LONG[a.kind];
    const hit = journey.air.some((a) => a.u >= 1 && (a.kind === "pass" || a.kind === "read"));
    journey.air = journey.air.filter((a) => a.u < 1);
    journey.waves = journey.waves.map((w) => w + dt * WAVE_SPEED).filter((w) => w < 1);
    if (hit && !(journey.waves[journey.waves.length - 1] < WAVE_GAP)) journey.waves.push(0);
  }
  return journey;
}
