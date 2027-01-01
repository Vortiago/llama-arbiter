// @ts-check
// The settings each backend runs with, side by side. No DOM.
import { count, gib } from "../../lib/units.js";
import { ctxOf } from "../../lib/status.js";
import { byName } from "../../lib/model-order.js";
import { awayOf } from "../../lib/away.js";

/** @typedef {import("../../lib/status.js").Backend} Backend */
/** @typedef {import("../../lib/status.js").Config} Config */
/** @typedef {{ name: string, cells: { says: string, odd: boolean }[] }} Row */

/** Each backend with its model, by the model's name, then by the backend's. A backend
 * says its model only once it was up, so the name is the model's own.
 * @template {{ name: string, backends: Backend[] }} M
 * @param {M[]} models @returns {{ be: Backend, m: M }[]} */
export const backendsInOrder = (models) => models.flatMap((m) => m.backends.map((be) => ({ be, m })))
  .sort((a, b) => byName(a.m.name, b.m.name) || byName(a.be.name, b.be.name));

/** llama-server names its threads only in this line.
 * @param {Config} config @returns {number | null} */
export function threadsOf({ system_info = "" }) {
  const found = /n_threads = (\d+)/.exec(system_info);
  return found ? Number(found[1]) : null;
}

/** @param {number[] | undefined} each @param {(n: number) => string} say */
const perNode = (each, say) => each?.map((n) => say(n)).join(", ") ?? count(null);

/** One row per setting, one cell per backend. In `alike` rows a value stands out
 * when more than half of the backends share another one. A row that no backend
 * knows is left out, but not the backend's own rows and the router's.
 * @param {Backend[]} backends @param {Record<string, Config>} settings @returns {Row[]} */
export function settingsTable(backends, settings) {
  const of = (/** @type {Backend} */ be) => settings[be.name] ?? {};
  const engine = (/** @type {Backend} */ be) => of(be).engine ?? {};
  const build = (/** @type {Backend} */ be) => {
    const said = engine(be).build;
    return said ? [said.version, said.commit].filter(Boolean).join(" ") : of(be).build?.split(" ")[0] ?? count(null);
  };
  /** @type {[string, boolean, (be: Backend) => string][]} */
  const rows = [
    ["Backend", false, (be) => be.name],
    ["Engine", false, (be) => be.engine ?? count(null)],
    ["Context", false, (be) => count(ctxOf([be], settings))],
    ["Batch", true, (be) => count(of(be).n_batch)],
    ["Ubatch", true, (be) => count(of(be).n_ubatch)],
    ["Threads", true, (be) => count(threadsOf(of(be)))],
    ["Slots", true, (be) => count(be.slots)],
    ["Build", true, build],
    ["Device", true, (be) => engine(be).backend ?? count(null)],
    ["Model file", false, (be) => gib(engine(be).model_file?.bytes)],
    ["Card memory", false, (be) => gib(engine(be).memory?.card_bytes)],
    ["RAM", false, (be) => gib(engine(be).memory?.ram_bytes)],
    ["Experts on card", false, (be) => {
      const on = engine(be).experts_on_card;
      return on ? `${count(on.count)} · ${gib(on.bytes)}` : count(null);
    }],
    ["Experts in RAM", false, (be) => perNode(engine(be).expert_bytes_per_node, gib)],
    ["Workers per node", false, (be) => perNode(engine(be).workers_per_node, count)],
    ["Layers in RAM", false, (be) => count(engine(be).layers)],
    ["Prompt part", false, (be) => count(engine(be).prompt_part)],
    ["Parts at once", false, (be) => count(engine(be).parts_at_once)],
    ["Halves from", false, (be) => {
      const from = engine(be).halves_from;
      return from === null ? "never" : count(from);
    }],
    ["Options", false, (be) => engine(be).options?.flat().join(" ") ?? count(null)],
    ["Save from", false, (be) => count(be.park_min_tokens)],
    ["Save again after", false, (be) => count(be.park_min_new_tokens)],
  ];
  const own = new Set(["Backend", "Engine", "Save from", "Save again after"]);
  return rows.map(([name, alike, read]) => {
    const said = backends.map(read);
    const known = said.filter((v) => v !== count(null));
    const usual = known.find((v) => known.filter((w) => w === v).length > known.length / 2);
    return { name, known: known.length > 0, cells: said.map((says) =>
      ({ says, odd: alike && usual !== undefined && says !== usual && says !== count(null) })) };
  }).filter((row) => row.known || own.has(row.name)).map(({ name, cells }) => ({ name, cells }));
}

/** @typedef {{ state: string, mode: import("../../lib/status.js").Mode, action: "drain" | "resume" }} BackendRow */

/** Draining is the backend's own. A backend that is up is on the card. Otherwise it
 * says what its engine does, or where its model is, and Down when its model should be
 * on the card.
 * @param {Backend} be @param {import("../../lib/card.js").CardModel | null} m its model
 * @returns {BackendRow} */
export function backendRow(be, m) {
  if (be.draining) return { state: be.active && be.up ? "Draining" : "Drained", mode: "drain", action: "resume" };
  if (be.up) return { state: "On card", mode: "write", action: "drain" };
  if (m?.place !== "loading" && m?.place !== "off") return { state: "Down", mode: "down", action: "drain" };
  const away = awayOf([be]) ?? (m.place === "loading" ? m : { word: "Off", mode: /** @type {const} */ ("idle") });
  return { state: away.word, mode: away.mode, action: "drain" };
}
