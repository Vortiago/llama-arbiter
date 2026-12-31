// @ts-check
// The settings each backend runs with, side by side. No DOM.
import { count } from "../../lib/units.js";
import { ctxOf } from "../../lib/status.js";
import { byName } from "../../lib/model-order.js";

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

/** One row per setting, one cell per backend. In `alike` rows a value stands out
 * when more than half of the backends share another one.
 * @param {Backend[]} backends @param {Record<string, Config>} settings @returns {Row[]} */
export function settingsTable(backends, settings) {
  const of = (/** @type {Backend} */ be) => settings[be.name] ?? {};
  /** @type {[string, boolean, (be: Backend) => string][]} */
  const rows = [
    ["Backend", false, (be) => be.name],
    ["Engine", false, (be) => be.engine ?? count(null)],
    ["Context", false, (be) => count(ctxOf([be], settings))],
    ["Batch", true, (be) => count(of(be).n_batch)],
    ["Ubatch", true, (be) => count(of(be).n_ubatch)],
    ["Threads", true, (be) => count(threadsOf(of(be)))],
    ["Slots", true, (be) => count(be.slots)],
    ["Nodes", false, (be) => be.nodes?.join(", ") ?? count(null)],
    ["Build", true, (be) => of(be).build?.split(" ")[0] ?? count(null)],
    ["Save from", false, (be) => count(be.park_min_tokens)],
    ["Save again after", false, (be) => count(be.park_min_new_tokens)],
  ];
  return rows.map(([name, alike, read]) => {
    const said = backends.map(read);
    const known = said.filter((v) => v !== count(null));
    const usual = known.find((v) => known.filter((w) => w === v).length > known.length / 2);
    return { name, cells: said.map((says) =>
      ({ says, odd: alike && usual !== undefined && says !== usual && says !== count(null) })) };
  });
}

/** @typedef {{ state: string, mode: import("../../lib/status.js").Mode, action: "drain" | "resume" }} BackendRow */

/** Draining is the backend's own. A backend that is up is on the card. Otherwise it
 * says where its model is, and Down when its model should be on the card.
 * @param {Backend} be @param {import("../../lib/card.js").CardModel | null} m its model
 * @returns {BackendRow} */
export function backendRow(be, m) {
  if (be.draining) return { state: be.active && be.up ? "Draining" : "Drained", mode: "drain", action: "resume" };
  if (be.up) return { state: "On card", mode: "write", action: "drain" };
  if (m?.place === "loading" || m?.place === "off") return { state: m.word, mode: m.mode, action: "drain" };
  return { state: "Down", mode: "down", action: "drain" };
}
