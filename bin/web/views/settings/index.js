// @ts-check
// What the models, the router and its clients are set to, and each backend's switch.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { reconcileList, renderRegion } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { modelsOf } from "../../lib/status.js";
import { cardOf } from "../../lib/card.js";
import { drawAddress } from "../../lib/address.js";
import { gib, secs } from "../../lib/units.js";
import { control } from "../../lib/control.js";
import { paintMark } from "../../lib/model-mark.js";
import { backendRow, backendsInOrder, settingsTable } from "./settings-model.js";

/** @typedef {import("../../lib/status.js").Backend} Backend */
/** @typedef {import("../../lib/status.js").Said} Said */

/** @param {string} id */
const clone = (id) => /** @type {HTMLElement} */ (tpl(id).firstElementChild);

/** @param {HTMLElement} root @param {Said["now"]} now @param {Said["settings"]} settings */
function drawTable(root, now, settings) {
  const models = modelsOf(now), backends = backendsInOrder(models.flatMap((m) => m.backends));
  const rows = settingsTable(backends, settings);
  const names = backends.map((be) => be.model);
  const markOf = (/** @type {string} */ name) => models.find((m) => m.name === name)?.mark ?? null;
  renderRegion(pick(root, "names"), () => {
    const all = new DocumentFragment();
    all.append(clone("tpl-settings-corner"), ...names.map((name) => {
      const head = clone("tpl-settings-model");
      pick(head, "name").textContent = name;
      paintMark(pick(head, "mark"), markOf(name));
      pick(head, "address").append(drawAddress(name));
      return head;
    }));
    return all;
  }, { sig: JSON.stringify(names.map((name) => [name, markOf(name)?.colour])) });
  renderRegion(pick(root, "rows"), () => {
    const all = new DocumentFragment();
    for (const { name, cells } of rows) {
      const row = clone("tpl-settings-row");
      /** @type {Element} */ (row.firstElementChild).textContent = name;
      row.append(...cells.map(({ says, odd }) => {
        const cell = clone("tpl-settings-cell");
        cell.textContent = says;
        cell.classList.toggle("odd", odd);
        return cell;
      }));
      all.append(row);
    }
    return all;
  }, { sig: JSON.stringify(rows) });
}

/** @param {HTMLElement} host @param {[string, string][]} facts @param {string} [klass] */
function drawFacts(host, facts, klass) {
  renderRegion(host, () => {
    const all = new DocumentFragment();
    for (const [name, says] of facts) {
      const row = clone("tpl-settings-fact");
      pick(row, "name").textContent = name;
      pick(row, "says").textContent = says;
      if (klass) pick(row, "says").classList.add(klass);
      all.append(row);
    }
    return all;
  }, { sig: JSON.stringify(facts) });
}

/** @param {Said["now"]} now @param {Said["caches"]} caches @returns {[string, string][]} */
function routerFacts(now, caches) {
  const { models, card } = now;
  const each = models.length > 1 ? " per model" : "";
  const disk = caches.models[0]?.disk;
  return [
    ["Default model", models.find((m) => m.default)?.name ?? "–"],
    ...(card ? /** @type {[string, string][]} */ ([["Card time", secs(card.card_time)], ["Card idle", secs(card.idle)], ["Hold", secs(card.hold_seconds)]]) : []),
    ...(disk ? /** @type {[string, string][]} */ ([["Copies", gib(disk.copies.budget, 0) + each], ["Openings", gib(disk.openings.budget, 0) + each]]) : []),
  ];
}

/** @param {HTMLElement} host @param {AbortSignal} signal */
function wireBackends(host, signal) {
  /** @param {Element} row @param {{ be: Backend, m: import("../../lib/card.js").CardModel | null }} item */
  const fill = (row, { be, m }) => {
    const { state, mode, action } = backendRow(be, m);
    const button = /** @type {HTMLButtonElement} */ (pick(row, "action"));
    /** @type {HTMLElement} */ (row).dataset.mode = mode;
    pick(row, "state").textContent = mode === "down" && be.down_reason ? `${state}: ${be.down_reason}` : state;
    button.textContent = action;
    button.value = action;
    button.ariaLabel = `${action} ${be.name}`;
    paintMark(pick(row, "mark"), m?.mark ?? null);
  };
  listen(["now"], ({ now }) => {
    const card = cardOf(now, routerNow());
    const modelOf = (/** @type {Backend} */ be) => card.models.find((m) => m.name === be.model) ?? null;
    reconcileList(host, backendsInOrder(now.backends).map((be) => ({ be, m: modelOf(be) })), ({ be }) => be.name, (item) => {
      const row = clone("tpl-settings-backend");
      const button = /** @type {HTMLButtonElement} */ (pick(row, "action"));
      pick(row, "name").textContent = item.be.name;
      pick(row, "url").textContent = item.be.url;
      button.addEventListener("click", async () => {
        const said = pick(row, "said");
        said.textContent = "";
        said.textContent = await control(`${button.value}/${encodeURIComponent(item.be.name)}`);
      }, { signal });
      fill(row, item);
      return row;
    }, fill);
  }, signal);
}

export default {
  id: "settings",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    await loadParts(import.meta.url, "./settings.html", "./style.css", signal);
    const root = clone("tpl-settings");
    const base = location.origin;
    drawFacts(pick(root, "endpoints"), [["OpenAI", `${base}/v1`], ["Anthropic", `${base}/v1/messages`], ["Typed questions", `${base}/v1/systemone`]], "mono");
    listen(["now", "settings"], ({ now, settings }) => drawTable(root, now, settings), signal);
    listen(["now", "caches"], ({ now, caches }) => drawFacts(pick(root, "router"), routerFacts(now, caches)), signal);
    wireBackends(pick(root, "backends"), signal);
    mount(container, root);
  },
  unmount() {},
};
