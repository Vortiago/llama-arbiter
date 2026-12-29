// @ts-check
// What the router does at this moment.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { listen } from "../../lib/feed.js";
import { routerNow } from "../../lib/usual.js";
import { createGate, loadGate } from "../../components/gate/gate.js";
import { gateView } from "../../components/gate/view.js";
import { createWaitingList } from "../../components/waiting-list/waiting-list.js";
import { wireFinished } from "./finished.js";
import { wireMachine } from "./machine.js";
import { wireModels } from "./models.js";
import { wireTurns } from "./turns.js";

/** @typedef {import("../../lib/status.js").Said} Said */

export default {
  id: "now",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { every, signal }) {
    await loadParts(import.meta.url, "./now.html", "./style.css", signal);
    await loadGate(signal);
    const gate = createGate(signal), waiting = await createWaitingList({}, signal);
    const page = tpl("tpl-now");
    const [word, reason] = [pick(page, "word"), pick(page, "reason")];
    pick(page, "gate").append(gate.el);
    pick(page, "waiting").append(waiting.el);
    wireTurns(pick(page, "running"), signal);
    wireMachine(pick(page, "machine"), signal);
    wireFinished({ rows: pick(page, "finishedRows"), table: pick(page, "finished"), none: pick(page, "noFinished") }, signal);
    const drawModels = wireModels(pick(page, "models"), signal);

    /** @type {Said | null} */ let last = null;
    const draw = () => {
      if (!last) return;
      const view = gateView(last.now, last.link, routerNow());
      word.textContent = view.state.word;
      reason.textContent = view.state.reason;
      reason.hidden = !view.state.reason;
      gate.update(view);
    };
    listen(["link", "now"], (said) => { last = said; draw(); }, signal);
    // A swap and a reservation come as the time they began and end.
    every(() => {
      if (last?.now.card?.swap_to || last?.now.card?.held) { draw(); drawModels(); }
    }, 1000, signal);
    mount(container, page);
  },
  unmount() {},
};
