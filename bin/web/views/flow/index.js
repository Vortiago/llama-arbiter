// @ts-check
// Turns on their way through the gate.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { cardOf } from "../../lib/card.js";
import { loadGate } from "../../components/gate/gate.js";
import { createWaitingList } from "../../components/waiting-list/waiting-list.js";
import { wireRuns } from "./runs.js";
import { placesOf } from "./shown.js";
import { createStage } from "./stage.js";

export default {
  id: "flow",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    const [waiting] = await Promise.all([createWaitingList({ limit: 4 }, signal), loadGate(signal),
      loadParts(import.meta.url, "./flow.html", "./style.css", signal)]);
    const root = /** @type {HTMLElement} */ (tpl("tpl-flow").firstElementChild);
    const host = pick(root, "stages");
    /** @type {Map<string, { place: import("./shown.js").Place, stage: ReturnType<typeof createStage>, life: AbortController }>} */
    const stages = new Map();

    listen(["link", "now", "turns", "caches"], (said) => {
      const kept = [...stages.values()].map((s) => s.place);
      const places = placesOf(said.now, cardOf(said.now, routerNow()), kept);
      for (const [key, { life }] of stages) {
        if (places.some((p) => p.key === key)) continue;
        life.abort();
        stages.delete(key);
      }
      for (const place of places) {
        if (stages.has(place.key)) continue;
        const life = new AbortController();
        stages.set(place.key, { place, life, stage: createStage(place, AbortSignal.any([signal, life.signal])) });
      }
      const all = places.flatMap((p) => stages.get(p.key)?.stage ?? []);
      reconcileList(host, all, (s) => places[all.indexOf(s)].key, (s) => s.el);
      if (waiting.el.parentElement !== all[0].wait) all[0].wait.append(waiting.el);
      for (const stage of all) stage.update(said);
    }, signal);
    listen(["clock"], () => { for (const { stage } of stages.values()) stage.tick(); }, signal);
    wireRuns(root, signal);
    mount(container, root);
  },
  unmount() {},
};
