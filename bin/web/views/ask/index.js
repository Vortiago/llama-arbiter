// @ts-check
// One typed question, and the odds behind its answer. The state stays in its
// box: a second question about it does not read it again.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { share } from "../../lib/units.js";
import { createCardWait } from "../../components/card-wait/card-wait.js";
import { createModelPicker } from "../../components/model-picker/model-picker.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { chipOf, fillChip } from "../../lib/model-chip.js";
import { bodyOf, readReply } from "./question.js";

/** @typedef {import("./question.js").Kind} Kind */
/** @typedef {import("./question.js").Said} Said */

/** @type {[Kind, string][]} */
const KINDS = [["noul", "Yes / no"], ["choice", "Choice"], ["score", "Score"]];
const LIST_NAMES = { noul: "", choice: "Answers", score: "Levels" };
const LIST_HINTS = { noul: "", choice: "name: meaning", score: "lowest\nhighest" };
const LETTER_MS = 60;

/** @param {HTMLElement} host @param {Said} said */
function drawOdds(host, { odds }) {
  renderRegion(host, () => {
    const all = new DocumentFragment();
    for (const [name, p] of odds) {
      const row = /** @type {HTMLElement} */ (tpl("tpl-ask-odds").firstElementChild);
      pick(row, "name").textContent = name;
      pick(row, "share").textContent = share(p, 1);
      row.style.setProperty("--share", `${100 * p}%`);
      all.append(row);
    }
    return all;
  }, { force: true });
}

/** @param {HTMLElement} host @param {string} text @param {AbortSignal} signal */
function typeOut(host, text, signal) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { host.textContent = text; return; }
  let shown = 0;
  const timer = setInterval(() => {
    host.textContent = text.slice(0, ++shown);
    if (shown >= text.length) clearInterval(timer);
  }, LETTER_MS);
  signal.addEventListener("abort", () => clearInterval(timer), { once: true });
}

export default {
  id: "ask",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    await loadParts(import.meta.url, "./ask.html", "./style.css", signal);
    const root = /** @type {HTMLElement} */ (tpl("tpl-ask").firstElementChild);
    const [none, phase, error, answer, word, odds, cost, listPart, listName] =
      ["none", "phase", "error", "said", "word", "odds", "cost", "listPart", "listName"].map((s) => pick(root, s));
    const [state, list] = ["state", "list"].map((s) => /** @type {HTMLTextAreaElement} */ (pick(root, s)));
    const question = /** @type {HTMLInputElement} */ (pick(root, "question"));
    const send = /** @type {HTMLButtonElement} */ (pick(root, "send"));
    /** @type {Kind} */ let kind = "noul";
    /** @type {Record<Kind, string>} */ const lists = { noul: "", choice: "", score: "" };
    let asking = false, drawn = new AbortController();

    const picker = await createModelPicker(signal);
    const wait = await createCardWait({ onChange: () => { phase.hidden = !asking || !wait.el.hidden; } }, signal);
    pick(root, "picker").append(picker.el);
    pick(root, "wait").append(wait.el);

    /** @param {Kind} next */
    function setKind(next) {
      lists[kind] = list.value;
      kind = next;
      list.value = lists[kind];
      list.placeholder = LIST_HINTS[kind];
      list.disabled = kind === "noul";       // or the hidden box stops the form
      listPart.hidden = kind === "noul";
      listName.textContent = LIST_NAMES[kind];
    }
    const kinds = await createSegmented({ label: "Type", options: KINDS, value: kind, onPick: setKind }, signal);
    pick(root, "kinds").append(kinds.el);
    setKind(kind);

    async function ask() {
      const model = picker.value();
      asking = send.disabled = true;
      picker.disable(true);
      none.hidden = error.hidden = answer.hidden = true;
      phase.hidden = false;
      drawn.abort();
      drawn = new AbortController();
      wait.start(model);
      try {
        const reply = await fetch("/v1/systemone", { method: "POST", signal,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyOf({ model, state: state.value, question: question.value.trim(), kind, list: list.value })) });
        const said = readReply(reply.status, await reply.json().catch(() => null));
        answer.dataset.kind = kind;
        drawOdds(odds, said);
        cost.textContent = said.cost;
        fillChip(pick(root, "chip"), chipOf({ asked: model, model }, picker.models()));
        cost.classList.toggle("bad", said.weak);
        word.textContent = "";
        answer.hidden = false;
        typeOut(word, said.word, AbortSignal.any([signal, drawn.signal]));
      } catch (err) {
        if (signal.aborted) return;
        error.textContent = String(/** @type {Error} */ (err).message);
        error.hidden = false;
      }
      asking = send.disabled = false;
      picker.disable(false);
      phase.hidden = true;
      wait.stop();
    }
    pick(root, "form").addEventListener("submit", (e) => {
      e.preventDefault();
      if (!asking) void ask();
    }, { signal });

    mount(container, root);
  },
  unmount() {},
};
