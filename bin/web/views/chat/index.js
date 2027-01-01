// @ts-check
// A plain chat with one of the models.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { count, rate } from "../../lib/units.js";
import { createCardWait } from "../../components/card-wait/card-wait.js";
import { createModelPicker } from "../../components/model-picker/model-picker.js";
import { chipOf, fillChip } from "../../lib/model-chip.js";
import { complete } from "./completion.js";
import { keepThread, readThread } from "./thread.js";

/** @typedef {import("./thread.js").Line} Line */

const MARKS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉ0123456789";
const TAIL = 3, NEAR_END = 120;

/** Marks that have not become text yet. */
const tail = () => Array.from({ length: TAIL }, () => MARKS[Math.floor(Math.random() * MARKS.length)]).join("");

/** @param {import("./completion.js").Reply} reply */
const statsOf = (reply) => [...(reply.rate == null ? [] : [`${rate(reply.rate)} tok/s`]),
  ...(reply.written == null ? [] : [`${count(reply.written)} written`])].join(", ");

export default {
  id: "chat",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    await loadParts(import.meta.url, "./chat.html", "./style.css", signal);
    const root = /** @type {HTMLElement} */ (tpl("tpl-chat").firstElementChild);
    const [messages, phase, error, fresh, send, stop] =
      ["messages", "phase", "error", "fresh", "send", "stop"].map((s) => pick(root, s));
    const form = /** @type {HTMLFormElement} */ (pick(root, "form"));
    const draft = /** @type {HTMLTextAreaElement} */ (pick(root, "draft"));
    let thread = readThread();
    /** @type {string | null} the reply that is being written */ let coming = null;
    /** @type {AbortController | null} */ let running = null;
    let word = "";

    const picker = await createModelPicker(signal);
    const wait = await createCardWait({ onChange: () => drawPhase() }, signal);
    pick(root, "picker").append(picker.el);
    pick(root, "wait").append(wait.el);

    function drawPhase() {
      const says = wait.el.hidden ? word : "";
      if (phase.textContent !== says) phase.textContent = says;
    }
    /** @param {string} next */
    function setWord(next) { word = next; drawPhase(); }

    function draw() {
      const atEnd = innerHeight + scrollY > document.documentElement.scrollHeight - NEAR_END;
      const lines = coming == null ? thread : [...thread, /** @type {Line} */ ({ role: "assistant", content: coming })];
      const fill = (/** @type {Element} */ row, /** @type {Line} */ line) => {
        const text = pick(row, "text");
        if (text.textContent !== line.content) text.textContent = line.content;
        pick(row, "tail").textContent = coming != null && line === lines[lines.length - 1] ? tail() : "";
        pick(row, "stats").textContent = line.stats ?? "";
        fillChip(pick(row, "chip"), line.model ? chipOf({ asked: line.model, model: line.model }, picker.models()) : null);
      };
      reconcileList(messages, lines, (line) => `${lines.indexOf(line)} ${line.role}`, (line) => {
        const row = /** @type {HTMLElement} */ (tpl("tpl-chat-message").firstElementChild);
        row.dataset.role = line.role;
        fill(row, line);
        return row;
      }, fill);
      if (atEnd) form.scrollIntoView({ block: "end" });
    }

    /** @param {boolean} on */
    function setBusy(on) {
      send.hidden = on;
      stop.hidden = !on;
      picker.disable(on);
      /** @type {HTMLButtonElement} */ (fresh).disabled = on;
    }

    /** @param {string} text */
    async function ask(text) {
      const model = picker.value(), before = thread;
      const life = running = new AbortController();
      thread = [...thread, { role: "user", content: text }];
      draft.value = "";
      error.hidden = true;
      setBusy(true);
      setWord("Reading");
      wait.start(model);
      draw();
      let frame = 0;
      /** @type {string | undefined} */ let stats;
      try {
        const reply = await complete({ model, signal: AbortSignal.any([signal, life.signal]),
          messages: thread.map(({ role, content }) => ({ role, content })),
          onThinking: () => { wait.stop(); setWord("Thinking"); },
          onText: (so_far) => {
            if (coming == null) { wait.stop(); setWord(""); }
            coming = so_far;
            frame ||= requestAnimationFrame(() => { frame = 0; draw(); });
          } });
        coming = reply.text;
        stats = statsOf(reply);
      } catch (err) {
        if (!life.signal.aborted && !signal.aborted) {
          error.textContent = String(/** @type {Error} */ (err).message);
          error.hidden = false;
        }
      }
      cancelAnimationFrame(frame);
      if (coming) {
        thread = [...thread, { role: "assistant", content: coming, stats, model }];
      } else {
        thread = before;                 // nothing came: the message goes back to its box
        draft.value ||= text;
      }
      coming = null;
      running = null;
      keepThread(thread);
      if (signal.aborted) return;
      wait.stop();
      setWord("");
      setBusy(false);
      draw();
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const text = draft.value.trim();
      if (text && !running) void ask(text);
    }, { signal });
    draft.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
      e.preventDefault();
      form.requestSubmit();
    }, { signal });
    stop.addEventListener("click", () => running?.abort(), { signal });
    fresh.addEventListener("click", () => {
      thread = [];
      keepThread(thread);
      error.hidden = true;
      draw();
      draft.focus();
    }, { signal });

    mount(container, root);
    draw();
  },
  unmount() {},
};
