// @ts-check
// The bench runs of card holds (bin/router/store/benches.py). A hold benches
// a test server on its own port, so none of this is in Stats.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl, withPending } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { num, time } from "../../lib/format.js";
import { count, span } from "../../lib/units.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { comparedOf, firstPicked, outcomeOf, promptNames, stepShares, tempsOf, vramOf } from "./benches-model.js";

/** @typedef {import("./benches-model.js").Run} Run */
/** @typedef {import("./benches-model.js").Compared} Compared */
/** @typedef {import("./benches-model.js").TempNumbers} TempNumbers */

const NONE = "–";
const WHEN = /** @type {Intl.DateTimeFormatOptions} */ ({ day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** @param {number | null | undefined} n @param {number} digits */
const fixed = (n, digits) => (n == null ? NONE : num(n, { minimumFractionDigits: digits, maximumFractionDigits: digits }));
/** @param {number} seconds */
const when = (seconds) => time(seconds * 1000, WHEN);
/** @param {[number, number] | null} range */
const mib = (range) => (!range ? NONE : range[0] === range[1] ? `${count(range[0])} MiB` : `${count(range[0])}–${count(range[1])} MiB`);
/** @param {string[]} words */
const each = (words) => [...new Set(words)].join(", ");

/** @param {AbortSignal} signal @returns {Promise<Run[]>} */
async function getRuns(signal) {
  const reply = await fetch("/router/bench-runs", { signal });
  const said = await reply.json().catch(() => null);
  if (!reply.ok || !said) throw new Error(said?.error?.message ?? `HTTP ${reply.status}`);
  return said.runs;
}

/** @param {Node[]} nodes */
function together(nodes) {
  const all = new DocumentFragment();
  all.append(...nodes);
  return all;
}

/** @param {Element} host @param {Node[]} nodes */
const show = (host, nodes) => renderRegion(host, () => together(nodes));

/** @param {string} id */
const clone = (id) => /** @type {HTMLElement} */ (tpl(id).firstElementChild);

/** @param {Run} run @param {boolean} ticked @param {(on: boolean) => void} onTick @param {AbortSignal} signal */
function buildRun(run, ticked, onTick, signal) {
  const row = clone("tpl-benches-run"), tick = /** @type {HTMLInputElement} */ (pick(row, "tick"));
  const outcome = outcomeOf(run.configs);
  tick.checked = ticked;
  tick.ariaLabel = `Compare ${run.id}`;
  tick.addEventListener("change", () => onTick(tick.checked), { signal });
  pick(row, "id").textContent = run.id;
  pick(row, "started").textContent = when(run.started);
  pick(row, "took").textContent = span(run.ended - run.started);
  pick(row, "model").textContent = each(run.configs.map((c) => c.model)) || NONE;
  pick(row, "build").textContent = each(run.configs.map((c) => c.build)) || NONE;
  pick(row, "configs").textContent = count(run.configs.length);
  pick(row, "vram").textContent = mib(vramOf(run.configs));
  pick(row, "outcome").textContent = outcome.text;
  row.style.setProperty("--tone", outcome.tone);
  return row;
}

/** @param {Compared} c @param {number} temp */
const numbersAt = (c, temp) => c.gen?.temps.find((t) => t.temp === temp) ?? null;

/** @param {Compared} c @param {TempNumbers | null} at @param {number} fastest */
function buildConfig(c, at, fastest) {
  const row = clone("tpl-benches-config");
  pick(row, "name").textContent = c.name;
  pick(row, "where").textContent = `${c.run}, ${c.model}`;
  pick(row, "build").textContent = c.build;
  pick(row, "tps").textContent = fixed(at?.tps, 2);
  pick(row, "tps").classList.toggle("best", at?.tps === fastest);
  row.style.setProperty("--share", at?.tps ? `${(100 * at.tps) / fastest}%` : "0%");
  row.style.setProperty("--fill", at?.tps === fastest ? "var(--gate)" : "var(--dim)");
  const why = pick(row, "why");
  why.hidden = c.result === "survived" || c.result == null;
  why.textContent = `${c.result}${c.why ? `: ${c.why}` : ""}`;
  pick(row, "ms").textContent = fixed(at?.ms_step, 1);
  pick(row, "tok").textContent = fixed(at?.tok_step, 2);
  pick(row, "accepted").textContent = at?.acceptance == null ? NONE : `${fixed(100 * at.acceptance, 0)}%`;
  pick(row, "prefill").textContent = fixed(c.gen?.prefill.tps, 1);
  pick(row, "prefill").title = c.gen ? `${count(c.gen.prefill.tokens)} tokens` : "";
  pick(row, "vram").textContent = c.vram_mib == null ? NONE : `${count(c.vram_mib)} MiB`;
  return row;
}

/** @param {Compared} c @param {TempNumbers} at @param {number} longest */
function buildStep(c, at, longest) {
  const row = clone("tpl-benches-step"), parts = pick(row, "parts");
  const shares = stepShares(at, longest);
  pick(row, "name").textContent = c.name;
  pick(row, "ms").textContent = `${fixed(at.ms_step, 1)} ms`;
  for (const [part, share] of Object.entries(shares)) {
    /** @type {HTMLElement} */ (parts.querySelector(`.${part}`)).style.setProperty("--w", `${share}%`);
  }
  parts.ariaLabel = Object.entries(at.parts).map(([part, ms]) => `${part} ${fixed(ms, 1)} ms`).join(", ");
  return row;
}

/** @param {Compared} c */
function buildChanges(c) {
  const block = clone("tpl-benches-changes"), same = pick(block, "same");
  pick(block, "name").textContent = c.name;
  pick(block, "run").textContent = c.run;
  same.hidden = Boolean(c.changes?.length);
  same.textContent = c.changes ? "The same as the run's base command." : "The run saved no base command.";
  pick(block, "chips").append(...(c.changes ?? []).map((change) => {
    const chip = document.createElement("code");
    chip.textContent = change;
    return chip;
  }));
  return block;
}

/** @param {HTMLElement} root @param {Compared[]} compared @param {number} temp */
function drawCompared(root, compared, temp) {
  const shown = compared.map((c) => ({ c, at: numbersAt(c, temp) }));
  const benched = /** @type {{ c: Compared, at: TempNumbers }[]} */ (shown.filter((s) => s.at));
  const fastest = Math.max(0, ...benched.map((s) => s.at.tps ?? 0));
  const longest = Math.max(1, ...benched.map((s) => s.at.ms_step ?? 0));
  pick(root, "nonePicked").hidden = compared.length > 0;
  pick(root, "picked").hidden = !compared.length;
  pick(root, "changesPanel").hidden = !compared.length;
  pick(root, "detail").hidden = !benched.length;
  show(pick(root, "configRows"), shown.map((s) => buildConfig(s.c, s.at, fastest)));
  show(pick(root, "steps"), benched.map((s) => buildStep(s.c, s.at, longest)));

  const prompts = promptNames(benched.map((s) => s.at));
  const cell = (/** @type {"th" | "td"} */ tag, /** @type {string} */ text, scope = "") => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (scope) el.scope = scope;
    return el;
  };
  show(pick(root, "promptHead"), [cell("th", "Config", "col"), ...prompts.map((p) => {
    const head = cell("th", p, "col");
    head.className = "end";
    return head;
  })]);
  show(pick(root, "promptRows"), benched.map(({ c, at }) => {
    const row = document.createElement("tr"), name = cell("th", c.name, "row");
    const rates = new Map(at.prompts);
    name.className = "mono";
    row.append(name, ...prompts.map((p) => {
      const rate = cell("td", fixed(rates.get(p), 2));
      rate.className = "end";
      return rate;
    }));
    return row;
  }));
  show(pick(root, "changes"), compared.map(buildChanges));
}

export default {
  id: "benches",
  /** @param {HTMLElement} container @param {unknown} _data
   * @param {import("../../shell.js").Helpers} helpers */
  async mount(container, _data, { signal }) {
    await loadParts(import.meta.url, "./benches.html", "./style.css", signal);
    const root = /** @type {HTMLElement} */ (tpl("tpl-benches").firstElementChild);
    mount(container, root);
    pick(root, "picked").hidden = pick(root, "detail").hidden = pick(root, "changesPanel").hidden = true;

    /** @type {Run[]} */ let runs;
    try {
      runs = await withPending(root, getRuns(signal));
    } catch (err) {
      if (signal.aborted) return;
      pick(root, "error").textContent = String(/** @type {Error} */ (err).message);
      pick(root, "error").hidden = false;
      return;
    }
    if (signal.aborted) return;
    const picked = firstPicked(runs), temps = tempsOf(runs);
    let temp = temps[0] ?? 0;
    const draw = () => drawCompared(root, comparedOf(runs, picked), temp);

    pick(root, "runs").textContent = count(runs.length);
    pick(root, "configs").textContent = count(runs.reduce((n, r) => n + r.configs.length, 0));
    pick(root, "last").textContent = runs[0] ? when(runs[0].started) : NONE;
    pick(root, "noRuns").hidden = runs.length > 0;
    show(pick(root, "runRows"), runs.map((run) => buildRun(run, picked.has(run.id), (on) => {
      if (on) picked.add(run.id); else picked.delete(run.id);
      draw();
    }, signal)));
    if (temps.length > 1) {
      const picker = await createSegmented({ label: "Temperature", value: String(temp),
        options: temps.map((t) => [String(t), `Temp ${t}`]),
        onPick: (id) => { temp = Number(id); draw(); } }, signal);
      pick(root, "temps").append(picker.el);
    }
    draw();
  },
  unmount() {},
};
