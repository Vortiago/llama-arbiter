// @ts-check
// The bench runs of card holds (bin/router/store/benches.py). A hold benches
// a test server on its own port, so none of this is in Stats.
import { loadParts } from "../../lib/load.js";
import { mount, pick, tpl, withPending } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { num, time } from "../../lib/format.js";
import { count, share, span } from "../../lib/units.js";
import { createSegmented } from "../../components/segmented/segmented.js";
import { benchKey, benchesOf, comparedOf, firstPicked, modelsOfRun, outcomeOf, promptNames, stepShares, vramOf } from "./benches-model.js";

/** @typedef {import("./benches-model.js").Run} Run */
/** @typedef {import("./benches-model.js").Compared} Compared */
/** @typedef {import("./benches-model.js").Bench} Bench */

const NONE = "–";
const WHEN = /** @type {Intl.DateTimeFormatOptions} */ ({ day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** @param {number | null | undefined} n @param {number} digits */
const fixed = (n, digits) => (n == null ? NONE : num(n, { minimumFractionDigits: digits, maximumFractionDigits: digits }));
/** @param {number} seconds */
const when = (seconds) => time(seconds * 1000, WHEN);
/** @param {number} n */
const mib = (n) => `${count(n)} MiB`;
/** @param {[number, number] | null} range */
const mibs = (range) => (!range ? NONE : range[0] === range[1] ? mib(range[0]) : `${count(range[0])}–${mib(range[1])}`);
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
  pick(row, "model").textContent = modelsOfRun(run.configs).join(", ") || NONE;
  pick(row, "build").textContent = each(run.configs.map((c) => c.build)) || NONE;
  pick(row, "configs").textContent = count(run.configs.length);
  pick(row, "vram").textContent = mibs(vramOf(run.configs));
  pick(row, "outcome").textContent = outcome.text;
  row.style.setProperty("--tone", outcome.tone);
  return row;
}

/** @param {Bench} b */
function benchLabel(b) {
  const what = b.bench === "depth" ? `Depth ${count(b.depth)}` : b.bench === "gen" ? "Gen" : "Real tasks";
  return b.temp == null ? what : `${what}, temp ${b.temp}`;
}

/** @param {Compared} c @param {string} key */
const numbersAt = (c, key) => c.benches.find((b) => benchKey(b) === key) ?? null;

/** @param {Compared} c @param {Bench | null} at @param {number} fastest */
function buildConfig(c, at, fastest) {
  const row = clone("tpl-benches-config");
  pick(row, "name").textContent = c.name;
  pick(row, "where").textContent = `${c.run}, ${c.model}`;
  pick(row, "build").textContent = c.build;
  pick(row, "tps").textContent = fixed(at?.tps, 2);
  row.classList.toggle("best", at?.tps === fastest);
  row.style.setProperty("--share", at?.tps ? `${(100 * at.tps) / fastest}%` : "0%");
  const why = pick(row, "why");
  why.hidden = c.result === "survived" || c.result == null;
  why.textContent = `${c.result}${c.why ? `: ${c.why}` : ""}`;
  pick(row, "ms").textContent = fixed(at?.ms_step, 1);
  pick(row, "tok").textContent = fixed(at?.tok_step, 2);
  pick(row, "accepted").textContent = at?.acceptance == null ? NONE : share(at.acceptance, 1);
  pick(row, "prefill").textContent = fixed(at?.prefill?.tps, 1);
  pick(row, "prefill").title = at?.prefill ? `${count(at.prefill.tokens)} tokens` : "";
  pick(row, "vram").textContent = c.vram_mib == null ? NONE : mib(c.vram_mib);
  return row;
}

/** @param {Compared} c @param {Bench} at @param {number} longest */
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

/** @param {HTMLElement} root @param {Compared[]} compared @param {string} key */
function drawCompared(root, compared, key) {
  const shown = compared.map((c) => ({ c, at: numbersAt(c, key) }));
  const benched = /** @type {{ c: Compared, at: Bench }[]} */ (shown.filter((s) => s.at));
  const fastest = Math.max(0, ...benched.map((s) => s.at.tps ?? 0));
  const longest = Math.max(1, ...benched.map((s) => s.at.ms_step ?? 0));
  pick(root, "nonePicked").hidden = compared.length > 0;
  pick(root, "picked").hidden = !compared.length;
  pick(root, "changesPanel").hidden = !compared.length;
  pick(root, "detail").hidden = !benched.length;
  show(pick(root, "configRows"), shown.map((s) => buildConfig(s.c, s.at, fastest)));
  show(pick(root, "steps"), benched.map((s) => buildStep(s.c, s.at, longest)));

  const prompts = promptNames(benched.map((s) => s.at));
  pick(root, "promptPanel").hidden = !prompts.length;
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
    const picked = firstPicked(runs), benches = benchesOf(runs);
    // The first bench of the run the page opens on.
    const first = benchesOf(runs.filter((r) => picked.has(r.id)))[0] ?? benches[0];
    let key = first ? benchKey(first) : "";
    const draw = () => drawCompared(root, comparedOf(runs, picked), key);

    pick(root, "runs").textContent = count(runs.length);
    pick(root, "configs").textContent = count(runs.reduce((n, r) => n + r.configs.length, 0));
    pick(root, "last").textContent = runs[0] ? when(runs[0].started) : NONE;
    pick(root, "noRuns").hidden = runs.length > 0;
    show(pick(root, "runRows"), runs.map((run) => buildRun(run, picked.has(run.id), (on) => {
      if (on) picked.add(run.id); else picked.delete(run.id);
      draw();
    }, signal)));
    if (benches.length) {
      const picker = await createSegmented({ label: "Bench", value: key,
        options: benches.map((b) => [benchKey(b), benchLabel(b)]),
        onPick: (id) => { key = id; draw(); } }, signal);
      pick(root, "benches").append(picker.el);
    }
    draw();
  },
  unmount() {},
};
