// @ts-check
/**
 * Models: how each model is used and how fast it runs, over an hour, a day,
 * a week or a month. The source is /router/stats (bin/router/store/stats.py),
 * which reads the event log each model's pool writes, so the numbers go on
 * across swaps and router restarts. /router/models names the model loaded now.
 */
import { loadTemplates, tpl, pick, mount } from "../../lib/templates.js";
import { renderRegion } from "../../lib/render.js";
import { num, time, date, relTime } from "../../lib/format.js";
import { niceMax, compact, stack, runs, cardShares, swapMarks, ticks } from "./stats-model.js";

/** @typedef {import("./stats-model.js").Summary} Summary */
/** @typedef {import("./stats-model.js").ModelRow} ModelRow */
/** @typedef {import("./stats-model.js").Spread} Spread */
/** @typedef {import("./stats-model.js").CountKey} CountKey */
/** @typedef {{ key: CountKey | "gen_tps" | "pre_tps" | "card", kind: "bars" | "lines" | "card",
 *   title: string, sub: string }} ChartSpec */

const SVG = "http://www.w3.org/2000/svg";
const W = 640, H = 170, L = 40, R = 40, T = 12, B = 24, GAP = 2;
const PLOT_W = W - L - R, BASE = H - B;
const REFRESH_MS = 30_000;
const STORE = "model-stats-range";

/** @type {ChartSpec[]} */
const CHARTS = [
  { key: "requests", kind: "bars", title: "requests", sub: "per bucket, the models stacked" },
  { key: "gen_tps", kind: "lines", title: "generate tok/s",
    sub: "median, band p10–p90; replies of 16 tokens or more" },
  { key: "pre_tps", kind: "lines", title: "prefill tok/s",
    sub: "median, band p10–p90; reads of 256 tokens or more" },
  { key: "tokens_out", kind: "bars", title: "tokens generated", sub: "per bucket" },
  { key: "tokens_read", kind: "bars", title: "prompt tokens read", sub: "computed on the card, not taken from a cache" },
  { key: "card", kind: "card", title: "loaded", sub: "the share of each bucket a model was loaded; ○ a swap" },
];

/** @param {string} name @param {Record<string, string | number>} attrs */
function el(name, attrs) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/** @param {SVGElement} g @param {number} x @param {number} y @param {string} text
 * @param {Record<string, string | number>} [attrs] */
function label(g, x, y, text, attrs = {}) {
  const t = el("text", { x: x.toFixed(1), y: y.toFixed(1), ...attrs });
  t.textContent = text;
  g.appendChild(t);
}

/** A model's colour slot: its place in the server's list, fixed. @param {number} i */
const slotOf = (i) => `s${Math.min(i + 1, 3)}`;

/** The label of a bucket's start, in the viewer's time zone. @param {string} range */
function bucketLabel(range) {
  return (/** @type {number} */ t) => {
    const ms = t * 1000;
    if (range === "week") return time(ms, { weekday: "short", hour: "2-digit", minute: "2-digit" });
    if (range === "month") return date(ms, { month: "short", day: "numeric" });
    return time(ms);
  };
}

/** @param {Spread} s */
const spreadText = (s) => (s ? `${num(s[1])} (${num(s[0])}–${num(s[2])})` : "–");

// ---------------------------------------------------------------- charts
/** The column of bucket i: its left edge and width. @param {number} i @param {number} n */
function column(i, n) {
  const w = PLOT_W / n;
  return { x: L + i * w + GAP / 2, w: Math.max(1, w - GAP), mid: L + (i + 0.5) * w };
}

/** Gridlines at 0, half and the top, with their values, and the time ticks.
 * @param {SVGElement} g @param {Summary} s @param {number} max @param {(v: number) => string} fmt */
function frame(g, s, max, fmt) {
  const y = (/** @type {number} */ v) => T + (BASE - T) * (1 - v / max);
  for (const f of [0, 0.5, 1]) {
    g.appendChild(el("line", { class: "grid", x1: L, x2: W - R, y1: y(f * max), y2: y(f * max) }));
    label(g, L - 5, y(f * max) + 4, fmt(f * max), { "text-anchor": "end" });
  }
  const n = s.models[0]?.buckets.t.length ?? 1;
  for (const tick of ticks(s, bucketLabel(s.range))) {
    label(g, column(tick.i, n).mid, H - 6, tick.text,
          { "text-anchor": tick.i === 0 ? "start" : tick.i === n - 1 ? "end" : "middle" });
  }
  return y;
}

/** Stacked bars, one segment per model. @param {SVGElement} g @param {Summary} s @param {CountKey} key */
function drawBars(g, s, key) {
  const { columns, max: top } = stack(s.models, key);
  const max = niceMax(top);
  const y = frame(g, s, max, compact);
  columns.forEach((col, i) => {
    const { x, w } = column(i, columns.length);
    col.forEach((seg, m) => {
      if (seg.y1 <= seg.y0) return;
      const y1 = y(seg.y1), y0 = y(seg.y0);
      // A 2px gap of surface between two segments of one column.
      const h = Math.max(1, y0 - y1 - (seg.y0 > 0 ? GAP : 0));
      g.appendChild(el("rect", { class: `col ${slotOf(m)}`, x: x.toFixed(1), y: y1.toFixed(1),
                                  width: w.toFixed(1), height: h.toFixed(1), rx: Math.min(2, w / 2) }));
    });
  });
}

/** Per model: the p10–p90 band, the median line, a dot on a lone point and
 * on the newest, and the newest median at the right edge.
 * @param {SVGElement} g @param {Summary} s @param {"gen_tps" | "pre_tps"} key */
function drawLines(g, s, key) {
  const top = Math.max(0, ...s.models.flatMap((m) => m.buckets[key].map((v) => (v ? v[2] : 0))));
  const max = niceMax(top);
  const y = frame(g, s, max, (v) => num(v));
  const n = s.models[0]?.buckets.t.length ?? 1;
  /** @type {number[]} */ const ends = [];
  s.models.forEach((m, mi) => {
    const cls = slotOf(mi);
    const spreads = m.buckets[key];
    const parts = runs(spreads.map((v) => (v ? v[1] : null)));
    for (const run of parts) {
      const up = run.map((p) => `${column(p.i, n).mid.toFixed(1)},${y(/** @type {[number, number, number]} */ (spreads[p.i])[2]).toFixed(1)}`);
      const down = run.slice().reverse()
        .map((p) => `${column(p.i, n).mid.toFixed(1)},${y(/** @type {[number, number, number]} */ (spreads[p.i])[0]).toFixed(1)}`);
      if (run.length > 1) g.appendChild(el("polygon", { class: `band ${cls}`, points: [...up, ...down].join(" ") }));
      const d = run.map((p, k) => `${k ? "L" : "M"}${column(p.i, n).mid.toFixed(1)},${y(p.v).toFixed(1)}`).join(" ");
      if (run.length > 1) g.appendChild(el("path", { class: `line ${cls}`, d }));
      if (run.length === 1) g.appendChild(el("circle", { class: `dot ${cls}`, cx: column(run[0].i, n).mid.toFixed(1),
                                                         cy: y(run[0].v).toFixed(1), r: 4 }));
    }
    const last = parts.at(-1)?.at(-1);
    if (!last) return;
    g.appendChild(el("circle", { class: `dot ${cls}`, cx: column(last.i, n).mid.toFixed(1), cy: y(last.v).toFixed(1), r: 4 }));
    // The newest median at the right edge; a second label keeps 12px away.
    let ly = y(last.v) + 4;
    for (const other of ends) if (Math.abs(other - ly) < 12) ly = other + (ly >= other ? 12 : -12);
    ends.push(ly);
    label(g, W - R + 6, ly, num(last.v, { maximumFractionDigits: 0 }), { class: "end" });
  });
}

/** Per bucket, the share each model was loaded, stacked on an idle column,
 * with a mark per swap. @param {SVGElement} g @param {Summary} s */
function drawCard(g, s) {
  const y = frame(g, s, 1, (v) => `${Math.round(v * 100)}%`);
  const shares = cardShares(s);
  shares.forEach((row, i) => {
    const { x, w } = column(i, shares.length);
    g.appendChild(el("rect", { class: "empty", x: x.toFixed(1), y: y(1).toFixed(1), width: w.toFixed(1),
                               height: (y(0) - y(1)).toFixed(1), rx: Math.min(2, w / 2) }));
    let base = 0;
    s.models.forEach((m, mi) => {
      const v = row[m.name] || 0;
      if (v <= 0) return;
      const y1 = y(base + v), y0 = y(base);
      g.appendChild(el("rect", { class: `col ${slotOf(mi)}`, x: x.toFixed(1), y: y1.toFixed(1), width: w.toFixed(1),
                                 height: Math.max(1, y0 - y1 - (base > 0 ? GAP : 0)).toFixed(1),
                                 rx: Math.min(2, w / 2) }));
      base += v;
    });
  });
  for (const mark of swapMarks(s)) {
    const x = L + mark.at * PLOT_W;
    g.appendChild(el("line", { class: "swapmark", x1: x.toFixed(1), x2: x.toFixed(1), y1: T - 2, y2: BASE }));
    g.appendChild(el("circle", { class: "swapdot", cx: x.toFixed(1), cy: T - 2, r: 4 }));
  }
}

/** @param {Summary} s @param {ChartSpec} spec */
function buildChart(s, spec) {
  const fig = tpl("tpl-model-chart");
  pick(fig, "title").textContent = spec.title;
  pick(fig, "sub").textContent = spec.sub;
  const svg = pick(fig, "svg");
  svg.dataset.chart = spec.key;
  svg.setAttribute("aria-label", `${spec.title}, ${spec.sub}`);
  const plot = /** @type {SVGElement} */ (/** @type {unknown} */ (pick(fig, "plot")));
  if (spec.kind === "bars") drawBars(plot, s, /** @type {CountKey} */ (spec.key));
  else if (spec.kind === "lines") drawLines(plot, s, /** @type {"gen_tps" | "pre_tps"} */ (spec.key));
  else drawCard(plot, s);
  return fig;
}

/** @param {Summary} s */
function buildCharts(s) {
  const frag = new DocumentFragment();
  for (const spec of CHARTS) frag.appendChild(buildChart(s, spec));
  return frag;
}

/** The legend: a swatch and a name per model, in the server's order. @param {Summary} s */
function buildLegend(s) {
  const frag = new DocumentFragment();
  s.models.forEach((m, i) => {
    const key = document.createElement("span");
    key.className = `key ${slotOf(i)}`;
    key.appendChild(document.createElement("i"));
    key.append(m.id);
    frag.appendChild(key);
  });
  return frag;
}

// ---------------------------------------------------------------- cards
/** @param {Summary} s @param {string | null} loaded */
function buildCards(s, loaded) {
  const frag = new DocumentFragment();
  const span = Math.max(1, Math.min(s.now, s.end) - s.start);
  s.models.forEach((m, i) => {
    const card = tpl("tpl-model-card");
    const root = /** @type {HTMLElement} */ (card.firstElementChild);
    root.classList.add(slotOf(i));
    pick(card, "name").textContent = m.name;
    pick(card, "id").textContent = m.id;
    const state = pick(card, "state");
    const on = loaded === null ? s.models.length === 1 : loaded === m.name;
    state.textContent = on ? "loaded now" : "not loaded";
    state.classList.toggle("on", on);
    const t = m.totals;
    pick(card, "requests").textContent = compact(t.requests || 0);
    pick(card, "gen").textContent = t.gen_tps ? num(t.gen_tps[1]) : "–";
    pick(card, "genNote").textContent = t.gen_tps
      ? `generate tok/s, ${num(t.gen_tps[0])}–${num(t.gen_tps[2])}` : "generate tok/s";
    pick(card, "pre").textContent = t.pre_tps ? num(t.pre_tps[1], { maximumFractionDigits: 0 }) : "–";
    pick(card, "preNote").textContent = t.pre_tps
      ? `prefill tok/s, ${num(t.pre_tps[0], { maximumFractionDigits: 0 })}–${num(t.pre_tps[2], { maximumFractionDigits: 0 })}`
      : "prefill tok/s";
    pick(card, "share").textContent = `${Math.round(100 * Math.min(1, (t.card_s || 0) / span))}%`;
    const clients = Object.entries(t.clients || {}).sort((a, b) => b[1] - a[1])
      .map(([c, n]) => `${c} ${compact(n)}`).join(", ");
    pick(card, "detail").textContent = [
      `tokens: ${compact(t.tokens_read || 0)} read, ${compact(t.tokens_cached || 0)} from cache, ${compact(t.tokens_out || 0)} out`,
      m.last_used ? `last used ${relTime(m.last_used * 1000)}` : "not used in the last month",
      clients ? `clients: ${clients}` : "",
    ].filter(Boolean).join(" · ");
    frag.appendChild(card);
  });
  return frag;
}

// ---------------------------------------------------------------- swaps and the table
/** @param {Summary} s */
function buildSwaps(s) {
  const frag = new DocumentFragment();
  const id = (/** @type {string} */ name) => s.models.find((m) => m.name === name)?.name ?? name;
  const list = [...s.swaps].reverse().slice(0, 20);
  if (!list.length) {
    const row = tpl("tpl-swap-row");
    pick(row, "what").textContent = "no swap in this range";
    frag.appendChild(row);
    return frag;
  }
  frag.appendChild(tpl("tpl-swap-head"));
  for (const w of list) {
    const row = tpl("tpl-swap-row");
    pick(row, "when").textContent = s.range === "hour" || s.range === "day"
      ? time(w.ts * 1000) : date(w.ts * 1000, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    const what = pick(row, "what");
    what.textContent = `${id(w.from)} → ${id(w.to)}` + (w.ok ? "" : ` failed: ${w.error || ""}`);
    what.classList.toggle("failed", !w.ok);
    pick(row, "took").textContent = `${num(w.seconds, { maximumFractionDigits: 1 })} s`;
    pick(row, "waiters").textContent = w.waiters === undefined ? "–" : String(w.waiters);
    pick(row, "waited").textContent = w.oldest_wait === undefined ? "–"
      : `${num(w.oldest_wait, { maximumFractionDigits: 0 })} s`;
    frag.appendChild(row);
  }
  return frag;
}

/** Every bucket with something in it, newest first: the numbers behind the
 * charts, for the reader who wants them exact. @param {Summary} s */
function buildTable(s) {
  const frag = new DocumentFragment();
  const head = document.createElement("thead");
  const hr = head.insertRow();
  const th = (/** @type {HTMLTableRowElement} */ row, /** @type {string} */ text) => {
    const c = document.createElement("th");
    c.textContent = text;
    row.appendChild(c);
  };
  th(hr, "bucket");
  for (const m of s.models) for (const f of ["requests", "gen tok/s", "prefill tok/s", "tokens out", "loaded"]) th(hr, `${m.name} ${f}`);
  frag.appendChild(head);
  const body = document.createElement("tbody");
  const t = s.models[0]?.buckets.t ?? [];
  const at = bucketLabel(s.range);
  for (let i = t.length - 1; i >= 0; i--) {
    const used = s.models.some((m) => m.buckets.requests[i] || m.buckets.card_s[i]);
    if (!used) continue;
    const row = body.insertRow();
    row.insertCell().textContent = at(t[i]);
    for (const m of s.models) {
      const b = m.buckets;
      for (const text of [String(b.requests[i]), spreadText(b.gen_tps[i]), spreadText(b.pre_tps[i]),
                          compact(b.tokens_out[i]), `${Math.round(b.card_s[i])} s`]) {
        row.insertCell().textContent = text;
      }
    }
  }
  frag.appendChild(body);
  return frag;
}

// ---------------------------------------------------------------- hover
/** The tooltip's lines for chart `key` at bucket i. @param {Summary} s @param {string} key @param {number} i */
function tipLines(s, key, i) {
  const shares = key === "card" ? cardShares(s) : null;
  const lines = s.models.map((m, mi) => {
    let value = "–";
    if (shares) value = `${Math.round(100 * (shares[i]?.[m.name] || 0))}%`;
    else if (key === "gen_tps" || key === "pre_tps") value = spreadText(m.buckets[key][i]);
    else value = num(m.buckets[/** @type {CountKey} */ (key)][i] || 0);
    return { cls: slotOf(mi), name: m.name, value };
  });
  const t = s.models[0]?.buckets.t ?? [];
  const swaps = key === "card"
    ? s.swaps.filter((w) => w.ts >= t[i] && w.ts < t[i] + s.step)
      .map((w) => `swap ${w.from} → ${w.to}, ${num(w.seconds, { maximumFractionDigits: 0 })} s`)
    : [];
  return { when: `${bucketLabel(s.range)(t[i])} – ${bucketLabel(s.range)(t[i] + s.step)}`, lines, swaps };
}

/** @param {HTMLElement} tip @param {Summary} s @param {string} key @param {number} i */
function fillTip(tip, s, key, i) {
  const { when, lines, swaps } = tipLines(s, key, i);
  const head = document.createElement("span");
  head.className = "when";
  head.textContent = when;
  const rows = lines.map((l) => {
    const row = document.createElement("span");
    row.className = `line ${l.cls}`;
    const b = document.createElement("b");
    b.textContent = l.value;
    row.append(document.createElement("i"), l.name, b);
    return row;
  });
  const notes = swaps.map((text) => {
    const n = document.createElement("span");
    n.className = "when";
    n.textContent = text;
    return n;
  });
  tip.replaceChildren(head, ...rows, ...notes); // static-render: a tooltip, rebuilt on each move
}

// ---------------------------------------------------------------- the view
export default {
  id: "model-stats",

  /** @param {HTMLElement} container @param {unknown} _data
   *  @param {{ loadCSS: Function, every: Function, signal: AbortSignal }} helpers */
  async mount(container, _data, { loadCSS, every, signal }) {
    loadCSS(import.meta.url, "../shared.css", signal);
    loadCSS(import.meta.url, "./style.css", signal);
    await loadTemplates(new URL("./model-stats.html", import.meta.url).href, { signal });
    if (signal.aborted) throw new DOMException("mount cancelled", "AbortError");

    mount(container, tpl("tpl-model-stats"));
    const root = /** @type {HTMLElement} */ (container.querySelector(".model-stats"));
    const ranges = pick(root, "ranges"), note = pick(root, "note"), cards = pick(root, "cards");
    const legend = pick(root, "legend"), charts = pick(root, "charts"), swaps = pick(root, "swaps");
    const table = pick(root, "table"), tip = pick(root, "tip");

    let range = localStorage.getItem(STORE) || "day";
    /** @type {Summary | null} */ let current = null;

    const load = async () => {
      /** @type {string | null} */ let loaded = null;
      try {
        const r = await fetch("/router/models", { cache: "no-store", signal });
        if (r.ok) loaded = (await r.json()).loaded;
      } catch { /* one model, or the router is down */ }
      const r = await fetch(`/router/stats?range=${encodeURIComponent(range)}`, { cache: "no-store", signal });
      if (!r.ok) {
        note.textContent = r.status === 404 ? "the router's event log is off: no stats" : `stats: HTTP ${r.status}`;
        return;
      }
      /** @type {Summary} */
      const s = await r.json();
      current = s;
      const step = s.step >= 86400 ? `${s.step / 86400} day` : s.step >= 3600 ? `${s.step / 3600} h`
        : `${s.step / 60} min`;
      note.textContent = `one bar per ${step}, since ${date(s.start * 1000, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}`;
      for (const b of ranges.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.range === range));
      const sig = JSON.stringify([s.range, s.start, s.models, s.swaps, loaded]);
      renderRegion(cards, () => buildCards(s, loaded), { sig: `c${sig}` });
      renderRegion(legend, () => buildLegend(s), { sig: `l${JSON.stringify(s.models.map((m) => m.id))}` });
      renderRegion(charts, () => buildCharts(s), { sig: `g${sig}` });
      renderRegion(swaps, () => buildSwaps(s), { sig: `s${JSON.stringify([s.range, s.swaps])}` });
      renderRegion(table, () => buildTable(s), { sig: `t${sig}` });
    };
    const reload = () => load().catch((e) => {
      if (/** @type {{ name?: string }} */ (e)?.name !== "AbortError") note.textContent = `stats: ${e}`;
    });

    for (const name of ["hour", "day", "week", "month"]) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "small";
      b.dataset.range = name;
      b.textContent = name;
      b.setAttribute("aria-pressed", String(name === range));
      b.addEventListener("click", () => {
        range = name;
        localStorage.setItem(STORE, name);
        reload();
      }, { signal });
      ranges.appendChild(b);
    }

    // One crosshair and tooltip for every chart: the bucket under the pointer.
    charts.addEventListener("pointermove", (e) => {
      const svg = /** @type {Element | null} */ (e.target instanceof Element ? e.target.closest("svg[data-chart]") : null);
      if (!svg || !current) { tip.hidden = true; return; }
      const box = svg.getBoundingClientRect();
      const vx = ((e.clientX - box.left) / box.width) * W;
      const n = current.models[0]?.buckets.t.length ?? 0;
      const i = Math.floor(((vx - L) / PLOT_W) * n);
      for (const c of charts.querySelectorAll(".cross")) c.setAttribute("visibility", "hidden");
      if (i < 0 || i >= n) { tip.hidden = true; return; }
      const cross = svg.querySelector(".cross");
      const x = column(i, n).mid.toFixed(1);
      cross?.setAttribute("x1", x);
      cross?.setAttribute("x2", x);
      cross?.setAttribute("visibility", "visible");
      fillTip(tip, current, /** @type {HTMLElement} */ (/** @type {unknown} */ (svg)).dataset.chart || "", i);
      tip.hidden = false;
      const left = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
      tip.style.left = `${left}px`;
      tip.style.top = `${e.clientY + 14}px`;
    }, { signal });
    charts.addEventListener("pointerleave", () => {
      tip.hidden = true;
      for (const c of charts.querySelectorAll(".cross")) c.setAttribute("visibility", "hidden");
    }, { signal });

    await reload();
    every(reload, REFRESH_MS, signal);
  },

  unmount() {},
};
