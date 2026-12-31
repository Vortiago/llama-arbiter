// @ts-check
// A card for each model: what it did in the range, and what it does now.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { drawAddress } from "../../lib/address.js";
import { inModelOrder } from "../../lib/model-order.js";
import { markCard, markOf, paintMark } from "../../lib/model-mark.js";
import { relTime } from "../../lib/format.js";
import { cardOf as readCard } from "../../lib/card.js";
import { cardOf, fastest, speedOf } from "./stats-model.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../lib/stats.js").ModelStats} ModelStats */
/** @typedef {import("../../lib/status.js").Now} Now */

/** @param {HTMLElement} figure @param {ReturnType<typeof speedOf>} speed */
function fillSpeed(figure, speed) {
  pick(figure, "says").textContent = speed?.says ?? "–";
  pick(figure, "between").textContent = speed?.between ?? "";
  pick(figure, "spread").hidden = !speed;
  if (!speed) return;
  figure.style.setProperty("--low", `${speed.low}%`);
  figure.style.setProperty("--high", `${speed.high}%`);
  figure.style.setProperty("--middle", `${speed.middle}%`);
}

/** @param {HTMLElement} host @param {AbortSignal} signal @returns {(stats: Stats) => void} */
export function createCards(host, signal) {
  /** @type {Stats | null} */ let stats = null;
  /** @type {Now | null} */ let now = null;

  /** @param {Element} el @param {ModelStats} model */
  function fill(el, model) {
    const card = /** @type {HTMLElement} */ (el), all = /** @type {Stats} */ (stats);
    const said = cardOf(model, all);
    pick(card, "turns").textContent = said.turns;
    pick(card, "written").textContent = `${said.written} written`;
    pick(card, "share").textContent = said.share;
    pick(card, "time").textContent = said.time;
    pick(card, "read").textContent = said.read;
    pick(card, "cached").textContent = said.cached;
    pick(card, "clients").textContent = said.clients;
    pick(card, "used").textContent = model.last_used ? relTime(model.last_used * 1000) : "–";
    fillSpeed(pick(card, "gen"), speedOf(model.totals.gen_tps, fastest(all.models, "gen_tps")));
    fillSpeed(pick(card, "pre"), speedOf(model.totals.pre_tps, fastest(all.models, "pre_tps")));
    const live = now && readCard(now, routerNow()).models.find((m) => m.name === model.name);
    const { word, mode } = live ?? { word: "", mode: "idle" };
    card.dataset.mode = mode;
    pick(card, "state").textContent = word;
    const mark = markOf(model.name, all.models.map((m) => m.name));
    paintMark(pick(card, "mark"), mark);
    markCard(card, mark, live ? live.place : null);
  }

  /** @param {ModelStats} model */
  function build(model) {
    const card = /** @type {HTMLElement} */ (tpl("tpl-stats-model").firstElementChild);
    pick(card, "name").textContent = model.name;
    pick(card, "address").append(drawAddress(model.name));
    fill(card, model);
    return card;
  }

  const draw = () => { if (stats) reconcileList(host, inModelOrder(stats.models, (m) => m.name), (m) => m.name, build, fill); };
  listen(["now"], (said) => { now = said.now; draw(); }, signal);
  return (next) => { stats = next; draw(); };
}
