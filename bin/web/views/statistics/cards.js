// @ts-check
// A card for each model: what it did in the range, and what it does now.
import { pick, tpl } from "../../lib/templates.js";
import { reconcileList } from "../../lib/render.js";
import { listen, routerNow } from "../../lib/feed.js";
import { drawAddress } from "../../lib/address.js";
import { markCard, paintMark } from "../../lib/model-mark.js";
import { relTime } from "../../lib/format.js";
import { cardOf as readCard } from "../../lib/card.js";
import { cardOf, fastest, speedOf } from "./stats-model.js";

/** @typedef {import("../../lib/stats.js").Stats} Stats */
/** @typedef {import("../../lib/stats.js").ModelStats} ModelStats */
/** @typedef {import("../../lib/status.js").Now} Now */
/** @typedef {{ model: ModelStats, live: import("../../lib/card.js").CardModel }} Card */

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

  /** @param {Element} el @param {Card} item */
  function fill(el, { model, live }) {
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
    card.dataset.mode = live.mode;
    pick(card, "state").textContent = live.word;
    paintMark(pick(card, "mark"), live.mark);
    markCard(card, live.mark, live.place);
  }

  /** @param {Card} item */
  function build(item) {
    const card = /** @type {HTMLElement} */ (tpl("tpl-stats-model").firstElementChild);
    pick(card, "name").textContent = item.model.name;
    pick(card, "address").append(drawAddress(item.model.name));
    fill(card, item);
    return card;
  }

  /** A card for each model the router serves and counted, in the order of the models. */
  function draw() {
    if (!stats || !now) return;
    const counted = stats.models;
    const cards = readCard(now, routerNow()).models.flatMap((live) =>
      counted.filter((m) => m.name === live.name).map((model) => ({ model, live })));
    reconcileList(host, cards, ({ model }) => model.name, build, fill);
  }
  listen(["now"], (said) => { now = said.now; draw(); }, signal);
  return (next) => { stats = next; draw(); };
}
