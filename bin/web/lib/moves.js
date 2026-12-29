// @ts-check
// When the page draws again for the clock alone. Pure.

/** True while a swap runs, a card hold counts down, a run is live, or a request waits.
 * The feed sends these as the time they began or end, so a view counts on.
 * @param {import("./status.js").Now} now */
export function moves({ card, flow, waiting }) {
  return Boolean(card?.swap_to || (card?.held && card.hold_until != null) || flow?.live.length || waiting
    || Object.values(card?.waiting ?? {}).some((n) => n > 0));
}
