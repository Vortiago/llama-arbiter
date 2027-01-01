// @ts-check
// What an engine away from the card says it does: its model waits in RAM, or
// leaves or takes the card. The router sends the engine's own state word. Pure.

/** @typedef {import("./status.js").Backend} Backend */
/** @typedef {import("./modes.js").Mode} Mode */
/** @typedef {{ word: string, mode: Mode }} Looks */

/** The first one a backend says wins over the ones after it.
 * @type {[string, Looks][]} */
const LOOKS = [
  ["releasing", { word: "Unloading", mode: "swap" }],
  ["taking", { word: "Loading", mode: "swap" }],
  ["released", { word: "In RAM", mode: "idle" }],
];

/** @param {Backend[]} backends @returns {Looks | null} */
export function awayOf(backends) {
  const found = LOOKS.find(([state]) => backends.some((be) => be.state === state));
  return found ? found[1] : null;
}
