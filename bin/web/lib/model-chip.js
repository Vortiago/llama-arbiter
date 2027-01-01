// @ts-check
// The model of a turn, a request or a conversation, the same on every view: the
// model it asked for, in the colour of the model it ran on, and its effort.
import { markIn } from "./model-mark.js";

/** @typedef {import("./model-mark.js").Mark} Mark */
/** @typedef {import("./model-mark.js").Marked} Marked */
/** `label`: the model asked for, "current" for any. `ran`: the model it ran on. `mark`: that one's.
 * @typedef {{ label: string, ran: string | null, mark: Mark | null, effort: string | null }} Chip */

/** What the chip says. An older row that names no asked model shows the one it ran on.
 * @param {{ asked?: string | null, model?: string | null, effort?: string | null }} about
 * @param {Marked[]} models @returns {Chip | null} */
export function chipOf({ asked, model, effort }, models) {
  const label = asked ?? model;
  if (!label) return null;
  return { label, ran: model ?? null, mark: model ? markIn(models, model) : null, effort: effort ?? null };
}

/** How the chip reads in a line of text: "current (b)" when it ran on another name.
 * @param {Chip | null} chip */
export const chipText = (chip) => (!chip ? "" : [chip.ran && chip.ran !== chip.label ? `${chip.label} (${chip.ran})` : chip.label,
  chip.effort].filter(Boolean).join(" "));

/** Fill a `.chip` (shell.css): the tick in the colour of the model it ran on, the asked name,
 * its effort. No chip hides it. @param {Element} el @param {Chip | null} chip */
export function fillChip(el, chip) {
  const node = /** @type {HTMLElement} */ (el);
  node.hidden = !chip;
  if (!chip) return;
  if (node.childElementCount !== 3) {
    const tick = document.createElement("i"), name = document.createElement("span"), effort = document.createElement("span");
    tick.className = "mark";
    effort.className = "dim";
    node.replaceChildren(tick, name, effort);
  }
  const [tick, name, effort] = /** @type {HTMLElement[]} */ ([...node.children]);
  tick.hidden = !chip.mark;
  if (chip.mark) tick.style.setProperty("--colour", chip.mark.colour);
  name.textContent = chip.label;
  effort.textContent = chip.effort ?? "";
  effort.hidden = !chip.effort;
  node.title = chip.ran && chip.ran !== chip.label ? chip.ran : "";
}
