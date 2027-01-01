// @ts-check
// Each model's effort levels, and what each level a client asks for ends as. No DOM.
import { count } from "../../lib/units.js";

/** @typedef {import("../../lib/status.js").ModelEntry} ModelEntry */
/** @typedef {{ level: string, isDefault: boolean }} Level */
/** @typedef {{ asked: string, cells: string[] }} EffortRow */
/** @typedef {{ models: ModelEntry[], levels: Level[][], rows: EffortRow[] }} EffortTable */

/** The models that say their levels, in the order given, or null when none does.
 * @param {ModelEntry[]} models @returns {EffortTable | null} */
export function effortTable(models) {
  const said = models.filter((m) => m.effort);
  if (!said.length) return null;
  const efforts = said.map((m) => /** @type {import("../../lib/status.js").Effort} */ (m.effort));
  const asked = [...new Set(efforts.flatMap((e) => e.ends.map(([level]) => level)))];
  return {
    models: said,
    levels: efforts.map((e) => e.levels.map((level) => ({ level, isDefault: level === e.default }))),
    rows: asked.map((level) => ({ asked: level, cells: efforts.map((e) => {
      const end = e.ends.find(([from]) => from === level);
      return !end ? count(null) : end[1] ?? "refused";
    }) })),
  };
}
