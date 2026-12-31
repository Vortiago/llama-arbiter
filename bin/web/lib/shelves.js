// @ts-check
// The files each model keeps on disk: copies of conversations, and openings.
import { inModelOrder } from "./model-order.js";

/** @typedef {import("./status.js").Caches} Caches */
/** @typedef {import("./status.js").CacheFile} CacheFile */
/** @typedef {import("./status.js").Budget} Budget */
/** @typedef {{ name: string, copies: CacheFile[], openings: CacheFile[],
 *              copyBudget: Budget, openingBudget: Budget }} Shelf */

/** By model name. @param {Caches} caches @returns {Shelf[]} */
export function shelvesOf(caches) {
  return inModelOrder(caches.models, (m) => m.name).flatMap(({ name, disk }) => {
    if (!disk) return [];
    const copies = disk.files.filter((f) => f.kind === "copy");
    const openings = disk.files.filter((f) => f.kind !== "copy");
    return [{ name, copyBudget: disk.copies, openingBudget: disk.openings,
      copies: copies.sort((a, b) => (a.used ?? 0) - (b.used ?? 0)),
      openings: openings.sort((a, b) => b.bytes - a.bytes) }];
  });
}
