// @ts-check
// The files each model keeps on disk: copies of conversations, and openings.

/** @typedef {import("./status.js").Caches} Caches */
/** @typedef {import("./status.js").CacheFile} CacheFile */
/** @typedef {import("./status.js").Budget} Budget */
/** @typedef {{ name: string, copies: CacheFile[], openings: CacheFile[],
 *              copyBudget: Budget, openingBudget: Budget }} Shelf */

/** @param {Caches} caches @param {string} only the name when the router has one model
 * @returns {Shelf[]} */
export function shelvesOf(caches, only) {
  return (caches.models ?? [caches]).flatMap(({ name = only, disk }) => {
    if (!disk) return [];
    const copies = disk.files.filter((f) => f.kind === "copy");
    const openings = disk.files.filter((f) => f.kind !== "copy");
    return [{ name, copyBudget: disk.copies, openingBudget: disk.openings,
      copies: copies.sort((a, b) => (a.used ?? 0) - (b.used ?? 0)),
      openings: openings.sort((a, b) => b.bytes - a.bytes) }];
  });
}
