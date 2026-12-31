// @ts-check
// The files each model keeps on disk: copies of conversations, and openings.

/** @typedef {import("./status.js").Caches} Caches */
/** @typedef {import("./status.js").CacheFile} CacheFile */
/** @typedef {import("./status.js").Budget} Budget */
/** @typedef {{ name: string, mark: import("./model-mark.js").Mark | null, copies: CacheFile[], openings: CacheFile[],
 *              copyBudget: Budget, openingBudget: Budget }} Shelf */

/** In the order of the models, each with its model's mark.
 * @param {Caches} caches @param {import("./status.js").ModelEntry[]} models @returns {Shelf[]} */
export function shelvesOf(caches, models) {
  return models.flatMap(({ name, mark }) => {
    const disk = caches.models.find((m) => m.name === name)?.disk;
    if (!disk) return [];
    const copies = disk.files.filter((f) => f.kind === "copy");
    const openings = disk.files.filter((f) => f.kind !== "copy");
    return [{ name, mark, copyBudget: disk.copies, openingBudget: disk.openings,
      copies: copies.sort((a, b) => (a.used ?? 0) - (b.used ?? 0)),
      openings: openings.sort((a, b) => b.bytes - a.bytes) }];
  });
}
