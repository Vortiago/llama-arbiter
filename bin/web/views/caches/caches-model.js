// @ts-check
// The disks under the caches, and how turns started. No DOM.

import { startName } from "../../lib/status.js";

/** @typedef {import("../../lib/status.js").Mount} Mount */

/** The disks under the files. Models have their own directories on one disk, and
 * the same size and free space is the same disk.
 * @param {Record<string, Mount[]>} mounts */
export function disksOf(mounts) {
  /** @type {Map<string, Mount>} */ const disks = new Map();
  for (const mount of Object.values(mounts).flat()) {
    const key = `${mount.total} ${mount.free}`;
    if (!disks.has(key)) disks.set(key, mount);
  }
  return [...disks.values()].map(({ path, total, free }) =>
    ({ path, free, used: total ? (100 * (total - free)) / total : 0 }));
}

/** How the turns of all models started, the most common way first.
 * @param {import("../../lib/stats.js").Stats} stats @returns {[string, number][]} */
export function startsOf({ models }) {
  /** @type {Map<string, number>} */ const by = new Map();
  for (const m of models) {
    for (const [started, n] of Object.entries(m.totals.starts ?? {})) {
      const how = startName(started);
      by.set(how, (by.get(how) ?? 0) + n);
    }
  }
  return [...by].sort((a, b) => b[1] - a[1]);
}
