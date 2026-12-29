// @ts-check
// Which waiting rows fit, and how many turns fold into the count after them.

/** @template {{ count: number }} T
 * @param {T[]} list the rows, oldest first
 * @param {number | null} limit the most rows to show; null shows all
 * @returns {{ rows: T[], more: number, total: number }} */
export function shownOf(list, limit) {
  const turns = (/** @type {T[]} */ rows) => rows.reduce((n, r) => n + r.count, 0);
  const rows = limit == null ? list : list.slice(0, limit);
  const total = turns(list);
  return { rows, more: total - turns(rows), total };
}
