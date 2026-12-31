// @ts-check
// The order of models on every view that agrees on no other: by name, with case
// ignored and numbers in their order. Pure.

const NAMES = new Intl.Collator("en", { numeric: true, sensitivity: "base" });

/** Two names that differ in case alone still have one order.
 * @param {string} a @param {string} b @returns {number} */
export const byName = (a, b) => NAMES.compare(a, b) || (a < b ? -1 : a > b ? 1 : 0);

/** A copy of the list, by the model name of each item.
 * @template T
 * @param {T[]} items @param {(item: T) => string} nameOf @returns {T[]} */
export const inModelOrder = (items, nameOf) => [...items].sort((a, b) => byName(nameOf(a), nameOf(b)));
