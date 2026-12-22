// @ts-check
// Rows of small buttons where one is picked: by pointing at it, by a tap, or by
// going along its row with the arrow keys. A row is one tab stop, so its
// builder gives one button a tabIndex of 0 and the others -1.

/** @param {HTMLElement} host @param {(button: HTMLButtonElement) => void} onPick @param {AbortSignal} signal */
export function wirePicks(host, onPick, signal) {
  /** @param {Event} e */
  const show = (e) => {
    const button = /** @type {Element} */ (e.target).closest("button");
    if (!button || button.ariaCurrent === "true") return button;
    for (const old of host.querySelectorAll("[aria-current]")) old.removeAttribute("aria-current");
    button.ariaCurrent = "true";
    onPick(button);
    return button;
  };
  host.addEventListener("pointerover", show, { signal });
  host.addEventListener("focusin", (e) => {
    const button = show(e);
    for (const b of button?.parentElement?.querySelectorAll("button") ?? []) b.tabIndex = b === button ? 0 : -1;
  }, { signal });
  host.addEventListener("keydown", (e) => {
    const button = /** @type {Element} */ (e.target).closest("button");
    const next = e.key === "ArrowLeft" ? button?.previousElementSibling : e.key === "ArrowRight" ? button?.nextElementSibling : null;
    if (!(next instanceof HTMLButtonElement)) return;
    e.preventDefault();
    next.focus();
  }, { signal });
}
