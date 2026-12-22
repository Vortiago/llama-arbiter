// @ts-check
// The rain in the gate: one falling mark for each token written.

const MARKS = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉ0123456789";
const SIZE = 620, CELL = 24, FRAME_MS = 45;
/** Marks a second. More than this is a green disc, and work for nothing. */
const MOST = 80;

/** @param {HTMLCanvasElement} canvas @param {AbortSignal} signal
 * @returns {(tokensPerSecond: number) => void} */
export function createRain(canvas, signal) {
  canvas.width = canvas.height = SIZE;
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  /** @type {{ x: number, y: number, v: number }[]} */ let drops = [];
  let rate = 0, owed = 0, last = 0, frame = 0, wet = 0;

  /** @param {number} dt seconds */
  function step(dt) {
    g.globalCompositeOperation = "destination-out";
    g.globalAlpha = 0.1;
    g.fillRect(0, 0, SIZE, SIZE);
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = 1;
    owed += rate * dt;
    for (; owed >= 1; owed--) {
      drops.push({ x: Math.floor((Math.random() * SIZE) / CELL) * CELL, y: -CELL, v: 220 + Math.random() * 260 });
    }
    g.fillStyle = getComputedStyle(canvas).color;
    g.font = `22px ${getComputedStyle(canvas).fontFamily}`;
    for (const d of drops) {
      d.y += d.v * dt;
      g.fillText(MARKS[Math.floor(Math.random() * MARKS.length)], d.x, Math.round(d.y / CELL) * CELL);
    }
    drops = drops.filter((d) => d.y < SIZE + CELL);
    wet = drops.length ? 60 : wet - 1;       // frames until the last trail has faded
  }

  /** @param {number} now */
  function run(now) {
    frame = rate || wet > 0 ? requestAnimationFrame(run) : 0;
    if (now - last < FRAME_MS) return;
    step(Math.min(0.1, (now - last) / 1000));
    last = now;
    if (!frame) g.clearRect(0, 0, SIZE, SIZE);
  }

  function start() {
    if (still.matches) {
      cancelAnimationFrame(frame);
      frame = 0;
      drops = [];
      g.clearRect(0, 0, SIZE, SIZE);
      for (let i = 0; rate && i < 70; i++) step(0.05);
    } else if (rate && !frame) {
      last = performance.now();
      wet = 1;
      frame = requestAnimationFrame(run);
    }
  }

  still.addEventListener("change", start, { signal });
  signal.addEventListener("abort", () => cancelAnimationFrame(frame), { once: true });
  return (tokensPerSecond) => {
    const next = Math.min(MOST, tokensPerSecond);
    if (still.matches && Boolean(next) === Boolean(rate)) return;
    rate = next;
    start();
  };
}
