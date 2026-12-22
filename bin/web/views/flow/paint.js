// @ts-check
/**
 * The marks of a turn, on two canvases: one behind the gate, one before it. The
 * prompt goes in at the back as the gate's glyphs. The reply comes out at the
 * front, one mark for each token. The colours and places are the page's own.
 */
import { GLYPHS } from "../../lib/address.js";

/** @typedef {import("./journey.js").Marks} Marks */
/** @typedef {[number, number]} Point */
/** @typedef {{ field: HTMLElement, back: HTMLCanvasElement, front: HTMLCanvasElement, prompt: HTMLElement,
 *              reply: HTMLElement, gate: HTMLElement, shelf: HTMLElement }} Parts */

const RAIN = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉ0123456789";
const COL = 15, ROW = 19, GLYPH = 0.62;
/** The horizon of the gate against its box, and how narrow the tilt makes it. */
const HORIZON = 0.312, TILT = 0.669;

/** @param {number} n */
const mark = (n) => RAIN[(n * 7919 + 13) % RAIN.length];

/** @param {Point} a @param {Point} c @param {Point} b @param {number} u @returns {Point} */
function along(a, c, b, u) {
  const v = 1 - u;
  return [v * v * a[0] + 2 * v * u * c[0] + u * u * b[0], v * v * a[1] + 2 * v * u * c[1] + u * u * b[1]];
}

/** @param {HTMLElement} el */
const boxOf = (el) => ({ x: el.offsetLeft, y: el.offsetTop, w: el.offsetWidth, h: el.offsetHeight });
/** @param {HTMLElement} el */
const inkOf = (el) => getComputedStyle(el).color;

/** @param {HTMLCanvasElement} canvas @param {number} w @param {number} h */
function clean(canvas, w, h) {
  const d = Math.min(2, devicePixelRatio || 1), W = Math.round(w * d), H = Math.round(h * d);
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, w, h);
  return g;
}

/** @param {CanvasRenderingContext2D} g @param {number} n @param {Point} at @param {number} size */
function drawGlyph(g, n, [x, y], size) {
  g.beginPath();
  for (const [px, py] of GLYPHS[(n * 7) % GLYPHS.length]) g.lineTo(x + px * size, y + py * size);
  g.stroke();
}

/** @param {Parts} parts */
export function createPainter(parts) {
  /** @param {HTMLElement} el */
  const gridOf = (el) => {
    const box = boxOf(el);
    return { ...box, cols: Math.max(1, Math.floor(box.w / COL)), rows: Math.max(1, Math.floor(box.h / ROW)) };
  };

  return {
    /** How many marks fit: of the prompt, and of the reply. */
    room() {
      const [p, r] = [gridOf(parts.prompt), gridOf(parts.reply)];
      return { prompt: p.cols * p.rows, screen: r.cols * r.rows };
    },

    /** @param {ReturnType<typeof import("./journey.js").createJourney>} journey @param {Marks | null} marks
     * null for no turn @param {HTMLElement} file where this turn's file is */
    paint(journey, marks, file) {
      const w = parts.field.offsetWidth, h = parts.field.offsetHeight;
      if (!w || !h) return;
      const back = clean(parts.back, w, h), front = clean(parts.front, w, h);
      if (!marks) return;
      const { sent, air } = journey;
      const prompt = gridOf(parts.prompt), reply = gridOf(parts.reply), gate = boxOf(parts.gate), disk = boxOf(file);
      const amber = inkOf(parts.shelf), blue = inkOf(parts.prompt), green = inkOf(parts.reply);
      const r = gate.w * HORIZON;
      /** @type {Point} */ const eye = [gate.x + gate.w / 2, gate.y + gate.h / 2];
      const onDisk = (/** @type {number} */ chance) => /** @type {Point} */ ([disk.x + disk.w / 2 + (chance - 0.5) * Math.min(60, disk.w * 0.7), disk.y + 4]);

      // The prompt. Amber came from the file, blue is new.
      const cell = (/** @type {number} */ n) => /** @type {Point} */ ([prompt.x + prompt.w - COL / 2 - (n % prompt.cols) * COL,
        prompt.y + ROW / 2 + Math.floor(n / prompt.cols) * ROW]);
      back.lineWidth = 1.5;
      back.lineCap = back.lineJoin = "round";
      back.globalAlpha = 0.75;
      back.strokeStyle = amber;
      for (let n = sent.pass; n < sent.load - journey.flying("load"); n++) drawGlyph(back, n, cell(n), GLYPH);
      back.strokeStyle = blue;
      for (let n = marks.old + sent.read; n < marks.old + marks.fresh; n++) drawGlyph(back, n, cell(n), GLYPH);
      for (const a of air) {
        if (a.kind === "load") {
          const to = cell(a.n), from = onDisk(a.r);
          back.strokeStyle = amber;
          back.globalAlpha = 0.9;
          drawGlyph(back, a.n, along(from, [to[0] + (from[0] - to[0]) / 4, from[1] - 30], to, 1 - (1 - a.u) ** 2), GLYPH);
        } else if (a.kind === "pass" || a.kind === "read") {
          const n = a.kind === "read" ? marks.old + a.n : a.n, from = cell(n), u = a.u ** 2;
          back.strokeStyle = a.kind === "read" ? blue : amber;
          back.globalAlpha = Math.min(1, 0.7 + u);
          drawGlyph(back, n, along(from, [eye[0] - r * 1.5, from[1]], [eye[0], eye[1] + (a.r - 0.5) * r * 0.7], u), GLYPH + u / 2);
        }
      }

      // Each mark that arrives makes a wave on the horizon.
      front.strokeStyle = blue;
      front.lineWidth = 2;
      for (const wave of journey.waves) {
        front.globalAlpha = 0.7 * (1 - wave);
        front.beginPath();
        front.ellipse(eye[0], eye[1], r * TILT * wave, r * wave, 0, 0, 2 * Math.PI);
        front.stroke();
      }

      // The reply fills from the top, then its first lines go out of sight.
      const end = Math.floor((Math.max(1, sent.write) - 1) / reply.cols), base = Math.min(end, reply.rows - 1);
      const lineOf = (/** @type {number} */ n) => end - Math.floor(n / reply.cols);
      const spot = (/** @type {number} */ n) => /** @type {Point} */ ([reply.x + (n % reply.cols) * COL, reply.y + (base - lineOf(n)) * ROW + COL]);
      const shade = (/** @type {number} */ n) => Math.max(0.1, 0.95 - (0.7 * lineOf(n)) / reply.rows);
      front.fillStyle = green;
      front.font = `15px ${getComputedStyle(parts.reply).fontFamily}`;
      for (let n = Math.max(0, (end - reply.rows + 1) * reply.cols); n < sent.write - journey.flying("write") - sent.save; n++) {
        front.globalAlpha = shade(n);
        front.fillText(mark(n), ...spot(n));
      }
      for (const a of air) {
        const flicker = Math.floor(a.u * 8);
        if (a.kind === "write") {
          front.fillStyle = green;
          front.globalAlpha = Math.min(1, 0.3 + 2 * a.u);
          front.fillText(mark(a.n + flicker), ...along([eye[0] + (a.r - 0.5) * r * 0.5, eye[1] + (0.5 - a.r) * r * 0.9],
            [eye[0] + r * 1.6, eye[1] - r * 0.5], spot(a.n), 1 - (1 - a.u) ** 2));
        } else if (a.kind === "save") {
          // The last line falls first.
          const n = sent.write - 1 - a.n, from = spot(n), to = onDisk(a.r);
          front.fillStyle = a.u > 0.7 ? amber : green;
          front.globalAlpha = Math.max(shade(n), Math.min(1, 0.4 + a.u));
          front.fillText(mark(n + flicker), ...along(from, [from[0], to[1] - 20], to, a.u ** 2));
        }
      }
      front.globalAlpha = back.globalAlpha = 1;
    },
  };
}
