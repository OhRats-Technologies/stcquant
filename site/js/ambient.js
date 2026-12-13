// The room: a cold window glow, hanging cables, blinking LEDs and screen grain.
import { rng, TAU, C, lerp } from './engine.js';

export class Ambient {
  constructor() {
    const r = rng(7);
    this.cables = Array.from({ length: 11 }, (_, i) => ({
      x0: r(), x1: r(), sag: 0.25 + r() * 0.55, w: 2 + r() * 7, ph: r() * TAU, sp: 0.15 + r() * 0.3,
      depth: r(), from: r() < 0.5 ? 'top' : 'side',
    }));
    this.leds = Array.from({ length: 70 }, () => ({
      x: r() < 0.6 ? r() * 0.14 : 0.86 + r() * 0.14, y: 0.08 + r() * 0.8, ph: r() * 50, rate: 0.2 + r() * 2.5,
      col: r() < 0.85 ? C.amber : r() < 0.5 ? C.lime : C.blood,
    }));
    this.mood = 1; // 0..1, scenes can dim the room
    this.tint = 0;  // 0 cold, 1 warm
  }
  draw(g, W, H, t) {
    const c = g.c;
    // base: deep night gradient
    const bg = c.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, '#040914');
    bg.addColorStop(0.6, '#03060d');
    bg.addColorStop(1, '#010205');
    c.fillStyle = bg;
    c.fillRect(0, 0, W, H);

    // window light from the upper right
    const m = this.mood;
    const wx = W * 0.82, wy = H * 0.12;
    const win = c.createRadialGradient(wx, wy, 0, wx, wy, Math.max(W, H) * 0.75);
    win.addColorStop(0, `rgba(70,130,210,${0.20 * m})`);
    win.addColorStop(0.35, `rgba(30,70,140,${0.09 * m})`);
    win.addColorStop(1, 'rgba(0,0,0,0)');
    c.fillStyle = win;
    c.fillRect(0, 0, W, H);

    // floor bounce, faint
    const fl = c.createRadialGradient(W * 0.4, H * 1.1, 0, W * 0.4, H * 1.1, H * 0.8);
    fl.addColorStop(0, `rgba(40,70,120,${0.08 * m})`);
    fl.addColorStop(1, 'rgba(0,0,0,0)');
    c.fillStyle = fl;
    c.fillRect(0, 0, W, H);

    // cables: catenary-ish curves from the ceiling, swaying slowly
    for (const k of this.cables) {
      const sway = Math.sin(t * k.sp + k.ph) * 10 * (1 - k.depth * 0.5);
      let x0, y0, x1, y1;
      if (k.from === 'top') {
        x0 = k.x0 * W; y0 = -20; x1 = k.x1 * W; y1 = -20;
      } else {
        x0 = -20; y0 = k.x0 * H * 0.5; x1 = k.x1 * W; y1 = -20;
      }
      const mx = (x0 + x1) / 2 + sway, my = Math.max(y0, y1) + k.sag * H * 0.55 + sway * 0.6;
      const a = 0.45 + 0.4 * (1 - k.depth);
      c.lineCap = 'round';
      c.strokeStyle = `rgba(2,4,9,${a})`;
      c.lineWidth = k.w;
      c.beginPath(); c.moveTo(x0, y0); c.quadraticCurveTo(mx, my, x1, y1); c.stroke();
      // rim light on the window side
      c.strokeStyle = `rgba(90,150,230,${0.07 * m * (1 - k.depth * 0.6)})`;
      c.lineWidth = 1;
      c.beginPath(); c.moveTo(x0 + k.w * 0.3, y0 - k.w * 0.3); c.quadraticCurveTo(mx + k.w * 0.3, my - k.w * 0.4, x1 + k.w * 0.3, y1 - k.w * 0.3); c.stroke();
    }

    // LEDs on the server towers at both edges
    for (const l of this.leds) {
      const on = Math.sin(t * l.rate + l.ph) > 0.2 ? 1 : 0.15;
      const x = l.x * W, y = l.y * H;
      g.dot(x, y, 1.3, l.col, 0.5 * on * m);
      g.glow(x, y, 7, l.col, 0.22 * on * m);
    }
  }
}

// animated grain tile (drawn into a small canvas stretched over the screen)
// Fine analog noise: half-resolution luminance noise with short horizontal smear and
// per-line gain jitter, pre-rendered into a few frames and cycled at random offsets.
export function grainLoop(canvas) {
  const w = canvas.width = Math.ceil(innerWidth / 2), h = canvas.height = Math.ceil(innerHeight / 2);
  const c = canvas.getContext('2d');
  const frames = [];
  for (let f = 0; f < 6; f++) {
    const img = c.createImageData(w, h), d = img.data;
    for (let y = 0; y < h; y++) {
      const gain = 0.85 + Math.random() * 0.3;
      let prev = 128;
      for (let x = 0; x < w; x++) {
        const g = (Math.random() + Math.random() + Math.random() - 1.5) * 150 + 128;
        prev = prev * 0.35 + g * 0.65;
        const v = Math.max(0, Math.min(255, (prev - 128) * gain + 128)), i = (y * w + x) * 4;
        d[i] = d[i + 1] = d[i + 2] = v; d[i + 3] = 255;
      }
    }
    frames.push(img);
  }
  let last = 0;
  function frame(t) {
    if (t - last > 45) {
      last = t;
      c.putImageData(frames[(Math.random() * frames.length) | 0], 0, -((Math.random() * 4) | 0));
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// TV static for the gate screen, with a few rolling bands
export function staticLoop(canvas, isAlive) {
  const w = 220, h = 124;
  canvas.width = w; canvas.height = h;
  const c = canvas.getContext('2d');
  const img = c.createImageData(w, h);
  let roll = 0;
  function frame() {
    if (!isAlive()) return;
    roll = (roll + 0.7) % h;
    const d = img.data;
    for (let y = 0; y < h; y++) {
      const band = Math.abs(y - roll) < 6 ? 1.6 : 1;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const v = Math.random() * 120 * band;
        d[i] = v * 0.55; d[i + 1] = v * 0.8; d[i + 2] = Math.min(255, v * 1.15); d[i + 3] = 255;
      }
    }
    c.putImageData(img, 0, 0);
    requestAnimationFrame(frame);
  }
  frame();
}

export function lerpColor(a, b, t) {
  const pa = parseInt(a.slice(1), 16), pb = parseInt(b.slice(1), 16);
  const r = Math.round(lerp((pa >> 16) & 255, (pb >> 16) & 255, t));
  const gg = Math.round(lerp((pa >> 8) & 255, (pb >> 8) & 255, t));
  const bb = Math.round(lerp(pa & 255, pb & 255, t));
  return '#' + ((1 << 24) | (r << 16) | (gg << 8) | bb).toString(16).slice(1);
}
