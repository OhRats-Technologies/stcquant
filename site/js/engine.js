// Minimal 2D/3D canvas math engine: tweens, glow drawing, an orbit camera,
// cable-style widgets and a Scene base class. No dependencies.

export const TAU = Math.PI * 2;
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const unlerp = (a, b, x) => (x - a) / (b - a);

export const ease = {
  lin: t => t,
  io: t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
  out: t => 1 - Math.pow(1 - t, 3),
  expo: t => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t)),
  back: t => { const c = 1.6; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); },
};

export const C = {
  ink: '#02040a',
  phos: '#9ff6ff',
  cyan: '#49d8ff',
  glow: '#49b8ff',
  amber: '#ffb547',
  blood: '#ff4d6d',
  rose: '#ff6fa8',
  violet: '#a98bff',
  lime: '#b8ff7a',
  paper: '#cfe2f7',
  dim: '#7590b4',
  deep: '#1a3358',
};
// Ungerboeck coset colors, c = 0..3 (v = 2c+1 mod 8)
export const COSET = [C.cyan, C.amber, C.rose, C.violet];

export const MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace';
export const SERIF = '"Instrument Serif", "Times New Roman", serif';

// ---------- random ----------
export function rng(seed = 1) {
  let a = seed >>> 0;
  const r = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  r.gauss = () => {
    let u = 0;
    while (u === 0) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * r());
  };
  return r;
}

// ---------- normal distribution ----------
export function erfc(x) {
  // Numerical Recipes erfcc, fractional error < 1.2e-7
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}
export const Phi = x => (x === Infinity ? 1 : x === -Infinity ? 0 : 0.5 * erfc(-x / Math.SQRT2));
export const phi = x => (Math.abs(x) === Infinity ? 0 : Math.exp(-0.5 * x * x) / Math.sqrt(TAU));

// Exact MSE of a midrise uniform quantizer with N levels and step d on N(0,1).
export function uniformMSE(N, d) {
  let mse = 0;
  for (let i = 0; i < N; i++) {
    const q = (i - (N - 1) / 2) * d;
    const a = i === 0 ? -Infinity : q - d / 2;
    const b = i === N - 1 ? Infinity : q + d / 2;
    const xa = a === -Infinity ? 0 : a * phi(a), xb = b === Infinity ? 0 : b * phi(b);
    mse += (1 + q * q) * (Phi(b) - Phi(a)) - (xb - xa) + 2 * q * (phi(b) - phi(a));
  }
  return mse;
}
export function optimalStep(N) {
  let lo = 0.01, hi = 4 / Math.sqrt(N) + 1;
  for (let k = 0; k < 80; k++) {
    const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
    if (uniformMSE(N, m1) < uniformMSE(N, m2)) hi = m2; else lo = m1;
  }
  return (lo + hi) / 2;
}

// ---------- tween ----------
export class Tw {
  constructor(v = 0) { this.v = v; this.from = v; this.to = v; this.t = 1; this.d = 1; this.e = ease.io; }
  set(to, d = 0.9, e = ease.io) {
    if (Tw.instant || d <= 0) { this.v = this.from = this.to = to; this.t = 1; return this; }
    this.from = this.v; this.to = to; this.d = d; this.t = 0; this.e = e; return this;
  }
  snap(v) { this.v = this.from = this.to = v; this.t = 1; return this; }
  update(dt) {
    if (this.t < 1) { this.t = Math.min(1, this.t + dt / this.d); this.v = lerp(this.from, this.to, this.e(this.t)); }
  }
  get busy() { return this.t < 1; }
}
Tw.instant = false;

// ---------- glow sprites ----------
const sprites = new Map();
function sprite(color) {
  let s = sprites.get(color);
  if (s) return s;
  s = document.createElement('canvas');
  s.width = s.height = 64;
  const c = s.getContext('2d');
  const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, color);
  g.addColorStop(0.18, color + 'aa');
  g.addColorStop(0.45, color + '22');
  g.addColorStop(1, color + '00');
  c.fillStyle = g;
  c.fillRect(0, 0, 64, 64);
  sprites.set(color, s);
  return s;
}

export function hexA(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// ---------- draw ----------
export class Draw {
  constructor(ctx) { this.c = ctx; }
  alpha(a) { this.c.globalAlpha = clamp(a, 0, 1); }
  add() { this.c.globalCompositeOperation = 'lighter'; }
  norm() { this.c.globalCompositeOperation = 'source-over'; }
  glow(x, y, r, color, a = 1) {
    if (a <= 0.003) return;
    const c = this.c, ga = c.globalAlpha, op = c.globalCompositeOperation;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.globalCompositeOperation = 'lighter';
    c.drawImage(sprite(color), x - r, y - r, 2 * r, 2 * r);
    c.globalAlpha = ga; c.globalCompositeOperation = op;
  }
  dot(x, y, r, color, a = 1) {
    if (a <= 0.003) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.fillStyle = color;
    c.beginPath(); c.arc(x, y, Math.max(0.3, r), 0, TAU); c.fill();
    c.globalAlpha = ga;
  }
  ring(x, y, r, color, w = 1, a = 1) {
    if (a <= 0.003) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.strokeStyle = color; c.lineWidth = w;
    c.beginPath(); c.arc(x, y, Math.max(0.3, r), 0, TAU); c.stroke();
    c.globalAlpha = ga;
  }
  line(x1, y1, x2, y2, color, w = 1, a = 1, dash = null) {
    if (a <= 0.003) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.strokeStyle = color; c.lineWidth = w; c.lineCap = 'round';
    if (dash) c.setLineDash(dash);
    c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
    if (dash) c.setLineDash([]);
    c.globalAlpha = ga;
  }
  // a bright line with a soft halo
  beam(x1, y1, x2, y2, color, w = 1.5, a = 1) {
    if (a <= 0.003) return;
    const op = this.c.globalCompositeOperation;
    this.c.globalCompositeOperation = 'lighter';
    this.line(x1, y1, x2, y2, color, w * 5, a * 0.08);
    this.line(x1, y1, x2, y2, color, w * 2.2, a * 0.18);
    this.line(x1, y1, x2, y2, color, w, a);
    this.c.globalCompositeOperation = op;
  }
  path(pts, color, w = 1, a = 1, close = false, dash = null) {
    if (a <= 0.003 || pts.length < 2) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.strokeStyle = color; c.lineWidth = w; c.lineJoin = 'round'; c.lineCap = 'round';
    if (dash) c.setLineDash(dash);
    c.beginPath(); c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
    if (close) c.closePath();
    c.stroke();
    if (dash) c.setLineDash([]);
    c.globalAlpha = ga;
  }
  beamPath(pts, color, w = 1.5, a = 1, close = false) {
    if (a <= 0.003) return;
    const op = this.c.globalCompositeOperation;
    this.c.globalCompositeOperation = 'lighter';
    this.path(pts, color, w * 5, a * 0.07, close);
    this.path(pts, color, w * 2.2, a * 0.16, close);
    this.path(pts, color, w, a, close);
    this.c.globalCompositeOperation = op;
  }
  fillPoly(pts, color, a = 1) {
    if (a <= 0.003 || pts.length < 3) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.fillStyle = color;
    c.beginPath(); c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
    c.closePath(); c.fill();
    c.globalAlpha = ga;
  }
  rect(x, y, w, h, color, a = 1) {
    if (a <= 0.003) return;
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.fillStyle = color; c.fillRect(x, y, w, h);
    c.globalAlpha = ga;
  }
  text(s, x, y, o = {}) {
    const a = o.a ?? 1;
    if (a <= 0.003) return;
    s = sup(String(s));
    const c = this.c, ga = c.globalAlpha;
    c.globalAlpha = ga * clamp(a, 0, 1);
    c.font = `${o.style || ''} ${o.weight || 300} ${o.size || 13}px ${o.font || MONO}`;
    c.fillStyle = o.color || C.paper;
    c.textAlign = o.align || 'left';
    c.textBaseline = o.base || 'alphabetic';
    if (o.track) { try { c.letterSpacing = o.track + 'px'; } catch (e) { /* older canvas */ } }
    if (o.glow) { c.shadowColor = o.color || C.paper; c.shadowBlur = o.glow; }
    // keep every label on screen: shift it inward instead of letting it clip
    if (this.W) {
      const tw = c.measureText(s).width, al = o.align || 'left';
      const l = al === 'center' ? x - tw / 2 : al === 'right' ? x - tw : x;
      if (l + tw > this.W - 8) x -= l + tw - (this.W - 8);
      else if (l < 8) x += 8 - l;
    }
    c.fillText(s, x, y);
    if (this.boxes && a > 0.25) {
      const w = c.measureText(s).width, sz = o.size || 13, al = o.align || 'left';
      const x0 = al === 'center' ? x - w / 2 : al === 'right' ? x - w : x;
      const top = (o.base || 'alphabetic') === 'middle' ? y - sz / 2 : y - sz * 0.8;
      this.boxes.push({ s, x0, y0: top, x1: x0 + w, y1: top + sz * 1.05 });
    }
    if (o.glow) c.shadowBlur = 0;
    if (o.track) { try { c.letterSpacing = '0px'; } catch (e) { /* */ } }
    c.globalAlpha = ga;
  }
  measure(s, size = 13, font = MONO, weight = 300) {
    this.c.font = `${weight} ${size}px ${font}`;
    return this.c.measureText(s).width;
  }
  // tiny uppercase label, the house style for annotations
  label(s, x, y, o = {}) {
    this.text(s.toUpperCase(), x, y, { size: 10.5, color: C.dim, track: 1.8, weight: 400, ...o });
  }
}

// ---------- 3D ----------
// Render a^b exponents as Unicode superscripts: "4^-R" -> "4⁻ᴿ", "10^-96" -> "10⁻⁹⁶".
const SUP = { 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹', '-': '⁻', '+': '⁺', n: 'ⁿ', N: 'ᴺ', R: 'ᴿ', r: 'ʳ', D: 'ᴰ', d: 'ᵈ', k: 'ᵏ', K: 'ᴷ' };
export function sup(s) {
  return s.indexOf('^') < 0 ? s : s.replace(/\^\(?(-?[0-9nNRrDdkK]+)\)?/g, (_, e) => [...e].map(ch => SUP[ch] || ch).join(''));
}

export class Cam {
  constructor(o = {}) {
    Object.assign(this, { yaw: 0.6, pitch: 0.32, dist: 7, scale: 300, cx: 0, cy: 0, spin: 0.06 }, o);
    this.vyaw = 0; this.vpitch = 0; this.held = false;
  }
  update(dt) {
    if (!this.held) {
      this.yaw += (this.spin + this.vyaw) * dt;
      this.pitch += this.vpitch * dt;
      this.vyaw *= Math.pow(0.04, dt); this.vpitch *= Math.pow(0.04, dt);
    }
    this.pitch = clamp(this.pitch, -1.4, 1.4);
  }
  drag(dx, dy, dt) {
    this.yaw += dx * 0.006; this.pitch += dy * 0.006;
    if (dt > 0) { this.vyaw = (dx * 0.006) / dt * 0.6; this.vpitch = (dy * 0.006) / dt * 0.6; }
  }
  // returns [sx, sy, depth, pixelsPerUnit]
  project(p) {
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const x = p[0] * cy - p[2] * sy, z = p[0] * sy + p[2] * cy;
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const y2 = p[1] * cp - z * sp, z2 = p[1] * sp + z * cp;
    const d = Math.max(this.dist, 16), f = this.scale * d / Math.max(0.2, d + z2);
    return [this.cx + x * f, this.cy - y2 * f, z2, f];
  }
}

// ---------- widgets: cables with a bead ----------
export class Slider {
  constructor(o) {
    Object.assign(this, {
      x: 0, y: 0, len: 220, min: 0, max: 1, value: 0, step: 0, log: false, label: '', unit: '',
      fmt: v => v.toFixed(2), onChange: null, color: C.amber, ticks: 0,
    }, o);
    this.vis = new Tw(0);
    this.hot = 0;
  }
  show(on = true, d = 0.8) { this.vis.set(on ? 1 : 0, d); return this; }
  get t() {
    return this.log ? Math.log(this.value / this.min) / Math.log(this.max / this.min) : unlerp(this.min, this.max, this.value);
  }
  setT(t) {
    t = clamp(t);
    let v = this.log ? this.min * Math.pow(this.max / this.min, t) : lerp(this.min, this.max, t);
    if (this.step) v = Math.round(v / this.step) * this.step;
    v = clamp(v, this.min, this.max);
    if (v !== this.value) { this.value = v; this.onChange && this.onChange(v); }
  }
  set(v) { this.value = clamp(v, this.min, this.max); this.onChange && this.onChange(this.value); return this; }
  hit(px, py) {
    if (this.vis.v < 0.5) return null;
    const bx = this.x + this.t * this.len;
    const near = Math.abs(py - this.y) < 16 && px > this.x - 14 && px < this.x + this.len + 14;
    if (!near && Math.hypot(px - bx, py - this.y) > 20) return null;
    return {
      move: (x) => this.setT((x - this.x) / this.len),
      cursor: 'ew-resize',
    };
  }
  draw(g, dt) {
    const a = this.vis.v;
    if (a < 0.01) return;
    const { x, y, len } = this;
    const drawn = len * ease.out(a);
    g.line(x, y, x + drawn, y, C.dim, 1, 0.55 * a);
    if (this.ticks) {
      for (let i = 0; i <= this.ticks; i++) {
        const tx = x + (len * i) / this.ticks;
        if (tx <= x + drawn) g.line(tx, y - 3, tx, y + 3, C.dim, 1, 0.45 * a);
      }
    }
    const bx = x + this.t * len;
    g.line(x, y, bx, y, this.color, 1.5, 0.85 * a);
    g.glow(bx, y, 22, this.color, 0.55 * a);
    g.dot(bx, y, 4.2, this.color, a);
    g.dot(bx, y, 1.8, '#ffffff', a);
    g.label(this.label, x, y - 14, { a: a * 0.9 });
    g.text(this.fmt(this.value) + (this.unit ? ' ' + this.unit : ''), x + len, y - 12,
      { align: 'right', size: 13, color: this.color, a, weight: 400 });
  }
}

export class Button {
  constructor(o) {
    Object.assign(this, { x: 0, y: 0, label: '', onClick: null, color: C.phos, size: 12, align: 'left', active: false }, o);
    this.vis = new Tw(0);
    this.hover = 0;
  }
  show(on = true, d = 0.8) { this.vis.set(on ? 1 : 0, d); return this; }
  bounds(g) {
    const w = g.measure(this.text(), this.size, MONO, 400);
    const x0 = this.align === 'center' ? this.x - w / 2 : this.align === 'right' ? this.x - w : this.x;
    return [x0 - 6, this.y - this.size - 6, w + 12, this.size + 14];
  }
  text() { return `[ ${this.label} ]`; }
  hit(px, py, g) {
    if (this.vis.v < 0.5) return null;
    const [bx, by, bw, bh] = this.bounds(g);
    if (px < bx || px > bx + bw || py < by || py > by + bh) return null;
    return { click: () => this.onClick && this.onClick(), cursor: 'pointer' };
  }
  draw(g) {
    const a = this.vis.v;
    if (a < 0.01) return;
    const col = this.active ? C.amber : this.color;
    g.text(this.text(), this.x, this.y, { size: this.size, color: col, a: a * (0.75 + 0.25 * this.hover), align: this.align, weight: 400, track: 1.5 });
  }
}

// ---------- Scene base ----------
export class Scene {
  constructor(app) {
    this.app = app;
    this.widgets = [];
    this.tweens = [];
    this.formulas = new Map();
    this.cam = null;
  }
  tw(v) { const t = new Tw(v); this.tweens.push(t); return t; }
  slider(o) { const s = new Slider(o); this.widgets.push(s); this.tweens.push(s.vis); return s; }
  button(o) { const b = new Button(o); this.widgets.push(b); this.tweens.push(b.vis); return b; }
  layout(W, H) {}
  reset() {}
  enter() {}
  exit() { this.clearTex(); }
  update(dt, t) {}
  draw(g, t) {}
  pointerDown(px, py) { return null; }
  tick(dt, t) {
    for (const tw of this.tweens) tw.update(dt);
    if (this.cam) this.cam.update(dt);
    this.update(dt, t);
    for (const [, f] of this.formulas) {
      const p = f.pos();
      const k = Math.round(p[0]) + ',' + Math.round(p[1]);
      if (k !== f.k) {
        f.k = k;
        const ax = f.align === 'center' ? '-50%' : f.align === 'right' ? '-100%' : '0';
        f.el.style.transform = `translate(${p[0]}px, ${p[1]}px) translate(${ax}, -50%)`;
      }
    }
  }
  // KaTeX overlay at a position function (CSS px). cls: 'hot' | 'warm'
  tex(key, latex, pos, o = {}) {
    let f = this.formulas.get(key);
    if (!f) {
      const el = document.createElement('div');
      el.className = 'f';
      document.getElementById('tex').appendChild(el);
      f = { el, k: '' };
      this.formulas.set(key, f);
    }
    f.pos = typeof pos === 'function' ? pos : () => pos;
    f.align = o.align || 'left';
    f.el.style.fontSize = (o.size || 22) + 'px';
    f.el.className = 'f' + (o.cls ? ' ' + o.cls : '');
    const cap = o.cap ? `<span class="cap">${o.cap}</span>` : '';
    if (f.latex !== latex || f.cap !== o.cap) {
      f.latex = latex; f.cap = o.cap;
      const render = () => {
        if (window.katex) f.el.innerHTML = cap + window.katex.renderToString(latex, { throwOnError: false, displayMode: false });
        else { f.el.innerHTML = cap + '<span>' + latex + '</span>'; setTimeout(render, 400); }
      };
      render();
    }
    f.k = '';
    requestAnimationFrame(() => f.el.classList.add('on'));
    return f;
  }
  hideTex(key) {
    const f = this.formulas.get(key);
    if (!f) return;
    f.el.classList.remove('on');
    this.formulas.delete(key);
    setTimeout(() => f.el.remove(), 800);
  }
  clearTex() { for (const k of [...this.formulas.keys()]) this.hideTex(k); }
}

// ---------- trellis algebra (port of stcquant/trellis.py) ----------
export const POLYS = { 2: [0o5, 0o2], 4: [0o27, 0o16], 6: [0o103, 0o24], 8: [0o503, 0o64] };

export function trellis(nu) {
  const [h0, h1] = POLYS[nu];
  const S = 1 << nu;
  const next = [], cos = [];
  for (let s = 0; s < S; s++) {
    const y0 = s & 1;
    next.push([0, 1].map(b => (s >> 1) ^ (y0 * (h0 >> 1)) ^ (b * (h1 >> 1))));
    cos.push([0, 1].map(b => (b << 1) | y0));
  }
  return { nu, S, next, cos, h0, h1 };
}

function gf2Mat(nu) {
  const [h0, h1] = POLYS[nu];
  const ab = (h0 >> 1) ^ (h1 >> 1);
  const M = Array.from({ length: nu }, () => new Array(nu).fill(0));
  for (let j = 0; j < nu; j++) {
    const e = 1 << j;
    const ns = (e >> 1) ^ ((e & 1) * ab);
    for (let i = 0; i < nu; i++) M[i][j] = (ns >> i) & 1;
  }
  return M;
}
const matMul = (A, B) => A.map((r, i) => B[0].map((_, j) => r.reduce((s, _, k) => s ^ (A[i][k] & B[k][j]), 0)));
function matPow(M, p) {
  let R = M.map((r, i) => r.map((_, j) => (i === j ? 1 : 0))), B = M;
  while (p > 0) { if (p & 1) R = matMul(R, B); B = matMul(B, B); p >>= 1; }
  return R;
}
function matInv(A) {
  const n = A.length;
  const aug = A.map((r, i) => [...r, ...r.map((_, j) => (i === j ? 1 : 0))]);
  for (let col = 0; col < n; col++) {
    let piv = -1;
    for (let r = col; r < n; r++) if (aug[r][col]) { piv = r; break; }
    if (piv < 0) return null;
    [aug[col], aug[piv]] = [aug[piv], aug[col]];
    for (let r = 0; r < n; r++) if (r !== col && aug[r][col]) aug[r] = aug[r].map((v, k) => v ^ aug[col][k]);
  }
  return aug.map(r => r.slice(n));
}
const invCache = new Map();
export function tbInverse(nu, D) {
  const key = nu + ':' + D;
  if (!invCache.has(key)) {
    const M = gf2Mat(nu), MD = matPow(M, D);
    const I_MD = MD.map((r, i) => r.map((v, j) => v ^ (i === j ? 1 : 0)));
    invCache.set(key, matInv(I_MD));
  }
  return invCache.get(key);
}
export const tau = m => (((2 * m + 1) & 7) === 1 || ((2 * m + 1) & 7) === 7 ? 0 : 1);
export const tri = m => (m * (m + 1)) / 2;

// Exact tail-biting bijection Phi(m): returns {u, states, branches, cosets, s0, sEnd, sZero}
export function phiTB(m, nu) {
  const T = trellis(nu), D = m.length;
  let sz = 0;
  for (let t = 0; t < D; t++) sz = T.next[sz][(sz & 1) ^ tau(m[t])];
  const inv = tbInverse(nu, D);
  if (!inv) return null;
  let s0 = 0;
  for (let i = 0; i < nu; i++) {
    let bit = 0;
    for (let j = 0; j < nu; j++) bit ^= inv[i][j] & ((sz >> j) & 1);
    s0 |= bit << i;
  }
  const u = [], states = [s0], branches = [], cosets = [];
  let s = s0;
  for (let t = 0; t < D; t++) {
    const va = 2 * m[t] + 1;
    const b = (s & 1) ^ tau(m[t]);
    const c = T.cos[s][b];
    const v = (va & 7) === 2 * c + 1 ? va : -va;
    u.push(v / 2); branches.push(b); cosets.push(c);
    s = T.next[s][b];
    states.push(s);
  }
  return { u, states, branches, cosets, s0, sEnd: s, sZero: sz };
}
// coset of an odd integer v: v = 2c+1 mod 8
export const cosetOf = v => ((((v - 1) / 2) % 4) + 4) % 4;
