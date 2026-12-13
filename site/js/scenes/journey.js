import { Scene, C, COSET, clamp, lerp, ease, tri, cosetOf, SERIF, MONO } from '../engine.js';
import { run, X, SIGN1, D, FREQ, Q, NU } from '../pipeline.js';

const R = run();
const HALF = Array.from({ length: 8 }, (_, i) => i - 3.5);
const NAIVE = [-4.1, -4.1 / 3, 4.1 / 3, 4.1];
const near = (v, L) => L.reduce((b, l) => (Math.abs(l - v) < Math.abs(b - v) ? l : b), L[0]);
const KEYS = ['bars', 'naive', 'sign', 'st', 'flat', 'grid', 'lad', 'sweep', 'back', 'loops', 'pick', 'closedU',
  'ints', 'tris', 'sbit', 'table', 'enc', 'flush', 'proj', 'shat', 'rec', 'dec', 'bij', 'mulS', 'inv', 'over', 'sum'];

// forward Viterbi costs from state 0, per column, for the sweep animation
const FWD = (() => {
  const T = R.T, out = [];
  let c = Array(T.S).fill(Infinity); c[0] = 0; out.push(c.slice());
  for (let t = 0; t < D; t++) {
    const n = Array(T.S).fill(Infinity);
    for (let s = 0; s < T.S; s++) if (c[s] < Infinity) for (let b = 0; b < 2; b++) {
      const cc = T.cos[s][b], k = Math.round((2 * R.tgt[t] - (2 * cc + 1)) / 8), u = (2 * cc + 1 + 8 * k) / 2;
      n[T.next[s][b]] = Math.min(n[T.next[s][b]], c[s] + (R.tgt[t] - u) ** 2);
    }
    out.push(n.slice()); c = n;
  }
  return out;
})();

// One vector followed through the whole pipeline. Split into chapters with part().
export class Journey extends Scene {
  constructor(app) {
    super(app);
    this.title = 'one vector, end to end';
    for (const k of KEYS) this[k] = this.tw(0);
  }
  layout(W, H, A) {
    this.A = A;
    const w = A.x1 - A.x0, h = A.y1 - A.y0;
    this.bx = i => lerp(A.x0 + 60, A.x0 + w * 0.6, (i + 0.5) / D);   // bar columns
    this.by = A.y0 + h * 0.5; this.bu = h * 0.085;                     // bar baseline, px per unit
    this.lx = i => lerp(A.x0 + 70, A.x1 - 260, (i + 0.5) / D);         // ladder columns
    this.ly = u => lerp(A.y0 + h * 0.5, A.y0 + 30, (u + 4) / 8);      // ladder rows (top half)
    this.sy = s => lerp(A.y0 + h * 0.6, A.y1 - 10, s / 15);           // trellis states (bottom part)
    this.rx = A.x0 + w * 0.66;                                         // right readout column
  }
  reset() { for (const k of KEYS) this[k].snap(0); }
  // ---------- helpers
  barsOf(g, vals, a, col, opt = {}) {
    for (let i = 0; i < D; i++) {
      const x = this.bx(i) + (opt.dx || 0), v = vals[i], y = this.by - v * this.bu;
      const c = typeof col === 'function' ? col(i, v) : col;
      g.line(x, this.by, x, y, c, opt.w || 10, a * (opt.alpha || 0.85));
      if (opt.lab) g.text(v.toFixed(2), x, v >= 0 ? y - 8 : y + 16, { size: 11, color: c, a, align: 'center' });
    }
  }
  readout(g, rows, a) {
    rows.forEach(([lab, val, col], i) => {
      const y = this.A.y0 + 30 + i * 70;
      g.label(lab, this.rx, y, { a });
      g.text(val, this.rx, y + 36, { font: SERIF, size: 32, color: col || C.paper, a, glow: 8 });
    });
  }
  stageVals(p) { // interpolate through signs + 3 butterfly stages
    const S = [X, R.h1[0], R.h1[1], R.h1[2], R.h1[3]];
    const k = clamp(Math.floor(p), 0, 3), f = ease.io(clamp(p - k));
    return S[k].map((v, i) => lerp(v, S[k + 1][i], f));
  }
  draw(g, t) {
    const A = this.A, barsOn = this.bars.v * (1 - this.lad.v);
    if (barsOn > 0.01) this.drawBars(g, barsOn, t);
    const la = this.lad.v * (1 - this.ints.v);
    if (la > 0.01 && this.dec.v < 0.01) this.drawEncode(g, la, t);
    if (this.ints.v > 0.01 && this.table.v < 0.99) this.drawInts(g, this.ints.v * (1 - this.table.v));
    if (this.table.v > 0.01 && this.proj.v < 0.99) this.drawRans(g, this.table.v * (1 - this.proj.v), t);
    if (this.proj.v > 0.01 && this.dec.v < 0.99) this.drawScale(g, this.proj.v * (1 - this.dec.v));
    if (this.dec.v > 0.01) this.drawDecode(g, this.dec.v, t);
  }
  // ---------- J1, J2: the raw vector, naive rounding, rotation, scaling to the grid
  drawBars(g, a) {
    const A = this.A, rev = this.bars.v * D;
    g.line(this.bx(0) - 30, this.by, this.bx(D - 1) + 30, this.by, C.dim, 1, 0.5 * a);
    const p = this.sign.v + this.st.v * 3;
    const vals = p > 0.001 ? this.stageVals(p) : X;
    const shown = vals.map((v, i) => (i < rev ? v : 0) * (1 + (R.g - 1) * this.grid.v));
    if (this.grid.v > 0.01) for (const u of HALF) {
      const y = this.by - u * this.bu;
      g.line(this.bx(0) - 30, y, this.bx(D - 1) + 30, y, COSET[cosetOf(2 * u)], 1, 0.35 * this.grid.v * a, [2, 5]);
      g.text(u.toFixed(1), this.bx(0) - 36, y + 4, { size: 10, color: COSET[cosetOf(2 * u)], a: this.grid.v * a, align: 'right' });
    }
    this.barsOf(g, shown, a, (i, v) => (this.sign.v > 0.5 && this.st.v < 0.01 && SIGN1[i] < 0 ? C.rose : v >= 0 ? C.phos : C.glow), { lab: true });
    for (let i = 0; i < D; i++) g.text(`x${i + 1}`, this.bx(i), A.y1 - 10, { size: 11, color: C.dim, a, align: 'center' });
    // naive 2-bit grid wide enough for the outlier
    const na = this.naive.v;
    if (na > 0.01) {
      for (const l of NAIVE) { const y = this.by - l * this.bu; g.line(this.bx(0) - 30, y, this.bx(D - 1) + 30, y, C.amber, 1.5, 0.7 * na, [6, 4]); }
      let e = 0;
      for (let i = 0; i < D; i++) {
        const q = near(X[i], NAIVE), x = this.bx(i) + 12;
        e += (X[i] - q) ** 2;
        g.line(x, this.by - X[i] * this.bu, x, this.by - q * this.bu, C.blood, 3, 0.9 * na);
        g.dot(x, this.by - q * this.bu, 4, C.amber, na);
      }
      this.readout(g, [['4 levels spanning ±4.1', 'step 2.73', C.amber], ['mean squared error', (e / D).toFixed(3), C.blood]], na);
    }
    if (this.st.v > 0.01 || this.sign.v > 0.01) {
      const v = vals, len = Math.sqrt(v.reduce((s, x) => s + x * x, 0)), pk = Math.max(...v.map(Math.abs));
      const lab = this.st.v > 0.01 ? `butterfly stage ${Math.min(3, Math.floor(this.st.v * 3 + 0.001))} of 3` : 'random sign flips (rose bars)';
      this.readout(g, [[lab, ''], ['length', len.toFixed(3)], ['largest value', pk.toFixed(2), C.amber]], Math.max(this.sign.v, this.st.v) * (1 - this.naive.v) * a);
    }
    if (this.grid.v > 0.01) g.label(`scaled by ${R.g.toFixed(3)} onto the half-integer grid`, this.bx(0) - 30, A.y0 + 10, { a: this.grid.v * a, color: C.amber });
  }
  // ---------- J3, J4: trellis encode, open then closed
  drawEncode(g, a, t) {
    const A = this.A, T = R.T, sw = this.sweep.v, bk = this.back.v, cl = this.closedU.v;
    g.label('targets (white) on half-integer ladders; trellis of 16 states below', A.x0 + 70, A.y0 + 10, { a });
    const path = cl > 0.5 ? R.closed.path : R.open.path;
    for (let i = 0; i < D; i++) {
      const x = this.lx(i);
      g.line(x, this.ly(-3.7), x, this.ly(3.7), C.dim, 1, 0.25 * a);
      const e = path[i], show = bk * D > D - 1 - i || cl > 0.5;
      for (const u of HALF) {
        const c = cosetOf(2 * u), ok = show && (c === T.cos[e.s][0] || c === T.cos[e.s][1]);
        g.dot(x, this.ly(u), ok ? 3.4 : 2, COSET[c], a * (ok ? 0.95 : 0.25));
      }
      const y = this.ly(R.tgt[i]);
      if (show) {
        g.line(x, y, x, this.ly(e.u), C.blood, 2.5, 0.9 * a);
        g.glow(x, this.ly(e.u), 18, COSET[e.c], 0.9 * a); g.dot(x, this.ly(e.u), 4, COSET[e.c], a);
      }
      g.dot(x, y, 4.5, '#ffffff', a); g.ring(x, y, 8, C.paper, 1, 0.4 * a);
    }
    // trellis strip
    const tx = i => lerp(this.lx(0) - (this.lx(1) - this.lx(0)) / 2, this.lx(D - 1) + (this.lx(1) - this.lx(0)) / 2, i / D);
    for (let i = 0; i <= D; i++) for (let s = 0; s < T.S; s++) {
      let al = 0.25;
      if (sw * D >= i && cl < 0.5 && this.loops.v < 0.01) { const c = FWD[i][s]; al = c === Infinity ? 0.12 : 0.35 + 0.6 * Math.exp(-c); }
      g.dot(tx(i), this.sy(s), 2.2, C.paper, al * a);
    }
    // sweep head
    if (sw > 0.01 && sw < 0.999 && this.loops.v < 0.01) g.line(tx(sw * D), this.sy(0) - 10, tx(sw * D), this.sy(15) + 10, C.phos, 1, 0.6 * a);
    const drawPath = (p, col, al, upTo = D) => {
      const pts = [];
      for (let i = 0; i < upTo; i++) { if (!pts.length) pts.push([tx(i), this.sy(p[i].s)]); pts.push([tx(i + 1), this.sy(p[i].ns)]); }
      if (pts.length) g.beamPath(pts, col, 2, al);
    };
    if (bk > 0.01 && cl < 0.5 && this.loops.v < 0.01) {
      const k = Math.ceil(bk * D), p = R.open.path, pts = [];
      for (let i = D - k; i < D; i++) { if (!pts.length) pts.push([tx(i), this.sy(p[i].s)]); pts.push([tx(i + 1), this.sy(p[i].ns)]); }
      g.beamPath(pts, C.phos, 2, a);
      if (bk > 0.99) { g.ring(tx(0), this.sy(0), 10, C.blood, 1.5, a); g.text('forced start: state 0', tx(0) + 14, this.sy(0) + 4, { size: 11, color: C.blood, a }); }
    }
    // closing the loop: try every start state
    const lp = this.loops.v * 16;
    if (lp > 0.01 && cl < 0.5) {
      const cur = Math.min(15, Math.floor(lp));
      drawPath(R.loops[cur].path, C.amber, 0.8 * a);
      g.ring(tx(0), this.sy(cur), 9, C.amber, 1.5, a); g.ring(tx(D), this.sy(cur), 9, C.amber, 1.5, a);
    }
    if (cl > 0.01) {
      drawPath(R.closed.path, C.phos, a);
      g.ring(tx(0), this.sy(R.best), 10, C.amber, 1.5, a); g.ring(tx(D), this.sy(R.best), 10, C.amber, 1.5, a);
      g.text(`start = end = state ${R.best}`, tx(0) + 16, this.sy(R.best) + 22, { size: 12, color: C.amber, a });
    }
    // loop totals as bars at right
    if (lp > 0.01) {
      const x0 = A.x1 - 200, n = Math.min(16, Math.ceil(lp));
      g.label('error of each closed loop', x0, this.sy(0) - 18, { a });
      for (let s = 0; s < n; s++) {
        const y = this.sy(s), w = R.loops[s].total * 16, best = s === R.best && this.pick.v > 0.5;
        g.line(x0, y, x0 + w, y, best ? C.phos : C.amber, best ? 4 : 2, a * (best ? 1 : 0.6));
        g.text(R.loops[s].total.toFixed(2), x0 + w + 6, y + 4, { size: 10, color: best ? C.phos : C.dim, a });
      }
    }
    // totals
    const tot = (p, cnt) => p.slice(0, cnt).reduce((s, e, i) => s + (R.tgt[i] - e.u) ** 2, 0);
    if (bk > 0.01 || cl > 0.01) {
      const rows = [['open, start 0', R.open.total.toFixed(3), C.blood]];
      if (cl > 0.01 || this.pick.v > 0.5) rows.push(['closed, best start', R.closed.total.toFixed(3), C.phos]);
      rows.forEach(([l, v, c], i) => { g.label(l, A.x0 + 290 + i * 190, A.y0 + h0(A) * 0.55, { a }); g.text(v, A.x0 + 290 + i * 190, A.y0 + h0(A) * 0.55 + 28, { font: SERIF, size: 26, color: c, a, glow: 8 }); });
    }
  }
  // ---------- J5: only the integers are kept
  drawInts(g, a) {
    const A = this.A, ta = this.tris.v, y0 = A.y0 + 50;
    g.label('the chosen half integers u, then m = |u| − ½', A.x0 + 70, A.y0 + 10, { a });
    for (let i = 0; i < D; i++) {
      const x = this.lx(i), u = R.u[i], m = R.m[i];
      g.text(u.toFixed(1), x, y0 + 10, { font: SERIF, size: 28, color: COSET[cosetOf(2 * u)], a: a * (1 - 0.6 * this.ints.v), align: 'center' });
      g.text(String(m), x, y0 + 60, { font: SERIF, size: 40, color: C.amber, a, align: 'center', glow: 8 });
      if (ta > 0.01) {
        const s = 12;
        for (let r = 0; r < m; r++) for (let c = 0; c <= r; c++) g.dot(x + (c - r / 2) * s, y0 + 100 + r * s, 3, C.amber, ta * a);
        g.text(`tri ${tri(m)}`, x, y0 + 160, { size: 12, color: C.dim, a: ta * a, align: 'center' });
      }
    }
    if (ta > 0.01) {
      g.text(`sum of triangles K = ${R.m.map(tri).join(' + ')} = ${R.K}`, A.x0 + 70, y0 + 210, { font: SERIF, size: 26, color: C.paper, a: ta * a, glow: 6 });
      g.text(`‖u‖² = 8/4 + 2 × ${R.K} = ${2 + 2 * R.K}   (check: ${R.u.map(v => (v * v).toFixed(2)).join(' + ')})`, A.x0 + 70, y0 + 236, { size: 12, color: C.dim, a: ta * a });
    }
    const sb = this.sbit.v;
    if (sb > 0.01) {
      g.text('stored: the 8 integers + 1 sign bit', A.x0 + 70, y0 + 290, { font: SERIF, size: 26, color: C.phos, a: sb * a, glow: 6 });
      g.text('not stored: the signs of each number, the states, the start state', A.x0 + 70, y0 + 314, { size: 13, color: C.dim, a: sb * a });
    }
  }
  // ---------- J6: rANS into bytes
  drawRans(g, a, t) {
    const A = this.A, w = A.x1 - A.x0;
    const tx0 = A.x0 + 60, ty = A.y0 + 40, tw = w * 0.32, th = (A.y1 - A.y0) * 0.3;
    g.label('p(m) ∝ exp(−0.35 tri m)', tx0, ty - 14, { a });
    FREQ.forEach((f, m) => {
      const x = tx0 + (m + 0.5) * tw / FREQ.length, h = (f / Q) * th / 0.5;
      g.line(x, ty + th, x, ty + th - h, C.amber, 10, 0.8 * a);
      g.text(String(m), x, ty + th + 16, { size: 12, color: C.dim, a, align: 'center' });
      g.text((f / Q).toFixed(3), x, ty + th - h - 6, { size: 10, color: C.amber, a, align: 'center' });
    });
    const ea = this.enc.v * 8, tr = R.enc.trace, k = Math.min(8, Math.floor(ea + 0.0001));
    const rx = A.x0 + w * 0.45, ry = A.y0 + 40;
    // integers queue, encoded from last to first
    g.label('integers, fed in from the last one', rx, ry - 14, { a });
    for (let i = 0; i < D; i++) {
      const used = 7 - i < k;
      g.text(String(R.m[i]), rx + i * 34, ry + 18, { font: MONO, size: 20, color: used ? C.dim : C.amber, a: a * (used ? 0.35 : 1), weight: 400 });
    }
    const x = k === 0 ? 1 << 23 : tr[k - 1].x;
    g.label('32-bit register', rx, ry + 64, { a });
    const bits = Math.floor(x).toString(2).padStart(32, '0');
    for (let b = 0; b < 32; b++) g.dot(rx + b * 13, ry + 84, 4, bits[b] === '1' ? C.phos : C.deep, a);
    g.text(Math.floor(x).toLocaleString('en-US'), rx, ry + 118, { font: SERIF, size: 28, color: C.paper, a, glow: 6 });
    // byte stream
    const emitted = [];
    for (let i = 0; i < k; i++) emitted.push(...tr[i].out);
    const fl = this.flush.v > 0.5;
    const stream = fl ? R.enc.stream : emitted;
    g.label(fl ? `byte stream: ${stream.length} bytes` : 'bytes pushed out at the bottom', rx, ry + 170, { a });
    stream.forEach((b, i) => {
      const bx = rx + i * 64;
      g.text(b.toString(16).padStart(2, '0'), bx, ry + 210, { font: MONO, size: 26, color: C.amber, a, glow: 8, weight: 400 });
      g.text(b.toString(2).padStart(8, '0'), bx, ry + 228, { size: 9, color: C.dim, a });
    });
  }
  // ---------- J7: one scale
  drawScale(g, a) {
    const A = this.A, sh = this.shat.v;
    g.line(this.bx(0) - 30, this.by, this.bx(D - 1) + 30, this.by, C.dim, 1, 0.5 * a);
    this.barsOf(g, R.y, a, C.phos, { dx: -7, w: 8, alpha: 0.7 });
    this.barsOf(g, R.u.map(v => v * lerp(1, R.scale, sh)), a, C.amber, { dx: 7, w: 8, alpha: 0.8 });
    g.label('rotated vector y (cyan) and codeword u (amber)', this.bx(0) - 30, A.y0 + 10, { a });
    const rows = [['scale s = ⟨y, u⟩ / ⟨u, u⟩', R.scale.toFixed(4), C.amber]];
    if (sh > 0.5) rows.push(['after scaling, mean squared error', (R.y.reduce((s, v, i) => s + (v - R.u[i] * R.scale) ** 2, 0) / D).toFixed(4), C.blood]);
    this.readout(g, rows, a);
    const ra = this.rec.v;
    if (ra > 0.01) {
      const y = A.y0 + 230;
      g.label('the stored record for this vector', this.rx, y, { a: ra });
      const parts = [[`${R.enc.stream.length} bytes`, `${R.enc.stream.length * 8} bits`, C.amber], ['sign', '1 bit', C.phos], ['scale, fp16', '16 bits', C.paper]];
      let x = this.rx;
      parts.forEach(([l, b, c]) => { g.text(l, x, y + 30, { font: SERIF, size: 22, color: c, a: ra, glow: 6 }); g.text(b, x, y + 48, { size: 11, color: C.dim, a: ra }); x += g.measure(l, 22, SERIF) + 28; });
    }
  }
  // ---------- J8: decode
  drawDecode(g, a) {
    const A = this.A, dp = this.dec.v * 8, tr = R.dec.trace, k = Math.min(8, Math.floor(dp + 0.0001));
    const bj = this.bij.v, ms = this.mulS.v, iv = this.inv.v;
    const fa = a * (1 - ms);
    if (iv < 0.01 && fa > 0.01) {
      g.label('decoding: bytes back into the register, integers out in order', A.x0 + 70, A.y0 + 10, { a: fa });
      R.enc.stream.forEach((b, i) => g.text(b.toString(16).padStart(2, '0'), A.x0 + 70 + i * 54, A.y0 + 44, { font: MONO, size: 22, color: C.amber, a: fa * (i < 4 || k > 3 ? 0.35 : 1), weight: 400 }));
      for (let i = 0; i < D; i++) g.text(i < k ? String(tr[i].m) : '·', this.lx(i), A.y0 + 100, { font: SERIF, size: 34, color: C.amber, a: fa, align: 'center', glow: 6 });
    }
    if (bj > 0.01 && iv < 0.01 && fa > 0.01) {
      const p = R.bij, ys = s => lerp(A.y0 + 140, A.y0 + 300, s / 15), n = Math.ceil(bj * D);
      g.label(`start state solved from the integers: ${p.s0}`, A.x0 + 70, A.y0 + 132, { a: bj * fa, color: C.amber });
      const pts = [];
      for (let i = 0; i < n; i++) { const x0 = this.lx(i) - 30, x1 = this.lx(i) + 30; if (!pts.length) pts.push([x0, ys(p.states[i])]); pts.push([x1, ys(p.states[i + 1])]); }
      g.beamPath(pts, C.phos, 2, bj * fa);
      for (let i = 0; i < n; i++) g.text((p.u[i] * R.sign).toFixed(1), this.lx(i), A.y0 + 330, { font: SERIF, size: 26, color: COSET[p.cosets[i]], a: bj * fa, align: 'center', glow: 6 });
    }
    if (ms > 0.01) {
      const by = this.by, u = this.bu;
      const vals = iv > 0.01 ? this.invVals(iv) : R.yHat.map((v, i) => lerp(R.uHat[i], v, ms));
      const ref = iv > 0.5 ? X : R.y;
      for (let i = 0; i < D; i++) {
        const x = this.bx(i);
        g.line(x - 6, by, x - 6, by - ref[i] * u, C.paper, 6, 0.3 * a);
        g.line(x + 5, by, x + 5, by - vals[i] * u, C.phos, 8, 0.9 * a);
      }
      g.line(this.bx(0) - 30, by, this.bx(D - 1) + 30, by, C.dim, 1, 0.5 * a);
      if (iv > 0.01) g.label(iv < 0.99 ? 'inverse rotation: the butterfly run backwards' : 'decoded x̂ (cyan) over the original x (grey)', this.bx(0) - 30, A.y0 + 10, { a });
    }
    if (this.over.v > 0.01) {
      const nx = X.reduce((s, v) => s + v * v, 0);
      this.readout(g, [['mean squared error', R.err.toFixed(4), C.blood], ['relative to the energy of x', (R.err * D / nx).toFixed(4), C.phos], ['naive 4-level grid, 2 bits each', NAIVE_E.toFixed(4), C.amber]], this.over.v * a);
    }
  }
  invVals(p) { // decoded y-hat back through the butterfly, then the signs
    const S = [R.yHat, R.i1[1], R.i1[2], R.i1[3], R.xHat];
    const q = clamp(p * 4, 0, 3.999), k = Math.floor(q), f = ease.io(q - k);
    return S[k].map((v, i) => lerp(v, S[k + 1][i], f));
  }
  beats = [
    // J1 one key vector
    { run: s => s.bars.set(1, 3, t => t), hold: 1.5 },
    { run: s => s.naive.set(1, 1.2), hold: 2 },
    { run: s => s.naive.set(0, 0.8), hold: 1 },
    // J2 rotate it first
    { run: s => s.sign.set(1, 1.2), hold: 1.5 },
    { run: s => s.st.set(1, 6, t => t), hold: 1.5 },
    { run: s => s.flat.set(1, 1), hold: 1.5 },
    { run: s => s.grid.set(1, 2), hold: 1.5 },
    // J3 encoding with a trellis
    { cut: true, run: s => s.lad.set(1, 1), hold: 1.5 },
    { run: s => s.sweep.snap(0).set(1, 6, t => t), hold: 1.5 },
    { run: s => s.back.snap(0).set(1, 3, t => t), hold: 2 },
    { hold: 1.5 },
    { hold: 1.5 },
    // J4 closing the loop
    { run: s => { s.loops.snap(0).set(1, 8, t => t); }, hold: 1.5 },
    { run: s => s.pick.set(1, 0.8), hold: 1.5 },
    { run: s => s.closedU.set(1, 1), hold: 2 },
    { hold: 1.5 },
    // J5 only integers are kept
    { cut: true, run: s => s.ints.set(1, 1.5), hold: 1.5 },
    { run: s => s.tris.set(1, 1.5), hold: 2 },
    { run: s => s.sbit.set(1, 1), hold: 2 },
    // J6 into bytes
    { cut: true, run: s => s.table.set(1, 1), hold: 1.5 },
    { run: s => s.enc.snap(0).set(1, 8, t => t), hold: 1.5 },
    { run: s => s.flush.set(1, 0.8), hold: 2 },
    { hold: 1.5 },
    // J7 one scale
    { cut: true, run: s => s.proj.set(1, 1), hold: 1.5 },
    { run: s => s.shat.set(1, 2), hold: 1.5 },
    { run: s => s.rec.set(1, 1), hold: 2 },
    // J8 decoding
    { cut: true, run: s => s.dec.snap(0).set(1, 6, t => t), hold: 1.5 },
    { run: s => s.bij.set(1, 4, t => t), hold: 1.5 },
    { run: s => s.mulS.set(1, 2), hold: 1.5 },
    { run: s => s.inv.set(1, 4, t => t), hold: 1.5 },
    { run: s => s.over.set(1, 1), hold: 2.5 },
    { run: s => s.sum.set(1, 1), hold: 2 },
  ];
}
const h0 = A => A.y1 - A.y0;

const NAIVE_E = X.reduce((s, v) => s + (v - near(v, NAIVE)) ** 2, 0) / D;
