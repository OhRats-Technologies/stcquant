import { Scene, Cam, C, COSET, clamp, lerp, ease, trellis, phiTB, tri, TAU, SERIF } from '../engine.js';

const TRI_COLS = ['#49d8ff', '#2a86b8', '#ffb547', '#b07a2a', '#ff6fa8', '#a8456f', '#a98bff', '#6a55b0'];
const DB = 8, NUB = 4;

// which of the 8 pinwheel triangles a dot (x,y) of the (2m+1)^2 square belongs to
function triClass(x, y, m) {
  for (let k = 0; k < 4; k++) {
    if (x >= 1 && x <= m && y >= 0 && y <= m) return k * 2 + (y <= x - 1 ? 0 : 1);
    [x, y] = [y, -x];
  }
  return -1;
}

export class Sphere extends Scene {
  constructor(app) {
    super(app);
    this.title = 'a sphere built from integers';
    this.cam = new Cam({ dist: 7, spin: 0.14, pitch: 0.35 });
    this.A1 = this.tw(0); this.split = this.tw(0); this.B1 = this.tw(0); this.closeChk = this.tw(0);
    this.C1 = this.tw(0); this.anti = this.tw(0); this.cycle = false; this.cyT = 0;
    this.m = 3; this.mT = this.tw(3);
    this.mv = [2, 0, 1, 3, 0, 1, 2, 0];
    this.K = 6; this.nu = 6; this.cb = null;
    this.sM = this.slider({ label: 'm', min: 0, max: 7, step: 1, ticks: 7, value: 3, fmt: v => v.toFixed(0), onChange: v => { this.m = v; this.mT.snap(v); } });
    this.sK = this.slider({ label: 'energy budget  K', min: 0, max: 40, step: 1, value: 6, fmt: v => v.toFixed(0), onChange: v => { this.K = v; this.cb = null; }, color: C.phos });
    this.sBtns = [4, 6, 8].map(nu => this.button({ label: `S = ${1 << nu}`, onClick: () => { this.nu = nu; this.cb = null; this.sBtns.forEach(b => (b.active = b === this.sBtns[(nu - 4) / 2])); } }));
    this.sBtns[1].active = true;
  }
  layout(W, H, A) {
    this.A = A;
    this.sq = { cx: A.x0 + (A.x1 - A.x0) * 0.3, cy: (A.y0 + A.y1) / 2, r: Math.min(A.x1 - A.x0, A.y1 - A.y0) * 0.36 };
    Object.assign(this.sM, { x: this.sq.cx - 110, y: A.y1 - 4, len: 220 });
    // bijection demo layout
    const bw = Math.min(A.x1 - A.x0 - 40, 900);
    this.bj = { x0: A.x0 + (A.x1 - A.x0 - bw) / 2 + 20, w: bw - 40, mTop: A.y0 + 30, mBot: A.y0 + (A.y1 - A.y0) * 0.33, trTop: A.y0 + (A.y1 - A.y0) * 0.48, trBot: A.y0 + (A.y1 - A.y0) * 0.7, uMid: A.y0 + (A.y1 - A.y0) * 0.87 };
    // codebook view
    const split = A.x0 + (A.x1 - A.x0) * 0.6;
    this.cam.cx = (A.x0 + split) / 2; this.cam.cy = (A.y0 + A.y1) / 2;
    this.cam.scale = Math.min(split - A.x0, A.y1 - A.y0) * 0.33;
    this.cbX = split + 40;
    Object.assign(this.sK, { x: this.cbX, y: A.y1 - 6, len: Math.min(260, A.x1 - this.cbX - 20) });
    this.sBtns.forEach((b, i) => { b.x = this.cbX + i * 110; b.y = A.y1 - 52; });
  }
  reset() {
    for (const k of ['A1', 'split', 'B1', 'closeChk', 'C1', 'anti']) this[k].snap(0);
    this.sM.vis.snap(0); this.sK.vis.snap(0); this.sBtns.forEach(b => b.vis.snap(0));
    this.m = 3; this.sM.value = 3; this.mT.snap(3);
    this.mv = [2, 0, 1, 3, 0, 1, 2, 0];
    this.cycle = false;
  }
  update(dt) {
    if (this.cycle && this.C1.v > 0.5 && (this.cyT += dt) > 1.6) {
      this.cyT = 0; this.nu = this.nu === 8 ? 4 : this.nu + 2; this.cb = null;
      this.sBtns.forEach((b, i) => (b.active = i === (this.nu - 4) / 2));
    }
    if (this.mT.v !== this._lastM) { this._lastM = this.mT.v; this.m = Math.round(this.mT.v); this.sM.value = this.m; }
  }
  colX(t) { return this.bj.x0 + (t + 0.5) * this.bj.w / DB; }
  pointerDown(px, py) {
    if (this.B1.v < 0.5) return null;
    const b = this.bj;
    if (py < b.mTop - 20 || py > b.mBot + 20) return null;
    const t = Math.floor((px - b.x0) / (b.w / DB));
    if (t < 0 || t >= DB) return null;
    const set = (mx, my) => { this.mv[t] = clamp(Math.round((b.mBot - my) / ((b.mBot - b.mTop) / 6)), 0, 6); };
    set(px, py);
    return { move: set, cursor: 'ns-resize' };
  }
  hover(px, py) {
    const b = this.bj;
    return this.B1.v > 0.5 && py > b.mTop - 20 && py < b.mBot + 20 && px > b.x0 && px < b.x0 + b.w ? { cursor: 'ns-resize' } : null;
  }
  draw(g, t) {
    if (this.A1.v > 0.01) this.drawSquare(g, this.A1.v, t);
    if (this.B1.v > 0.01) this.drawBijection(g, this.B1.v, t);
    if (this.C1.v > 0.01) this.drawCodebook(g, this.C1.v, t);
  }
  drawSquare(g, a, t) {
    const m = this.m, n = 2 * m + 1, { cx, cy, r } = this.sq;
    const step = Math.min(34, (2 * r) / Math.max(n, 5));
    const sp = ease.io(this.split.v);
    for (let x = -m; x <= m; x++) for (let y = -m; y <= m; y++) {
      const k = x === 0 && y === 0 ? -1 : triClass(x, y, m);
      // when split, each triangle drifts outward a little along its rectangle's direction
      const rect = k >> 1, dir = [[1, 0.4], [-0.4, 1], [-1, -0.4], [0.4, -1]][rect] || [0, 0];
      const off = k < 0 ? 0 : sp * step * (0.9 + (k & 1) * 0.6);
      const px = cx + x * step + dir[0] * off, py = cy - y * step - dir[1] * off;
      const col = k < 0 ? '#ffffff' : TRI_COLS[k];
      g.glow(px, py, step * 0.7, col, 0.35 * a);
      g.dot(px, py, Math.max(1.6, step * 0.16), col, a);
    }
    const x = this.A.x0 + (this.A.x1 - this.A.x0) * 0.62;
    g.label('dots in an odd square', x, this.A.y0 + 40, { a });
    g.text(`${n}² = ${n * n}`, x, this.A.y0 + 92, { font: SERIF, size: 46, color: C.paper, a, glow: 10 });
    g.text(`= 1 + 8 × ${tri(m)}`, x, this.A.y0 + 140, { font: SERIF, size: 46, color: C.amber, a: a * (0.3 + 0.7 * this.split.v), glow: 10 });
    g.text(`eight copies of the triangle number tri(${m}) = ${m}(${m}+1)/2`, x, this.A.y0 + 168, { size: 12, color: C.dim, a: a * this.split.v });
  }
  drawBijection(g, a, t) {
    const b = this.bj;
    const p = phiTB(this.mv, NUB);
    const T = trellis(NUB);
    const cw = b.w / DB, unit = (b.mBot - b.mTop) / 6;
    // integers m_t as stacks of LEDs
    for (let k = 0; k < DB; k++) {
      const x = this.colX(k);
      for (let j = 0; j < 6; j++) g.dot(x, b.mBot - (j + 0.5) * unit, 2, C.dim, 0.3 * a);
      for (let j = 0; j < this.mv[k]; j++) {
        const y = b.mBot - (j + 0.5) * unit;
        g.glow(x, y, 14, C.amber, 0.5 * a); g.dot(x, y, 3.4, C.amber, a);
      }
      g.text(String(this.mv[k]), x, b.mBot + 20, { size: 14, color: C.amber, a, align: 'center', weight: 400 });
      const typ = (2 * this.mv[k] + 1) & 7;
      g.text(typ === 1 || typ === 7 ? 'type A' : 'type B', x, b.mBot + 36, { size: 10, color: C.dim, a, align: 'center' });
    }
    g.label('integers m  (drag the columns)', b.x0, b.mTop - 14, { a, color: C.amber });
    // trellis strip, 16 states, the forced closed path
    const sY = s => lerp(b.trTop, b.trBot, s / (T.S - 1));
    const sX = k => b.x0 + k * cw;
    for (let k = 0; k <= DB; k++) for (let s = 0; s < T.S; s++) g.dot(sX(k), sY(s), 1.2, C.dim, 0.5 * a);
    const pts = [];
    for (let k = 0; k < DB; k++) {
      const xa = sX(k), xb = sX(k + 1), ya = sY(p.states[k]), yb = sY(p.states[k + 1]);
      g.beam(xa, ya, xb, yb, COSET[p.cosets[k]], 1.6, a);
      pts.push([xa, ya]);
    }
    const ok = p.sEnd === p.s0;
    const ca = this.closeChk.v * a;
    g.glow(sX(0), sY(p.s0), 20, C.amber, 0.8 * a); g.dot(sX(0), sY(p.s0), 3.5, C.amber, a);
    g.glow(sX(DB), sY(p.sEnd), 20, ok ? C.amber : C.blood, 0.8 * a); g.dot(sX(DB), sY(p.sEnd), 3.5, ok ? C.amber : C.blood, a);
    g.label(`forced path through ${T.S} states`, b.x0, b.trTop - 12, { a });
    if (ca > 0.01) {
      g.text(`start state ${p.s0}    end state ${p.sEnd}    ${ok ? 'closed ✓' : 'open'}`, b.x0 + b.w, b.trTop - 12, { size: 12, color: ok ? C.amber : C.blood, a: ca, align: 'right', weight: 400 });
    }
    // resulting codeword u
    const uScale = Math.min(18, (this.A.y1 - b.uMid) / 4);
    g.line(b.x0, b.uMid, b.x0 + b.w, b.uMid, C.dim, 1, 0.4 * a);
    for (let k = 0; k < DB; k++) {
      const x = this.colX(k), u = p.u[k];
      g.line(x, b.uMid, x, b.uMid - u * uScale, COSET[p.cosets[k]], Math.max(3, cw * 0.18), a);
      g.text((u > 0 ? '+' : '') + u.toFixed(1), x + cw * 0.18, b.uMid - u * uScale + (u > 0 ? -4 : 14), { size: 11, color: COSET[p.cosets[k]], a });
    }
    const K = this.mv.reduce((s, m) => s + tri(m), 0);
    const e = p.u.reduce((s, u) => s + u * u, 0);
    g.label('codeword u', b.x0, b.uMid - 4 * uScale - 4, { a });
    g.text(`‖u‖² = ${e.toFixed(2)} = ${DB}/4 + 2×${K}`, b.x0 + b.w, b.uMid - 4 * uScale - 4, { size: 13, color: C.phos, a, align: 'right', weight: 400 });
  }
  codebook() {
    if (this.cb && this.cb.K === this.K && this.cb.nu === this.nu) return this.cb;
    const pts = [], all = [];
    const mmax = Math.floor((-1 + Math.sqrt(1 + 8 * this.K)) / 2);
    for (let a = 0; a <= mmax; a++) for (let b = 0; b <= mmax; b++) for (let c = 0; c <= mmax; c++) {
      if (tri(a) + tri(b) + tri(c) > this.K) continue;
      const p = phiTB([a, b, c], this.nu);
      pts.push(p.u);
      for (let s = 0; s < 8; s++) all.push([(s & 1 ? -1 : 1) * (a + 0.5), (s & 2 ? -1 : 1) * (b + 0.5), (s & 4 ? -1 : 1) * (c + 0.5)]);
    }
    this.cb = { K: this.K, nu: this.nu, pts, all, R: Math.sqrt((3 + 8 * this.K) / 4) };
    return this.cb;
  }
  drawCodebook(g, a, t) {
    const cb = this.codebook(), cam = this.cam, k = 1 / cb.R;
    // ball outline
    for (const ax of [0, 1, 2]) {
      const pts = [];
      for (let i = 0; i <= 64; i++) {
        const th = (i / 64) * TAU, c = Math.cos(th), s = Math.sin(th);
        pts.push(cam.project(ax === 0 ? [c, s, 0] : ax === 1 ? [c, 0, s] : [0, c, s]));
      }
      g.path(pts, C.glow, 1, 0.3 * a);
    }
    g.add();
    for (const q of cb.all) { const p = cam.project([q[0] * k, q[1] * k, q[2] * k]); g.dot(p[0], p[1], 1.3, C.dim, 0.5 * a); }
    const an = this.anti.v;
    for (const u of cb.pts) {
      const p = cam.project([u[0] * k, u[1] * k, u[2] * k]);
      g.glow(p[0], p[1], 10, C.phos, 0.4 * a); g.dot(p[0], p[1], 2.2, C.phos, a);
      if (an > 0.01) {
        const q = cam.project([-u[0] * k, -u[1] * k, -u[2] * k]);
        g.glow(q[0], q[1], 10, C.amber, 0.4 * a * an); g.dot(q[0], q[1], 2.2, C.amber, a * an);
      }
    }
    g.norm();
    const x = this.cbX;
    let y = this.A.y0 + 40;
    g.label(`codebook in D = 3, K = ${this.K}, ${1 << this.nu} states`, x, y, { a });
    const n = cb.pts.length;
    g.text(String(an > 0.5 ? 2 * n : n), x, y + 62, { font: SERIF, size: 64, color: an > 0.5 ? C.amber : C.phos, a, glow: 14 });
    g.text(an > 0.5 ? `codewords in C*:  2 × ${n}` : 'closed paths inside the ball', x, y + 88, { size: 12, color: C.dim, a });
    g.text(`dim dots: all ${cb.all.length} half-integer points with the same magnitudes`, x, y + 108, { size: 11, color: C.dim, a: a * 0.8 });
    g.text(`radius² = (D + 8K)/4 = ${((3 + 8 * this.K) / 4).toFixed(2)}`, x, y + 128, { size: 11, color: C.dim, a: a * 0.8 });
  }
  beats = [
    { run: s => s.B1.set(1, 1) },
    {},
    { run: s => { s.closeChk.set(1, 1); s.tex('s0', 's_0 = (I + M^{D})^{-1}\\, s_{\\mathrm{zero}}(m)', () => [s.bj.x0 + s.bj.w, s.A.y0 - 6], { size: 22, align: 'right', cls: 'hot', cap: 'over GF(2), exact' }); } },
    {},
    { run: s => s.hideTex('s0') },
    { cut: true, run: s => { s.B1.set(0, 0.6); s.C1.set(1, 1.2); s.cycle = true; } },
    { run: s => { s.cycle = false; s.anti.set(1, 1.4); s.tex('cs', '|\\mathcal{C}^*| = 2\\,\\bigl|\\{m : \\textstyle\\sum_t \\mathrm{tri}(m_t) \\le K\\}\\bigr|', () => [s.cbX, s.A.y0 + 250], { size: 22, cls: 'warm', cap: 'independent of the state count' }); } },
    { run: s => { s.sBtns.forEach(b => b.show()); s.sK.show(); } },
  ];
}
