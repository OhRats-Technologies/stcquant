import { Scene, C, TAU, clamp, lerp, rng, SERIF, ease } from '../engine.js';

const NB = 16, NMAX = 64, PTS = 900, GOLD = 2.399963229728653;

const lgamma = z => { // Lanczos
  const g = 7, p = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1; let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(TAU) + (z + 0.5) * Math.log(t) - t + Math.log(x);
};
// density of |x|^2 / n for x with n iid N(0,1) coordinates (scaled chi-square)
const chi2n = (y, n) => {
  if (y <= 0) return 0;
  const x = n * y, k = n / 2;
  return n * Math.exp((k - 1) * Math.log(x) - x / 2 - k * Math.log(2) - lgamma(k));
};

// Sphere-covering derivation of the Gaussian rate-distortion bound, one geometric step per beat.
export class Floor extends Scene {
  constructor(app) {
    super(app);
    this.title = 'where the floor comes from';
    const r = rng(17);
    this.x = Array.from({ length: NB }, () => r.gauss());
    this.pts = Array.from({ length: PTS }, () => {
      const cum = [0];
      for (let k = 0; k < NMAX; k++) { const z = r.gauss(); cum.push(cum[k] + z * z); }
      return { th: r() * TAU, cum };
    });
    this.R = 2;
    for (const k of ['bars', 'sq', 'hist', 'cloud', 'big', 'one', 'vol', 'cover', 'bitsL', 'seg', 'read']) this[k] = this.tw(0);
    this.nH = this.tw(1); this.n = this.tw(2); this.volK = this.tw(0);
    this.sR = this.slider({ label: 'bits per number  R', min: 1, max: 4, step: 1, value: 2, ticks: 3, fmt: v => v.toFixed(0), onChange: v => { this.R = v; } });
    this.fs = [];
  }
  layout(W, H, A) {
    this.A = A;
    const w = A.x1 - A.x0, h = A.y1 - A.y0;
    this.L = { x0: A.x0 + 20, x1: A.x0 + w * 0.56, y0: A.y0 + 30, y1: A.y1 - 30 };
    this.cx = A.x0 + w * 0.28; this.cy = A.y0 + h * 0.5;
    this.rho = Math.min(w * 0.22, h * 0.38);
    this.fx = A.x0 + w * 0.6;
    Object.assign(this.sR, { x: this.fx, y: A.y1 - 6, len: Math.min(240, A.x1 - this.fx - 20) });
  }
  reset() {
    for (const k of ['bars', 'sq', 'hist', 'cloud', 'big', 'one', 'vol', 'cover', 'bitsL', 'seg', 'read']) this[k].snap(0);
    this.nH.snap(1); this.n.snap(2); this.volK.snap(0);
    this.sR.vis.snap(0); this.R = this.sR.value = 2; this.fs = [];
  }
  // formula ledger: the newest formula is large; earlier ones shrink into a dim list above it
  formula(latex, cap) {
    this.fs.push([latex, cap]);
    const last = this.fs.length - 1;
    this.fs.forEach(([lx, c], i) => {
      if (i < last) this.tex('f' + i, lx, () => [this.fx, this.A.y0 + 20 + i * 40], { size: 15, cls: 'old' });
      else this.tex('f' + i, lx, () => [this.fx, this.A.y0 + 30 + Math.max(3, last) * 40 + 50], { size: Math.min(30, (this.A.x1 - this.fx) / 11), cls: 'hot', cap: c });
    });
  }
  draw(g, t) {
    if (this.bars.v > 0.01) this.drawBars(g, this.bars.v);
    if (this.hist.v > 0.01) this.drawHist(g, this.hist.v);
    if (this.cloud.v > 0.01 || this.big.v > 0.01 || this.cover.v > 0.01) this.drawBall(g);
    if (this.vol.v > 0.01) this.drawVolume(g, this.vol.v);
    if (this.seg.v > 0.01) this.drawSegments(g, this.seg.v);
  }
  // one vector of 16 numbers as bars; then each number's square stacks into a column
  drawBars(g, a) {
    const L = this.L, y0 = L.y0 + (L.y1 - L.y0) * 0.32, u = (L.y1 - L.y0) * 0.1;
    const bw = (L.x1 - L.x0) * 0.62 / NB, sq = this.sq.v * NB;
    g.line(L.x0, y0, L.x0 + bw * NB, y0, C.dim, 1, 0.5 * a);
    g.label('one vector, n = 16 numbers', L.x0, L.y0, { a });
    let sum = 0;
    const colX = L.x0 + bw * NB + 50, base = L.y1 - 40, k = (base - L.y0 - 40) / 26;
    for (let i = 0; i < NB; i++) {
      const v = this.x[i], x = L.x0 + (i + 0.5) * bw;
      const moved = clamp(sq - i);
      g.line(x, y0, x, y0 - v * u, v >= 0 ? C.phos : C.rose, Math.max(2, bw * 0.5), a * (1 - 0.7 * moved));
      if (moved > 0) {
        const h = v * v * k, yTop = base - (sum + v * v) * k;
        const tx = lerp(x, colX, ease.io(moved)), ty = lerp(y0 - h, yTop, ease.io(moved));
        g.fillPoly([[tx - 14, ty], [tx + 14, ty], [tx + 14, ty + h], [tx - 14, ty + h]], i % 2 ? C.glow : C.phos, 0.55 * a * moved);
        sum += v * v * moved;
      }
    }
    if (this.sq.v > 0.01) {
      const b = this.sq.v * a, ny = base - NB * k;
      g.line(colX - 30, ny, colX + 30, ny, C.amber, 1.5, b, [4, 4]);
      g.text('n σ² = 16', colX + 36, ny + 4, { size: 12, color: C.amber, a: b });
      g.label('sum of squares', colX, base + 18, { a: b, align: 'center' });
      g.text(sum.toFixed(1), colX, base - sum * k - 10, { font: SERIF, size: 24, color: C.paper, a: b, align: 'center', glow: 8 });
    }
  }
  // how |x|^2 / n concentrates at sigma^2 = 1 as n grows
  drawHist(g, a) {
    const L = this.L, n = Math.max(1, Math.round(this.nH.v));
    const p = { x0: L.x0, x1: L.x1 - 20, y0: L.y0 + (L.y1 - L.y0) * 0.45, y1: L.y1 - 20 };
    const X = y => lerp(p.x0, p.x1, y / 3);
    let mx = 0; const vals = [];
    for (let i = 1; i <= 240; i++) { const y = (3 * i) / 240, v = chi2n(y, n); vals.push([y, v]); mx = Math.max(mx, v); }
    mx = Math.max(mx, 1.2);
    const pts = vals.map(([y, v]) => [X(y), p.y1 - Math.min(v / mx, 1) * (p.y1 - p.y0)]);
    g.line(p.x0, p.y1, p.x1, p.y1, C.dim, 1, 0.5 * a);
    g.fillPoly([[p.x0, p.y1], ...pts, [p.x1, p.y1]], C.glow, 0.14 * a);
    g.beamPath(pts, C.phos, 1.3, a);
    for (const y of [0, 1, 2, 3]) g.text(String(y), X(y), p.y1 + 16, { size: 11, color: C.dim, a, align: 'center' });
    g.line(X(1), p.y0, X(1), p.y1, C.amber, 1, 0.7 * a, [3, 4]);
    g.label(`squared length ÷ n, over many vectors,  n = ${n}`, p.x0, p.y0 - 14, { a });
    g.text('σ²', X(1) + 6, p.y0 + 12, { size: 13, color: C.amber, a });
  }
  drawBall(g) {
    const { cx, cy, rho } = this, ca = this.cloud.v, n = Math.max(1, Math.round(this.n.v));
    if (ca > 0.01) {
      const dim = 1 - 0.7 * this.cover.v;
      g.add();
      for (const p of this.pts) {
        const rr = rho * Math.sqrt(p.cum[n] / n);
        if (rr > rho * 1.6) continue;
        g.dot(cx + Math.cos(p.th) * rr, cy + Math.sin(p.th) * rr, 1.2, C.phos, 0.7 * ca * dim);
      }
      g.norm();
      g.label(`n = ${n}  ·  one dot per vector`, cx - rho, cy - rho * 1.22, { a: ca });
    }
    const ba = this.big.v;
    if (ba > 0.01) {
      g.ring(cx, cy, rho, C.paper, 1.2, 0.8 * ba);
      g.line(cx, cy, cx + rho, cy, C.paper, 1, 0.5 * ba, [3, 5]);
      g.text('√(nσ²)', cx + rho / 2, cy - 8, { size: 13, color: C.paper, a: ba, align: 'center' });
    }
    const N = Math.pow(4, this.R), r = rho / Math.pow(2, this.R);
    const oa = this.one.v * (1 - this.cover.v);
    if (oa > 0.01) {
      const ox = cx + rho * 0.4, oy = cy - rho * 0.3, rr = rho / 4;
      g.ring(ox, oy, rr, C.amber, 1.5, oa);
      g.glow(ox, oy, 22, C.amber, 0.8 * oa); g.dot(ox, oy, 3.5, C.amber, oa);
      for (let k = 0; k < 9; k++) {
        const ang = k * GOLD, d = rr * Math.sqrt((k + 0.5) / 9) * 0.92;
        const px = ox + Math.cos(ang) * d, py = oy + Math.sin(ang) * d;
        g.line(px, py, ox, oy, C.blood, 1, 0.6 * oa); g.dot(px, py, 2, C.phos, oa);
      }
      g.text('codeword c', ox - rr - 8, oy - rr * 0.7, { size: 12, color: C.amber, a: oa, align: 'right' });
      g.text('√(nD)', ox + rr + 8, oy + 4, { size: 13, color: C.amber, a: oa });
    }
    const cv = this.cover.v;
    if (cv > 0.01) {
      const shown = Math.ceil(N * clamp(cv * 1.15)), bl = this.bitsL.v, bits = 2 * this.R;
      for (let i = 0; i < shown; i++) {
        const ang = i * GOLD, d = rho * Math.sqrt((i + 0.5) / N);
        const x = cx + Math.cos(ang) * d, y = cy + Math.sin(ang) * d;
        g.ring(x, y, r, C.amber, 1, 0.45 * cv);
        g.dot(x, y, N > 64 ? 1.4 : 2.4, C.amber, 0.9 * cv);
        if (bl > 0.01 && N <= 64) g.text(i.toString(2).padStart(bits, '0'), x, y - 6, { size: N > 16 ? 8 : 10, color: C.paper, a: bl * cv, align: 'center' });
      }
    }
    const ra = this.read.v;
    if (ra > 0.01) {
      const x = cx - rho, y = cy + rho + 34;
      g.text(`${N} codewords = 2^${2 * this.R}:  2 numbers × ${this.R} bits`, x, y, { font: SERIF, size: 24, color: C.amber, a: ra, glow: 8 });
      g.text(`small radius = big radius / ${Math.pow(2, this.R)}     error D = σ² / ${N}`, x, y + 22, { size: 12, color: C.dim, a: ra });
    }
  }
  // halving the size of a segment, square, cube needs 2, 4, 8 copies
  drawVolume(g, a) {
    const L = this.L, k = this.volK.v, s = Math.min((L.x1 - L.x0) / 5.2, (L.y1 - L.y0) / 3.4);
    const y = L.y0 + (L.y1 - L.y0) * 0.45, xs = [L.x0 + 10, L.x0 + s * 1.7, L.x0 + s * 3.5];
    const item = (i, f) => clamp(k - i) * a;
    // 1D
    let b = item(0);
    if (b > 0) {
      const x0 = xs[0], yy = y;
      g.line(x0, yy, x0 + s, yy, C.paper, 2, b);
      g.line(x0 + s / 2, yy - 8, x0 + s / 2, yy + 8, C.amber, 2, b);
      g.text('1D: 2 copies', x0, y + s * 0.7, { size: 13, color: C.amber, a: b });
    }
    // 2D
    b = item(1);
    if (b > 0) {
      const x0 = xs[1], yy = y - s / 2;
      g.path([[x0, yy], [x0 + s, yy], [x0 + s, yy + s], [x0, yy + s]], C.paper, 1.5, b, true);
      g.line(x0 + s / 2, yy, x0 + s / 2, yy + s, C.amber, 1.5, b);
      g.line(x0, yy + s / 2, x0 + s, yy + s / 2, C.amber, 1.5, b);
      g.text('2D: 4 copies', x0, y + s * 0.7, { size: 13, color: C.amber, a: b });
    }
    // 3D, oblique projection of a 2x2x2 subdivision
    b = item(2);
    if (b > 0) {
      const x0 = xs[2], yy = y + s / 2, P = (px, py, pz) => [x0 + s * (px * 0.8 + pz * 0.42), yy - s * (py * 0.8 + pz * 0.32)];
      const G = [0, 0.5, 1];
      for (const u of G) for (const v of G) {
        const outer = (u === 0 || u === 1) && (v === 0 || v === 1);
        const col = outer ? C.paper : C.amber, al = (outer ? 0.9 : 0.55) * b;
        let p = P(0, u, v), q = P(1, u, v); g.line(p[0], p[1], q[0], q[1], col, 1.2, al);
        p = P(u, 0, v); q = P(u, 1, v); g.line(p[0], p[1], q[0], q[1], col, 1.2, al);
        p = P(u, v, 0); q = P(u, v, 1); g.line(p[0], p[1], q[0], q[1], col, 1.2, al);
      }
      g.text('3D: 8 copies', x0, y + s * 0.7, { size: 13, color: C.amber, a: b });
    }
    b = item(3);
    if (b > 0) {
      g.text('n dimensions:  2ⁿ copies', L.x0 + 10, y + s * 1.3, { font: SERIF, size: 30, color: C.paper, a: b, glow: 8 });
      g.text('shrink the radius k times  →  kⁿ copies', L.x0 + 10, y + s * 1.3 + 30, { size: 13, color: C.dim, a: b });
    }
  }
  // per number: R bits split one axis into 2^R pieces; the error scales with the piece width squared
  drawSegments(g, a) {
    const L = this.L, w = (L.x1 - L.x0) * 0.8, x0 = L.x0 + 10;
    g.label('one coordinate of the ball, cut by R bits', x0, L.y0 + 10, { a });
    for (let R = 1; R <= 3; R++) {
      const y = L.y0 + 60 + (R - 1) * ((L.y1 - L.y0) * 0.26), k = 1 << R, pw = w / k;
      g.line(x0, y, x0 + w, y, C.paper, 1.5, a);
      for (let i = 0; i <= k; i++) g.line(x0 + i * pw, y - 7, x0 + i * pw, y + 7, C.amber, 1.5, a);
      for (let i = 0; i < k; i++) g.dot(x0 + (i + 0.5) * pw, y, 3, C.amber, a);
      g.text(`R = ${R}:  ${k} pieces,  width ÷ ${k},  squared error ÷ ${k * k}`, x0, y + 28, { size: 13, color: R === 2 ? C.amber : C.dim, a });
    }
  }
  beats = [
    { run: s => s.bars.set(1, 1.2), hold: 1.2 },
    { run: s => s.sq.set(1, 4, t => t), hold: 1.5 },
    { run: s => { s.formula('\\lVert x\\rVert^2 = \\textstyle\\sum_i x_i^2 \\;\\approx\\; n\\,\\sigma^2', 'each square averages σ²'); }, hold: 1.2 },
    { run: s => { s.bars.set(0, 0.6); s.hist.set(1, 1); s.nH.snap(1).set(128, 6, t => t * t); }, hold: 1.5 },
    { cut: true, run: s => { s.hist.set(0, 0.5); s.cloud.set(1, 1.2); s.n.snap(2).set(NMAX, 4, t => t); s.big.set(1, 1.5); s.formula('\\lVert x\\rVert \\;\\approx\\; \\sqrt{n\\,\\sigma^2}', 'a thin shell: the big ball'); }, hold: 1.5 },
    { run: s => { s.one.set(1, 1); s.formula('\\lVert x - c\\rVert^2 \\;\\approx\\; n\\,D', 'same argument for the error'); }, hold: 1.5 },
    { cut: true, run: s => { s.cloud.set(0, 0.5); s.big.set(0, 0.5); s.one.set(0, 0.5); s.vol.set(1, 0.8); s.volK.snap(0).set(1, 1); }, hold: 1 },
    { run: s => s.volK.set(3, 3, t => t), hold: 1.5 },
    { run: s => s.volK.set(4, 1), hold: 1.5 },
    { cut: true, run: s => { s.vol.set(0, 0.5); s.cloud.set(1, 0.8); s.big.set(1, 0.8); s.cover.snap(0).set(1, 3, t => t); s.formula('N \\;\\ge\\; \\Big(\\tfrac{\\sqrt{n\\sigma^2}}{\\sqrt{nD}}\\Big)^{n} = \\Big(\\tfrac{\\sigma^2}{D}\\Big)^{n/2}', 'big ball ÷ small ball'); }, hold: 1.5 },
    { run: s => { s.bitsL.set(1, 1); s.read.set(1, 1); s.formula('N \\;=\\; 2^{\\,nR}', 'every bit pattern names one codeword'); }, hold: 1.5 },
    { run: s => s.formula('2^{\\,nR} \\ge \\Big(\\tfrac{\\sigma^2}{D}\\Big)^{n/2} \\;\\Rightarrow\\; 2^{R} \\ge \\sqrt{\\tfrac{\\sigma^2}{D}}', 'take the n-th root: n cancels'), hold: 1.5 },
    { cut: true, run: s => { s.cloud.set(0, 0.5); s.big.set(0, 0.5); s.cover.set(0, 0.5); s.bitsL.set(0, 0.3); s.read.set(0, 0.3); s.seg.set(1, 1); }, hold: 1.5 },
    { run: s => s.formula('D \\;\\ge\\; \\sigma^2\\, 4^{-R}', 'the rate-distortion bound'), hold: 2 },
    { cut: true, run: s => { s.seg.set(0, 0.5); s.cloud.set(1, 0.8); s.big.set(1, 0.8); s.cover.snap(1); s.read.set(1, 0.8); s.sR.show(); } },
    { run: s => { s.sR.show(false); s.R = s.sR.value = 2; } },
  ];
}
