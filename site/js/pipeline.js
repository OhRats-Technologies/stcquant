// One example vector, carried through the whole STCQuant pipeline:
// rotate -> scale to the grid -> tail-biting trellis encode -> integers -> rANS bytes
// -> decode bytes -> bijection -> scale -> inverse rotation.
import { trellis, phiTB, tri } from './engine.js';
import { viterbi } from './scenes/trellis.js';

export const NU = 4, D = 8;
export const X = [0.31, -0.22, 4.1, 0.12, -0.45, 0.2, 0.05, -0.33];
export const SIGN1 = [1, -1, 1, 1, -1, 1, -1, -1];

// orthonormal fast Walsh-Hadamard transform, returning every stage
export function fwhtStages(v) {
  const out = [v.slice()];
  for (let h = 1; h < v.length; h <<= 1) {
    const a = out[out.length - 1].slice();
    for (let i = 0; i < v.length; i++) if (!(i & h)) {
      const p = a[i], q = a[i | h];
      a[i] = (p + q) / Math.SQRT2; a[i | h] = (p - q) / Math.SQRT2;
    }
    out.push(a);
  }
  return out;
}
const fwht = v => fwhtStages(v).pop();
const mul = (a, b) => a.map((x, i) => x * b[i]);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = a => Math.sqrt(dot(a, a));

// ---- rANS with a Gibbs table p(m) ~ exp(-beta tri(m)), 32-bit state, byte renormalisation
export const MMAX = 7, QB = 12, Q = 1 << QB, L = 1 << 23, BETA = 0.35;
export const FREQ = (() => {
  const w = Array.from({ length: MMAX + 1 }, (_, m) => Math.exp(-BETA * tri(m)));
  const s = w.reduce((a, b) => a + b, 0);
  const f = w.map(x => Math.max(1, Math.round((x / s) * Q)));
  f[0] += Q - f.reduce((a, b) => a + b, 0);
  return f;
})();
export const CUM = FREQ.reduce((c, f, i) => (c.push(c[i] + f), c), [0]);

export function ransEncode(ms) {
  let x = L;
  const bytes = [], trace = [];
  for (let t = ms.length - 1; t >= 0; t--) {
    const s = ms[t], f = FREQ[s], out = [];
    const xmax = (L / Q) * 256 * f;
    while (x >= xmax) { out.push(x % 256); bytes.push(x % 256); x = Math.floor(x / 256); }
    x = Math.floor(x / f) * Q + (x % f) + CUM[s];
    trace.push({ t, m: s, x, out });
  }
  const flush = [];
  for (let i = 0; i < 4; i++) { flush.push(x % 256); x = Math.floor(x / 256); }
  // stream is read back from the end: flush bytes first (high byte first), then emitted bytes in reverse
  const stream = [...flush.reverse(), ...bytes.slice().reverse()];
  return { stream, trace, flushLen: 4 };
}
export function ransDecode(stream, n) {
  let p = 0, x = 0;
  for (let i = 0; i < 4; i++) x = x * 256 + stream[p++];
  const ms = [], trace = [];
  for (let t = 0; t < n; t++) {
    const slot = x % Q;
    let s = 0;
    while (CUM[s + 1] <= slot) s++;
    x = FREQ[s] * Math.floor(x / Q) + slot - CUM[s];
    const read = [];
    while (x < L && p < stream.length) { const b = stream[p++]; read.push(b); x = x * 256 + b; }
    ms.push(s); trace.push({ t, m: s, x, read });
  }
  return { ms, trace };
}

// ---- the full run
export function run() {
  const T = trellis(NU);
  const x1 = mul(X, SIGN1), h1 = fwhtStages(x1);
  // one randomized Hadamard pass: with 8 numbers it already spreads the outlier evenly
  // (the deployed transform at D = 128 applies two passes)
  const y = h1[h1.length - 1];
  const g = 1.6 / Math.sqrt(dot(y, y) / D);           // bring the coordinates to the half-integer grid
  const tgt = y.map(v => v * g);
  const open = viterbi(T, tgt, 0, null);
  const loops = [];
  for (let s = 0; s < T.S; s++) loops.push(viterbi(T, tgt, s, s));
  const best = loops.reduce((b, v, s) => (v.total < loops[b].total ? s : b), 0);
  const closed = loops[best];
  const u = closed.path.map(e => e.u);
  const m = u.map(v => Math.abs(v) - 0.5);
  const K = m.reduce((s, v) => s + tri(v), 0);
  const bij = phiTB(m, NU);
  const sign = bij.u[0] === u[0] ? 1 : -1;               // C* = {+1,-1} x C_TB: one sign bit
  const scale = dot(y, u) / dot(u, u);
  const enc = ransEncode(m);
  const dec = ransDecode(enc.stream, D);
  const uHat = phiTB(dec.ms, NU).u.map(v => v * sign);
  const yHat = uHat.map(v => v * scale);
  // inverse rotation: H is its own inverse, then undo the signs
  const i1 = fwhtStages(yHat), xHat = mul(i1[i1.length - 1], SIGN1);
  const err = xHat.reduce((s, v, i) => s + (v - X[i]) ** 2, 0) / D;
  return { T, x1, h1, y, g, tgt, open, loops, best, closed, u, m, K, bij, sign, scale, enc, dec, uHat, yHat, i1, xHat, err };
}
