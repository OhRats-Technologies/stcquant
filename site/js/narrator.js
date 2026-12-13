// The narrator: typed subtitles, optional speech synthesis, and a live oscilloscope voice.
import { clamp } from './engine.js';

export class Narrator {
  constructor(root) {
    this.root = root;
    this.lineEl = root.querySelector('.line');
    this.stateEl = root.querySelector('.state');
    this.scope = root.querySelector('#scope');
    this.sc = this.scope.getContext('2d');
    this.voiceOn = true;
    this.voice = null;
    this.token = 0;
    this.env = 0;      // speaking envelope 0..1
    this.kick = 0;     // word-boundary pulses
    this.speaking = false;
    this.text = '';
    this.shown = 0;
    this.cps = 30;
    if ('speechSynthesis' in window) {
      const pick = () => {
        const vs = speechSynthesis.getVoices().filter(v => /^en/i.test(v.lang));
        const pref = ['Google UK English Female', 'Microsoft Libby', 'Microsoft Sonia', 'Samantha', 'Microsoft Aria', 'Google US English', 'Karen', 'Moira'];
        this.voice = pref.map(n => vs.find(v => v.name.includes(n))).find(Boolean) || vs.find(v => /female/i.test(v.name)) || vs[0] || null;
      };
      pick();
      speechSynthesis.onvoiceschanged = pick;
    } else {
      this.voiceOn = false;
    }
  }
  get canSpeak() { return 'speechSynthesis' in window; }
  setState(s) { this.stateEl.textContent = s; }
  stop() {
    this.token++;
    this.speaking = false;
    if (this.canSpeak) speechSynthesis.cancel();
    if (this.audio) { this.audio.pause(); this.audio = null; }
  }
  preload(src) {
    this.cache = this.cache || new Map();
    if (this.cache.has(src)) return;
    const a = new Audio();
    a.preload = 'auto';
    a.src = src;
    this.cache.set(src, a);
    if (this.cache.size > 6) this.cache.delete(this.cache.keys().next().value);
  }
  // Say a line; calls done() when finished (speech end, or estimated reading time).
  say(text, audioSrc, dur, done) {
    this.stop();
    const my = ++this.token;
    this.text = text;
    this.shown = 0;
    this.speaking = true;
    const words = text.split(/\s+/).length;
    const readSec = Math.max(2.6, words * 0.38 + 0.8);
    this.cps = text.length / (this.voiceOn ? (dur || readSec) * 0.95 : readSec * 0.7);
    let finished = false;
    const finish = () => {
      if (finished || my !== this.token) return;
      finished = true;
      this.speaking = false;
      this.shown = this.text.length;
      done && done();
    };
    if (this.voiceOn && audioSrc) {
      const a = (this.cache && this.cache.get(audioSrc)) || new Audio(audioSrc);
      if (this.cache) this.cache.delete(audioSrc);
      a.currentTime = 0;
      this.audio = a;
      a.onended = finish;
      a.onerror = () => { if (my === this.token) setTimeout(finish, readSec * 1000); };
      this.analyse(a);
      a.play().catch(() => setTimeout(finish, readSec * 1000));
      setTimeout(finish, ((dur || readSec) + 6) * 1000);
    } else if (this.voiceOn && this.canSpeak) {
      const u = new SpeechSynthesisUtterance(speakable(text));
      if (this.voice) u.voice = this.voice;
      u.rate = 1.0; u.pitch = 0.92; u.volume = 1;
      u.onboundary = () => { this.kick = 1; };
      u.onend = finish;
      u.onerror = finish;
      // Chrome sometimes never fires onend; a generous fallback keeps the show moving.
      setTimeout(finish, (words * 0.62 + 4) * 1000);
      speechSynthesis.speak(u);
    } else {
      setTimeout(finish, readSec * 1000);
    }
  }
  // route narration audio through an analyser so the scope follows the real voice
  analyse(a) {
    try {
      this.ac = this.ac || new (window.AudioContext || window.webkitAudioContext)();
      if (this.ac.state === 'suspended') this.ac.resume();
      if (!a._node) {
        a._node = this.ac.createMediaElementSource(a);
        this.an = this.an || this.ac.createAnalyser();
        this.an.fftSize = 512;
        this.buf = this.buf || new Uint8Array(this.an.fftSize);
        a._node.connect(this.an);
        if (!this._anOut) { this.an.connect(this.ac.destination); this._anOut = true; }
      }
    } catch (e) { /* analyser is decoration only */ }
  }
  update(dt, t) {
    if (this.shown < this.text.length) this.shown = Math.min(this.text.length, this.shown + this.cps * dt);
    const n = Math.floor(this.shown);
    const vis = this.text.slice(0, n), rest = this.text.slice(n);
    const html = esc(vis) + (n < this.text.length ? '<span class="caret"></span>' : '') + `<span class="ghost">${esc(rest)}</span>`;
    if (html !== this._html) { this._html = html; this.lineEl.innerHTML = html; }
    let target = this.speaking ? 0.55 + 0.45 * Math.abs(Math.sin(t * 7.3) * Math.sin(t * 3.1)) : 0;
    if (this.speaking && this.audio && this.an) {
      this.an.getByteTimeDomainData(this.buf);
      let e = 0;
      for (let i = 0; i < this.buf.length; i++) { const v = (this.buf[i] - 128) / 128; e += v * v; }
      target = Math.min(1, Math.sqrt(e / this.buf.length) * 5);
    }
    this.env += (target - this.env) * clamp(dt * 8);
    this.kick *= Math.pow(0.02, dt);
    this.drawScope(t);
  }
  drawScope(t) {
    const c = this.sc, w = this.scope.width, h = this.scope.height;
    c.clearRect(0, 0, w, h);
    c.globalCompositeOperation = 'lighter';
    const amp = (this.env * 0.8 + this.kick * 0.5) * (h * 0.4);
    for (let pass = 0; pass < 2; pass++) {
      c.beginPath();
      for (let x = 0; x <= w; x++) {
        const u = x / w;
        const win = Math.sin(Math.PI * u);
        const y = h / 2 + amp * win * (
          Math.sin(u * 23 + t * 11) * 0.5 + Math.sin(u * 51 - t * 17) * 0.3 + Math.sin(u * 7 + t * 5) * 0.4) +
          (pass ? 0 : Math.sin(u * 90 + t * 30) * 0.4);
        x === 0 ? c.moveTo(x, y) : c.lineTo(x, y);
      }
      c.strokeStyle = pass ? 'rgba(160,246,255,0.95)' : 'rgba(73,184,255,0.25)';
      c.lineWidth = pass ? 1.2 : 4;
      c.stroke();
    }
    c.globalCompositeOperation = 'source-over';
  }
}

function esc(s) { return s.replace(/[&<>]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[ch])); }

// Make math-flavoured subtitles pronounceable.
function speakable(s) {
  return s
    .replace(/C\*/g, 'C star')
    .replace(/2\^D/g, '2 to the D')
    .replace(/2\^R/g, '2 to the R')
    .replace(/4\^-R/g, '4 to the minus R')
    .replace(/√D/g, 'root D')
    .replace(/O\(D\)/g, 'order D')
    .replace(/log₂D/g, 'log D')
    .replace(/s₀/g, 's zero')
    .replace(/μ/g, 'mew')
    .replace(/β/g, 'beta')
    .replace(/σ²/g, 'sigma squared')
    .replace(/×/g, ' times ')
    .replace(/E8/g, 'E 8')
    .replace(/KV/g, 'K V')
    .replace(/RTX 3090/g, 'R T X 30 90')
    .replace(/GPU/g, 'G P U')
    .replace(/rANS/g, 'R A N S')
    .replace(/STCQuant/g, 'S T C Quant')
    .replace(/Qwen3-4B/g, 'Qwen 3, 4 B')
    .replace(/dB\b/g, 'decibels');
}
