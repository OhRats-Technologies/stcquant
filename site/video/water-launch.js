/* Player engine, Web Audio optional ambient chimes, and deterministic frame capture API. */
(function () {
  'use strict';

  const D = window.WATER_LAUNCH_DATA;
  const H = window.WATER_LAUNCH_HELPERS;
  const SCENES = window.WATER_LAUNCH_SCENES;
  const { WIDTH, HEIGHT, FPS, DURATION, TOTAL_FRAMES, CHAPTERS } = D;

  const params = new URLSearchParams(window.location.search);
  const isCapture = params.get('capture') === '1' || params.get('bare') === '1';
  if (isCapture) {
    document.body.classList.add('is-capture');
  }

  const canvas = document.getElementById('wl-canvas');
  const ctx = canvas.getContext('2d', { alpha: false });
  const stageWrap = document.getElementById('wl-stage-wrap');
  const playBtn = document.getElementById('wl-play-btn');
  const restartBtn = document.getElementById('wl-restart-btn');
  const audioBtn = document.getElementById('wl-audio-btn');
  const speedBtn = document.getElementById('wl-speed-btn');
  const fsBtn = document.getElementById('wl-fs-btn');
  const timeEl = document.getElementById('wl-time');
  const scrubWrap = document.getElementById('wl-scrub-wrap');
  const scrubTrack = document.getElementById('wl-scrub-track');
  const scrubFill = document.getElementById('wl-scrub-fill');
  const scrubHead = document.getElementById('wl-scrub-head');
  const tooltip = document.getElementById('wl-tooltip');
  const chaptersEl = document.getElementById('wl-chapters');

  const logoImg = new Image();
  logoImg.src = './ohrats_logo.svg';

  let currentTime = 0;
  let playing = false;
  let speed = 1.0;
  let lastPerf = 0;
  let lastChapterIdx = -1;
  let rafId = null;
  let soundOn = false;
  let audioCtx = null;
  let isScrubbing = false;

  const SPEEDS = [1.0, 1.5, 2.0, 0.5];
  let speedIdx = 0;

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, '0')}`;
  }

  function findChapter(t) {
    for (let i = 0; i < CHAPTERS.length; i++) {
      const ch = CHAPTERS[i];
      if (t >= ch.start && t < ch.end) return { ch, idx: i };
    }
    const last = CHAPTERS.length - 1;
    return { ch: CHAPTERS[last], idx: last };
  }

  // Optional zero-dependency Web Audio chime synced to chapter cuts
  function playChime(idx) {
    if (!soundOn || !audioCtx) return;
    try {
      if (audioCtx.state === 'suspended') audioCtx.resume();
      const chords = [
        [261.63, 329.63],
        [220.00, 329.63],
        [196.00, 293.66],
        [261.63, 392.00],
        [246.94, 392.00],
        [246.94, 329.63],
        [220.00, 349.23],
        [293.66, 392.00],
        [261.63, 392.00],
        [261.63, 440.00],
        [261.63, 392.00],
        [349.23, 440.00],
        [261.63, 329.63],
      ];
      const pair = chords[idx % chords.length];
      const now = audioCtx.currentTime;
      for (let k = 0; k < pair.length; k++) {
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(pair[k], now);
        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.exponentialRampToValueAtTime(0.045 / (k + 1), now + 0.03);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.1);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now);
        osc.stop(now + 1.15);
      }
    } catch (_err) {
      // Ignore autoplay errors silently
    }
  }

  function resizeCanvas() {
    const dpr = isCapture ? 1 : Math.min(2, window.devicePixelRatio || 1);
    const targetW = isCapture ? WIDTH : Math.round(WIDTH * dpr);
    const targetH = isCapture ? HEIGHT : Math.round(HEIGHT * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(targetW / WIDTH, 0, 0, targetH / HEIGHT, 0, 0);
  }

  function renderAt(t) {
    const clamped = Math.max(0, Math.min(DURATION, t));
    const { ch, idx } = findChapter(clamped);
    const lt = clamped - ch.start;
    const dur = ch.end - ch.start;

    H.drawGrid(ctx);
    const fn = SCENES[ch.id];
    if (fn) fn(ctx, lt, dur, logoImg);
    H.drawChrome(ctx, clamped, ch);

    if (!isCapture) {
      const pct = (clamped / DURATION) * 100;
      scrubFill.style.width = `${pct}%`;
      scrubHead.style.left = `${pct}%`;
      scrubWrap.setAttribute('aria-valuenow', String(Math.round(clamped)));
      timeEl.textContent = `${fmtTime(clamped)} / ${fmtTime(DURATION)}`;

      if (idx !== lastChapterIdx) {
        if (lastChapterIdx !== -1 && playing) playChime(idx);
        lastChapterIdx = idx;
        const chips = chaptersEl.querySelectorAll('.wl-chip');
        chips.forEach((c, i) => c.classList.toggle('active', i === idx));
      }
    }
  }

  function tick(now) {
    if (!playing) return;
    const dt = Math.min(0.1, (now - lastPerf) / 1000);
    lastPerf = now;
    currentTime += dt * speed;
    if (currentTime >= DURATION) {
      currentTime = DURATION;
      renderAt(currentTime);
      pause();
      return;
    }
    renderAt(currentTime);
    rafId = requestAnimationFrame(tick);
  }

  function play() {
    if (currentTime >= DURATION - 0.05) currentTime = 0;
    playing = true;
    lastPerf = performance.now();
    stageWrap.classList.remove('is-paused');
    playBtn.textContent = 'Pause';
    rafId = requestAnimationFrame(tick);
  }

  function pause() {
    playing = false;
    stageWrap.classList.add('is-paused');
    playBtn.textContent = 'Play';
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function togglePlay() {
    stageWrap.classList.add('is-user-touched');
    if (playing) pause();
    else play();
  }

  function seekTo(sec) {
    currentTime = Math.max(0, Math.min(DURATION, sec));
    renderAt(currentTime);
  }

  // Build chapter marker ticks & jump chips
  function buildControls() {
    if (isCapture) return;
    CHAPTERS.forEach((ch, idx) => {
      if (idx > 0) {
        const tick = document.createElement('div');
        tick.className = 'wl-scrub-tick';
        tick.style.left = `${(ch.start / DURATION) * 100}%`;
        scrubTrack.appendChild(tick);
      }
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'wl-chip';
      chip.textContent = ch.label;
      chip.title = `${fmtTime(ch.start)} - ${ch.title}`;
      chip.addEventListener('click', () => {
        seekTo(ch.start + 0.01);
      });
      chaptersEl.appendChild(chip);
    });

    playBtn.addEventListener('click', togglePlay);
    stageWrap.addEventListener('click', togglePlay);
    restartBtn.addEventListener('click', () => {
      seekTo(0);
      play();
    });
    audioBtn.addEventListener('click', () => {
      soundOn = !soundOn;
      if (soundOn && !audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) audioCtx = new AC();
      }
      audioBtn.textContent = `Sound: ${soundOn ? 'On' : 'Off'}`;
      if (soundOn) playChime(Math.max(0, lastChapterIdx));
    });
    speedBtn.addEventListener('click', () => {
      speedIdx = (speedIdx + 1) % SPEEDS.length;
      speed = SPEEDS[speedIdx];
      speedBtn.textContent = `${speed.toFixed(1)}x`;
    });
    fsBtn.addEventListener('click', () => {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen?.();
      } else {
        document.exitFullscreen?.();
      }
    });

    const calcTime = (clientX) => {
      const rect = scrubTrack.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      return frac * DURATION;
    };

    scrubWrap.addEventListener('pointerdown', (e) => {
      isScrubbing = true;
      scrubWrap.setPointerCapture(e.pointerId);
      seekTo(calcTime(e.clientX));
    });
    scrubWrap.addEventListener('pointermove', (e) => {
      const t = calcTime(e.clientX);
      const rect = scrubWrap.getBoundingClientRect();
      const x = Math.max(40, Math.min(rect.width - 40, e.clientX - rect.left));
      const { ch } = findChapter(t);
      tooltip.style.left = `${x}px`;
      tooltip.textContent = `${fmtTime(t)}  ${ch.title}`;
      tooltip.classList.add('visible');
      if (isScrubbing) seekTo(t);
    });
    scrubWrap.addEventListener('pointerup', () => {
      isScrubbing = false;
    });
    scrubWrap.addEventListener('pointerleave', () => {
      if (!isScrubbing) tooltip.classList.remove('visible');
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.code === 'ArrowRight') {
        seekTo(currentTime + 5);
      } else if (e.code === 'ArrowLeft') {
        seekTo(currentTime - 5);
      } else if (e.key === 'm' || e.key === 'M') {
        audioBtn.click();
      } else if (e.key === 'f' || e.key === 'F') {
        fsBtn.click();
      }
    });
  }

  // Deterministic capture API for headless Chromium / Playwright + ffmpeg rendering
  window.__getVideoMeta = function () {
    return {
      width: WIDTH,
      height: HEIGHT,
      fps: FPS,
      durationSec: DURATION,
      totalFrames: TOTAL_FRAMES,
      chapters: CHAPTERS,
    };
  };

  window.__seekToTime = function (sec) {
    pause();
    resizeCanvas();
    currentTime = Math.max(0, Math.min(DURATION, Number(sec) || 0));
    renderAt(currentTime);
    return true;
  };

  window.__seekToFrame = function (frameIdx, fps) {
    const rate = Number(fps) || FPS;
    return window.__seekToTime((Number(frameIdx) || 0) / rate);
  };

  // Boot
  resizeCanvas();
  buildControls();
  window.addEventListener('resize', () => {
    resizeCanvas();
    renderAt(currentTime);
  });

  // Render first frame (poster shows hero title clearly at t=3.2s when not in capture mode!)
  logoImg.addEventListener('load', () => renderAt(currentTime));
  if (isCapture) {
    renderAt(0);
  } else {
    currentTime = 0;
    renderAt(0);
    // Start smoothly after a brief paint so live visitors immediately see motion
    if (params.get('autoplay') !== '0') {
      requestAnimationFrame(() => play());
    }
  }
})();
