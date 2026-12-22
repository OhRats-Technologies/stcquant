/* Shared Canvas2D drawing helpers and Acts 1 to 3 for the Water launch animation. */
(function () {
  'use strict';

  const D = window.WATER_LAUNCH_DATA;
  const { C, FONTS, WIDTH, HEIGHT, QWEN4_SENSITIVITY, LADDER, RAW_ROW, ROT_ROW } = D;

  const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const easeOutCubic = (x) => 1 - Math.pow(1 - clamp(x), 3);
  const easeInOutCubic = (x) => {
    const t = clamp(x);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  };
  const easeOutBack = (x) => {
    const t = clamp(x);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  };
  const prog = (lt, start, dur = 0.65) => easeOutCubic((lt - start) / dur);
  const progIO = (lt, start, dur = 0.8) => easeInOutCubic((lt - start) / dur);

  function roundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function drawGrid(ctx) {
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    ctx.lineWidth = 1;
    ctx.strokeStyle = C.gridMinor;
    ctx.beginPath();
    for (let x = 0; x <= WIDTH; x += 48) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, HEIGHT);
    }
    for (let y = 0; y <= HEIGHT; y += 48) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(WIDTH, y + 0.5);
    }
    ctx.stroke();

    ctx.strokeStyle = C.gridMajor;
    ctx.beginPath();
    for (let x = 0; x <= WIDTH; x += 240) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, HEIGHT);
    }
    for (let y = 0; y <= HEIGHT; y += 240) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(WIDTH, y + 0.5);
    }
    ctx.stroke();
  }

  function drawChrome(ctx, t, chapter) {
    // Top progress hairline
    const pct = clamp(t / D.DURATION);
    ctx.fillStyle = 'rgba(99, 73, 54, 0.14)';
    ctx.fillRect(0, 0, WIDTH, 4);
    ctx.fillStyle = C.accent;
    ctx.fillRect(0, 0, WIDTH * pct, 4);

    if (chapter.id === 'act1-title' || chapter.id === 'act5-outro') return;

    // Minimalist top-left act tag
    const actNames = {
      1: 'ACT 1 / THE PROBLEM',
      2: 'ACT 2 / ONE MULTIPLIER',
      3: 'ACT 3 / TENSOR CORE CODEC',
      4: 'ACT 4 / RTX 3090 RESULTS',
      5: 'WATER',
    };
    ctx.save();
    ctx.fillStyle = C.accent;
    ctx.fillRect(72, 42, 4, 22);
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(actNames[chapter.act] || '', 88, 53);

    // Top-right subtle brand tag
    ctx.textAlign = 'right';
    ctx.fillStyle = C.faint;
    ctx.fillText('water.ohrats.party', WIDTH - 72, 53);
    ctx.restore();
  }

  // Draw mixed-color segments centered at cx with exact pixel widths (zero overlap guarantee)
  function drawPartsCentered(ctx, parts, cx, y, font, baseline = 'middle') {
    ctx.save();
    ctx.font = font;
    ctx.textBaseline = baseline;
    ctx.textAlign = 'left';
    let totalW = 0;
    const widths = parts.map((pt) => {
      const w = ctx.measureText(pt.text).width;
      totalW += w;
      return w;
    });
    let x = cx - totalW / 2;
    for (let i = 0; i < parts.length; i++) {
      ctx.fillStyle = parts[i].color || C.ink;
      ctx.fillText(parts[i].text, x, y);
      x += widths[i];
    }
    ctx.restore();
  }

  // Centered bold headline with highlighted accent phrase segments: [{text, color}]
  function drawHeadline(ctx, parts, y, lt, size = 68, delay = 0.05) {
    const p = prog(lt, delay, 0.55);
    ctx.save();
    ctx.globalAlpha *= p;
    ctx.translate(0, (1 - p) * 20);
    ctx.font = `800 ${size}px ${FONTS.sans}`;
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';

    let totalW = 0;
    const widths = parts.map((pt) => {
      const w = ctx.measureText(pt.text).width;
      totalW += w;
      return w;
    });
    let x = (WIDTH - totalW) / 2;
    for (let i = 0; i < parts.length; i++) {
      ctx.fillStyle = parts[i].color || C.ink;
      ctx.fillText(parts[i].text, x, y);
      x += widths[i];
    }
    ctx.restore();
  }

  function drawSubtitle(ctx, text, y, lt, delay = 0.2, color = C.muted, size = 28) {
    const p = prog(lt, delay, 0.55);
    ctx.save();
    ctx.globalAlpha *= p;
    ctx.translate(0, (1 - p) * 14);
    ctx.font = `500 ${size}px ${FONTS.sans}`;
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(text, WIDTH / 2, y);
    ctx.restore();
  }

  function drawFooterNote(ctx, text, lt, delay = 0.4) {
    const p = prog(lt, delay, 0.6);
    ctx.save();
    ctx.globalAlpha *= p;
    ctx.font = `400 18px ${FONTS.mono}`;
    ctx.fillStyle = C.faint;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(text, WIDTH / 2, HEIGHT - 42);
    ctx.restore();
  }

  function drawPill(ctx, x, y, text, bg, fg, border, size = 20) {
    ctx.save();
    ctx.font = `700 ${size}px ${FONTS.mono}`;
    const w = ctx.measureText(text).width + 32;
    const h = size + 20;
    roundRect(ctx, x - w / 2, y - h / 2, w, h, 4);
    ctx.fillStyle = bg;
    ctx.fill();
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.fillStyle = fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y + 1);
    ctx.restore();
    return w;
  }

  function drawCard(ctx, x, y, w, h, fill = C.cardBg, stroke = C.borderSoft, r = 6) {
    ctx.save();
    roundRect(ctx, x, y, w, h, r);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = stroke;
    ctx.stroke();
    ctx.restore();
  }

  // Smooth fade in/out envelope for a chapter
  function sceneAlpha(lt, dur) {
    const fin = clamp(lt / 0.28);
    const fout = clamp((dur - lt) / 0.28);
    return easeOutCubic(Math.min(fin, fout));
  }

  // Helper: draw wireframe sphere with latitude/longitude lines and optional lattice dots
  function drawWireSphere(ctx, cx, cy, r, rot, opts = {}) {
    const dotColor = opts.dotColor || C.accent;
    const lineColor = opts.lineColor || 'rgba(201, 91, 43, 0.35)';
    const fillColor = opts.fillColor || 'rgba(201, 91, 43, 0.11)';
    const showDots = opts.showDots !== false;

    ctx.save();
    const grad = ctx.createRadialGradient(cx - r * 0.28, cy - r * 0.28, r * 0.08, cx, cy, r);
    grad.addColorStop(0, 'rgba(255,255,255,0.45)');
    grad.addColorStop(0.55, fillColor);
    grad.addColorStop(1, 'rgba(201, 91, 43, 0.20)');
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = dotColor;
    ctx.stroke();

    // Latitude ellipses
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.4;
    for (let i = -2; i <= 2; i++) {
      const lat = (i / 3) * (Math.PI / 2);
      const yr = r * Math.sin(lat);
      const rr = r * Math.cos(lat);
      ctx.beginPath();
      ctx.ellipse(cx, cy + yr, rr, rr * 0.26, 0, 0, Math.PI * 2);
      ctx.stroke();
    }
    // Longitude ellipses
    for (let i = 0; i < 4; i++) {
      const ang = rot + (i * Math.PI) / 4;
      const rx = Math.abs(Math.cos(ang)) * r;
      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(2, rx), r, 0, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Golden-angle sphere lattice dots
    if (showDots) {
      const n = opts.dotCount || 68;
      const phi = Math.PI * (3 - Math.sqrt(5));
      for (let i = 0; i < n; i++) {
        const y = 1 - (i / (n - 1)) * 2;
        const rad = Math.sqrt(Math.max(0, 1 - y * y));
        const th = phi * i + rot * 1.15;
        const x3 = Math.cos(th) * rad;
        const z3 = Math.sin(th) * rad;
        const px = cx + x3 * r * 0.96;
        const py = cy + y * r * 0.96;
        const depth = (z3 + 1) / 2;
        ctx.beginPath();
        ctx.arc(px, py, 2.5 + depth * 5.2, 0, Math.PI * 2);
        ctx.fillStyle = z3 > 0.15 && opts.darkFrontDots ? C.ink : dotColor;
        ctx.globalAlpha = 0.25 + depth * 0.72;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    ctx.restore();
  }

  // ==================== SCENE 1: TITLE (0-8s) ====================
  function renderTitle(ctx, lt, dur, logoImg) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    // Concentric expanding water ripples on the engineering grid
    const cx = WIDTH / 2;
    const cy = HEIGHT / 2 - 20;
    for (let i = 0; i < 6; i++) {
      const phase = ((lt * 0.42 + i * 0.32) % 1.92) / 1.92;
      const rad = 80 + phase * 640;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.strokeStyle = i % 2 === 0 ? C.water : C.accent;
      ctx.globalAlpha = a * (1 - phase) * 0.22;
      ctx.lineWidth = 2.5 - phase * 1.4;
      ctx.stroke();
    }
    ctx.globalAlpha = a;

    // OhRats Technologies eyebrow pill
    const pLogo = prog(lt, 0.2, 0.55);
    ctx.save();
    ctx.globalAlpha = a * pLogo;
    ctx.translate(0, (1 - pLogo) * 16);
    if (logoImg && logoImg.complete && logoImg.naturalWidth > 0) {
      ctx.drawImage(logoImg, cx - 148, 258, 36, 36);
    }
    ctx.font = `700 24px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('OHRATS TECHNOLOGIES', cx - 100, 276);
    ctx.restore();

    // Giant Water wordmark
    const pTitle = easeOutBack((lt - 0.45) / 0.72);
    ctx.save();
    ctx.globalAlpha = a * clamp((lt - 0.45) / 0.45);
    ctx.translate(cx, 488 + (1 - pTitle) * 28);
    ctx.font = `800 184px ${FONTS.sans}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = C.ink;
    ctx.fillText('Water', 0, 0);
    // Crisp accent drop dot
    ctx.beginPath();
    ctx.arc(285, -18, 18, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.restore();

    // Hook subtitle
    drawSubtitle(
      ctx,
      'Why uniform quantization wastes your GPU.',
      572,
      lt,
      1.15,
      C.ink,
      40
    );

    // Three clean spec pills
    const pills = [
      { label: '1 Lagrange Multiplier', bg: C.accentSoft, fg: C.accentDeep, b: C.accent },
      { label: '147 Lean 4 Theorems', bg: C.waterSoft, fg: C.water, b: C.water },
      { label: '95B @ 105.6 tok/s / 24 GB', bg: C.positiveSoft, fg: C.positive, b: C.positive },
    ];
    const gap = 26;
    ctx.font = `700 22px ${FONTS.mono}`;
    const pws = pills.map((p) => ctx.measureText(p.label).width + 40);
    const total = pws.reduce((s, w) => s + w, 0) + gap * (pills.length - 1);
    let px = cx - total / 2;
    for (let i = 0; i < pills.length; i++) {
      const pp = prog(lt, 2.0 + i * 0.22, 0.5);
      ctx.save();
      ctx.globalAlpha = a * pp;
      ctx.translate(0, (1 - pp) * 14);
      drawPill(ctx, px + pws[i] / 2, 682, pills[i].label, pills[i].bg, pills[i].fg, pills[i].b, 22);
      ctx.restore();
      px += pws[i] + gap;
    }

    drawFooterNote(ctx, 'github.com/OhRats-Technologies/water   |   water.ohrats.party   |   Apache-2.0', lt, 2.8);
    ctx.restore();
  }

  // ==================== SCENE 2: HIGH-D SPHERE IN CUBE (8-20s) ====================
  function renderSphere(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Cube grids ' },
        { text: 'waste everything', color: C.accent },
      ],
      166,
      lt,
      72
    );
    drawSubtitle(
      ctx,
      'As dimension grows, almost all volume lives in empty corners outside the weight sphere.',
      222,
      lt,
      0.3,
      C.muted,
      28
    );

    // Dimension ramps smoothly from D=4 to D=107 between t=1.2s and t=8.5s
    const dFrac = easeInOutCubic((lt - 1.2) / 7.2);
    const Ddim = Math.round(lerp(4, 107, dFrac));
    const stretch = lerp(0.18, 1.0, dFrac);

    // Left: morphing concave hypercube corners around sphere
    const lcx = 510;
    const lcy = 595;
    const r = 148;
    ctx.save();
    const corner = r * (1.22 + stretch * 0.68);
    const waist = r * (0.98 - stretch * 0.14);
    ctx.beginPath();
    ctx.moveTo(lcx - corner, lcy - corner);
    ctx.quadraticCurveTo(lcx, lcy - waist, lcx + corner, lcy - corner);
    ctx.quadraticCurveTo(lcx + waist, lcy, lcx + corner, lcy + corner);
    ctx.quadraticCurveTo(lcx, lcy + waist, lcx - corner, lcy + corner);
    ctx.quadraticCurveTo(lcx - waist, lcy, lcx - corner, lcy - corner);
    ctx.closePath();
    ctx.fillStyle = `rgba(166, 50, 40, ${0.06 + stretch * 0.10})`;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = C.negative;
    ctx.stroke();

    // Corner dots representing wasted cube vertices
    const pts = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ];
    for (const [sx, sy] of pts) {
      ctx.beginPath();
      ctx.arc(lcx + sx * corner, lcy + sy * corner, 7 + stretch * 5, 0, Math.PI * 2);
      ctx.fillStyle = C.negative;
      ctx.fill();
    }

    drawWireSphere(ctx, lcx, lcy, r, lt * 0.35, { dotCount: 54 });
    drawPill(ctx, lcx, lcy + corner + 42, 'useful weight vectors', C.accentSoft, C.accentDeep, C.accent, 19);
    if (stretch > 0.35) {
      const wp = prog(lt, 3.0, 0.5);
      ctx.save();
      ctx.globalAlpha = a * wp;
      ctx.font = `700 20px ${FONTS.mono}`;
      ctx.fillStyle = C.negative;
      ctx.textAlign = 'center';
      ctx.fillText('empty corners', lcx, lcy - corner - 24);
      ctx.restore();
    }
    ctx.restore();

    // Right: exact share of cube filled by hypersphere V_ball / V_cube = pi^(d/2) / (Gamma(d/2+1) * 2^d)
    const gx = 960;
    const gy = 400;
    const gw = 820;
    const gh = 400;
    drawCard(ctx, gx - 40, gy - 80, gw + 80, gh + 160);

    // Compute log10 ratio accurately via Stirling/log-gamma
    const logGamma = (z) => {
      // Lanczos approximation
      const p = [
        676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7,
      ];
      if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
      z -= 1;
      let x = 0.99999999999980993;
      for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
      const t = z + p.length - 0.5;
      return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
    };
    const log10Share = (d) =>
      ((d / 2) * Math.log(Math.PI) - logGamma(d / 2 + 1) - d * Math.log(2)) / Math.LN10;

    const curLog = log10Share(Ddim);
    const expStr = Ddim <= 6 ? `${Math.round(Math.pow(10, curLog) * 100)}%` : `10^${Math.round(curLog)}`;

    ctx.font = `800 54px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'left';
    ctx.fillText(`D = ${Ddim}`, gx + 10, gy - 12);

    ctx.textAlign = 'right';
    ctx.fillStyle = Ddim < 12 ? C.accent : C.negative;
    ctx.fillText(expStr, gx + gw - 10, gy - 12);

    ctx.font = `500 20px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'left';
    ctx.fillText('share of cube filled by sphere (log scale)', gx + 10, gy + 24);

    // Axes
    const plotY0 = gy + 64;
    const plotH = gh - 74;
    const yTicks = [0, -24, -48, -72, -96];
    ctx.font = `500 17px ${FONTS.mono}`;
    for (const yt of yTicks) {
      const py = plotY0 + (yt / -96) * plotH;
      ctx.strokeStyle = 'rgba(99,73,54,0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx + 78, py);
      ctx.lineTo(gx + gw - 10, py);
      ctx.stroke();
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(yt === 0 ? '100%' : `10^${yt}`, gx + 66, py);
    }

    const xTicks = [2, 32, 64, 96, 128];
    for (const xt of xTicks) {
      const px = gx + 78 + ((xt - 2) / 126) * (gw - 88);
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${xt}`, px, plotY0 + plotH + 14);
    }
    ctx.textAlign = 'right';
    ctx.fillText('dimensions', gx + gw - 10, plotY0 + plotH + 42);

    // Curve
    ctx.beginPath();
    let lastX = gx + 78;
    let lastY = plotY0;
    for (let d = 2; d <= Ddim; d++) {
      const px = gx + 78 + ((d - 2) / 126) * (gw - 88);
      const lv = Math.max(-96, Math.min(0, log10Share(d)));
      const py = plotY0 + (lv / -96) * plotH;
      if (d === 2) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
      lastX = px;
      lastY = py;
    }
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 5;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(lastX, lastY, 10, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = C.surface;
    ctx.stroke();

    drawFooterNote(ctx, 'Even before allocating bits across layers, geometry penalizes naive cube quantization.', lt, 1.0);
    ctx.restore();
  }

  // ==================== SCENE 3: 962x SENSITIVITY SPREAD (20-32s) ====================
  function renderSpread(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Not every layer ' },
        { text: 'weighs the same', color: C.accent },
      ],
      154,
      lt,
      68
    );
    drawSubtitle(
      ctx,
      'Real Qwen4-35B Fisher sensitivity across 40 layers (dense trunk vs routed MoE experts, log scale).',
      208,
      lt,
      0.25,
      C.muted,
      26
    );

    const cx = 140;
    const cy = 278;
    const cw = 1640;
    const ch = 590;
    drawCard(ctx, cx, cy, cw, ch);

    // Legend
    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = C.accent;
    ctx.fillRect(cx + 42, cy + 34, 22, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('Dense trunk (37x spread)', cx + 74, cy + 42);

    ctx.fillStyle = C.water;
    ctx.fillRect(cx + 430, cy + 34, 22, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('Routed MoE experts (108x spread)', cx + 462, cy + 42);

    // Callout badge
    const bp = prog(lt, 4.0, 0.55);
    ctx.save();
    ctx.globalAlpha = a * bp;
    drawPill(ctx, cx + cw - 210, cy + 44, '962x MAX / MIN SPREAD', C.negativeSoft, C.negative, C.negative, 20);
    ctx.restore();

    // Plot area: log10 from 1e-6.4 to 1e-3
    const px0 = cx + 115;
    const py0 = cy + 92;
    const pw = cw - 160;
    const ph = ch - 175;
    const lo = -6.35;
    const hi = -3.1;

    ctx.font = `500 17px ${FONTS.mono}`;
    for (const exp of [-6, -5, -4, -3.2]) {
      const y = py0 + (1 - (exp - lo) / (hi - lo)) * ph;
      ctx.strokeStyle = 'rgba(99,73,54,0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px0, y);
      ctx.lineTo(px0 + pw, y);
      ctx.stroke();
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(exp === -3.2 ? '6e-4' : `1e${exp}`, px0 - 14, y);
    }

    const n = QWEN4_SENSITIVITY.length;
    const groupW = pw / n;
    const barW = Math.max(8, groupW * 0.36);

    for (let i = 0; i < n; i++) {
      const [layer, trunkVal, routedVal] = QWEN4_SENSITIVITY[i];
      const reveal = prog(lt, 0.65 + i * 0.065, 0.45);
      const gx = px0 + i * groupW;

      const tLog = Math.max(lo, Math.log10(trunkVal));
      const tH = ((tLog - lo) / (hi - lo)) * ph * reveal;
      ctx.fillStyle = C.accent;
      ctx.fillRect(gx + 3, py0 + ph - tH, barW, tH);

      const rLog = Math.max(lo, Math.log10(routedVal));
      const rH = ((rLog - lo) / (hi - lo)) * ph * reveal;
      ctx.fillStyle = C.water;
      ctx.fillRect(gx + barW + 5, py0 + ph - rH, barW, rH);

      if (i % 5 === 0 || i === 39) {
        ctx.font = `500 16px ${FONTS.mono}`;
        ctx.fillStyle = C.faint;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(`L${layer}`, gx + barW + 3, py0 + ph + 12);
      }
    }

    // Uniform horizontal danger line showing wasted/starved bits
    if (lt > 5.0) {
      const up = prog(lt, 5.0, 0.7);
      const uy = py0 + ph * 0.42;
      ctx.save();
      ctx.globalAlpha = a * up;
      ctx.setLineDash([12, 8]);
      ctx.strokeStyle = C.negative;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(px0, uy);
      ctx.lineTo(px0 + pw * up, uy);
      ctx.stroke();
      ctx.setLineDash([]);
      drawPill(ctx, px0 + pw * 0.78, uy - 54, 'uniform bitrate starves L0, overpays L39', C.negativeSoft, C.negative, C.negative, 18);
      ctx.restore();
    }

    drawFooterNote(ctx, 'Source: benchmarks/results/qwen4_fisher_sensitivity.json (4,096 self-sampled tokens, isotropic probe)', lt, 0.8);
    ctx.restore();
  }

  // ==================== SCENE 4: EVERETT ONE MULTIPLIER (32-46s) ====================
  function renderEverett(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'One multiplier. ' },
        { text: 'Every bit optimal.', color: C.accent },
      ],
      154,
      lt,
      68
    );

    // Equation card
    drawCard(ctx, 430, 204, 1060, 88, C.surface, C.border);
    drawPartsCentered(
      ctx,
      [
        { text: 'min sum_u [ d_u(o) + ', color: C.ink },
        { text: 'mu', color: C.accent },
        { text: ' * r_u(o) ]', color: C.ink },
      ],
      WIDTH / 2,
      248,
      `700 34px ${FONTS.mono}`
    );

    // Water-filling visualizer: 16 representative tensor columns of varying curvature
    const bx = 170;
    const by = 340;
    const bw = 1580;
    const bh = 460;
    drawCard(ctx, bx, by, bw, bh);

    // Base inverted curvature floors ("vessel floor")
    const heights = [0.06, 0.14, 0.18, 0.28, 0.24, 0.36, 0.32, 0.48, 0.42, 0.56, 0.62, 0.54, 0.72, 0.78, 0.84, 0.90];
    const roles = ['L0 QKV', 'L0 Out', 'L1 QKV', 'L2 FFN', 'L4 Down', 'L8 QKV', 'L12 GU', 'L16 Out', 'L20 GU', 'L24 MoE', 'L28 MoE', 'L30 MoE', 'L32 MoE', 'L35 MoE', 'L38 MoE', 'L39 MoE'];

    // Water level rises smoothly as budget fills, settles to optimal mu*
    const sweep = lt < 4.5
      ? easeInOutCubic((lt - 0.8) / 3.4) * 0.86
      : lt < 7.2
      ? lerp(0.86, 0.56, easeInOutCubic((lt - 4.5) / 2.2))
      : 0.66 + Math.sin(lt * 0.7) * 0.004;
    const waterY = by + 64 + (1 - sweep) * (bh - 132);

    const padX = 56;
    const innerW = bw - padX * 2;
    const colW = innerW / heights.length;
    const floorBase = by + bh - 68;
    const usableH = bh - 132;

    for (let i = 0; i < heights.length; i++) {
      const x = bx + padX + i * colW + 8;
      const w = colW - 16;
      const floorH = heights[i] * usableH;
      const floorY = floorBase - floorH;

      // Water column (bits allocated above curvature floor!)
      const topY = Math.min(floorY, waterY);
      const fillH = Math.max(0, floorY - topY);
      if (fillH > 0) {
        const grad = ctx.createLinearGradient(0, topY, 0, floorY);
        grad.addColorStop(0, 'rgba(37, 92, 120, 0.88)');
        grad.addColorStop(1, 'rgba(37, 92, 120, 0.55)');
        ctx.fillStyle = grad;
        ctx.fillRect(x, topY, w, fillH);

        // Water meniscus highlight
        ctx.fillStyle = C.waterLight;
        ctx.fillRect(x, topY, w, 4);

        // Rate label inside water
        const bits = clamp((fillH / usableH) * 9.5, 0, 8.0);
        if (fillH > 38) {
          ctx.font = `700 17px ${FONTS.mono}`;
          ctx.fillStyle = '#ffffff';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${bits.toFixed(1)}b`, x + w / 2, topY + fillH / 2);
        }
      }

      // Solid vessel floor (cost of precision)
      ctx.fillStyle = '#d4cec2';
      ctx.fillRect(x, floorY, w, floorH);
      ctx.strokeStyle = C.borderSoft;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x, floorY, w, floorH);

      // Column label
      ctx.font = `500 13px ${FONTS.mono}`;
      ctx.fillStyle = C.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(roles[i], x + w / 2, floorBase + 12);
    }

    // Horizontal multiplier line (mu)
    ctx.save();
    ctx.setLineDash([12, 8]);
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(bx + 26, waterY);
    ctx.lineTo(bx + bw - 26, waterY);
    ctx.stroke();
    ctx.setLineDash([]);
    const muLabel = lt < 7.0 ? 'bisecting mu...' : 'mu* hits VRAM budget exactly';
    drawPill(ctx, bx + bw - 210, waterY - 30, muLabel, C.accent, '#ffffff', null, 18);
    ctx.restore();

    // Poetic Water quote
    const qp = prog(lt, 6.2, 0.8);
    ctx.save();
    ctx.globalAlpha = a * qp;
    ctx.font = `600 28px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.fillText(
      '"Water takes the shape of the memory that holds it,',
      WIDTH / 2,
      882
    );
    ctx.fillStyle = C.accent;
    ctx.fillText(
      'and gives back every drop where the curvature is steepest."',
      WIDTH / 2,
      924
    );
    ctx.restore();

    drawFooterNote(ctx, 'Monotonic rate-vs-mu lets bisection hit any continuous GPU VRAM target in O(log eps^-1) steps.', lt, 1.0);
    ctx.restore();
  }

  // ==================== SCENE 5: 147 LEAN 4 THEOREMS (46-58s) ====================
  function renderProofs(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Not a heuristic. ' },
        { text: 'Formally proved.', color: C.water },
      ],
      160,
      lt,
      70
    );
    drawSubtitle(
      ctx,
      'Every core theorem is machine-checked in Lean 4.36 + Mathlib with zero sorry.',
      216,
      lt,
      0.25,
      C.muted,
      27
    );

    // Big hero counter strip
    const countP = easeOutCubic((lt - 0.5) / 1.4);
    const thmCount = Math.round(countP * 147);
    const stats = [
      { value: `${thmCount}`, label: 'Verified Theorems', color: C.accent },
      { value: '0', label: 'Proof Gaps (sorry)', color: C.positive },
      { value: '3', label: 'Standard Axioms Only', color: C.water },
    ];
    for (let i = 0; i < 3; i++) {
      const sx = 240 + i * 500;
      const sy = 276;
      const sp = prog(lt, 0.35 + i * 0.2, 0.55);
      ctx.save();
      ctx.globalAlpha = a * sp;
      ctx.translate(0, (1 - sp) * 18);
      drawCard(ctx, sx, sy, 440, 178, C.surface, C.border);
      ctx.font = `800 84px ${FONTS.mono}`;
      ctx.fillStyle = stats[i].color;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(stats[i].value, sx + 220, sy + 72);
      ctx.font = `600 22px ${FONTS.sans}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(stats[i].label, sx + 220, sy + 138);
      ctx.restore();
    }

    // Three theorem cards
    const thms = [
      {
        tag: 'THEOREM 1 / EVERETT',
        title: 'One-Multiplier Optimality',
        body: 'Minimizing d_u(o) + mu * r_u(o) per tensor is globally optimal and strictly rate-monotone over arbitrary discrete ladders.',
        file: 'Water/Allocation/Lagrangian.lean',
      },
      {
        tag: 'THEOREM 2 / KKT LAW',
        title: 'Energy-Density Rate Gaps',
        body: 'Derives exact closed-form bit gaps separating dense trunks, sparse MoE banks, SwiGLU projections, and lookup tables.',
        file: 'Water/Allocation/EnergyDensity.lean',
      },
      {
        tag: 'THEOREM 3 / ROUTING',
        title: 'Majorize-Minimize Descent',
        body: 'Handles discontinuous top-k router flips with provable descent via probit margin curvature bounds.',
        file: 'Water/Routing/MajorizeMinimize.lean',
      },
    ];
    for (let i = 0; i < 3; i++) {
      const tx = 140 + i * 560;
      const ty = 508;
      const tp = prog(lt, 1.8 + i * 0.45, 0.6);
      ctx.save();
      ctx.globalAlpha = a * tp;
      ctx.translate(0, (1 - tp) * 24);
      drawCard(ctx, tx, ty, 520, 320, C.cardBg, C.borderSoft);

      // Header bar
      ctx.fillStyle = i === 0 ? C.accent : i === 1 ? C.water : C.positive;
      ctx.fillRect(tx, ty, 520, 8);

      ctx.font = `700 17px ${FONTS.mono}`;
      ctx.fillStyle = i === 0 ? C.accent : i === 1 ? C.water : C.positive;
      ctx.textAlign = 'left';
      ctx.fillText(thms[i].tag, tx + 32, ty + 52);

      ctx.font = `800 30px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.fillText(thms[i].title, tx + 32, ty + 104);

      // Wrap body
      ctx.font = `500 22px ${FONTS.sans}`;
      ctx.fillStyle = C.muted;
      wrapText(ctx, thms[i].body, tx + 32, ty + 156, 456, 32);

      ctx.font = `400 16px ${FONTS.mono}`;
      ctx.fillStyle = C.faint;
      ctx.fillText(thms[i].file, tx + 32, ty + 286);

      // Check badge
      ctx.beginPath();
      ctx.arc(tx + 472, ty + 48, 16, 0, Math.PI * 2);
      ctx.fillStyle = C.positiveSoft;
      ctx.fill();
      ctx.strokeStyle = C.positive;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.strokeStyle = C.positive;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(tx + 464, ty + 48);
      ctx.lineTo(tx + 470, ty + 54);
      ctx.lineTo(tx + 481, ty + 42);
      ctx.stroke();
      ctx.restore();
    }

    drawPill(ctx, WIDTH / 2, 916, 'axioms: propext, Classical.choice, Quot.sound', C.surface, C.ink, C.border, 20);
    drawFooterNote(ctx, 'Verified by ./scripts/verify_lean.sh (build + proof-gap scan + recursive axiom audit)', lt, 1.4);
    ctx.restore();
  }

  function wrapText(ctx, text, x, y, maxW, lineH) {
    const words = text.split(' ');
    let line = '';
    let yy = y;
    for (let i = 0; i < words.length; i++) {
      const test = line ? `${line} ${words[i]}` : words[i];
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, yy);
        line = words[i];
        yy += lineH;
      } else {
        line = test;
      }
    }
    if (line) ctx.fillText(line, x, yy);
  }

  // ==================== SCENE 6: EXACT MoE RATE GAP (58-70s) ====================
  function renderGap(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'The exact ' },
        { text: 'MoE-vs-dense gap', color: C.accent },
      ],
      160,
      lt,
      70
    );

    // Big formula card
    const fp = prog(lt, 0.35, 0.65);
    ctx.save();
    ctx.globalAlpha = a * fp;
    drawCard(ctx, 240, 224, 1440, 140, C.surface, C.border);
    drawPartsCentered(
      ctx,
      [
        { text: 'r*_dense - r*_moe  =  ', color: C.ink },
        { text: '0.5 * log2( E / k )', color: C.accent },
      ],
      WIDTH / 2,
      294,
      `800 54px ${FONTS.mono}`
    );
    ctx.restore();

    // Two visual comparison columns
    // Left: Dense projection (active every token)
    const lx = 180;
    const ry = 434;
    const p1 = prog(lt, 1.3, 0.6);
    ctx.save();
    ctx.globalAlpha = a * p1;
    drawCard(ctx, lx, ry, 710, 390, C.cardBg, C.accent);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.textAlign = 'left';
    ctx.fillText('DENSE TRUNK PROJECTION', lx + 42, ry + 54);
    ctx.font = `800 44px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.fillText('Runs on 100% of tokens', lx + 42, ry + 114);

    // 1 solid active block
    ctx.fillStyle = C.accent;
    roundRect(ctx, lx + 42, ry + 160, 200, 110, 6);
    ctx.fill();
    ctx.font = `800 32px ${FONTS.mono}`;
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.fillText('1x stored', lx + 142, ry + 225);

    ctx.textAlign = 'left';
    ctx.font = `700 26px ${FONTS.mono}`;
    ctx.fillStyle = C.accentDeep;
    ctx.fillText('+2.5 extra bits', lx + 280, ry + 206);
    ctx.font = `500 21px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('relative to routed experts', lx + 280, ry + 244);

    drawPill(ctx, lx + 355, ry + 332, 'Example: 4.0 bpw dense', C.accentSoft, C.accentDeep, C.accent, 20);
    ctx.restore();

    // Right: Top-8-of-256 MoE bank (32x stored vs active)
    const rx = 1030;
    const p2 = prog(lt, 2.0, 0.6);
    ctx.save();
    ctx.globalAlpha = a * p2;
    drawCard(ctx, rx, ry, 710, 390, C.cardBg, C.water);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.water;
    ctx.textAlign = 'left';
    ctx.fillText('TOP-8-OF-256 MOE BANK', rx + 42, ry + 54);
    ctx.font = `800 44px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.fillText('Only 8 / 256 active (3.1%)', rx + 42, ry + 114);

    // 8x4 grid of 32 slots where only 1 lights up at a time
    const activeSlot = Math.floor(lt * 3.0) % 32;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 8; c++) {
        const idx = r * 8 + c;
        const gx = rx + 42 + c * 40;
        const gy = ry + 158 + r * 30;
        ctx.fillStyle = idx === activeSlot ? C.accent : 'rgba(37, 92, 120, 0.28)';
        ctx.fillRect(gx, gy, 32, 22);
      }
    }
    ctx.font = `700 26px ${FONTS.mono}`;
    ctx.fillStyle = C.water;
    ctx.fillText('32x stored', rx + 390, ry + 206);
    ctx.font = `500 21px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('0.5 * log2(32) = 2.5', rx + 390, ry + 244);

    drawPill(ctx, rx + 355, ry + 332, 'Example: 1.5 bpw routed', C.waterSoft, C.water, C.water, 20);
    ctx.restore();

    // SwiGLU bonus pill at bottom
    const p3 = prog(lt, 4.2, 0.6);
    ctx.save();
    ctx.globalAlpha = a * p3;
    drawPill(ctx, WIDTH / 2, 898, 'Corollary: SwiGLU down projection gets +0.5 bit over fused gate+up', C.surface, C.ink, C.border, 22);
    ctx.restore();

    drawFooterNote(ctx, 'Zero hand-tuned magic menus. Same formula governs NemoChonk-95B m1.5d4.0.', lt, 1.8);
    ctx.restore();
  }

  // ==================== SCENE 7: THE rANS WALL (70-82s) ====================
  function renderRans(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Variable-length rANS ' },
        { text: 'stalls GPU warps', color: C.negative },
      ],
      154,
      lt,
      68
    );
    drawSubtitle(
      ctx,
      'At batch-1 decode, 32 lanes must finish together. One serial state machine breaks parallelism.',
      210,
      lt,
      0.25,
      C.muted,
      26
    );

    // Two horizontal race cards
    const cx = 140;
    const cw = 1640;

    // Top card: Variable-length rANS (stalled!)
    drawCard(ctx, cx, 268, cw, 286, C.cardBg, C.negative);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.negative;
    ctx.textAlign = 'left';
    ctx.fillText('VARIABLE-LENGTH rANS (ENTROPY CODED)', cx + 38, 314);
    ctx.textAlign = 'right';
    ctx.fillText('STALLED: serial state decode', cx + cw - 38, 314);

    // 16 visible lanes representing warp divergence
    const raceT = clamp((lt - 0.8) / 7.5);
    const barX = cx + 150;
    const barW = cw - 360;
    for (let i = 0; i < 16; i++) {
      const ly = 342 + i * 12;
      ctx.font = `400 10px ${FONTS.mono}`;
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      if (i % 3 === 0) ctx.fillText(`lane ${i * 2}`, barX - 14, ly + 4);

      ctx.fillStyle = 'rgba(99,73,54,0.10)';
      ctx.fillRect(barX, ly, barW, 8);

      // Variable erratic speed per lane
      const seed = Math.sin(i * 12.9898) * 43758.5453;
      const rand = seed - Math.floor(seed);
      const speed = 0.22 + rand * 0.56;
      const w = barW * Math.min(0.86, raceT * speed * 1.4);
      ctx.fillStyle = i === 7 || i === 12 ? C.negative : 'rgba(166, 50, 40, 0.55)';
      ctx.fillRect(barX, ly, w, 8);
    }
    // Red barrier showing slowest lane blocks the entire warp
    const barrierX = barX + barW * Math.min(0.86, raceT * 0.24 * 1.4);
    ctx.strokeStyle = C.negative;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(barrierX, 336);
    ctx.lineTo(barrierX, 536);
    ctx.stroke();

    // Bottom card: Fixed-rate coalesced warp words
    drawCard(ctx, cx, 598, cw, 286, C.cardBg, C.positive);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.positive;
    ctx.textAlign = 'left';
    ctx.fillText('WATER FIXED-RATE 2D TRELLIS (COALESCED 32-BIT WORDS)', cx + 38, 644);
    ctx.textAlign = 'right';
    const done = raceT > 0.58;
    ctx.fillText(done ? 'ALL 32 LANES DONE IN LOCKSTEP' : 'LOCKSTEP PARALLEL READ', cx + cw - 38, 644);

    const wFast = barW * clamp(raceT * 1.65, 0, 1);
    for (let i = 0; i < 16; i++) {
      const ly = 672 + i * 12;
      ctx.font = `400 10px ${FONTS.mono}`;
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      if (i % 3 === 0) ctx.fillText(`lane ${i * 2}`, barX - 14, ly + 4);

      ctx.fillStyle = 'rgba(45,122,83,0.10)';
      ctx.fillRect(barX, ly, barW, 8);
      ctx.fillStyle = done ? C.positive : C.accent;
      ctx.fillRect(barX, ly, wFast, 8);
    }

    drawPill(ctx, WIDTH / 2, 932, 'Constant-offset indexing: 1 funnel shift per weight pair, zero branches', C.surface, C.ink, C.border, 21);
    drawFooterNote(ctx, 'Variable-rate 256-state ECTCQ stays within 0.43 dB of Shannon, yet stalls Tensor Core pipelines.', lt, 1.0);
    ctx.restore();
  }

  // ==================== SCENE 8: HADAMARD ROTATION (82-94s) ====================
  function renderHadamard(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    const spun = lt > 4.2;
    drawHeadline(
      ctx,
      spun
        ? [{ text: 'One Hadamard rotation. ' }, { text: 'Spikes gone.', color: C.accent }]
        : [{ text: 'Outliers wreck ' }, { text: 'low-bit quantization', color: C.negative }],
      154,
      lt,
      68
    );

    const sx = 150;
    const sy = 250;
    const sw = 1620;
    const sh = 590;
    drawCard(ctx, sx, sy, sw, sh);

    // Column labels
    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'center';
    ctx.fillText('raw column', sx + 170, sy + 52);
    ctx.fillText('stage 1', sx + 500, sy + 52);
    ctx.fillText('stage 2', sx + 810, sy + 52);
    ctx.fillText('stage 3', sx + 1120, sy + 52);
    ctx.fillText('rotated', sx + 1450, sy + 52);

    const rowY = (i) => sy + 112 + i * 60;
    const colsX = [sx + 300, sx + 610, sx + 920, sx + 1230];
    const bfProg = easeInOutCubic((lt - 1.5) / 3.8);

    // Draw 3-stage butterfly edges
    const stages = [
      { stride: 4, x1: colsX[0], x2: colsX[1] },
      { stride: 2, x1: colsX[1], x2: colsX[2] },
      { stride: 1, x1: colsX[2], x2: colsX[3] },
    ];
    for (let s = 0; s < 3; s++) {
      const sp = clamp((bfProg * 3) - s);
      const st = stages[s];
      for (let i = 0; i < 8; i++) {
        const partner = i ^ st.stride;
        const isHot = (s === 0 && (i === 3 || i === 7)) || (s === 1 && (i === 1 || i === 3 || i === 5 || i === 7)) || s === 2;
        ctx.strokeStyle = sp > 0 && isHot ? C.accent : 'rgba(99, 73, 54, 0.14)';
        ctx.lineWidth = sp > 0 && isHot ? 3 : 1.2;
        ctx.globalAlpha = a * (isHot ? 0.35 + sp * 0.65 : 0.45);
        ctx.beginPath();
        ctx.moveTo(st.x1, rowY(i));
        ctx.lineTo(lerp(st.x1, st.x2, sp > 0 ? sp : 1), lerp(rowY(i), rowY(partner), sp > 0 ? sp : 1));
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(st.x1, rowY(i));
        ctx.lineTo(st.x2, rowY(i));
        ctx.stroke();
      }
    }
    ctx.globalAlpha = a;

    // Input pills (with +7.6 spike at index 3)
    for (let i = 0; i < 8; i++) {
      const v = RAW_ROW[i];
      const hot = Math.abs(v) > 3;
      const fill = hot ? C.negative : '#dcd7cc';
      const fg = hot ? '#ffffff' : C.ink;
      roundRect(ctx, sx + 92, rowY(i) - 21, 156, 42, 6);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = hot ? C.negative : C.borderSoft;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.font = `700 23px ${FONTS.mono}`;
      ctx.fillStyle = fg;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText((v >= 0 ? '+' : '') + v.toFixed(1), sx + 170, rowY(i) + 1);
    }

    // Butterfly nodes
    for (let s = 0; s < 4; s++) {
      for (let i = 0; i < 8; i++) {
        ctx.beginPath();
        ctx.arc(colsX[s], rowY(i), 5, 0, Math.PI * 2);
        ctx.fillStyle = C.border;
        ctx.fill();
      }
    }

    // Output rotated pills
    const outP = prog(lt, 4.0, 0.7);
    for (let i = 0; i < 8; i++) {
      const v = ROT_ROW[i];
      roundRect(ctx, sx + 1372, rowY(i) - 21, 156, 42, 6);
      ctx.save();
      ctx.globalAlpha = a * (0.2 + outP * 0.8);
      ctx.fillStyle = v > 0 ? C.accent : C.water;
      ctx.fill();
      ctx.font = `700 23px ${FONTS.mono}`;
      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText((v >= 0 ? '+' : '') + v.toFixed(1), sx + 1450, rowY(i) + 1);
      ctx.restore();
    }

    // Bottom contrast badge
    const ratioStr = spun ? 'peak / typical:  38x  ->  1.3x' : 'peak / typical:  38x';
    drawPill(
      ctx,
      WIDTH / 2 - 275,
      904,
      ratioStr,
      spun ? C.positiveSoft : C.negativeSoft,
      spun ? C.positive : C.negative,
      spun ? C.positive : C.negative,
      24
    );
    drawPill(
      ctx,
      WIDTH / 2 + 295,
      904,
      '||Hx|| = ||x||   <Hq, Hk> = <q, k>',
      C.surface,
      C.ink,
      C.border,
      22
    );

    drawFooterNote(ctx, 'Orthogonal Hadamard rotation spreads outliers evenly so one compact trellis table fits every row.', lt, 1.0);
    ctx.restore();
  }

  // ==================== SCENE 9: 2D TRELLIS LUT IN TENSOR CORES (94-106s) ====================
  function renderTrellis(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Unpack straight inside ' },
        { text: 'Tensor Core registers', color: C.accent },
      ],
      148,
      lt,
      64
    );

    // Top half: Memory -> GPU Core pipeline diagram (zero global round trip!)
    const mx = 120;
    const my = 200;
    const mw = 1680;
    const mh = 290;
    drawCard(ctx, mx, my, mw, mh);

    // HBM block
    roundRect(ctx, mx + 36, my + 38, 170, 214, 6);
    ctx.fillStyle = '#d8d2c7';
    ctx.fill();
    ctx.strokeStyle = C.border;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.fillText('HBM', mx + 121, my + 78);
    ctx.font = `500 15px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('packed', mx + 121, my + 122);
    ctx.fillText('weights', mx + 121, my + 144);
    ctx.fillText('936 GB/s', mx + 121, my + 206);
    ctx.fillText('RTX 3090', mx + 121, my + 228);

    // GPU Core block
    const gcx = mx + mw - 270;
    roundRect(ctx, gcx, my + 38, 234, 214, 6);
    ctx.fillStyle = C.surface;
    ctx.fill();
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.font = `700 19px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.fillText('TENSOR CORE', gcx + 117, my + 72);
    ctx.font = `500 15px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('shared LUT (<=4 KB)', gcx + 117, my + 106);
    // Tiny MMA grid
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 4; c++) {
        ctx.fillStyle = (r + c) % 2 === 0 ? C.accentSoft : C.waterSoft;
        ctx.fillRect(gcx + 48 + c * 36, my + 130 + r * 30, 30, 24);
        ctx.strokeStyle = C.borderSoft;
        ctx.lineWidth = 1;
        ctx.strokeRect(gcx + 48 + c * 36, my + 130 + r * 30, 30, 24);
      }
    }
    ctx.font = `700 14px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.fillText('FP16 MMA', gcx + 117, my + 236);

    // 3 tracks comparing BF16, Other Quantizers, Water 2D Trellis
    const laneX = mx + 234;
    const laneW = gcx - laneX - 28;
    const loopT = ((lt - 0.6) % 4.0) / 4.0;
    const tracks = [
      { label: 'BF16 (16 bpw)', sub: '4x bytes read from HBM', y: my + 66, col: C.barGray, p: clamp(loopT * 0.95) },
      { label: 'Naive quantizers', sub: 'extra round trip to global memory', y: my + 144, col: C.negative, p: clamp(loopT * 0.55) },
      { label: 'Water 2D Trellis (4 bpw)', sub: '700-859 GB/s (75%-92% HBM peak)', y: my + 222, col: C.accent, p: clamp(loopT * 1.45) },
    ];
    for (let i = 0; i < tracks.length; i++) {
      const tr = tracks[i];
      ctx.font = `700 17px ${FONTS.mono}`;
      ctx.fillStyle = tr.col === C.barGray ? C.ink : tr.col;
      ctx.textAlign = 'left';
      ctx.fillText(tr.label, laneX, tr.y - 14);
      ctx.font = `500 15px ${FONTS.sans}`;
      ctx.fillStyle = C.muted;
      ctx.textAlign = 'right';
      ctx.fillText(tr.sub, laneX + laneW, tr.y - 14);

      ctx.fillStyle = 'rgba(99,73,54,0.09)';
      ctx.fillRect(laneX, tr.y - 2, laneW, 20);
      const packetW = i === 0 ? 340 : 120;
      const px = laneX + tr.p * (laneW - packetW);
      ctx.fillStyle = tr.col;
      ctx.fillRect(px, tr.y - 2, packetW, 20);
    }

    // Bottom half: compact operating ladder table
    const tx = 120;
    const ty = 528;
    const tw = 1140;
    const th = 390;
    drawCard(ctx, tx, ty, tw, th);

    const cols = [tx + 36, tx + 210, tx + 430, tx + 680, tx + 890];
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'left';
    ctx.fillText('RATE (bpw)', cols[0], ty + 42);
    ctx.fillText('CODEC', cols[1], ty + 42);
    ctx.fillText('S x K', cols[2], ty + 42);
    ctx.fillText('SHARED LUT', cols[3], ty + 42);
    ctx.fillText('MSE (N(0,1))', cols[4], ty + 42);

    ctx.strokeStyle = C.borderSoft;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(tx + 24, ty + 62);
    ctx.lineTo(tx + tw - 24, ty + 62);
    ctx.stroke();

    for (let i = 0; i < LADDER.length; i++) {
      const row = LADDER[i];
      const ry = ty + 92 + i * 33;
      const highlight = row.rate === '2.0' || row.rate === '4.0';
      if (highlight) {
        ctx.fillStyle = C.accentSoft;
        ctx.fillRect(tx + 20, ry - 16, tw - 40, 29);
      }
      ctx.font = highlight ? `700 18px ${FONTS.mono}` : `500 17px ${FONTS.mono}`;
      ctx.fillStyle = highlight ? C.accentDeep : C.ink;
      ctx.fillText(row.rate, cols[0], ry + 4);
      ctx.fillText(row.codec, cols[1], ry + 4);
      ctx.fillText(row.sk, cols[2], ry + 4);
      ctx.fillText(row.lut, cols[3], ry + 4);
      ctx.fillText(row.mse, cols[4], ry + 4);
    }

    // Right side: HBM Bandwidth highlight cards
    const rx = 1300;
    drawCard(ctx, rx, ty, 500, 182, C.surface, C.accent);
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.textAlign = 'left';
    ctx.fillText('FUSED GATE+UP (4.0 bpw)', rx + 30, ty + 46);
    ctx.font = `800 66px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.fillText('700 GB/s', rx + 30, ty + 114);
    ctx.font = `600 20px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('75% of RTX 3090 HBM peak (936 GB/s)', rx + 30, ty + 154);

    drawCard(ctx, rx, ty + 208, 500, 182, C.surface, C.positive);
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.fillStyle = C.positive;
    ctx.fillText('LM_HEAD DECODE (INT8)', rx + 30, ty + 254);
    ctx.font = `800 66px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.fillText('859 GB/s', rx + 30, ty + 322);
    ctx.font = `600 20px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('92% of RTX 3090 HBM peak (936 GB/s)', rx + 30, ty + 362);

    drawFooterNote(ctx, 'Synthesized via NVRTC (water/codegen.py). One kernel template covers 1.0 to 8.0 bpw dense and 3D MoE.', lt, 1.0);
    ctx.restore();
  }

  window.WATER_LAUNCH_HELPERS = {
    clamp, lerp, easeOutCubic, easeInOutCubic, easeOutBack, prog, progIO,
    roundRect, drawGrid, drawChrome, drawPartsCentered, drawHeadline, drawSubtitle, drawFooterNote,
    drawPill, drawCard, sceneAlpha, drawWireSphere,
  };

  window.WATER_LAUNCH_SCENES = {
    'act1-title': renderTitle,
    'act1-sphere': renderSphere,
    'act1-spread': renderSpread,
    'act2-everett': renderEverett,
    'act2-proofs': renderProofs,
    'act2-gap': renderGap,
    'act3-rans': renderRans,
    'act3-hadamard': renderHadamard,
    'act3-trellis': renderTrellis,
  };
})();
