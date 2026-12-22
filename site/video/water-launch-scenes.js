/* Shared Canvas2D helpers, typographic math typesetter, and Acts 1 to 3. */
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
  const prog = (lt, start, dur = 0.6) => easeOutCubic((lt - start) / dur);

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
    const pct = clamp(t / D.DURATION);
    ctx.fillStyle = 'rgba(99, 73, 54, 0.14)';
    ctx.fillRect(0, 0, WIDTH, 4);
    ctx.fillStyle = C.accent;
    ctx.fillRect(0, 0, WIDTH * pct, 4);
  }

  // ==================== TYPOGRAPHIC CANVAS MATH ENGINE ====================
  function nodeFont(size, italic, bold) {
    const w = bold ? '700' : '500';
    const st = italic ? 'italic ' : '';
    return `${st}${w} ${size}px ${FONTS.math}`;
  }

  function measureNodes(ctx, nodes, size) {
    let w = 0;
    for (const nd of nodes) {
      if (nd.t === 'var' || nd.t === 'op' || nd.t === 'sym') {
        const sc = nd.scale || 1;
        ctx.font = nodeFont(size * sc, nd.t === 'var' || nd.italic, nd.bold);
        w += ctx.measureText(nd.s).width;
      } else if (nd.t === 'gap') {
        w += size * (nd.w || 0.25);
      } else if (nd.t === 'sub') {
        w += measureNodes(ctx, nd.base, size) + measureNodes(ctx, nd.sub, size * 0.62) + size * 0.04;
      } else if (nd.t === 'sup') {
        w += measureNodes(ctx, nd.base, size) + measureNodes(ctx, nd.sup, size * 0.60) + size * 0.04;
      } else if (nd.t === 'subsup') {
        const bw = measureNodes(ctx, nd.base, size * (nd.baseScale || 1));
        const supW = nd.sup ? measureNodes(ctx, nd.sup, size * 0.58) : 0;
        const subW = nd.sub ? measureNodes(ctx, nd.sub, size * 0.58) : 0;
        w += nd.stack ? Math.max(bw, supW, subW) + size * 0.08 : bw + Math.max(supW, subW) + size * 0.05;
      } else if (nd.t === 'frac') {
        const nw = measureNodes(ctx, nd.num, size * 0.80);
        const dw = measureNodes(ctx, nd.den, size * 0.80);
        w += Math.max(nw, dw) + size * 0.34;
      }
    }
    return w;
  }

  function renderNodes(ctx, nodes, x, baselineY, size, defaultColor) {
    let cx = x;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    for (const nd of nodes) {
      const col = nd.color || defaultColor;
      if (nd.t === 'var' || nd.t === 'op' || nd.t === 'sym') {
        const sc = nd.scale || 1;
        ctx.font = nodeFont(size * sc, nd.t === 'var' || nd.italic, nd.bold);
        ctx.fillStyle = col;
        const dy = nd.dy ? nd.dy * size : 0;
        ctx.fillText(nd.s, cx, baselineY + dy);
        cx += ctx.measureText(nd.s).width;
      } else if (nd.t === 'gap') {
        cx += size * (nd.w || 0.25);
      } else if (nd.t === 'sub') {
        cx = renderNodes(ctx, nd.base, cx, baselineY, size, col);
        cx = renderNodes(ctx, nd.sub, cx + size * 0.02, baselineY + size * 0.22, size * 0.62, nd.subColor || col);
        cx += size * 0.02;
      } else if (nd.t === 'sup') {
        cx = renderNodes(ctx, nd.base, cx, baselineY, size, col);
        cx = renderNodes(ctx, nd.sup, cx + size * 0.02, baselineY - size * 0.42, size * 0.60, nd.supColor || col);
        cx += size * 0.02;
      } else if (nd.t === 'subsup') {
        const bScale = nd.baseScale || 1;
        const bw = measureNodes(ctx, nd.base, size * bScale);
        const supW = nd.sup ? measureNodes(ctx, nd.sup, size * 0.58) : 0;
        const subW = nd.sub ? measureNodes(ctx, nd.sub, size * 0.58) : 0;
        if (nd.stack) {
          const slotW = Math.max(bw, supW, subW);
          renderNodes(ctx, nd.base, cx + (slotW - bw) / 2, baselineY + size * 0.08, size * bScale, col);
          if (nd.sup) renderNodes(ctx, nd.sup, cx + (slotW - supW) / 2, baselineY - size * 0.86, size * 0.54, nd.supColor || col);
          if (nd.sub) renderNodes(ctx, nd.sub, cx + (slotW - subW) / 2, baselineY + size * 0.84, size * 0.54, nd.subColor || col);
          cx += slotW + size * 0.08;
        } else {
          const afterBase = renderNodes(ctx, nd.base, cx, baselineY, size * bScale, col);
          if (nd.sup) renderNodes(ctx, nd.sup, afterBase + size * 0.03, baselineY - size * 0.44, size * 0.58, nd.supColor || col);
          if (nd.sub) renderNodes(ctx, nd.sub, afterBase + size * 0.03, baselineY + size * 0.24, size * 0.58, nd.subColor || col);
          cx = afterBase + Math.max(supW, subW) + size * 0.05;
        }
      } else if (nd.t === 'frac') {
        const subSz = size * 0.80;
        const nw = measureNodes(ctx, nd.num, subSz);
        const dw = measureNodes(ctx, nd.den, subSz);
        const slotW = Math.max(nw, dw) + size * 0.34;
        const barY = baselineY - size * 0.30;
        ctx.fillStyle = col;
        ctx.fillRect(cx + size * 0.06, barY, slotW - size * 0.12, Math.max(2, size * 0.052));
        renderNodes(ctx, nd.num, cx + (slotW - nw) / 2, barY - size * 0.20, subSz, col);
        renderNodes(ctx, nd.den, cx + (slotW - dw) / 2, barY + size * 0.72, subSz, col);
        cx += slotW;
      }
    }
    return cx;
  }

  function drawMath(ctx, nodes, x, baselineY, size, color = C.ink, align = 'center') {
    ctx.save();
    const w = measureNodes(ctx, nodes, size);
    const startX = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
    renderNodes(ctx, nodes, startX, baselineY, size, color);
    ctx.restore();
    return w;
  }

  // Convenience shorthands for math AST nodes
  const mv = (s, color, bold) => ({ t: 'var', s, color, bold });
  const mo = (s, color, bold, scale) => ({ t: 'op', s, color, bold, scale });
  const mg = (w = 0.24) => ({ t: 'gap', w });
  const msub = (base, sub, subColor) => ({ t: 'sub', base, sub, subColor });
  const msup = (base, sup, supColor) => ({ t: 'sup', base, sup, supColor });
  const msubsup = (base, sup, sub, stack = false, baseScale = 1) => ({ t: 'subsup', base, sup, sub, stack, baseScale });
  const mfrac = (num, den, color) => ({ t: 'frac', num, den, color });

  function drawHeadline(ctx, parts, y, lt, size = 76, delay = 0.05) {
    const p = prog(lt, delay, 0.5);
    ctx.save();
    ctx.globalAlpha *= p;
    ctx.translate(0, (1 - p) * 18);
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

  function drawPill(ctx, x, y, text, bg, fg, border, size = 20) {
    ctx.save();
    ctx.font = `700 ${size}px ${FONTS.mono}`;
    const w = ctx.measureText(text).width + 34;
    const h = size + 20;
    roundRect(ctx, x - w / 2, y - h / 2, w, h, 4);
    ctx.fillStyle = bg;
    ctx.fill();
    if (border) {
      ctx.strokeStyle = border;
      ctx.lineWidth = 1.6;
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

  function sceneAlpha(lt, dur) {
    const fin = clamp(lt / 0.25);
    const fout = clamp((dur - lt) / 0.25);
    return easeOutCubic(Math.min(fin, fout));
  }

  function drawWireSphere(ctx, cx, cy, r, rot, opts = {}) {
    const dotColor = opts.dotColor || C.accent;
    const lineColor = opts.lineColor || 'rgba(201, 91, 43, 0.35)';
    const fillColor = opts.fillColor || 'rgba(201, 91, 43, 0.11)';

    ctx.save();
    const grad = ctx.createRadialGradient(cx - r * 0.28, cy - r * 0.28, r * 0.08, cx, cy, r);
    grad.addColorStop(0, 'rgba(255,255,255,0.45)');
    grad.addColorStop(0.55, fillColor);
    grad.addColorStop(1, 'rgba(201, 91, 43, 0.20)');
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = dotColor;
    ctx.stroke();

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
    for (let i = 0; i < 4; i++) {
      const ang = rot + (i * Math.PI) / 4;
      const rx = Math.abs(Math.cos(ang)) * r;
      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(2, rx), r, 0, 0, Math.PI * 2);
      ctx.stroke();
    }

    const n = opts.dotCount || 64;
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
      ctx.arc(px, py, 2.6 + depth * 5.2, 0, Math.PI * 2);
      ctx.fillStyle = z3 > 0.15 && opts.darkFrontDots ? C.ink : dotColor;
      ctx.globalAlpha = 0.25 + depth * 0.72;
      ctx.fill();
    }
    ctx.restore();
  }

  // ==================== SCENE 1: TITLE (0-8s) ====================
  function renderTitle(ctx, lt, dur, logoImg) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    const cx = WIDTH / 2;
    const cy = HEIGHT / 2 - 20;
    for (let i = 0; i < 6; i++) {
      const phase = ((lt * 0.42 + i * 0.32) % 1.92) / 1.92;
      const rad = 90 + phase * 640;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.strokeStyle = i % 2 === 0 ? C.water : C.accent;
      ctx.globalAlpha = a * (1 - phase) * 0.22;
      ctx.lineWidth = 2.6 - phase * 1.4;
      ctx.stroke();
    }
    ctx.globalAlpha = a;

    const pLogo = prog(lt, 0.2, 0.5);
    ctx.save();
    ctx.globalAlpha = a * pLogo;
    if (logoImg && logoImg.complete && logoImg.naturalWidth > 0) {
      ctx.drawImage(logoImg, cx - 102, 294, 34, 34);
    }
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('OHRATS', cx - 54, 312);
    ctx.restore();

    const pTitle = easeOutBack((lt - 0.4) / 0.7);
    ctx.save();
    ctx.globalAlpha = a * clamp((lt - 0.4) / 0.4);
    ctx.translate(cx, 536 + (1 - pTitle) * 26);
    ctx.font = `800 208px ${FONTS.sans}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = C.ink;
    ctx.fillText('Water', 0, 0);
    ctx.beginPath();
    ctx.arc(322, -20, 20, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.restore();

    const pSub = prog(lt, 1.15, 0.55);
    ctx.save();
    ctx.globalAlpha = a * pSub;
    ctx.font = `600 42px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'center';
    ctx.fillText('Precision flows to curvature.', cx, 646);
    ctx.restore();

    ctx.restore();
  }

  // ==================== SCENE 2: HIGH-D SPHERE IN CUBE (8-20s) ====================
  function renderSphere(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'Cube grids ' }, { text: 'waste everything', color: C.accent }],
      158,
      lt,
      78
    );

    const dFrac = easeInOutCubic((lt - 1.0) / 7.4);
    const Ddim = Math.round(lerp(4, 107, dFrac));
    const stretch = lerp(0.18, 1.0, dFrac);

    const lcx = 500;
    const lcy = 578;
    const r = 160;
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
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = C.negative;
    ctx.stroke();

    for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
      ctx.beginPath();
      ctx.arc(lcx + sx * corner, lcy + sy * corner, 7 + stretch * 5, 0, Math.PI * 2);
      ctx.fillStyle = C.negative;
      ctx.fill();
    }
    drawWireSphere(ctx, lcx, lcy, r, lt * 0.35, { dotCount: 54 });

    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.negative;
    ctx.textAlign = 'center';
    ctx.fillText('empty corners', lcx, lcy - corner - 24);
    drawPill(ctx, lcx, lcy + corner + 42, 'sphere', C.accentSoft, C.accentDeep, C.accent, 20);

    // Right chart card
    const gx = 940;
    const gy = 384;
    const gw = 840;
    const gh = 420;
    drawCard(ctx, gx - 40, gy - 84, gw + 80, gh + 168);

    const logGamma = (z) => {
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
    drawMath(ctx, [mv('D'), mo(' = '), mo(String(Ddim), C.ink, true)], gx + 10, gy - 4, 62, C.ink, 'left');
    if (Ddim <= 6) {
      drawMath(ctx, [mo(`${Math.round(Math.pow(10, curLog) * 100)}%`, C.accent, true)], gx + gw - 10, gy - 4, 62, C.accent, 'right');
    } else {
      drawMath(ctx, [msup([mo('10', C.negative, true)], [mo(`\u2212${Math.abs(Math.round(curLog))}`, C.negative, true)])], gx + gw - 10, gy - 4, 62, C.negative, 'right');
    }

    const plotY0 = gy + 56;
    const plotH = gh - 64;
    for (const yt of [0, -24, -48, -72, -96]) {
      const py = plotY0 + (yt / -96) * plotH;
      ctx.strokeStyle = 'rgba(99,73,54,0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx + 86, py);
      ctx.lineTo(gx + gw - 10, py);
      ctx.stroke();
      if (yt === 0) {
        drawMath(ctx, [mo('100%', C.faint)], gx + 70, py + 7, 22, C.faint, 'right');
      } else {
        drawMath(ctx, [msup([mo('10', C.faint)], [mo(`\u2212${Math.abs(yt)}`, C.faint)])], gx + 70, py + 8, 22, C.faint, 'right');
      }
    }
    ctx.font = `500 18px ${FONTS.mono}`;
    for (const xt of [2, 32, 64, 96, 128]) {
      const px = gx + 86 + ((xt - 2) / 126) * (gw - 96);
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${xt}`, px, plotY0 + plotH + 14);
    }
    ctx.textAlign = 'right';
    ctx.fillText('dimensions', gx + gw - 10, plotY0 + plotH + 46);

    ctx.beginPath();
    let lastX = gx + 86;
    let lastY = plotY0;
    for (let d = 2; d <= Ddim; d++) {
      const px = gx + 86 + ((d - 2) / 126) * (gw - 96);
      const lv = Math.max(-96, Math.min(0, log10Share(d)));
      const py = plotY0 + (lv / -96) * plotH;
      if (d === 2) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
      lastX = px;
      lastY = py;
    }
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 5.5;
    ctx.lineJoin = 'round';
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(lastX, lastY, 10, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = C.surface;
    ctx.stroke();

    ctx.restore();
  }

  // ==================== SCENE 3: 962x SENSITIVITY SPREAD (20-32s) ====================
  function renderSpread(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'One bitrate wastes ' }, { text: '962\u00d7', color: C.accent }],
      158,
      lt,
      78
    );

    const cx = 140;
    const cy = 236;
    const cw = 1640;
    const ch = 680;
    drawCard(ctx, cx, cy, cw, ch);

    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = C.accent;
    ctx.fillRect(cx + 46, cy + 40, 22, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('dense trunk', cx + 78, cy + 48);

    ctx.fillStyle = C.water;
    ctx.fillRect(cx + 300, cy + 40, 22, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('routed experts', cx + 332, cy + 48);

    const px0 = cx + 115;
    const py0 = cy + 104;
    const pw = cw - 160;
    const ph = ch - 180;
    const lo = -6.35;
    const hi = -3.1;

    for (const exp of [-6, -5, -4, -3.2]) {
      const y = py0 + (1 - (exp - lo) / (hi - lo)) * ph;
      ctx.strokeStyle = 'rgba(99,73,54,0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px0, y);
      ctx.lineTo(px0 + pw, y);
      ctx.stroke();
      if (exp === -3.2) {
        drawMath(ctx, [mo('6 \u00d7 '), msup([mo('10')], [mo('\u22124')])], px0 - 16, y + 7, 21, C.faint, 'right');
      } else {
        drawMath(ctx, [msup([mo('10')], [mo(`\u2212${Math.abs(exp)}`)])], px0 - 16, y + 7, 22, C.faint, 'right');
      }
    }

    const n = QWEN4_SENSITIVITY.length;
    const groupW = pw / n;
    const barW = Math.max(8, groupW * 0.36);

    for (let i = 0; i < n; i++) {
      const [layer, trunkVal, routedVal] = QWEN4_SENSITIVITY[i];
      const reveal = prog(lt, 0.55 + i * 0.06, 0.45);
      const gx = px0 + i * groupW;

      const tH = ((Math.max(lo, Math.log10(trunkVal)) - lo) / (hi - lo)) * ph * reveal;
      ctx.fillStyle = C.accent;
      ctx.fillRect(gx + 3, py0 + ph - tH, barW, tH);

      const rH = ((Math.max(lo, Math.log10(routedVal)) - lo) / (hi - lo)) * ph * reveal;
      ctx.fillStyle = C.water;
      ctx.fillRect(gx + barW + 5, py0 + ph - rH, barW, rH);

      if (i % 5 === 0 || i === 39) {
        ctx.font = `500 17px ${FONTS.mono}`;
        ctx.fillStyle = C.faint;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(`L${layer}`, gx + barW + 3, py0 + ph + 14);
      }
    }

    if (lt > 4.6) {
      const up = prog(lt, 4.6, 0.65);
      const uy = py0 + ph * 0.42;
      ctx.save();
      ctx.globalAlpha = a * up;
      ctx.setLineDash([12, 8]);
      ctx.strokeStyle = C.negative;
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(px0, uy);
      ctx.lineTo(px0 + pw * up, uy);
      ctx.stroke();
      ctx.setLineDash([]);
      drawPill(ctx, px0 + pw * 0.86, uy - 54, 'uniform bitrate', C.negativeSoft, C.negative, C.negative, 20);
      ctx.restore();
    }

    ctx.restore();
  }

  // ==================== SCENE 4: EVERETT ONE MULTIPLIER (32-46s) ====================
  function renderEverett(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'One multiplier. ' }, { text: 'Optimal bits.', color: C.accent }],
      154,
      lt,
      78
    );

    // Real typeset math card: min  sum_u ( d_u + mu r_u )
    drawCard(ctx, 480, 202, 960, 128, C.surface, C.border);
    drawMath(
      ctx,
      [
        mo('min', C.ink, true),
        mg(0.28),
        msubsup([mo('\u2211', C.ink, false, 1.38)], null, [mv('u', C.muted)], true),
        mg(0.20),
        mo('(', C.muted),
        msub([mv('d')], [mv('u')]),
        mo(' + '),
        mv('\u03bc', C.accent, true),
        mg(0.10),
        msub([mv('r')], [mv('u')]),
        mo(')', C.muted),
      ],
      WIDTH / 2,
      276,
      46,
      C.ink
    );

    const bx = 170;
    const by = 374;
    const bw = 1580;
    const bh = 468;
    drawCard(ctx, bx, by, bw, bh);

    const heights = [0.06, 0.14, 0.18, 0.28, 0.24, 0.36, 0.32, 0.48, 0.42, 0.56, 0.62, 0.54, 0.72, 0.78, 0.84, 0.90];
    const roles = ['L0', 'L0', 'L1', 'L2', 'L4', 'L8', 'L12', 'L16', 'L20', 'L24', 'L28', 'L30', 'L32', 'L35', 'L38', 'L39'];

    const sweep = lt < 4.5
      ? easeInOutCubic((lt - 0.8) / 3.4) * 0.86
      : lt < 7.2
      ? lerp(0.86, 0.56, easeInOutCubic((lt - 4.5) / 2.2))
      : 0.66 + Math.sin(lt * 0.7) * 0.004;
    const waterY = by + 64 + (1 - sweep) * (bh - 128);

    const padX = 56;
    const innerW = bw - padX * 2;
    const colW = innerW / heights.length;
    const floorBase = by + bh - 62;
    const usableH = bh - 128;

    for (let i = 0; i < heights.length; i++) {
      const x = bx + padX + i * colW + 8;
      const w = colW - 16;
      const floorH = heights[i] * usableH;
      const floorY = floorBase - floorH;

      const topY = Math.min(floorY, waterY);
      const fillH = Math.max(0, floorY - topY);
      if (fillH > 0) {
        const grad = ctx.createLinearGradient(0, topY, 0, floorY);
        grad.addColorStop(0, 'rgba(37, 92, 120, 0.90)');
        grad.addColorStop(1, 'rgba(37, 92, 120, 0.58)');
        ctx.fillStyle = grad;
        ctx.fillRect(x, topY, w, fillH);
        ctx.fillStyle = C.waterLight;
        ctx.fillRect(x, topY, w, 4);

        const bits = clamp((fillH / usableH) * 9.5, 0, 8.0);
        if (fillH > 40) {
          ctx.font = `700 18px ${FONTS.mono}`;
          ctx.fillStyle = '#ffffff';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(`${bits.toFixed(1)}`, x + w / 2, topY + fillH / 2);
        }
      }

      ctx.fillStyle = '#d4cec2';
      ctx.fillRect(x, floorY, w, floorH);
      ctx.strokeStyle = C.borderSoft;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(x, floorY, w, floorH);

      ctx.font = `500 15px ${FONTS.mono}`;
      ctx.fillStyle = C.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(roles[i], x + w / 2, floorBase + 12);
    }

    ctx.setLineDash([12, 8]);
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(bx + 26, waterY);
    ctx.lineTo(bx + bw - 26, waterY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Crisp μ* pill right on the dashed line
    const pillW = 86;
    const pillH = 44;
    roundRect(ctx, bx + bw - 134, waterY - pillH / 2, pillW, pillH, 6);
    ctx.fillStyle = C.accent;
    ctx.fill();
    drawMath(ctx, [msup([mv('\u03bc', '#ffffff', true)], [mo('*', '#ffffff', true)])], bx + bw - 91, waterY + 11, 32, '#ffffff');

    const qp = prog(lt, 6.0, 0.7);
    ctx.save();
    ctx.globalAlpha = a * qp;
    ctx.font = `600 32px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.fillText('Water takes the shape of memory.', WIDTH / 2, 922);
    ctx.restore();

    ctx.restore();
  }

  // ==================== SCENE 5: 147 FORMALLY VERIFIED THEOREMS (46-58s) ====================
  function renderProofs(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: '147 theorems. ' }, { text: 'Zero gaps.', color: C.water }],
      170,
      lt,
      80
    );

    // Big hero counter (only occurrence of "formally verified" in the entire video)
    const countP = easeOutCubic((lt - 0.35) / 1.2);
    const thmCount = Math.round(countP * 147);
    const sp = prog(lt, 0.25, 0.55);
    ctx.save();
    ctx.globalAlpha = a * sp;
    ctx.font = `800 168px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(String(thmCount), WIDTH / 2, 412);
    drawPill(ctx, WIDTH / 2, 468, 'FORMALLY VERIFIED', C.waterSoft, C.water, C.water, 22);
    ctx.restore();

    // Three ultra-clean theorem cards
    const thms = [
      { title: 'Everett Optimality', sub: 'One \u03bc, global optimum', col: C.accent },
      { title: 'Energy-Density KKT', sub: 'Exact bit rate gaps', col: C.water },
      { title: 'Routing Descent', sub: 'Router-flip bounds', col: C.positive },
    ];
    for (let i = 0; i < 3; i++) {
      const tx = 160 + i * 545;
      const ty = 568;
      const tp = prog(lt, 1.4 + i * 0.35, 0.55);
      ctx.save();
      ctx.globalAlpha = a * tp;
      ctx.translate(0, (1 - tp) * 22);
      drawCard(ctx, tx, ty, 505, 220, C.surface, C.borderSoft);
      ctx.fillStyle = thms[i].col;
      ctx.fillRect(tx, ty, 505, 9);

      // Clean checkmark
      ctx.beginPath();
      ctx.arc(tx + 448, ty + 62, 20, 0, Math.PI * 2);
      ctx.fillStyle = C.positiveSoft;
      ctx.fill();
      ctx.strokeStyle = C.positive;
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tx + 439, ty + 62);
      ctx.lineTo(tx + 446, ty + 69);
      ctx.lineTo(tx + 458, ty + 55);
      ctx.stroke();

      ctx.font = `800 34px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.textAlign = 'left';
      ctx.fillText(thms[i].title, tx + 36, ty + 114);

      ctx.font = `500 26px ${FONTS.sans}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(thms[i].sub, tx + 36, ty + 164);
      ctx.restore();
    }

    ctx.restore();
  }

  // ==================== SCENE 6: EXACT MoE RATE GAP (58-70s) ====================
  function renderGap(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'Exact ' }, { text: 'MoE rate gap', color: C.accent }],
      158,
      lt,
      78
    );

    // Real stacked-fraction typographic formula!
    const fp = prog(lt, 0.3, 0.6);
    ctx.save();
    ctx.globalAlpha = a * fp;
    drawCard(ctx, 290, 218, 1340, 178, C.surface, C.border);
    drawMath(
      ctx,
      [
        msubsup([mv('r')], [mo('*', C.accent, true)], [mo('dense', C.muted)]),
        mo('  \u2212  '),
        msubsup([mv('r')], [mo('*', C.accent, true)], [mo('moe', C.muted)]),
        mo('  =  '),
        mfrac([mo('1', C.accent, true)], [mo('2', C.accent, true)], C.accent),
        mg(0.14),
        msub([mo('log', C.accent, true)], [mo('2', C.accent, true)]),
        mo('(', C.accent, true, 1.32),
        mfrac([mv('E', C.accent, true)], [mv('k', C.accent, true)], C.accent),
        mo(')', C.accent, true, 1.32),
      ],
      WIDTH / 2,
      324,
      58,
      C.ink
    );
    ctx.restore();

    // Left: Dense trunk
    const lx = 200;
    const ry = 456;
    const p1 = prog(lt, 1.2, 0.55);
    ctx.save();
    ctx.globalAlpha = a * p1;
    drawCard(ctx, lx, ry, 700, 350, C.cardBg, C.accent);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.textAlign = 'left';
    ctx.fillText('DENSE TRUNK', lx + 48, ry + 58);

    ctx.fillStyle = C.accent;
    roundRect(ctx, lx + 48, ry + 114, 210, 128, 6);
    ctx.fill();
    ctx.font = `800 44px ${FONTS.mono}`;
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.fillText('1\u00d7', lx + 153, ry + 193);

    ctx.textAlign = 'left';
    ctx.font = `800 46px ${FONTS.mono}`;
    ctx.fillStyle = C.accentDeep;
    ctx.fillText('+2.5 bits', lx + 300, ry + 178);
    ctx.font = `500 24px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('4.0 bpw', lx + 300, ry + 224);
    ctx.restore();

    // Right: MoE bank
    const rx = 1020;
    const p2 = prog(lt, 1.8, 0.55);
    ctx.save();
    ctx.globalAlpha = a * p2;
    drawCard(ctx, rx, ry, 700, 350, C.cardBg, C.water);
    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.fillStyle = C.water;
    ctx.textAlign = 'left';
    ctx.fillText('TOP-8 OF 256', rx + 48, ry + 58);

    const activeSlot = Math.floor(lt * 3.0) % 32;
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 8; c++) {
        const idx = r * 8 + c;
        ctx.fillStyle = idx === activeSlot ? C.accent : 'rgba(37, 92, 120, 0.28)';
        ctx.fillRect(rx + 48 + c * 40, ry + 114 + r * 32, 32, 24);
      }
    }
    ctx.font = `800 46px ${FONTS.mono}`;
    ctx.fillStyle = C.water;
    ctx.fillText('32\u00d7', rx + 410, ry + 178);
    ctx.font = `500 24px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('1.5 bpw', rx + 410, ry + 224);
    ctx.restore();

    const p3 = prog(lt, 3.6, 0.5);
    ctx.save();
    ctx.globalAlpha = a * p3;
    drawPill(ctx, WIDTH / 2, 888, 'SwiGLU down: +0.5 bit', C.surface, C.ink, C.border, 22);
    ctx.restore();

    ctx.restore();
  }

  // ==================== SCENE 7: THE rANS WALL (70-82s) ====================
  function renderRans(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'rANS ' }, { text: 'stalls GPU warps', color: C.negative }],
      166,
      lt,
      78
    );

    const cx = 140;
    const cw = 1640;
    const raceT = clamp((lt - 0.7) / 7.5);
    const barX = cx + 110;
    const barW = cw - 200;

    // rANS card
    drawCard(ctx, cx, 260, cw, 290, C.cardBg, C.negative);
    ctx.font = `700 24px ${FONTS.mono}`;
    ctx.fillStyle = C.negative;
    ctx.textAlign = 'left';
    ctx.fillText('rANS', cx + 42, 308);
    ctx.textAlign = 'right';
    ctx.fillText('serial stall', cx + cw - 42, 308);

    for (let i = 0; i < 16; i++) {
      const ly = 338 + i * 12;
      ctx.fillStyle = 'rgba(99,73,54,0.10)';
      ctx.fillRect(barX, ly, barW, 8);
      const seed = Math.sin(i * 12.9898) * 43758.5453;
      const rand = seed - Math.floor(seed);
      const w = barW * Math.min(0.86, raceT * (0.22 + rand * 0.56) * 1.4);
      ctx.fillStyle = i === 7 || i === 12 ? C.negative : 'rgba(166, 50, 40, 0.55)';
      ctx.fillRect(barX, ly, w, 8);
    }
    const barrierX = barX + barW * Math.min(0.86, raceT * 0.24 * 1.4);
    ctx.strokeStyle = C.negative;
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(barrierX, 330);
    ctx.lineTo(barrierX, 534);
    ctx.stroke();

    // Water lockstep card
    drawCard(ctx, cx, 600, cw, 290, C.cardBg, C.positive);
    ctx.font = `700 24px ${FONTS.mono}`;
    ctx.fillStyle = C.positive;
    ctx.textAlign = 'left';
    ctx.fillText('WATER 2D TRELLIS', cx + 42, 648);
    ctx.textAlign = 'right';
    const done = raceT > 0.56;
    ctx.fillText(done ? '32 LANES DONE' : 'lockstep', cx + cw - 42, 648);

    const wFast = barW * clamp(raceT * 1.7, 0, 1);
    for (let i = 0; i < 16; i++) {
      const ly = 678 + i * 12;
      ctx.fillStyle = 'rgba(45,122,83,0.10)';
      ctx.fillRect(barX, ly, barW, 8);
      ctx.fillStyle = done ? C.positive : C.accent;
      ctx.fillRect(barX, ly, wFast, 8);
    }

    ctx.restore();
  }

  // ==================== SCENE 8: HADAMARD ROTATION (82-94s) ====================
  function renderHadamard(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    const spun = lt > 4.0;
    drawHeadline(
      ctx,
      spun
        ? [{ text: 'One rotation. ' }, { text: 'Spikes gone.', color: C.accent }]
        : [{ text: 'Outliers wreck ' }, { text: 'low bits', color: C.negative }],
      158,
      lt,
      78
    );

    const sx = 150;
    const sy = 240;
    const sw = 1620;
    const sh = 590;
    drawCard(ctx, sx, sy, sw, sh);

    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.textAlign = 'center';
    ctx.fillText('raw', sx + 170, sy + 52);
    ctx.fillText('1', sx + 500, sy + 52);
    ctx.fillText('2', sx + 810, sy + 52);
    ctx.fillText('3', sx + 1120, sy + 52);
    ctx.fillText('rotated', sx + 1450, sy + 52);

    const rowY = (i) => sy + 112 + i * 60;
    const colsX = [sx + 300, sx + 610, sx + 920, sx + 1230];
    const bfProg = easeInOutCubic((lt - 1.3) / 3.8);

    const stages = [
      { stride: 4, x1: colsX[0], x2: colsX[1] },
      { stride: 2, x1: colsX[1], x2: colsX[2] },
      { stride: 1, x1: colsX[2], x2: colsX[3] },
    ];
    for (let s = 0; s < 3; s++) {
      const sp = clamp(bfProg * 3 - s);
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

    for (let i = 0; i < 8; i++) {
      const v = RAW_ROW[i];
      const hot = Math.abs(v) > 3;
      roundRect(ctx, sx + 92, rowY(i) - 21, 156, 42, 6);
      ctx.fillStyle = hot ? C.negative : '#dcd7cc';
      ctx.fill();
      ctx.strokeStyle = hot ? C.negative : C.borderSoft;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.font = `700 23px ${FONTS.mono}`;
      ctx.fillStyle = hot ? '#ffffff' : C.ink;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText((v >= 0 ? '+' : '') + v.toFixed(1), sx + 170, rowY(i) + 1);
    }

    for (let s = 0; s < 4; s++) {
      for (let i = 0; i < 8; i++) {
        ctx.beginPath();
        ctx.arc(colsX[s], rowY(i), 5, 0, Math.PI * 2);
        ctx.fillStyle = C.border;
        ctx.fill();
      }
    }

    const outP = prog(lt, 3.8, 0.7);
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

    // Crisp ratio pill + serif math identity card
    drawPill(
      ctx,
      WIDTH / 2 - 285,
      904,
      spun ? '38\u00d7  \u2192  1.3\u00d7' : 'peak / typical: 38\u00d7',
      spun ? C.positiveSoft : C.negativeSoft,
      spun ? C.positive : C.negative,
      spun ? C.positive : C.negative,
      26
    );
    drawCard(ctx, WIDTH / 2 - 50, 874, 590, 60, C.surface, C.border, 4);
    drawMath(
      ctx,
      [
        mo('\u2016'), mv('Hx'), mo('\u2016 = \u2016'), mv('x'), mo('\u2016'),
        mg(0.85),
        mo('\u27e8'), mv('Hq'), mo(', '), mv('Hk'), mo('\u27e9 = \u27e8'), mv('q'), mo(', '), mv('k'), mo('\u27e9'),
      ],
      WIDTH / 2 + 245,
      914,
      29,
      C.ink
    );

    ctx.restore();
  }

  // ==================== SCENE 9: MEMORY-TO-CORE HIGHWAY RACE (94-106s) ====================
  function drawBlocks(ctx, right, n, pitch, w, y, h, col, a, xlo, xhi) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(xlo, y - h, xhi - xlo, 2 * h);
    ctx.clip();
    for (let k = 0; k < n; k++) {
      const x1 = right - k * pitch;
      roundRect(ctx, x1 - w, y - h / 2, w, h, 8);
      ctx.globalAlpha = a;
      ctx.fillStyle = col;
      ctx.fill();
    }
    ctx.restore();
  }

  function renderTrellis(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    // Punchline morph matching STCQuant's iconic highway race
    if (lt < 4.2) {
      drawHeadline(ctx, [{ text: 'Smaller means ' }, { text: 'slower?', color: C.negative }], 128, lt, 80);
    } else {
      drawHeadline(ctx, [{ text: 'Not when you ' }, { text: 'unpack in the core', color: C.accent }], 128, lt - 4.2, 78, 0.0);
    }

    const xA = 264;
    const xB = 1520;
    const xG = 960;
    const p = Math.max(0, (lt - 0.8) / 5.4);
    const L_b = 1016;
    const L_s = 192;

    // Left: HBM Memory bank tower
    drawCard(ctx, 56, 224, 184, 668, C.surface, C.border, 16);
    for (let k = 0; k < 8; k++) {
      roundRect(ctx, 76, 248 + k * 79, 144, 52, 8);
      ctx.fillStyle = 'rgba(99, 73, 54, 0.16)';
      ctx.fill();
    }
    ctx.font = `700 28px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Memory', 148, 200);

    // Right: Tensor Core tower
    drawCard(ctx, 1546, 224, 318, 668, C.surface, C.border, 16);
    for (let gx = 0; gx < 7; gx++) {
      for (let gy = 0; gy < 16; gy++) {
        roundRect(ctx, 1568 + gx * 40, 244 + gy * 40, 30, 30, 5);
        ctx.fillStyle = 'rgba(99, 73, 54, 0.08)';
        ctx.fill();
      }
    }
    ctx.font = `700 28px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.fillText('Tensor Core', 1705, 200);

    // Dashed finish line
    ctx.save();
    ctx.setLineDash([10, 10]);
    ctx.strokeStyle = 'rgba(26, 26, 27, 0.42)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(xB + 12, 238);
    ctx.lineTo(xB + 12, 876);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    const lanes = [
      { y: 318, name: 'BF16', sub: '4\u00d7 bytes', col: C.barGray, end: 1.0, badge: '2nd  1.0\u00d7' },
      { y: 564, name: 'Others', sub: 'unpack first', col: C.negative, end: 1.72, badge: '3rd  0.58\u00d7' },
      { y: 804, name: 'Water 2D', sub: '\u2264 4 KB LUT', col: C.accent, end: 0.72, badge: '1st  1.4\u00d7' },
    ];

    for (let li = 0; li < lanes.length; li++) {
      const ln = lanes[li];
      const al = a * clamp(prog(lt, 0.2 + li * 0.16, 0.4));

      // Pipe
      roundRect(ctx, xA, ln.y - 38, xB + 22 - xA, 76, 16);
      ctx.fillStyle = 'rgba(255, 255, 255, 0.62)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(99, 73, 54, 0.5)';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Lane title
      ctx.font = `700 32px ${FONTS.sans}`;
      ctx.fillStyle = ln.col === C.barGray ? C.ink : ln.col;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillText(ln.name, xA + 6, ln.y - 54);
      const nw = ctx.measureText(ln.name).width;
      ctx.font = `500 24px ${FONTS.mono}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(ln.sub, xA + 22 + nw, ln.y - 54);

      if (li === 0) {
        // BF16: wide heavy train
        drawBlocks(ctx, lerp(xA, xB + L_b, clamp(p)), 4, 250, 240, ln.y, 58, C.barGray, 0.88 * al, xA, xB + 20);
      } else if (li === 1) {
        // Others: zip to gate, inflate 4x, U-turn to memory, crawl across
        const s1 = 0.26;
        const s2 = 0.46;
        const s3 = 0.82;
        const ry = ln.y + 84;
        if (p < s1) {
          drawBlocks(ctx, lerp(xA, xG, p / s1), 4, 48, 40, ln.y, 38, C.border, al, xA, xG);
        } else if (p < s2) {
          const k = easeInOutCubic((p - s1) / (s2 - s1));
          const pitch = lerp(48, 248, k);
          drawBlocks(ctx, xG, 4, pitch, pitch - 8, ln.y, lerp(38, 58, k), C.negative, al, xA, xG);
          ctx.font = `800 36px ${FONTS.mono}`;
          ctx.fillStyle = C.negative;
          ctx.textAlign = 'right';
          ctx.fillText('4\u00d7', xG - 14, ln.y - 52);
        } else if (p < s3) {
          const f = (p - s2) / (s3 - s2);
          const yy = lerp(ln.y, ry, easeInOutCubic(Math.min(1, f * 4)));
          drawBlocks(ctx, lerp(xG, xA, f), 4, 248, 240, yy, 58, C.negative, 0.9 * al, xA, xG + 8);
          ctx.save();
          ctx.setLineDash([8, 8]);
          ctx.strokeStyle = 'rgba(166, 50, 40, 0.45)';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.moveTo(xA, ry);
          ctx.lineTo(xG, ry);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.font = `700 24px ${FONTS.sans}`;
          ctx.fillStyle = C.negative;
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText('extra round trip', xG + 28, ry);
          ctx.restore();
        } else {
          drawBlocks(ctx, lerp(xA, xB + L_b, clamp((p - s3) / 0.92)), 4, 248, 240, ln.y, 58, C.negative, 0.9 * al, xA, xB + 20);
        }
        // Red gate bar
        roundRect(ctx, xG + 4, ln.y - 58, 16, 116, 6);
        ctx.fillStyle = C.negative;
        ctx.fill();
      } else {
        // Water 2D: tiny packets fly straight through into Tensor Core registers
        const trav = 0.56;
        if (p <= trav) {
          drawBlocks(ctx, lerp(xA, xB + L_s, p / trav), 4, 48, 40, ln.y, 38, C.accent, al, xA, xB + 20);
        } else {
          const f = clamp((p - trav) / 0.36);
          const bits = ['01', '10', '11', '00'];
          const vals = ['-1.5', '+0.5', '+2.5', '-0.5'];
          for (let k = 0; k < 4; k++) {
            const cx_ = 1603 + k * 68;
            const fk = clamp(f * 3.2 - k * 0.45);
            ctx.font = `700 20px ${FONTS.mono}`;
            ctx.textAlign = 'center';
            ctx.fillStyle = C.accent;
            ctx.globalAlpha = al * (1 - fk);
            ctx.fillText(bits[k], cx_, ln.y - 26);
            ctx.fillStyle = C.ink;
            ctx.globalAlpha = al * fk;
            ctx.fillText(vals[k], cx_, ln.y - 4 + fk * 22);
          }
          ctx.globalAlpha = al * clamp(f * 2);
          ctx.font = `800 24px ${FONTS.mono}`;
          ctx.fillStyle = C.accent;
          ctx.textAlign = 'center';
          ctx.fillText('FP16 MMA', 1705, ln.y + 62);
          ctx.globalAlpha = a;
        }
        // Arrival burst ring
        const ring = clamp((p - 0.56) / 0.25);
        if (ring > 0 && ring < 1) {
          ctx.beginPath();
          ctx.arc(xB + 12, ln.y, 26 + ring * 110, 0, Math.PI * 2);
          ctx.strokeStyle = C.accent;
          ctx.globalAlpha = (1 - ring) * 0.8;
          ctx.lineWidth = 6 * (1 - ring);
          ctx.stroke();
          ctx.globalAlpha = a;
        }
      }

      // Finish badge
      if (p >= ln.end) {
        ctx.font = `800 32px ${FONTS.mono}`;
        ctx.fillStyle = ln.col === C.barGray ? C.muted : ln.col;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(ln.badge, xB - 2, ln.y - 54);
      }
    }

    // Two clean headline bandwidth numbers at bottom
    const bp = prog(lt, 4.9, 0.55);
    ctx.save();
    ctx.globalAlpha = a * bp;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.font = `800 50px ${FONTS.mono}`;
    ctx.fillStyle = C.accent;
    ctx.fillText('700 GB/s', 640, 982);
    ctx.font = `600 24px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('4.0b Gate+Up (75% HBM)', 640, 1020);

    ctx.font = `800 50px ${FONTS.mono}`;
    ctx.fillStyle = C.positive;
    ctx.fillText('859 GB/s', 1280, 982);
    ctx.font = `600 24px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('lm_head (92% HBM)', 1280, 1020);
    ctx.restore();

    ctx.restore();
  }

  window.WATER_LAUNCH_HELPERS = {
    clamp, lerp, easeOutCubic, easeInOutCubic, easeOutBack, prog,
    roundRect, drawGrid, drawChrome, drawMath, mv, mo, mg, msub, msup, msubsup, mfrac,
    drawHeadline, drawPill, drawCard, sceneAlpha, drawWireSphere,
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
