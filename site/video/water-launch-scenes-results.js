/* Acts 4 and 5 (verified RTX 3090 benchmarks, 95B hero moment, and outro). */
(function () {
  'use strict';

  const D = window.WATER_LAUNCH_DATA;
  const H = window.WATER_LAUNCH_HELPERS;
  const S = window.WATER_LAUNCH_SCENES;
  const { C, FONTS, WIDTH, HEIGHT, KL_GAINS, SPEED_ROWS } = D;
  const {
    prog, easeOutCubic, easeOutBack, roundRect,
    drawHeadline, drawSubtitle, drawFooterNote, drawPill, drawCard, sceneAlpha, drawWireSphere,
  } = H;

  // ==================== SCENE 10: 21% TO 43% LOWER KL (106-118s) ====================
  function renderKL(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Same bytes. ' },
        { text: '21% to 43% lower KL.', color: C.accent },
      ],
      154,
      lt,
      68
    );
    drawSubtitle(
      ctx,
      'One-multiplier Fisher allocation vs matched Uniform coding (4,088 held-out WikiText-2 tokens).',
      210,
      lt,
      0.25,
      C.muted,
      26
    );

    const cx = 160;
    const cy = 278;
    const cw = 1600;
    const ch = 610;
    drawCard(ctx, cx, cy, cw, ch);

    // Legend
    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = C.accent;
    ctx.fillRect(cx + 46, cy + 36, 24, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('3.0 bpw (Water vs Uniform)', cx + 80, cy + 44);

    ctx.fillStyle = C.positive;
    ctx.fillRect(cx + 470, cy + 36, 24, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('4.0 bpw (Water vs Uniform)', cx + 504, cy + 44);

    ctx.textAlign = 'right';
    ctx.fillStyle = C.muted;
    ctx.fillText('higher = bigger KL reduction', cx + cw - 46, cy + 44);

    // Plot
    const px0 = cx + 110;
    const py0 = cy + 100;
    const pw = cw - 170;
    const ph = ch - 190;
    const yMax = 50;

    ctx.font = `500 18px ${FONTS.mono}`;
    for (let v = 0; v <= 50; v += 10) {
      const y = py0 + ph - (v / yMax) * ph;
      ctx.strokeStyle = v === 0 ? C.border : 'rgba(99,73,54,0.14)';
      ctx.lineWidth = v === 0 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(px0, y);
      ctx.lineTo(px0 + pw, y);
      ctx.stroke();
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${v}%`, px0 - 18, y);
    }

    const n = KL_GAINS.length;
    const groupW = pw / n;
    const barW = 74;

    for (let i = 0; i < n; i++) {
      const row = KL_GAINS[i];
      const gx = px0 + i * groupW + groupW / 2;
      const p3 = prog(lt, 0.7 + i * 0.22, 0.75);
      const p4 = prog(lt, 0.92 + i * 0.22, 0.75);

      const h3 = (row.r3 / yMax) * ph * p3;
      const h4 = (row.r4 / yMax) * ph * p4;

      // 3.0b bar
      ctx.fillStyle = C.accent;
      ctx.fillRect(gx - barW - 8, py0 + ph - h3, barW, h3);
      ctx.font = `800 24px ${FONTS.mono}`;
      ctx.fillStyle = C.accentDeep;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      if (p3 > 0.4) ctx.fillText(`-${Math.round(row.r3)}%`, gx - barW / 2 - 8, py0 + ph - h3 - 10);

      // 4.0b bar
      ctx.fillStyle = C.positive;
      ctx.fillRect(gx + 8, py0 + ph - h4, barW, h4);
      ctx.fillStyle = C.positive;
      if (p4 > 0.4) ctx.fillText(`-${Math.round(row.r4)}%`, gx + barW / 2 + 8, py0 + ph - h4 - 10);

      // Model label
      ctx.font = `700 22px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.textBaseline = 'top';
      ctx.fillText(row.model, gx, py0 + ph + 20);
      ctx.font = `400 14px ${FONTS.mono}`;
      ctx.fillStyle = C.faint;
      ctx.fillText(`4.0b: ${row.kl4u} -> ${row.kl4w}`, gx, py0 + ph + 52);
    }

    drawFooterNote(ctx, 'Also Muse-Glimmer-1.5-30B 3.0b: KL 0.0978 -> 0.0928 (-5.2%, Top-1 +1.47 pts). Same GiB in every pair.', lt, 1.4);
    ctx.restore();
  }

  // ==================== SCENE 11: RTX 3090 THROUGHPUT (118-132s) ====================
  function renderSpeed(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [
        { text: 'Single-GPU ' },
        { text: 'RTX 3090 (24 GB)', color: C.accent },
        { text: ' decode speed' },
      ],
      148,
      lt,
      66
    );
    drawSubtitle(
      ctx,
      'Fused CUDA-graphed 2D Trellis kernels (tokens/s, higher is better). Verified benchmarks/results/*.json.',
      202,
      lt,
      0.22,
      C.muted,
      25
    );

    const cx = 110;
    const cy = 248;
    const cw = 1700;
    const ch = 684;
    drawCard(ctx, cx, cy, cw, ch);

    // Legend
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const leg = [
      { col: C.barGray, label: 'BF16 baseline' },
      { col: C.accent, label: 'Water (4.0b / m1.5d4.0)' },
      { col: C.positive, label: 'Water + DFlash-2 (tree-16)' },
    ];
    let lx = cx + 44;
    for (const item of leg) {
      ctx.fillStyle = item.col;
      ctx.fillRect(lx, cy + 32, 22, 16);
      ctx.fillStyle = C.ink;
      ctx.fillText(item.label, lx + 32, cy + 40);
      lx += ctx.measureText(item.label).width + 82;
    }

    const barX = cx + 325;
    const maxW = cw - 490;
    const maxTPS = 410;

    // Vertical gridlines
    ctx.font = `500 16px ${FONTS.mono}`;
    for (let v = 0; v <= 400; v += 100) {
      const gx = barX + (v / maxTPS) * maxW;
      ctx.strokeStyle = v === 0 ? C.border : 'rgba(99,73,54,0.13)';
      ctx.lineWidth = v === 0 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(gx, cy + 72);
      ctx.lineTo(gx, cy + ch - 46);
      ctx.stroke();
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${v}`, gx, cy + ch - 36);
    }

    const rowH = 78;
    for (let i = 0; i < SPEED_ROWS.length; i++) {
      const r = SPEED_ROWS[i];
      const ry = cy + 92 + i * rowH;
      const p = prog(lt, 0.55 + i * 0.25, 0.85);

      ctx.font = `700 22px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(r.model, barX - 24, ry + 26);

      // BF16 bar (or OOM tag)
      if (r.bf16 > 0) {
        const bw = (r.bf16 / maxTPS) * maxW * p;
        ctx.fillStyle = C.barGray;
        ctx.fillRect(barX, ry + 2, bw, 20);
        if (p > 0.35) {
          ctx.font = `600 16px ${FONTS.mono}`;
          ctx.fillStyle = C.muted;
          ctx.textAlign = 'left';
          ctx.fillText(`${r.bf16.toFixed(0)} tok/s`, barX + bw + 10, ry + 13);
        }
      } else {
        ctx.font = `700 15px ${FONTS.mono}`;
        ctx.fillStyle = C.negative;
        ctx.textAlign = 'left';
        ctx.fillText(`BF16: ${r.oom}`, barX + 10, ry + 12);
      }

      // Water main bar (for Muse show DFlash-2 green bar right underneath!)
      const isMuse = r.model.startsWith('Muse');
      const mainVal = isMuse ? r.extra : r.water;
      const mainCol = isMuse ? C.positive : C.accent;
      const mw = (mainVal / maxTPS) * maxW * p;
      ctx.fillStyle = mainCol;
      ctx.fillRect(barX, ry + 26, mw, 28);

      if (p > 0.3) {
        ctx.font = `800 20px ${FONTS.mono}`;
        ctx.fillStyle = mainCol;
        ctx.textAlign = 'left';
        const suffix = isMuse
          ? `${mainVal.toFixed(1)} tok/s (DFlash-2, ${r.note})`
          : r.model.startsWith('Nemo')
          ? `${mainVal.toFixed(1)} tok/s (m1.5d4.0, ${r.note})`
          : `${mainVal.toFixed(0)} tok/s (${r.waterLabel}, ${r.note})`;
        ctx.fillText(suffix, barX + mw + 12, ry + 41);
      }
    }

    drawFooterNote(ctx, 'Token speeds are end-to-end single-GPU CUDA-graphed measurements. Peak 2.0b Qwen3.5-9B: 112.8 tok/s (2.77x BF16).', lt, 1.4);
    ctx.restore();
  }

  // ==================== SCENE 12: 95B HERO MOMENT (132-140s) ====================
  function renderHero95B(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    // Subtle celebratory radial burst behind hero number
    const pHero = easeOutBack((lt - 0.5) / 0.75);
    ctx.save();
    const grad = ctx.createRadialGradient(WIDTH / 2, 470, 40, WIDTH / 2, 470, 560);
    grad.addColorStop(0, 'rgba(201, 91, 43, 0.16)');
    grad.addColorStop(1, 'rgba(201, 91, 43, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    ctx.restore();

    drawHeadline(
      ctx,
      [
        { text: 'NemoChonk-Nano-95B on ' },
        { text: 'one consumer GPU', color: C.accent },
      ],
      168,
      lt,
      68
    );

    // Three monumental metric tiles
    const cards = [
      { value: '95B', label: '512-expert MoE parameters', sub: '58.98 GiB MXFP4 source (OOM)', color: C.ink },
      { value: '19.3 GiB', label: 'GPU-resident VRAM', sub: 'm1.5d4.0, CPU embeddings', color: C.water },
      { value: '105.6', label: 'tokens / second', sub: 'Single RTX 3090 (24 GB)', color: C.accent },
    ];
    for (let i = 0; i < 3; i++) {
      const x = 150 + i * 560;
      const y = 266;
      const cp = prog(lt, 0.4 + i * 0.28, 0.65);
      ctx.save();
      ctx.globalAlpha = a * cp;
      ctx.translate(0, (1 - cp) * 28);
      drawCard(ctx, x, y, 500, 300, C.surface, i === 2 ? C.accent : C.border);
      ctx.fillStyle = cards[i].color;
      ctx.fillRect(x, y, 500, 10);
      ctx.font = `800 78px ${FONTS.mono}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(cards[i].value, x + 250, y + 124);
      ctx.font = `700 26px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.fillText(cards[i].label, x + 250, y + 206);
      ctx.font = `500 20px ${FONTS.mono}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(cards[i].sub, x + 250, y + 248);
      ctx.restore();
    }

    // VRAM Fit Bar comparing 58.98 GiB vs 24 GiB limit vs 19.3 GiB Water
    const bx = 260;
    const by = 640;
    const bw = 1400;
    drawCard(ctx, bx, by, bw, 224, C.cardBg, C.borderSoft);

    const barStart = bx + 260;
    const barMaxW = bw - 320;
    const maxGB = 64;
    const fP = easeOutCubic((lt - 1.5) / 1.1);

    // 24 GB RTX 3090 wall
    const wallX = barStart + (24 / maxGB) * barMaxW;
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 3;
    ctx.setLineDash([10, 6]);
    ctx.beginPath();
    ctx.moveTo(wallX, by + 26);
    ctx.lineTo(wallX, by + 194);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `700 17px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.fillText('24 GB RTX 3090 LIMIT', wallX, by + 210);

    // Source bar
    ctx.textBaseline = 'middle';
    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = C.negative;
    ctx.fillText('MXFP4 source', barStart - 22, by + 71);
    ctx.fillStyle = 'rgba(166, 50, 40, 0.78)';
    ctx.fillRect(barStart, by + 50, (58.98 / maxGB) * barMaxW * fP, 42);
    ctx.textAlign = 'left';
    ctx.fillStyle = '#ffffff';
    if (fP > 0.5) ctx.fillText('58.98 GiB (2.46x over)', barStart + 20, by + 71);

    // Water bar
    ctx.textAlign = 'right';
    ctx.fillStyle = C.accent;
    ctx.fillText('Water m1.5d4.0', barStart - 22, by + 143);
    ctx.fillStyle = C.accent;
    const wBarW = (19.3 / maxGB) * barMaxW * fP;
    ctx.fillRect(barStart, by + 122, wBarW, 42);
    if (fP > 0.5) {
      ctx.textAlign = 'left';
      ctx.fillStyle = '#ffffff';
      ctx.fillText('19.3 GiB GPU', barStart + 20, by + 143);
      ctx.fillStyle = C.accentDeep;
      ctx.fillText('105.6 tok/s  (fits inside 24 GB VRAM)', wallX + 22, by + 143);
    }

    drawFooterNote(
      ctx,
      'Pack report: 25.36 GiB total (1.63 GiB dense + 16.01 GiB MoE + 7.72 GiB passthrough; vision/MTP excluded, embeddings on CPU).',
      lt,
      1.2
    );
    ctx.restore();
  }

  // ==================== SCENE 13: OUTRO (140-150s) ====================
  function renderOutro(ctx, lt, dur, logoImg) {
    const a = easeOutCubic(Math.min(1, lt / 0.5));
    ctx.save();
    ctx.globalAlpha = a;

    // Animated lattice sphere emblem on the left (callback to STCQuant closing frame!)
    const sx = 540;
    const sy = 500;
    const sp = easeOutBack((lt - 0.15) / 0.9);
    ctx.save();
    ctx.translate(sx, sy);
    ctx.scale(0.85 + 0.15 * sp, 0.85 + 0.15 * sp);
    drawWireSphere(ctx, 0, 0, 215, lt * 0.28, { dotCount: 84, darkFrontDots: true });
    ctx.restore();

    // Right column: Wordmark + Tagline + Links
    const rx = 860;
    const p1 = prog(lt, 0.4, 0.6);
    ctx.save();
    ctx.globalAlpha = a * p1;
    ctx.translate(0, (1 - p1) * 20);
    ctx.font = `800 132px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Water', rx, 404);
    ctx.beginPath();
    ctx.arc(rx + 412, 390, 14, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.restore();

    const p2 = prog(lt, 0.75, 0.6);
    ctx.save();
    ctx.globalAlpha = a * p2;
    ctx.font = `500 36px ${FONTS.sans}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('Take the shape of the memory that holds it.', rx, 470);
    ctx.restore();

    // Three clean action link rows
    const links = [
      { key: 'CODE', url: 'github.com/OhRats-Technologies/water' },
      { key: 'WEIGHTS', url: 'huggingface.co/OhRats' },
      { key: 'DEMO', url: 'water.ohrats.party' },
    ];
    for (let i = 0; i < links.length; i++) {
      const lp = prog(lt, 1.15 + i * 0.22, 0.55);
      const ly = 548 + i * 68;
      ctx.save();
      ctx.globalAlpha = a * lp;
      ctx.translate((1 - lp) * -16, 0);
      roundRect(ctx, rx, ly - 24, 128, 44, 4);
      ctx.fillStyle = i === 2 ? C.accent : C.surface;
      ctx.fill();
      ctx.strokeStyle = i === 2 ? C.accent : C.border;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.font = `700 17px ${FONTS.mono}`;
      ctx.fillStyle = i === 2 ? '#ffffff' : C.ink;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(links[i].key, rx + 64, ly - 1);

      ctx.font = `700 29px ${FONTS.mono}`;
      ctx.fillStyle = i === 2 ? C.accent : C.ink;
      ctx.textAlign = 'left';
      ctx.fillText(links[i].url, rx + 150, ly);
      ctx.restore();
    }

    // Bottom OhRats Technologies + Apache-2.0 sign-off
    const pFoot = prog(lt, 2.0, 0.65);
    ctx.save();
    ctx.globalAlpha = a * pFoot;
    if (logoImg && logoImg.complete && logoImg.naturalWidth > 0) {
      ctx.drawImage(logoImg, rx, 784, 42, 42);
    }
    ctx.font = `700 26px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('OhRats Technologies', rx + 56, 805);

    ctx.font = `500 20px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('Apache-2.0', rx + 340, 805);
    ctx.restore();

    ctx.restore();
  }

  S['act4-kl'] = renderKL;
  S['act4-speed'] = renderSpeed;
  S['act4-hero95b'] = renderHero95B;
  S['act5-outro'] = renderOutro;
})();
