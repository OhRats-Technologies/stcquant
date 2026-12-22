/* Acts 4 and 5: sparse, bold RTX 3090 results, 95B hero moment, and outro. */
(function () {
  'use strict';

  const D = window.WATER_LAUNCH_DATA;
  const H = window.WATER_LAUNCH_HELPERS;
  const S = window.WATER_LAUNCH_SCENES;
  const { C, FONTS, WIDTH, HEIGHT, KL_GAINS, SPEED_ROWS } = D;
  const {
    prog, easeOutCubic, easeOutBack, roundRect,
    drawMath, mv, mo,
    drawHeadline, drawPill, drawCard, sceneAlpha, drawWireSphere,
  } = H;

  // ==================== SCENE 10: 21% TO 43% LOWER KL (106-118s) ====================
  function renderKL(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: '21% to 43% ' }, { text: 'lower KL', color: C.accent }],
      158,
      lt,
      78
    );

    const cx = 160;
    const cy = 236;
    const cw = 1600;
    const ch = 640;
    drawCard(ctx, cx, cy, cw, ch);

    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = C.accent;
    ctx.fillRect(cx + 48, cy + 40, 24, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('3.0 bpw', cx + 82, cy + 48);

    ctx.fillStyle = C.positive;
    ctx.fillRect(cx + 250, cy + 40, 24, 16);
    ctx.fillStyle = C.ink;
    ctx.fillText('4.0 bpw', cx + 284, cy + 48);

    ctx.textAlign = 'right';
    ctx.fillStyle = C.muted;
    ctx.fillText('vs Uniform', cx + cw - 48, cy + 48);

    const px0 = cx + 110;
    const py0 = cy + 110;
    const pw = cw - 170;
    const ph = ch - 190;
    const yMax = 50;

    ctx.font = `500 20px ${FONTS.mono}`;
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

    const groupW = pw / KL_GAINS.length;
    const barW = 78;

    for (let i = 0; i < KL_GAINS.length; i++) {
      const row = KL_GAINS[i];
      const gx = px0 + i * groupW + groupW / 2;
      const p3 = prog(lt, 0.55 + i * 0.2, 0.72);
      const p4 = prog(lt, 0.75 + i * 0.2, 0.72);

      const h3 = (row.r3 / yMax) * ph * p3;
      const h4 = (row.r4 / yMax) * ph * p4;

      ctx.fillStyle = C.accent;
      ctx.fillRect(gx - barW - 8, py0 + ph - h3, barW, h3);
      ctx.font = `800 26px ${FONTS.mono}`;
      ctx.fillStyle = C.accentDeep;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      if (p3 > 0.4) ctx.fillText(`\u2212${Math.round(row.r3)}%`, gx - barW / 2 - 8, py0 + ph - h3 - 10);

      ctx.fillStyle = C.positive;
      ctx.fillRect(gx + 8, py0 + ph - h4, barW, h4);
      ctx.fillStyle = C.positive;
      if (p4 > 0.4) ctx.fillText(`\u2212${Math.round(row.r4)}%`, gx + barW / 2 + 8, py0 + ph - h4 - 10);

      ctx.font = `700 24px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.textBaseline = 'top';
      ctx.fillText(row.model, gx, py0 + ph + 22);
    }

    ctx.restore();
  }

  // ==================== SCENE 11: RTX 3090 DECODE SPEED (118-132s) ====================
  function renderSpeed(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    drawHeadline(
      ctx,
      [{ text: 'RTX 3090 ' }, { text: 'decode speed', color: C.accent }],
      154,
      lt,
      78
    );

    const cx = 120;
    const cy = 228;
    const cw = 1680;
    const ch = 706;
    drawCard(ctx, cx, cy, cw, ch);

    ctx.font = `700 20px ${FONTS.mono}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const leg = [
      { col: C.barGray, label: 'BF16' },
      { col: C.accent, label: 'Water' },
      { col: C.positive, label: '+ DFlash-2' },
    ];
    let lx = cx + 48;
    for (const item of leg) {
      ctx.fillStyle = item.col;
      ctx.fillRect(lx, cy + 36, 22, 16);
      ctx.fillStyle = C.ink;
      ctx.fillText(item.label, lx + 32, cy + 44);
      lx += ctx.measureText(item.label).width + 86;
    }
    ctx.textAlign = 'right';
    ctx.fillStyle = C.muted;
    ctx.fillText('tok/s', cx + cw - 48, cy + 44);

    const barX = cx + 310;
    const maxW = cw - 470;
    const maxTPS = 400;

    ctx.font = `500 18px ${FONTS.mono}`;
    for (let v = 0; v <= 400; v += 100) {
      const gx = barX + (v / maxTPS) * maxW;
      ctx.strokeStyle = v === 0 ? C.border : 'rgba(99,73,54,0.13)';
      ctx.lineWidth = v === 0 ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(gx, cy + 78);
      ctx.lineTo(gx, cy + ch - 48);
      ctx.stroke();
      ctx.fillStyle = C.faint;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(`${v}`, gx, cy + ch - 38);
    }

    const rowH = 80;
    for (let i = 0; i < SPEED_ROWS.length; i++) {
      const r = SPEED_ROWS[i];
      const ry = cy + 98 + i * rowH;
      const p = prog(lt, 0.45 + i * 0.22, 0.8);

      ctx.font = `700 24px ${FONTS.sans}`;
      ctx.fillStyle = C.ink;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(r.model, barX - 24, ry + 26);

      if (r.bf16 > 0) {
        const bw = (r.bf16 / maxTPS) * maxW * p;
        ctx.fillStyle = C.barGray;
        ctx.fillRect(barX, ry + 2, bw, 20);
        if (p > 0.35) {
          ctx.font = `600 17px ${FONTS.mono}`;
          ctx.fillStyle = C.muted;
          ctx.textAlign = 'left';
          ctx.fillText(`${r.bf16.toFixed(0)}`, barX + bw + 10, ry + 13);
        }
      } else {
        ctx.font = `700 16px ${FONTS.mono}`;
        ctx.fillStyle = C.negative;
        ctx.textAlign = 'left';
        ctx.fillText(r.oom, barX + 10, ry + 12);
      }

      const isMuse = r.model.startsWith('Muse');
      const mainVal = isMuse ? r.extra : r.water;
      const mainCol = isMuse ? C.positive : C.accent;
      const mw = (mainVal / maxTPS) * maxW * p;
      ctx.fillStyle = mainCol;
      ctx.fillRect(barX, ry + 26, mw, 28);

      if (p > 0.3) {
        ctx.font = `800 22px ${FONTS.mono}`;
        ctx.fillStyle = mainCol;
        ctx.textAlign = 'left';
        if (isMuse) {
          ctx.fillText('100.2  (', barX + mw + 12, ry + 41);
          const ox = barX + mw + 12 + ctx.measureText('100.2  (').width;
          drawMath(ctx, [mv('\u03c4', mainCol, true), mo(' = 3.17)', mainCol, true)], ox, ry + 47, 24, mainCol, 'left');
        } else {
          const valStr = r.model.startsWith('Nemo') ? '105.6' : `${mainVal.toFixed(0)}`;
          ctx.fillText(`${valStr}  (${r.note})`, barX + mw + 12, ry + 41);
        }
      }
    }

    ctx.restore();
  }

  // ==================== SCENE 12: 95B HERO MOMENT (132-140s) ====================
  function renderHero95B(ctx, lt, dur) {
    const a = sceneAlpha(lt, dur);
    ctx.save();
    ctx.globalAlpha = a;

    const grad = ctx.createRadialGradient(WIDTH / 2, 470, 40, WIDTH / 2, 470, 560);
    grad.addColorStop(0, 'rgba(201, 91, 43, 0.16)');
    grad.addColorStop(1, 'rgba(201, 91, 43, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    drawHeadline(
      ctx,
      [{ text: '95B on ' }, { text: 'one 24 GB GPU', color: C.accent }],
      172,
      lt,
      80
    );

    const cards = [
      { value: '95B', label: '512 experts', color: C.ink },
      { value: '19.3 GiB', label: 'GPU VRAM', color: C.water },
      { value: '105.6', label: 'tok/s', color: C.accent },
    ];
    for (let i = 0; i < 3; i++) {
      const x = 150 + i * 560;
      const y = 278;
      const cp = prog(lt, 0.35 + i * 0.25, 0.6);
      ctx.save();
      ctx.globalAlpha = a * cp;
      ctx.translate(0, (1 - cp) * 26);
      drawCard(ctx, x, y, 500, 274, C.surface, i === 2 ? C.accent : C.border);
      ctx.fillStyle = cards[i].color;
      ctx.fillRect(x, y, 500, 10);
      ctx.font = `800 84px ${FONTS.mono}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(cards[i].value, x + 250, y + 124);
      ctx.font = `700 28px ${FONTS.sans}`;
      ctx.fillStyle = C.muted;
      ctx.fillText(cards[i].label, x + 250, y + 210);
      ctx.restore();
    }

    const bx = 260;
    const by = 626;
    const bw = 1400;
    drawCard(ctx, bx, by, bw, 232, C.cardBg, C.borderSoft);

    const barStart = bx + 230;
    const barMaxW = bw - 290;
    const maxGB = 64;
    const fP = easeOutCubic((lt - 1.2) / 1.0);

    const wallX = barStart + (24 / maxGB) * barMaxW;
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 3;
    ctx.setLineDash([10, 6]);
    ctx.beginPath();
    ctx.moveTo(wallX, by + 28);
    ctx.lineTo(wallX, by + 190);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `700 18px ${FONTS.mono}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('24 GB limit', wallX, by + 208);

    ctx.font = `700 22px ${FONTS.mono}`;
    ctx.textAlign = 'right';
    ctx.fillStyle = C.negative;
    ctx.fillText('Source', barStart - 24, by + 74);
    ctx.fillStyle = 'rgba(166, 50, 40, 0.78)';
    ctx.fillRect(barStart, by + 50, (58.98 / maxGB) * barMaxW * fP, 48);
    if (fP > 0.5) {
      ctx.textAlign = 'left';
      ctx.fillStyle = '#ffffff';
      ctx.fillText('59.0 GiB', barStart + 22, by + 74);
    }

    ctx.textAlign = 'right';
    ctx.fillStyle = C.accent;
    ctx.fillText('Water', barStart - 24, by + 150);
    ctx.fillStyle = C.accent;
    ctx.fillRect(barStart, by + 126, (19.3 / maxGB) * barMaxW * fP, 48);
    if (fP > 0.5) {
      ctx.textAlign = 'left';
      ctx.fillStyle = '#ffffff';
      ctx.fillText('19.3 GiB', barStart + 22, by + 150);
      ctx.fillStyle = C.accentDeep;
      ctx.fillText('105.6 tok/s', wallX + 24, by + 150);
    }

    ctx.font = `400 18px ${FONTS.mono}`;
    ctx.fillStyle = C.faint;
    ctx.textAlign = 'center';
    ctx.fillText('25.4 GiB total pack (embeddings on CPU)', WIDTH / 2, 922);

    ctx.restore();
  }

  // ==================== SCENE 13: OUTRO (140-150s) ====================
  function renderOutro(ctx, lt, dur, logoImg) {
    const a = easeOutCubic(Math.min(1, lt / 0.45));
    ctx.save();
    ctx.globalAlpha = a;

    const sx = 540;
    const sy = 500;
    const sp = easeOutBack((lt - 0.1) / 0.85);
    ctx.save();
    ctx.translate(sx, sy);
    ctx.scale(0.85 + 0.15 * sp, 0.85 + 0.15 * sp);
    drawWireSphere(ctx, 0, 0, 215, lt * 0.28, { dotCount: 84, darkFrontDots: true });
    ctx.restore();

    const rx = 860;
    const p1 = prog(lt, 0.35, 0.55);
    ctx.save();
    ctx.globalAlpha = a * p1;
    ctx.translate(0, (1 - p1) * 18);
    ctx.font = `800 144px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Water', rx, 418);
    ctx.beginPath();
    ctx.arc(rx + 448, 404, 15, 0, Math.PI * 2);
    ctx.fillStyle = C.accent;
    ctx.fill();
    ctx.restore();

    const links = [
      { key: 'CODE', url: 'github.com/OhRats-Technologies/water' },
      { key: 'MODELS', url: 'huggingface.co/OhRats' },
      { key: 'LIVE', url: 'water.ohrats.party' },
    ];
    for (let i = 0; i < links.length; i++) {
      const lp = prog(lt, 0.85 + i * 0.2, 0.5);
      const ly = 516 + i * 72;
      ctx.save();
      ctx.globalAlpha = a * lp;
      ctx.translate((1 - lp) * -14, 0);
      roundRect(ctx, rx, ly - 24, 128, 46, 4);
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

      ctx.font = `700 30px ${FONTS.mono}`;
      ctx.fillStyle = i === 2 ? C.accent : C.ink;
      ctx.textAlign = 'left';
      ctx.fillText(links[i].url, rx + 150, ly);
      ctx.restore();
    }

    const pFoot = prog(lt, 1.7, 0.6);
    ctx.save();
    ctx.globalAlpha = a * pFoot;
    if (logoImg && logoImg.complete && logoImg.naturalWidth > 0) {
      ctx.drawImage(logoImg, rx, 770, 42, 42);
    }
    ctx.font = `700 26px ${FONTS.sans}`;
    ctx.fillStyle = C.ink;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('OhRats Technologies', rx + 56, 791);
    ctx.font = `500 20px ${FONTS.mono}`;
    ctx.fillStyle = C.muted;
    ctx.fillText('Apache-2.0', rx + 340, 791);
    ctx.restore();

    ctx.restore();
  }

  S['act4-kl'] = renderKL;
  S['act4-speed'] = renderSpeed;
  S['act4-hero95b'] = renderHero95B;
  S['act5-outro'] = renderOutro;
})();
