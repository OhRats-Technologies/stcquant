/* Verified data, palette, and 150-second timeline for the Water launch animation. */
(function () {
  'use strict';

  const C = {
    bg: '#efede5',
    surface: '#ffffff',
    gridMinor: '#e3dfd5',
    gridMajor: '#d5d0c4',
    ink: '#1a1a1b',
    muted: '#595550',
    faint: '#8f897f',
    border: '#634936',
    borderSoft: 'rgba(99, 73, 54, 0.28)',
    accent: '#c95b2b',
    accentSoft: 'rgba(201, 91, 43, 0.14)',
    accentDeep: '#9e4019',
    water: '#255c78',
    waterSoft: 'rgba(37, 92, 120, 0.14)',
    waterLight: '#4b8fb0',
    positive: '#2d7a53',
    positiveSoft: 'rgba(45, 122, 83, 0.14)',
    negative: '#a63228',
    negativeSoft: 'rgba(166, 50, 40, 0.12)',
    barGray: '#827c73',
    barLight: '#c8c2b7',
    cardBg: 'rgba(255, 255, 255, 0.86)',
  };

  const FONTS = {
    sans: '"Inter", -apple-system, BlinkMacSystemFont, "Helvetica Neue", system-ui, sans-serif',
    mono: '"Space Mono", "JetBrains Mono", ui-monospace, Menlo, monospace',
    math: '"STIX Two Text", "Noto Serif", "DejaVu Serif", "Liberation Serif", Georgia, serif',
  };

  // Exact 150.0s timeline (4500 frames @ 30fps)
  const CHAPTERS = [
    { id: 'act1-title', act: 1, title: 'Water', label: 'Intro', start: 0, end: 8 },
    { id: 'act1-sphere', act: 1, title: 'Cube Grids', label: 'Sphere', start: 8, end: 20 },
    { id: 'act1-spread', act: 1, title: '962x Spread', label: 'Spread', start: 20, end: 32 },
    { id: 'act2-everett', act: 2, title: 'One Multiplier', label: 'Everett', start: 32, end: 46 },
    { id: 'act2-proofs', act: 2, title: '147 Theorems', label: 'Proofs', start: 46, end: 58 },
    { id: 'act2-gap', act: 2, title: 'MoE Rate Gap', label: 'MoE Gap', start: 58, end: 70 },
    { id: 'act3-rans', act: 3, title: 'rANS Stall', label: 'rANS', start: 70, end: 82 },
    { id: 'act3-hadamard', act: 3, title: 'Hadamard', label: 'Hadamard', start: 82, end: 94 },
    { id: 'act3-trellis', act: 3, title: '2D Trellis', label: 'Trellis', start: 94, end: 106 },
    { id: 'act4-kl', act: 4, title: 'Lower KL', label: 'KL Gains', start: 106, end: 118 },
    { id: 'act4-speed', act: 4, title: 'RTX 3090', label: 'Speed', start: 118, end: 132 },
    { id: 'act4-hero95b', act: 4, title: '95B on 24 GB', label: '95B', start: 132, end: 140 },
    { id: 'act5-outro', act: 5, title: 'Water', label: 'Links', start: 140, end: 150 },
  ];

  // Real Qwen4-35B 40-layer Fisher sensitivity profile (trunk vs routed, w_per_weight)
  const QWEN4_SENSITIVITY = [
    [0, 0.0005915, 0.0000667], [1, 0.0004417, 0.0000600], [2, 0.0004077, 0.0000549],
    [3, 0.0003837, 0.0000517], [4, 0.0003003, 0.0000496], [5, 0.0003198, 0.0000457],
    [6, 0.0002408, 0.0000446], [7, 0.0002382, 0.0000396], [8, 0.0002066, 0.0000375],
    [9, 0.0002050, 0.0000360], [10, 0.0002128, 0.0000384], [11, 0.0002097, 0.0000314],
    [12, 0.0002007, 0.0000281], [13, 0.0001815, 0.0000269], [14, 0.0001991, 0.0000222],
    [15, 0.0001985, 0.0000242], [16, 0.0001575, 0.0000197], [17, 0.0001394, 0.0000169],
    [18, 0.0001456, 0.0000149], [19, 0.0001811, 0.0000162], [20, 0.0001027, 0.0000139],
    [21, 0.0000845, 0.0000116], [22, 0.0000994, 0.0000094], [23, 0.0000898, 0.0000078],
    [24, 0.0000752, 0.0000082], [25, 0.0000560, 0.0000071], [26, 0.0000497, 0.0000051],
    [27, 0.0000433, 0.0000056], [28, 0.0000431, 0.0000049], [29, 0.0000352, 0.0000042],
    [30, 0.0000316, 0.0000036], [31, 0.0000292, 0.0000038], [32, 0.0000270, 0.0000033],
    [33, 0.0000263, 0.0000031], [34, 0.0000216, 0.0000022], [35, 0.0000187, 0.0000019],
    [36, 0.0000276, 0.0000016], [37, 0.0000221, 0.0000011], [38, 0.0000159, 0.0000010],
    [39, 0.0000410, 0.0000006],
  ];

  // Compact operating ladder for display (paper Table 1)
  const LADDER = [
    { rate: '1.0', codec: '2D trellis', sk: '4 × 4', lut: '64 B' },
    { rate: '2.0', codec: '2D trellis', sk: '16 × 16', lut: '1 KB' },
    { rate: '3.0', codec: '2D trellis', sk: '16 × 64', lut: '4 KB' },
    { rate: '4.0', codec: '2D trellis', sk: '4 × 256', lut: '4 KB' },
    { rate: '5-8', codec: 'Scalar RHT', sk: 'direct', lut: '0 B' },
    { rate: '16', codec: 'BF16', sk: 'exact', lut: '0 B' },
  ];

  // Verified held-out KL reductions vs matched Uniform
  const KL_GAINS = [
    { model: 'd1-Omni', r3: 20.5, r4: 43.1 },
    { model: 'LFM3-Omni', r3: 38.7, r4: 30.6 },
    { model: 'MiniCPM5', r3: 38.4, r4: 24.8 },
    { model: 'Qwen3-4B', r3: 25.2, r4: 23.7 },
    { model: 'Qwen3.5-9B', r3: 32.3, r4: 24.2 },
  ];

  // Verified single-GPU RTX 3090 (24 GB) decode throughput
  const SPEED_ROWS = [
    { model: 'd1-Omni-2B', bf16: 205.7, water: 334.2, waterLabel: '4.0b', extra: 375.1, note: '1.6×' },
    { model: 'LFM3-Omni-2B', bf16: 206.4, water: 332.8, waterLabel: '4.0b', extra: 376.7, note: '1.6×' },
    { model: 'MiniCPM5-2B', bf16: 119.1, water: 118.4, waterLabel: '4.0b', extra: 127.0, note: '4.0b' },
    { model: 'Qwen3-4B', bf16: 72.2, water: 117.2, waterLabel: '4.0b', extra: 121.5, note: '1.6×' },
    { model: 'Qwen3.5-9B', bf16: 40.7, water: 100.1, waterLabel: '4.0b', extra: 112.8, note: '2.5×' },
    { model: 'Muse-30B', bf16: 0, water: 47.6, waterLabel: '3.9b', extra: 100.2, oom: 'OOM', note: 'τ = 3.17' },
    { model: 'NemoChonk-95B', bf16: 0, water: 105.6, waterLabel: 'm1.5d4.0', extra: 0, oom: 'OOM', note: '19.3 GiB' },
  ];

  // Hadamard 8x8 outlier matrix (inspired by STCQuant visual, exact norm preservation)
  const RAW_ROW = [-0.6, -0.1, -0.0, 7.6, 0.3, -0.4, -0.1, 0.1];
  const ROT_ROW = (() => {
    // Normalized 8-point Walsh-Hadamard transform (H * x / sqrt(8))
    let a = RAW_ROW.slice();
    for (let step = 1; step < 8; step *= 2) {
      const next = new Array(8);
      for (let i = 0; i < 8; i += step * 2) {
        for (let j = 0; j < step; j++) {
          const u = a[i + j];
          const v = a[i + j + step];
          next[i + j] = u + v;
          next[i + j + step] = u - v;
        }
      }
      a = next;
    }
    const s = 1 / Math.sqrt(8);
    return a.map((x) => Math.round(x * s * 10) / 10);
  })();

  window.WATER_LAUNCH_DATA = {
    WIDTH: 1920,
    HEIGHT: 1080,
    FPS: 30,
    DURATION: 150,
    TOTAL_FRAMES: 4500,
    C,
    FONTS,
    CHAPTERS,
    QWEN4_SENSITIVITY,
    LADDER,
    KL_GAINS,
    SPEED_ROWS,
    RAW_ROW,
    ROT_ROW,
  };
})();
