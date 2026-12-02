(() => {
  'use strict';
  const root = document.getElementById('motion-showcase');
  if (!root || !window.researchData) return;

  const SERIF = '"Source Serif", Georgia, serif';

  const CHAPTERS = [
    { idx: '01', name: 'Identity', duration: 5.2 },
    { idx: '02', name: 'Architecture', duration: 5.4 },
    { idx: '03', name: '25-Model Frontier', duration: 5.8 },
    { idx: '04', name: 'RTX 5090 Speed', duration: 5.6 }
  ];
  const EDGES = [0];
  CHAPTERS.forEach(c => EDGES.push(EDGES[EDGES.length - 1] + c.duration));
  const TOTAL = EDGES[EDGES.length - 1];

  // Verified numbers from HybridRSC paper (Tables 1, 2, 3, 5)
  const VARIANTS = [
    { scale: 'T', d: 20, params: '1.54M', flops: '0.274G', acc: 91.72, f1: 89.21 },
    { scale: 'S', d: 24, params: '2.21M', flops: '0.380G', acc: 92.18, f1: 89.80 },
    { scale: 'M', d: 32, params: '3.91M', flops: '0.644G', acc: 92.64, f1: 90.42 },
    { scale: 'L', d: 48, params: '8.75M', flops: '1.386G', acc: 92.94, f1: 90.82 }
  ];

  const EFFICIENCY = [
    { title: 'Eager GPU B1', pair: 'HybridRSC-M vs. RSPNet-L', ours: 2.43, ref: 7.16, unit: 'ms', delta: '−66.1%' },
    { title: 'Unified E2E B1', pair: 'HybridRSC-M vs. RSPNet-L', ours: 5.33, ref: 10.90, unit: 'ms', delta: '−51.1%' },
    { title: 'Compiled GPU B1', pair: 'HybridRSC-M vs. RSPNet-L', ours: 0.96, ref: 1.97, unit: 'ms', delta: '−51.1%' },
    { title: 'Compiled GPU B1', pair: 'HybridRSC-L vs. EfficientNetV2-B2', ours: 1.49, ref: 7.86, unit: 'ms', delta: '−81.1%' },
    { title: 'Peak B32 Memory', pair: 'HybridRSC-L vs. EfficientNetV2-B2', ours: 330.3, ref: 843.5, unit: 'MiB', delta: '−60.8%' }
  ];

  const PULSE_MODELS = [
    { name: 'HybridRSC-M', ms: 0.96, ours: true },
    { name: 'HybridRSC-L', ms: 1.49, ours: true },
    { name: 'EfficientNet-B0', ms: 1.70, ours: false },
    { name: 'RSPNet-L', ms: 1.97, ours: false }
  ];

  const fmtVal = (v, u) => v.toFixed(u === 'MiB' ? 1 : 2);
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const easeOutCubic = t => 1 - Math.pow(1 - clamp(t), 3);
  const easeOutQuart = t => 1 - Math.pow(1 - clamp(t), 4);
  const easeInOut = t => {
    const x = clamp(t);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  };

  // Optional restrained Web Audio tactile synthesizer (muted by default)
  let audioCtx = null;
  let soundOn = false;
  function playChime(freq = 330, dur = 0.24, vol = 0.032) {
    if (!soundOn) return;
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === 'suspended') audioCtx.resume();
      const now = audioCtx.currentTime;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.015, now + dur);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(vol, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now);
      osc.stop(now + dur + 0.02);
    } catch (_) {}
  }

  root.innerHTML = `
    <div class="ms-stage" tabindex="0" aria-label="HybridRSC interactive research motion reel">
      <canvas class="ms-canvas" aria-hidden="true"></canvas>
      <div class="ms-vignette" aria-hidden="true"></div>

      <div class="ms-scenes">
        <!-- ACT 0: Identity & Surface Horizon -->
        <div class="ms-scene ms-act0 is-active" data-scene="0" aria-hidden="false">
          <div class="ms-act0-mask">
            <h2 class="ms-title ms-brand-title">Hybrid<em>RSC</em><span class="ms-dot">.</span></h2>
          </div>
          <p class="ms-brand-sub">Compact gated CNN–attention networks for fine-grained road surface classification across four width-scaled models.</p>
          <div class="ms-brand-pills">
            <span class="ms-pill"><strong>1.54–8.75M</strong> params</span>
            <span class="ms-pill"><strong>3-View</strong> Top · Center · Bottom</span>
            <span class="ms-pill"><strong>92.94%</strong> Peak test acc</span>
            <span class="ms-pill"><strong>0.96 ms</strong> Compiled B1</span>
          </div>
        </div>

        <!-- ACT 1: Architecture & Width Scaling -->
        <div class="ms-scene ms-act1" data-scene="1" aria-hidden="true" inert>
          <div class="ms-act1-head">
            <h2 class="ms-title">Local texture first. Global context next.</h2>
          </div>
          <div class="ms-arch-spacer" id="ms-arch-slot" aria-hidden="true"></div>
          <div class="ms-scale-strip">
            ${VARIANTS.map((v, i) => `
              <div class="ms-scale-card" data-scale-idx="${i}">
                <div class="ms-scale-row">
                  <span class="ms-scale-name">HybridRSC-${v.scale}</span>
                  <span class="ms-scale-params">${v.params}</span>
                </div>
                <div class="ms-scale-bar"><i style="width:${(v.d / 48) * 100}%"></i></div>
                <div class="ms-scale-meta">
                  <span><em>d</em> = ${v.d}</span>
                  <span>${v.flops} / crop</span>
                </div>
              </div>
            `).join('')}
          </div>
        </div>

        <!-- ACT 2: 25-Model Compact Accuracy Frontier -->
        <div class="ms-scene ms-act2" data-scene="2" aria-hidden="true" inert>
          <div class="ms-act2-left">
            <h2 class="ms-title">The compact accuracy frontier.</h2>
            <div class="ms-chart-slot" id="ms-chart-slot" aria-hidden="true"></div>
          </div>
          <div class="ms-act2-right">
            <div class="ms-hero-stat">
              <div class="ms-hero-num"><span id="ms-acc-roll">92.94</span><span class="ms-pct">%</span></div>
              <div class="ms-hero-cap" id="ms-acc-cap">HybridRSC-L · Highest across 25 models</div>
            </div>
            <div class="ms-frontier-cards">
              ${VARIANTS.map((v, i) => `
                <div class="ms-fcard" data-fcard="${i}">
                  <strong>HybridRSC-${v.scale}</strong>
                  <span>${v.params} · ${v.acc.toFixed(2)}% · ${v.f1.toFixed(2)} F1</span>
                </div>
              `).join('')}
            </div>
          </div>
        </div>

        <!-- ACT 3: Real-World Speed & Memory -->
        <div class="ms-scene ms-act3" data-scene="3" aria-hidden="true" inert>
          <div class="ms-act3-left">
            <h2 class="ms-title">Built for real-world latency and memory.</h2>
            <div class="ms-bars-wrap">
              ${EFFICIENCY.map((m, idx) => `
                <div class="ms-barrow" data-erow="${idx}">
                  <div class="ms-barlabel">${m.title}<small>${m.pair}</small></div>
                  <div class="ms-barpair">
                    <div class="ms-barline is-ours">
                      <div class="ms-track"><i data-ratio="${m.ours / m.ref}"></i></div>
                      <span class="ms-barval" data-target="${m.ours}" data-unit="${m.unit}">${fmtVal(m.ours, m.unit)} ${m.unit}</span>
                    </div>
                    <div class="ms-barline is-ref">
                      <div class="ms-track"><i data-ratio="1"></i></div>
                      <span class="ms-barval" data-target="${m.ref}" data-unit="${m.unit}">${fmtVal(m.ref, m.unit)} ${m.unit}</span>
                    </div>
                  </div>
                  <div class="ms-delta-badge">${m.delta}</div>
                </div>
              `).join('')}
            </div>
          </div>
          <div class="ms-act3-right">
            <div class="ms-pulse-label">Live compiled B1 cycle rate (ms)</div>
            <div class="ms-pulse-slot" id="ms-pulse-slot" aria-hidden="true"></div>
            <div class="ms-kpi-grid">
              <div class="ms-kpi"><strong>−66.1%</strong><span>Eager B1<br>vs. RSPNet-L</span></div>
              <div class="ms-kpi"><strong>−51.1%</strong><span>Unified E2E<br>vs. RSPNet-L</span></div>
              <div class="ms-kpi"><strong>−81.1%</strong><span>Compiled B1<br>vs. EffNetV2-B2</span></div>
              <div class="ms-kpi"><strong>−60.8%</strong><span>Peak B32 mem<br>vs. EffNetV2-B2</span></div>
            </div>
          </div>
        </div>
      </div>

      <div class="ms-controls">
        <div class="ms-chapters" role="tablist" aria-label="Showcase chapters">
          ${CHAPTERS.map((c, i) => `
            <button class="ms-chapter" data-chapter="${i}" role="tab">
              <span class="ms-chapter-head"><span class="ms-chapter-idx">${c.idx}</span>${c.name}</span>
              <span class="ms-chapter-track" aria-hidden="true"><i></i></span>
            </button>
          `).join('')}
        </div>
        <div class="ms-btn-group">
          <button class="ms-ctrl-btn" id="ms-sound" aria-pressed="false" aria-label="Toggle subtle audio">Sound off</button>
          <button class="ms-ctrl-btn" id="ms-play" aria-label="Pause showcase">Pause</button>
        </div>
      </div>
    </div>
  `;

  const stage = root.querySelector('.ms-stage');
  const canvas = root.querySelector('.ms-canvas');
  const ctx = canvas.getContext('2d');
  const scenes = [...root.querySelectorAll('.ms-scene')];
  const chapBtns = [...root.querySelectorAll('.ms-chapter')];
  const chapBars = [...root.querySelectorAll('.ms-chapter-track i')];
  const playBtn = root.querySelector('#ms-play');
  const soundBtn = root.querySelector('#ms-sound');
  const scaleCards = [...root.querySelectorAll('.ms-scale-card')];
  const fCards = [...root.querySelectorAll('.ms-fcard')];
  const accRollEl = root.querySelector('#ms-acc-roll');
  const accCapEl = root.querySelector('#ms-acc-cap');
  const effTracks = [...root.querySelectorAll('.ms-barrow .ms-track i')];
  const effVals = [...root.querySelectorAll('.ms-barrow .ms-barval')];
  const archSlot = root.querySelector('#ms-arch-slot');
  const chartSlot = root.querySelector('#ms-chart-slot');
  const pulseSlot = root.querySelector('#ms-pulse-slot');

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const urlChapter = new URLSearchParams(location.search).get('chapter');
  const startChapter = urlChapter !== null ? clamp(parseInt(urlChapter, 10) || 0, 0, CHAPTERS.length - 1) : -1;
  let playing = startChapter < 0 && !reduced.matches && document.documentElement.dataset.motion !== 'off';
  let time = startChapter >= 0 ? EDGES[startChapter] + CHAPTERS[startChapter].duration * 0.62 : (playing ? 0 : 1.8);
  let lastTs = null;
  let rafId = 0;
  let inView = true;
  let activeAct = -1;
  let width = 1100;
  let height = 560;
  let dpr = 1;
  let pointerX = 0;
  let pointerY = 0;
  let smoothPX = 0;
  let smoothPY = 0;

  // Deterministic ambient surface texture particles
  const PARTICLES = Array.from({ length: 64 }, (_, i) => {
    const s = Math.sin(i * 127.1 + 311.7) * 43758.5453;
    const f1 = s - Math.floor(s);
    const s2 = Math.sin(i * 269.5 + 183.3) * 43758.5453;
    const f2 = s2 - Math.floor(s2);
    return { x: f1, y: f2, r: 0.8 + (i % 3) * 0.55, speed: 0.015 + f1 * 0.025, phase: f2 * Math.PI * 2 };
  });

  const ATTN_PAIRS = [[0, 6], [1, 8], [2, 5], [3, 7], [4, 0], [5, 8], [2, 7], [1, 4], [6, 3]];

  const otherModels = window.researchData.models.filter(m => m.family !== 'HybridRSC');
  const ourModels = window.researchData.models.filter(m => m.family === 'HybridRSC');

  function resize() {
    const rect = stage.getBoundingClientRect();
    width = Math.max(320, rect.width);
    height = Math.max(320, rect.height);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    drawFrame();
  }

  function getRectInStage(el) {
    if (!el) return null;
    const sr = stage.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    return { x: r.left - sr.left, y: r.top - sr.top, w: r.width, h: r.height };
  }

  // ---------------- PROCEDURAL CANVAS RENDERER ----------------
  function drawBackdrop(act) {
    ctx.fillStyle = '#171513';
    ctx.fillRect(0, 0, width, height);

    const palettes = [
      ['rgba(176, 126, 86, 0.28)', 'rgba(54, 88, 108, 0.24)'],
      ['rgba(217, 93, 62, 0.20)', 'rgba(90, 128, 118, 0.20)'],
      ['rgba(217, 93, 62, 0.18)', 'rgba(138, 114, 84, 0.18)'],
      ['rgba(196, 82, 54, 0.22)', 'rgba(66, 92, 104, 0.20)']
    ];
    const [c1, c2] = palettes[act];
    const drift = Math.sin(time * 0.35) * 35;

    const g1 = ctx.createRadialGradient(
      width * 0.52 + drift + smoothPX * 26,
      height * (act === 0 ? 0.86 : 0.22) + smoothPY * 16,
      20,
      width * 0.52 + drift,
      height * (act === 0 ? 0.86 : 0.35),
      width * 0.65
    );
    g1.addColorStop(0, c1);
    g1.addColorStop(1, 'rgba(23, 21, 19, 0)');
    ctx.fillStyle = g1;
    ctx.fillRect(0, 0, width, height);

    const g2 = ctx.createRadialGradient(
      width * 0.18 - drift * 0.6,
      height * 0.78,
      10,
      width * 0.22,
      height * 0.75,
      width * 0.52
    );
    g2.addColorStop(0, c2);
    g2.addColorStop(1, 'rgba(23, 21, 19, 0)');
    ctx.fillStyle = g2;
    ctx.fillRect(0, 0, width, height);

    ctx.save();
    for (const p of PARTICLES) {
      const px = ((p.x + time * p.speed * 0.35) % 1) * width + smoothPX * 10 * p.r;
      const py = p.y * height + Math.sin(time * 0.7 + p.phase) * 7 + smoothPY * 8 * p.r;
      ctx.fillStyle = `rgba(246, 244, 236, ${0.06 + 0.08 * Math.sin(time + p.phase)})`;
      ctx.beginPath();
      ctx.arc(px, py, p.r, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawAct0Horizon(alpha) {
    ctx.save();
    ctx.globalAlpha = alpha;

    const cx = width * 0.5 + smoothPX * 18;
    const horizonY = height * 0.74;
    const radius = width * 1.12;

    const rim = ctx.createRadialGradient(cx, horizonY + radius, radius - 30, cx, horizonY + radius, radius + 95);
    rim.addColorStop(0, 'rgba(54, 88, 108, 0.0)');
    rim.addColorStop(0.32, 'rgba(84, 124, 146, 0.32)');
    rim.addColorStop(0.55, 'rgba(217, 134, 92, 0.24)');
    rim.addColorStop(1, 'rgba(23, 21, 19, 0)');
    ctx.fillStyle = rim;
    ctx.fillRect(0, horizonY - 120, width, height - horizonY + 120);

    ctx.beginPath();
    ctx.arc(cx, horizonY + radius, radius, Math.PI * 1.15, Math.PI * 1.85);
    ctx.lineTo(width, height);
    ctx.lineTo(0, height);
    ctx.closePath();
    const domeGrad = ctx.createLinearGradient(0, horizonY, 0, height);
    domeGrad.addColorStop(0, 'rgba(42, 68, 84, 0.62)');
    domeGrad.addColorStop(0.45, 'rgba(28, 36, 42, 0.78)');
    domeGrad.addColorStop(1, 'rgba(17, 16, 14, 0.96)');
    ctx.fillStyle = domeGrad;
    ctx.fill();

    ctx.save();
    ctx.clip();
    const scroll = (time * 0.22) % 1;
    ctx.strokeStyle = 'rgba(246, 244, 236, 0.11)';
    ctx.lineWidth = 1;
    for (let i = -8; i <= 8; i++) {
      ctx.beginPath();
      ctx.moveTo(cx + i * 24, horizonY - 10);
      ctx.lineTo(cx + i * 165, height + 20);
      ctx.stroke();
    }
    for (let j = 0; j < 7; j++) {
      const f = Math.pow((j + scroll) / 7, 1.85);
      const y = horizonY + f * (height - horizonY + 10);
      ctx.strokeStyle = `rgba(246, 244, 236, ${0.04 + f * 0.12})`;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    ctx.restore();
    ctx.restore();
  }

  function drawAct1Architecture(local, dur, alpha) {
    const box = getRectInStage(archSlot);
    if (!box || box.h < 40) return;

    ctx.save();
    ctx.globalAlpha = alpha;

    const scaleIdx = Math.min(3, Math.floor(local / (dur / 4)));
    const ribbonThickness = [1.0, 1.25, 1.55, 2.1][scaleIdx];

    const stages = [
      { x: 0.04, w: 0.16, tag: 'Input', name: '3-View Crop', sub: '224×224 × 3', kind: 'input' },
      { x: 0.25, w: 0.20, tag: 'Stages 1–2', name: 'Residual CNN', sub: '56² → 28² · Texture', kind: 'cnn' },
      { x: 0.50, w: 0.25, tag: 'Stages 3–4', name: 'Gated CNN + Attn', sub: '14² → 7² · Context', kind: 'hybrid' },
      { x: 0.80, w: 0.16, tag: 'Fusion', name: '27 Classes', sub: 'Mean Prob.', kind: 'out' }
    ];

    const cy = box.y + box.h * 0.50;
    const cardH = Math.min(164, box.h * 0.78);

    for (let i = 0; i < stages.length - 1; i++) {
      const x1 = box.x + (stages[i].x + stages[i].w) * box.w;
      const x2 = box.x + stages[i + 1].x * box.w;
      const segProgress = easeOutCubic((local - 0.25 - i * 0.28) / 0.7);
      const curX = x1 + (x2 - x1) * segProgress;

      for (let s = 0; s < 3; s++) {
        const oy = (s - 1) * (5 + ribbonThickness * 2.5);
        ctx.strokeStyle = i === 1 ? 'rgba(239, 116, 84, 0.35)' : 'rgba(246, 244, 236, 0.18)';
        ctx.lineWidth = ribbonThickness;
        ctx.beginPath();
        ctx.moveTo(x1, cy + oy);
        ctx.lineTo(curX, cy + oy);
        ctx.stroke();

        if (segProgress > 0.85) {
          const phase = ((local * 0.85 - i * 0.32 - s * 0.14) % 1 + 1) % 1;
          const bx = x1 + (x2 - x1) * phase;
          const bAlpha = Math.sin(phase * Math.PI);
          ctx.fillStyle = i >= 1 ? `rgba(239, 116, 84, ${0.95 * bAlpha})` : `rgba(246, 244, 236, ${0.85 * bAlpha})`;
          ctx.beginPath();
          ctx.arc(bx, cy + oy, 2.3 + ribbonThickness * 0.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    stages.forEach((st, i) => {
      const appear = easeOutCubic((local - i * 0.2) / 0.65);
      const sx = box.x + st.x * box.w;
      const sw = st.w * box.w;
      const sy = cy - cardH / 2 + (1 - appear) * 10;

      ctx.save();
      ctx.globalAlpha = alpha * appear;

      const isHybrid = st.kind === 'hybrid';
      ctx.fillStyle = isHybrid ? 'rgba(217, 93, 62, 0.10)' : 'rgba(246, 244, 236, 0.04)';
      ctx.strokeStyle = isHybrid ? 'rgba(239, 116, 84, 0.65)' : 'rgba(246, 244, 236, 0.16)';
      ctx.lineWidth = isHybrid ? 1.3 : 1;
      roundRect(ctx, sx, sy, sw, cardH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isHybrid ? '#ef7454' : 'rgba(246, 244, 236, 0.52)';
      ctx.font = `italic 12px ${SERIF}`;
      ctx.textAlign = 'left';
      ctx.fillText(st.tag, sx + 14, sy + 22);

      ctx.fillStyle = '#f6f4ec';
      ctx.font = `480 ${sw < 145 ? 16 : 18}px ${SERIF}`;
      ctx.fillText(st.name, sx + 14, sy + 44);

      ctx.fillStyle = 'rgba(246, 244, 236, 0.56)';
      ctx.font = `12.5px ${SERIF}`;
      ctx.fillText(st.sub, sx + 14, sy + cardH - 13);

      const gx = sx + 14;
      const gy = sy + 56;
      const gw = sw - 28;
      const gh = cardH - 84;

      if (gh > 22 && gw > 40) {
        if (st.kind === 'input') {
          for (let k = 0; k < 3; k++) {
            const ky = gy + k * (gh / 3) + 2;
            const kh = gh / 3 - 4;
            const hi = Math.floor((local * 1.4) % 3) === k;
            ctx.fillStyle = hi ? 'rgba(239, 116, 84, 0.30)' : 'rgba(246, 244, 236, 0.08)';
            ctx.strokeStyle = hi ? 'rgba(239, 116, 84, 0.80)' : 'rgba(246, 244, 236, 0.18)';
            ctx.fillRect(gx, ky, gw, kh);
            ctx.strokeRect(gx, ky, gw, kh);
          }
        } else if (st.kind === 'cnn') {
          const cols = 7, rows = 3;
          const cw = gw / cols, ch = gh / rows;
          const scan = Math.floor((local * 4.5) % (cols - 2));
          for (let r = 0; r < rows; r++) {
            for (let c = 0; c < cols; c++) {
              const inWin = c >= scan && c < scan + 3;
              ctx.fillStyle = inWin ? 'rgba(126, 163, 151, 0.42)' : 'rgba(246, 244, 236, 0.07)';
              ctx.fillRect(gx + c * cw + 1, gy + r * ch + 1, cw - 2, ch - 2);
            }
          }
          ctx.strokeStyle = 'rgba(126, 163, 151, 0.9)';
          ctx.lineWidth = 1.2;
          ctx.strokeRect(gx + scan * cw, gy, cw * 3, gh);
        } else if (st.kind === 'hybrid') {
          const midX = gx + gw * 0.45;
          ctx.strokeStyle = 'rgba(203, 185, 158, 0.72)';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          for (let px = 0; px <= gw * 0.38; px += 3) {
            const t = px / (gw * 0.38);
            const yv = gy + gh * 0.5 + Math.sin(t * Math.PI * 3 - local * 4) * (gh * 0.32) * Math.sin(t * Math.PI);
            if (px === 0) ctx.moveTo(gx + px, yv);
            else ctx.lineTo(gx + px, yv);
          }
          ctx.stroke();

          const ax = midX + 6;
          const aw = gw * 0.52;
          const nodes = [];
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              nodes.push({ x: ax + (c + 0.5) * (aw / 3), y: gy + (r + 0.5) * (gh / 3) });
            }
          }
          const activePair = Math.floor((local * 3.2) % ATTN_PAIRS.length);
          ATTN_PAIRS.forEach(([a, b], pi) => {
            const p1 = nodes[a], p2 = nodes[b];
            const isMain = pi === activePair || pi === (activePair + 1) % ATTN_PAIRS.length;
            ctx.strokeStyle = isMain ? 'rgba(239, 116, 84, 0.88)' : 'rgba(239, 116, 84, 0.16)';
            ctx.lineWidth = isMain ? 1.4 : 0.7;
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.quadraticCurveTo((p1.x + p2.x) / 2, (p1.y + p2.y) / 2 - 12, p2.x, p2.y);
            ctx.stroke();
          });
          nodes.forEach(n => {
            ctx.fillStyle = '#f6f4ec';
            ctx.beginPath();
            ctx.arc(n.x, n.y, 2.2, 0, Math.PI * 2);
            ctx.fill();
          });
        } else if (st.kind === 'out') {
          const bars = 9;
          const bw = gw / bars;
          for (let b = 0; b < bars; b++) {
            const hFrac = b === 5 ? 0.92 : 0.14 + 0.18 * Math.abs(Math.sin(b * 2.1 + local * 0.8));
            const bh = gh * hFrac;
            ctx.fillStyle = b === 5 ? '#ef7454' : 'rgba(246, 244, 236, 0.18)';
            ctx.fillRect(gx + b * bw + 1.5, gy + gh - bh, bw - 3, bh);
          }
        }
      }
      ctx.restore();
    });

    ctx.restore();
  }

  function drawAct2Frontier(local, dur, alpha) {
    const box = getRectInStage(chartSlot);
    if (!box || box.w < 120 || box.h < 120) return;

    ctx.save();
    ctx.globalAlpha = alpha;

    const padL = 46, padR = 24, padT = 26, padB = 34;
    const x0 = box.x + padL, y0 = box.y + padT;
    const pw = box.w - padL - padR, ph = box.h - padT - padB;
    const sx = p => x0 + (p / 11) * pw;
    const sy = a => y0 + ph - ((a - 88.5) / 4.8) * ph;

    ctx.font = `12.5px ${SERIF}`;
    ctx.textAlign = 'right';
    [89, 90, 91, 92, 93].forEach(v => {
      const y = sy(v);
      ctx.strokeStyle = 'rgba(246, 244, 236, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x0 + pw, y);
      ctx.stroke();
      ctx.fillStyle = 'rgba(246, 244, 236, 0.50)';
      ctx.fillText(v + '%', x0 - 9, y + 4);
    });

    ctx.textAlign = 'center';
    [0, 2, 4, 6, 8, 10].forEach(v => {
      const x = sx(v);
      ctx.fillStyle = 'rgba(246, 244, 236, 0.50)';
      ctx.fillText(v + 'M', x, y0 + ph + 20);
    });

    ctx.fillStyle = 'rgba(246, 244, 236, 0.45)';
    ctx.font = `italic 12.5px ${SERIF}`;
    ctx.textAlign = 'left';
    ctx.fillText('Official RSCD test accuracy (%)', x0, y0 - 9);

    const keyRefs = new Set(['RSPNet-L', 'EfficientNet-B0', 'EfficientNetV2-B2']);
    otherModels.forEach((m, i) => {
      const t = easeOutCubic((local - 0.15 - (i % 7) * 0.1) / 0.55);
      if (t <= 0) return;
      const mx = sx(m.params), my = sy(m.acc);
      const isKey = keyRefs.has(m.name);
      ctx.fillStyle = isKey ? `rgba(203, 185, 158, ${0.74 * t})` : `rgba(246, 244, 236, ${0.26 * t})`;
      ctx.beginPath();
      ctx.arc(mx, my, (isKey ? 4.2 : 3.2) * t, 0, Math.PI * 2);
      ctx.fill();

      if (isKey && pw > 300) {
        ctx.fillStyle = `rgba(203, 185, 158, ${0.72 * t})`;
        ctx.font = `12px ${SERIF}`;
        ctx.textAlign = m.name === 'EfficientNetV2-B2' ? 'right' : 'left';
        const ox = m.name === 'EfficientNetV2-B2' ? -12 : 8;
        const oy = m.name === 'EfficientNetV2-B2' ? 21 : (m.name === 'RSPNet-L' ? 14 : 4);
        ctx.fillText(m.name, mx + ox, my + oy);
      }
    });

    const pts = ourModels.map(m => ({ x: sx(m.params), y: sy(m.acc), m }));
    const curveProg = easeInOut((local - 0.9) / 2.25);

    if (curveProg > 0.01) {
      const segs = [];
      let totalLen = 0;
      for (let i = 0; i < pts.length - 1; i++) {
        const len = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
        segs.push(len);
        totalLen += len;
      }
      let rem = totalLen * curveProg;
      const drawn = [pts[0]];
      for (let i = 0; i < segs.length; i++) {
        if (rem >= segs[i]) {
          drawn.push(pts[i + 1]);
          rem -= segs[i];
        } else {
          const f = rem / segs[i];
          drawn.push({
            x: pts[i].x + (pts[i + 1].x - pts[i].x) * f,
            y: pts[i].y + (pts[i + 1].y - pts[i].y) * f
          });
          break;
        }
      }

      ctx.beginPath();
      ctx.moveTo(drawn[0].x, y0 + ph);
      drawn.forEach(p => ctx.lineTo(p.x, p.y));
      ctx.lineTo(drawn[drawn.length - 1].x, y0 + ph);
      ctx.closePath();
      const areaGrad = ctx.createLinearGradient(0, y0, 0, y0 + ph);
      areaGrad.addColorStop(0, 'rgba(239, 116, 84, 0.24)');
      areaGrad.addColorStop(1, 'rgba(239, 116, 84, 0.0)');
      ctx.fillStyle = areaGrad;
      ctx.fill();

      ctx.save();
      ctx.strokeStyle = '#ef7454';
      ctx.lineWidth = 2.6;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.shadowColor = 'rgba(239, 116, 84, 0.65)';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      drawn.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.stroke();
      ctx.restore();
    }

    const activeFIdx = getFrontierIdx(local, !playing && reduced.matches);
    pts.forEach((p, idx) => {
      const ptT = easeOutQuart((local - 0.85 - idx * 0.65) / 0.55);
      if (ptT <= 0) return;

      if (idx === activeFIdx) {
        const pulse = 1 + 0.35 * Math.sin(time * 3.4);
        ctx.fillStyle = `rgba(239, 116, 84, ${0.26 * ptT})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, 11 * pulse * ptT, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = '#ef7454';
      ctx.strokeStyle = '#171513';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 5.5 * ptT, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = `rgba(246, 244, 236, ${0.95 * ptT})`;
      ctx.font = `600 13px ${SERIF}`;
      ctx.textAlign = idx === 3 ? 'right' : 'left';
      const lx = idx === 3 ? p.x - 10 : p.x + 10;
      const ly = idx === 0 ? p.y + 4 : p.y - 10;
      ctx.fillText(p.m.name.replace('HybridRSC-', ''), lx, ly);
    });

    ctx.restore();
  }

  function drawAct3Pulses(local, dur, alpha) {
    const box = getRectInStage(pulseSlot);
    if (!box || box.w < 80 || box.h < 60) return;

    ctx.save();
    ctx.globalAlpha = alpha;

    const rowH = box.h / PULSE_MODELS.length;
    PULSE_MODELS.forEach((m, idx) => {
      const y = box.y + idx * rowH + rowH * 0.55;
      const trackX = box.x + 114;
      const trackW = Math.max(40, box.w - 156);

      ctx.fillStyle = m.ours ? '#f6f4ec' : 'rgba(246, 244, 236, 0.56)';
      ctx.font = `${m.ours ? '560' : '400'} 13px ${SERIF}`;
      ctx.textAlign = 'left';
      ctx.fillText(m.name, box.x, y + 4);

      ctx.strokeStyle = 'rgba(246, 244, 236, 0.12)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(trackX, y);
      ctx.lineTo(trackX + trackW, y);
      ctx.stroke();

      const cyclesPerSec = 1.15 / m.ms;
      const phase = ((time * cyclesPerSec + idx * 0.17) % 1);
      const px = trackX + phase * trackW;

      const tailLen = Math.min(34, trackW * 0.38);
      const grad = ctx.createLinearGradient(Math.max(trackX, px - tailLen), y, px, y);
      grad.addColorStop(0, 'rgba(239, 116, 84, 0)');
      grad.addColorStop(1, m.ours ? 'rgba(239, 116, 84, 0.92)' : 'rgba(203, 185, 158, 0.58)');
      ctx.strokeStyle = grad;
      ctx.lineWidth = m.ours ? 2.5 : 1.8;
      ctx.beginPath();
      ctx.moveTo(Math.max(trackX, px - tailLen), y);
      ctx.lineTo(px, y);
      ctx.stroke();

      ctx.fillStyle = m.ours ? '#ef7454' : 'rgba(203, 185, 158, 0.75)';
      ctx.beginPath();
      ctx.arc(px, y, m.ours ? 3 : 2.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = m.ours ? '#ef7454' : 'rgba(246, 244, 236, 0.52)';
      ctx.font = `13px ${SERIF}`;
      ctx.textAlign = 'right';
      ctx.fillText(m.ms.toFixed(2), box.x + box.w, y + 4);
    });

    ctx.restore();
  }

  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.arcTo(x + w, y, x + w, y + h, r);
    c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r);
    c.arcTo(x, y, x + w, y, r);
    c.closePath();
  }

  const F_STOPS = [0, 1.55, 2.45, 3.35];
  function getFrontierIdx(local, isStatic) {
    if (isStatic) return 3;
    if (local < F_STOPS[1]) return 0;
    if (local < F_STOPS[2]) return 1;
    if (local < F_STOPS[3]) return 2;
    return 3;
  }

  function getAct(t) {
    for (let i = 0; i < CHAPTERS.length; i++) {
      if (t < EDGES[i + 1]) return i;
    }
    return CHAPTERS.length - 1;
  }

  function drawFrame() {
    const act = getAct(time);
    const local = time - EDGES[act];
    const dur = CHAPTERS[act].duration;
    const isStatic = !playing && reduced.matches;

    const fadeIn = isStatic ? 1 : easeOutCubic(local / 0.45);
    const fadeOut = isStatic ? 1 : clamp((dur - local) / 0.42);
    const actAlpha = Math.min(fadeIn, fadeOut);

    if (activeAct !== act) {
      activeAct = act;
      scenes.forEach((sc, i) => {
        const on = i === act;
        sc.classList.toggle('is-active', on);
        sc.setAttribute('aria-hidden', String(!on));
        sc.inert = !on;
        if (!on) sc.style.opacity = '0';
      });
      chapBtns.forEach((b, i) => b.setAttribute('aria-current', String(i === act)));
      root.dataset.chapter = String(act);
      playChime([293.66, 329.63, 392.0, 440.0][act], 0.28, 0.025);
    }

    chapBars.forEach((bar, i) => {
      const p = i < act ? 1 : i === act ? clamp(local / dur) : 0;
      bar.style.transform = `scaleX(${p})`;
    });

    const sc = scenes[act];
    sc.style.opacity = String(actAlpha);
    sc.style.transform = `translate3d(0, ${isStatic ? 0 : (1 - easeOutQuart(local / 0.85)) * 12}px, 0)`;

    if (act === 1) {
      const lit = Math.min(3, Math.floor(local / (dur / 4)));
      scaleCards.forEach((card, i) => {
        card.classList.toggle('is-lit', i === lit);
        const bar = card.querySelector('.ms-scale-bar i');
        if (bar) bar.style.transform = `scaleX(${isStatic ? 1 : easeOutCubic((local - i * 0.15) / 0.65)})`;
      });
    }

    if (act === 2 && accRollEl) {
      const fIdx = getFrontierIdx(local, isStatic);
      fCards.forEach((card, i) => card.classList.toggle('is-peak', i === fIdx));
      const v = VARIANTS[fIdx];
      const fromAcc = fIdx === 0 ? 90.80 : VARIANTS[fIdx - 1].acc;
      const stepT = isStatic ? 1 : easeOutQuart((local - F_STOPS[fIdx]) / 0.55);
      accRollEl.textContent = (fromAcc + (v.acc - fromAcc) * stepT).toFixed(2);
      if (accCapEl) {
        accCapEl.textContent = fIdx === 3
          ? 'HybridRSC-L · Highest across 25 models'
          : `HybridRSC-${v.scale} · ${v.params} · ${v.f1.toFixed(2)}% Macro-F1`;
      }
    }

    if (act === 3) {
      effTracks.forEach((bar, i) => {
        const row = Math.floor(i / 2);
        const e = isStatic ? 1 : easeOutQuart((local - 0.18 - row * 0.18) / 1.05);
        bar.style.transform = `scaleX(${Number(bar.dataset.ratio) * e})`;
      });
      effVals.forEach((el, i) => {
        const row = Math.floor(i / 2);
        const e = isStatic ? 1 : easeOutQuart((local - 0.18 - row * 0.18) / 1.05);
        const target = Number(el.dataset.target);
        const unit = el.dataset.unit;
        el.textContent = `${fmtVal(target * e, unit)} ${unit}`;
      });
    }

    smoothPX += (pointerX - smoothPX) * 0.08;
    smoothPY += (pointerY - smoothPY) * 0.08;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawBackdrop(act);
    if (act === 0) drawAct0Horizon(actAlpha);
    if (act === 1) drawAct1Architecture(local, dur, actAlpha);
    if (act === 2) drawAct2Frontier(local, dur, actAlpha);
    if (act === 3) drawAct3Pulses(local, dur, actAlpha);
  }

  function tick(now) {
    rafId = 0;
    if (!playing || !inView || document.hidden) {
      lastTs = null;
      return;
    }
    if (lastTs !== null) {
      const dt = Math.min((now - lastTs) / 1000, 0.08);
      time = (time + dt) % TOTAL;
    }
    lastTs = now;
    drawFrame();
    rafId = requestAnimationFrame(tick);
  }

  function schedule() {
    if (playing && inView && !document.hidden && !rafId) {
      lastTs = null;
      rafId = requestAnimationFrame(tick);
    }
  }

  function syncUI() {
    playBtn.textContent = playing ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-label', playing ? 'Pause showcase' : 'Play showcase');
    root.dataset.playing = String(playing);
    soundBtn.textContent = soundOn ? 'Sound on' : 'Sound off';
    soundBtn.setAttribute('aria-pressed', String(soundOn));
  }

  function setPlaying(val) {
    playing = val;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    lastTs = null;
    syncUI();
    drawFrame();
    schedule();
  }

  function jumpTo(idx) {
    const i = ((idx % CHAPTERS.length) + CHAPTERS.length) % CHAPTERS.length;
    time = EDGES[i] + (playing ? 0.05 : CHAPTERS[i].duration * 0.55);
    lastTs = null;
    drawFrame();
    schedule();
  }

  playBtn.addEventListener('click', () => setPlaying(!playing));
  soundBtn.addEventListener('click', () => {
    soundOn = !soundOn;
    syncUI();
    if (soundOn) playChime(440, 0.18, 0.03);
  });
  chapBtns.forEach((b, i) => b.addEventListener('click', () => jumpTo(i)));

  stage.addEventListener('pointermove', e => {
    const r = stage.getBoundingClientRect();
    pointerX = ((e.clientX - r.left) / r.width - 0.5) * 2;
    pointerY = ((e.clientY - r.top) / r.height - 0.5) * 2;
    if (!playing) drawFrame();
  });
  stage.addEventListener('pointerleave', () => {
    pointerX = 0;
    pointerY = 0;
  });
  stage.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight') { e.preventDefault(); jumpTo(activeAct + 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); jumpTo(activeAct - 1); }
    else if (e.key === ' ') { e.preventDefault(); setPlaying(!playing); }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { lastTs = null; } else schedule();
  });
  new IntersectionObserver(entries => {
    inView = entries[0].isIntersecting;
    if (!inView && rafId) { cancelAnimationFrame(rafId); rafId = 0; lastTs = null; }
    else schedule();
  }, { threshold: 0.05 }).observe(root);

  reduced.addEventListener('change', e => { if (e.matches) setPlaying(false); });
  new MutationObserver(() => {
    setPlaying(document.documentElement.dataset.motion === 'on');
  }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-motion'] });

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(drawFrame);
  }
  new ResizeObserver(resize).observe(stage);
  syncUI();
  resize();
  schedule();
})();
