(() => {
  'use strict';
  const data = window.researchData;
  const $ = s => document.querySelector(s);

  // Motion toggle
  let motionEnabled = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  function setMotion() {
    document.documentElement.dataset.motion = motionEnabled ? 'on' : 'off';
    $('#motion-toggle').textContent = motionEnabled ? 'Motion on' : 'Enable motion';
    $('#motion-toggle').setAttribute('aria-pressed', String(motionEnabled));
  }
  $('#motion-toggle').addEventListener('click', () => { motionEnabled = !motionEnabled; setMotion(); });
  setMotion();

  // Benchmark scatter chart
  const colors = {
    'HybridRSC': '#ce482c', 'RSPNet': '#77766f', 'MobileViT': '#b3a482', 'EdgeNeXt': '#638f83',
    'ConvNeXt V2': '#748ca8', 'EfficientNet': '#ab8b9b', 'EfficientNetV2': '#927d58', 'LeViT': '#9caa67'
  };
  let axis = 'params', metric = 'acc', selected = 'HybridRSC-M', allClasses = false;
  const svg = $('#scatter'), ns = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) {
    const n = document.createElementNS(ns, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => n.setAttribute(k, v));
    if (text !== undefined) n.textContent = text;
    return n;
  }
  const axes = el('g'), lines = el('g'), points = el('g'), labels = el('g');
  svg.append(axes, lines, points, labels);
  const pointNodes = new Map();

  $('#model-picker').innerHTML = data.models.map(m => `<option value="${m.name}">${m.name}</option>`).join('');
  $('#model-picker').addEventListener('change', e => { selected = e.target.value; updateSelection(); });

  data.models.forEach(m => {
    const n = el('circle', {
      class: 'point', fill: colors[m.family], r: m.family === 'HybridRSC' ? 8 : 6,
      tabindex: 0, role: 'button', 'aria-label': m.name
    });
    n.append(el('title', {}, m.name));
    const pick = () => { selected = m.name; updateSelection(); };
    n.addEventListener('click', pick);
    n.addEventListener('focus', pick);
    n.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
    points.append(n);
    pointNodes.set(m.name, n);
  });

  function drawChart() {
    axes.replaceChildren(); lines.replaceChildren(); labels.replaceChildren();
    const xMax = axis === 'params' ? 11 : 14;
    const yMin = metric === 'acc' ? 88 : 85;
    const yMax = metric === 'acc' ? 93.5 : 91.5;
    const x = v => 65 + v / xMax * 720;
    const y = v => 410 - (v - yMin) / (yMax - yMin) * 360;
    const xTicks = axis === 'params' ? [0, 2, 4, 6, 8, 10] : [0, 2, 4, 6, 8, 10, 12, 14];

    for (let v = yMin; v <= Math.floor(yMax); v++) {
      axes.append(
        el('line', { x1: 65, x2: 785, y1: y(v), y2: y(v), stroke: '#deded5', 'stroke-dasharray': '3 5' }),
        el('text', { x: 52, y: y(v) + 5, 'text-anchor': 'end' }, v + '%')
      );
    }
    xTicks.forEach(v => axes.append(el('text', { x: x(v), y: 437, 'text-anchor': 'middle' }, v)));
    axes.append(
      el('text', { x: 65, y: 22 }, metric === 'acc' ? 'Test accuracy (%)' : 'Test Macro-F1 (%)'),
      el('text', { x: 425, y: 465, 'text-anchor': 'middle' }, axis === 'params' ? 'Registered parameters (M)' : 'End-to-end latency (ms)')
    );

    const ours = data.models.filter(m => m.family === 'HybridRSC');
    if (axis === 'params') {
      lines.append(el('polyline', {
        points: ours.map(m => x(m[axis]) + ',' + y(m[metric])).join(' '),
        fill: 'none', stroke: colors.HybridRSC, 'stroke-width': 2.2, 'stroke-opacity': 0.72
      }));
    }

    data.models.forEach(m => {
      const n = pointNodes.get(m.name);
      n.setAttribute('cx', x(m[axis]));
      n.setAttribute('cy', y(m[metric]));
      n.setAttribute('aria-label', `${m.name}, accuracy ${m.acc}%, Macro-F1 ${m.f1}%, ${m.params}M parameters, E2E latency ${m.e2e} ms`);
    });

    // Direct T / S / M / L callout labels next to HybridRSC points
    ours.forEach(m => {
      const tag = m.name.replace('HybridRSC-', '');
      const px = x(m[axis]), py = y(m[metric]);
      const dx = (axis === 'e2e' && tag === 'T') ? 12 : (tag === 'L' ? 0 : 0);
      const dy = (axis === 'e2e' && tag === 'S') ? 20 : -13;
      labels.append(el('text', {
        x: px + dx, y: py + dy, class: 'our-tag', 'text-anchor': dx ? 'start' : 'middle'
      }, tag));
    });

    updateSelection();
  }

  function updateSelection() {
    const m = data.models.find(item => item.name === selected);
    $('#selected-name').textContent = m.name;
    $('#model-picker').value = m.name;
    $('#selected-stats').innerHTML = [
      ['Parameters', m.params.toFixed(3) + ' M'],
      ['Accuracy', m.acc.toFixed(2) + '%'],
      ['Macro-F1', m.f1.toFixed(2) + '%'],
      ['GPU B1', m.gpuB1.toFixed(3) + ' ms'],
      ['E2E median', m.e2e.toFixed(2) + ' ms'],
      ['Peak mem.', m.mem.toFixed(1) + ' MiB']
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
    pointNodes.forEach((node, name) => {
      node.classList.toggle('selected', name === selected);
      node.setAttribute('aria-pressed', String(name === selected));
    });
  }

  function activate(selector, current, attr) {
    document.querySelectorAll(selector).forEach(b => {
      const active = b.dataset[attr] === current;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });
  }

  document.querySelectorAll('[data-axis]').forEach(b => b.addEventListener('click', () => {
    axis = b.dataset.axis;
    activate('[data-axis]', axis, 'axis');
    drawChart();
  }));
  $('#metric').addEventListener('change', e => { metric = e.target.value; drawChart(); });
  $('#legend').innerHTML = Object.entries(colors).map(([family, color]) => `<span><i style="--dot:${color}"></i>${family}</span>`).join('');

  // Sortable 25-model full table
  let sortKey = 'params', sortDir = 'asc';
  function renderTable() {
    const sorted = [...data.models].sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      const cmp = typeof av === 'string' ? av.localeCompare(bv) : av - bv;
      return sortDir === 'asc' ? cmp : -cmp;
    });
    $('#benchmark-rows').innerHTML = sorted.map(m => `
      <tr class="${m.family === 'HybridRSC' ? 'ours' : ''}">
        <th scope="row">${m.name}</th>
        <td>${m.params.toFixed(3)}</td>
        <td>${m.acc.toFixed(2)}</td>
        <td>${m.f1.toFixed(2)}</td>
        <td>${m.gpuB1.toFixed(3)}</td>
        <td>${m.gpuB32.toLocaleString('en-US')}</td>
        <td>${m.e2e.toFixed(2)}</td>
        <td>${m.mem.toFixed(1)}</td>
      </tr>`).join('');
    document.querySelectorAll('.sort-btn').forEach(btn => {
      const active = btn.dataset.sort === sortKey;
      btn.classList.toggle('is-sorted', active);
      if (active) btn.setAttribute('data-active-dir', sortDir);
      else btn.removeAttribute('data-active-dir');
    });
  }
  document.querySelectorAll('.sort-btn').forEach(btn => btn.addEventListener('click', () => {
    const key = btn.dataset.sort;
    if (sortKey === key) sortDir = sortDir === 'asc' ? 'desc' : 'asc';
    else { sortKey = key; sortDir = btn.dataset.dir || 'asc'; }
    renderTable();
  }));

  // Interactive runtime section (Table 5)
  let currentBackend = 'compiled';
  let selectedRuntime = 'HybridRSC-M';
  const runtimeNodes = data.runtime.map(m => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'runtime-row';
    btn.innerHTML = `<div class="bar-heading"><span>${m.name}</span><strong></strong></div><div class="track"><i class="${m.name.startsWith('HybridRSC') ? 'accent' : ''}"></i></div>`;
    btn.addEventListener('click', () => { selectedRuntime = m.name; updateRuntimeInsight(); });
    $('#runtime-bars').append(btn);
    return btn;
  });

  function updateRuntimeInsight() {
    const m = data.runtime.find(item => item.name === selectedRuntime) || data.runtime[2];
    const isComp = currentBackend === 'compiled';
    $('#runtime-label').textContent = `${isComp ? 'Compiled' : 'FP32 eager'} · ${m.name}`;
    $('#runtime-value').textContent = m[currentBackend].toFixed(3);
    $('#runtime-throughput').textContent = (isComp ? m.b32C : m.b32E).toLocaleString('en-US');
    $('#runtime-description').textContent = m.note;
    runtimeNodes.forEach((node, i) => {
      const on = data.runtime[i].name === m.name;
      node.classList.toggle('is-active', on);
      node.setAttribute('aria-pressed', String(on));
    });
  }

  function drawRuntime(backend) {
    currentBackend = backend;
    activate('[data-backend]', backend, 'backend');
    data.runtime.forEach((m, i) => {
      runtimeNodes[i].querySelector('strong').textContent = m[backend].toFixed(3) + ' ± ' + m[backend === 'eager' ? 'sdE' : 'sdC'].toFixed(3);
      runtimeNodes[i].querySelector('i').style.setProperty('--bar', (m[backend] / 10 * 100) + '%');
    });
    updateRuntimeInsight();
  }
  document.querySelectorAll('[data-backend]').forEach(b => b.addEventListener('click', () => drawRuntime(b.dataset.backend)));

  // Four-scale tabs
  function drawScale(scale) {
    activate('[data-scale]', scale, 'scale');
    const d = data.scales[scale];
    $('#scale-detail').innerHTML = `
      <div><strong>${d[0].toFixed(3)}<small> M</small></strong><span>Parameters</span></div>
      <div><strong>${d[1].toFixed(3)}</strong><span>GFLOPs / crop</span></div>
      <div><strong>${d[2].toFixed(2)}<small> ± ${d[3].toFixed(2)}</small></strong><span>Test accuracy (%)</span></div>
      <div><strong>${d[4].toFixed(2)}<small> ± ${d[5].toFixed(2)}</small></strong><span>Test Macro-F1 (%)</span></div>`;
  }
  document.querySelectorAll('[data-scale]').forEach(b => b.addEventListener('click', () => drawScale(b.dataset.scale)));

  // Per-class difference bars
  function drawClasses() {
    const rows = allClasses ? data.classes : [...data.classes.slice(0, 5), ...data.classes.filter(c => c[1] < 0)];
    $('#class-bars').innerHTML = rows.map(([name, value]) => {
      const width = Math.abs(value) / 7.5 * 100;
      return `<div class="class-row"><span>${name}</span><div class="class-track" aria-hidden="true"><i class="${value < 0 ? 'negative' : ''}" style="left:${value < 0 ? 33.333 - width : 33.333}%;width:${width}%"></i></div><span>${value > 0 ? '+' : ''}${value.toFixed(2)}</span></div>`;
    }).join('');
    $('#class-toggle').textContent = allClasses ? 'Show highlights' : 'Show all 27 classes';
    $('#class-toggle').setAttribute('aria-expanded', String(allClasses));
  }
  $('#class-toggle').addEventListener('click', () => { allClasses = !allClasses; drawClasses(); });

  // BibTeX one-click copy
  const copyBtn = $('#copy-bibtex');
  if (copyBtn) {
    copyBtn.addEventListener('click', async () => {
      const txt = $('#bibtex-code').textContent;
      try {
        await navigator.clipboard.writeText(txt);
      } catch (_) {
        const ta = document.createElement('textarea');
        ta.value = txt; document.body.append(ta); ta.select(); document.execCommand('copy'); ta.remove();
      }
      copyBtn.textContent = 'Copied';
      copyBtn.classList.add('is-copied');
      setTimeout(() => { copyBtn.textContent = 'Copy BibTeX'; copyBtn.classList.remove('is-copied'); }, 1800);
    });
  }

  // Reveal & reading progress
  const observer = new IntersectionObserver(entries => entries.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add('is-visible'); observer.unobserve(e.target); }
  }), { threshold: 0.2 });
  document.querySelectorAll('.reveal').forEach(n => observer.observe(n));

  let ticking = false;
  window.addEventListener('scroll', () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(() => {
        const available = document.documentElement.scrollHeight - innerHeight;
        $('.reading-progress').style.width = (available > 0 ? scrollY / available * 100 : 0) + '%';
        ticking = false;
      });
    }
  }, { passive: true });

  drawChart();
  renderTable();
  drawRuntime('compiled');
  drawScale('M');
  drawClasses();
})();
