// Checkpoint explorer for the learning-dynamics page. Plain JavaScript, no libraries.
// Reads the JSON written by dynamics/site_data.py (one entry per checkpoint of a run) and shows, for the checkpoint chosen
// with the slider: its 2 s clip, the course table (tracking error, gait and stride frequency per segment), the push
// threshold, terrain survival, the command-grid falls, the foot contacts over 4-6 s and the body velocity over the course.
// Every number shown is a value from the JSON; nothing is computed here except unit formatting and the SVG drawing.
(function () {
  'use strict';
  const FEET = ['FL', 'FR', 'RL', 'RR'];
  const FOOT_COLOR = {FL: '#257de0', FR: '#f47230', RL: '#00b894', RR: '#6a4ce2'};   // dynamics/style.py FOOT_COLOR
  const SVGNS = 'http://www.w3.org/2000/svg';

  function el(tag, attrs, text) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function svg(tag, attrs) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    return e;
  }
  const fmt = (x, d) => (x === null || x === undefined) ? '–' : Number(x).toFixed(d);
  const mega = (s) => (s / 1e6).toFixed(1) + ' M';
  const cmdText = (c) => {
    const parts = [];
    if (c[0]) parts.push('vx ' + c[0].toFixed(1) + ' m/s');
    if (c[1]) parts.push('vy ' + c[1].toFixed(1) + ' m/s');
    if (c[2]) parts.push('wz ' + c[2].toFixed(1) + ' rad/s');
    return parts.length ? parts.join(', ') : 'stand';
  };

  function footfall(c, W) {
    // stance intervals over 4-6 s of the course (forward 0.5 m/s), from c.feet
    const H = 92, L = 30, R = 16, T = 6, rowH = 18, t0 = 4.0, t1 = 6.0;
    const g = svg('svg', {viewBox: `0 0 ${W} ${H}`, width: '100%', role: 'img',
      'aria-label': `Foot contacts of checkpoint ${c.k} over 4 to 6 s at 0.5 m/s`});
    const x = (t) => L + (t - t0) / (t1 - t0) * (W - L - R);
    FEET.forEach((f, j) => {
      const y = T + j * rowH;
      const lab = svg('text', {x: 0, y: y + 12, 'font-size': 10, fill: '#555', style: 'font-family: var(--sans)'});
      lab.textContent = f; g.appendChild(lab);
      g.appendChild(svg('rect', {x: L, y: y, width: W - L - R, height: 14, fill: '#f3f4f6'}));
      for (const [a, b] of c.feet[j]) {
        g.appendChild(svg('rect', {x: x(a), y: y, width: Math.max(1, x(b) - x(a)), height: 14, fill: FOOT_COLOR[f]}));
      }
    });
    for (const t of [4.0, 4.5, 5.0, 5.5, 6.0]) {
      const tx = svg('text', {x: x(t), y: H - 2, 'font-size': 9, fill: '#555', 'text-anchor': 'middle', style: 'font-family: var(--sans)'});
      tx.textContent = t.toFixed(1) + (t === 6.0 ? ' s' : ''); g.appendChild(tx);
    }
    return g;
  }

  function trace(c, key, ci, label, lo, hi, W) {
    // measured body velocity (10 Hz) against the command over the 26 s course
    const H = 74, L = 34, R = 16, T = 14, B = 12;
    const g = svg('svg', {viewBox: `0 0 ${W} ${H}`, width: '100%', role: 'img',
      'aria-label': `${label} of checkpoint ${c.k} over the course, measured and commanded`});
    const x = (t) => L + t / 26 * (W - L - R), y = (v) => T + (hi - v) / (hi - lo) * (H - T - B);
    for (const v of [lo, 0, hi]) {
      g.appendChild(svg('line', {x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: '#dcdcd6', 'stroke-width': 0.6}));
      const tx = svg('text', {x: L - 4, y: y(v) + 3, 'font-size': 9, fill: '#555', 'text-anchor': 'end', style: 'font-family: var(--sans)'});
      tx.textContent = v; g.appendChild(tx);
    }
    const ttl = svg('text', {x: L, y: 9, 'font-size': 10, fill: '#1a1a1a', style: 'font-family: var(--sans)'});
    ttl.textContent = label; g.appendChild(ttl);
    const path = (vals) => vals.map((v, i) => (i ? 'L' : 'M') + x(c.t[i]).toFixed(1) + ' ' + y(Math.max(lo, Math.min(hi, v))).toFixed(1)).join('');
    g.appendChild(svg('path', {d: path(c.cmd.map((r) => r[ci])), fill: 'none', stroke: '#1a1a1a', 'stroke-width': 1.1, 'stroke-dasharray': '4 3'}));
    g.appendChild(svg('path', {d: path(c[key]), fill: 'none', stroke: '#257de0', 'stroke-width': 1.4}));
    for (const t of [0, 5, 10, 15, 20, 25]) {
      const tx = svg('text', {x: x(t), y: H - 1, 'font-size': 9, fill: '#555', 'text-anchor': 'middle', style: 'font-family: var(--sans)'});
      tx.textContent = t + (t === 25 ? ' s' : ''); g.appendChild(tx);
    }
    return g;
  }

  function build(root, data) {
    const N = data.ckpts.length, start = Math.min(N - 1, Number(root.dataset.start || 0));
    root.textContent = '';
    const controls = el('div', {class: 'controls'});
    const lab = el('label', {for: 'ex-k'}, 'Checkpoint');
    const range = el('input', {type: 'range', id: 'ex-k', min: 0, max: N - 1, step: 1, value: start});
    const read = el('span', {class: 'readout', 'aria-live': 'polite'});
    const prev = el('button', {type: 'button', class: 'ex-step', 'aria-label': 'Previous checkpoint'}, '‹');
    const next = el('button', {type: 'button', class: 'ex-step', 'aria-label': 'Next checkpoint'}, '›');
    controls.append(lab, prev, range, next, read);
    const panes = el('div', {class: 'panes'});
    const left = el('div'), right = el('div');
    const video = el('video', {muted: '', loop: '', playsinline: '', autoplay: '', preload: 'auto', 'aria-label': 'Clip of the selected checkpoint'});
    video.muted = true;
    const vcap = el('p', {class: 'ex-cap'});
    const feetBox = el('div', {class: 'ex-svg'});
    left.append(video, vcap, el('p', {class: 'ex-h'}, 'Foot contacts, 4 to 6 s at 0.5 m/s'), feetBox);
    const facts = el('dl', {class: 'ex-facts'});
    const tbl = el('table', {class: 'ex-table'});
    const traces = el('div', {class: 'ex-svg ex-traces'});
    right.append(facts, tbl, traces);
    panes.append(left, right);
    root.append(controls, panes);

    function fact(k, v) { facts.append(el('dt', {}, k), el('dd', {}, v)); }
    function show(k) {
      const c = data.ckpts[k];
      range.value = k;
      read.textContent = `k ${c.k} of ${N - 1}, ${mega(c.step)} steps`;
      if (video.getAttribute('src') !== c.clip) {
        video.setAttribute('src', c.clip);
        const p = video.play(); if (p && p.catch) p.catch(() => {});
      }
      vcap.textContent = `Course, 3 to 5 s, command vx 0.5 m/s, real time. Gait on this segment: ${c.segs[1].gait}.`;
      facts.textContent = '';
      fact('Training evaluation return', fmt(c.ret, 1) + ' (MJX, sampled actions)');
      fact('Course falls', c.fell === null ? 'none in 26 s' : `fell at ${fmt(c.fell, 2)} s`);
      fact('Push survived, both sides', c.push + ' N s');
      fact('Terrain without a fall', `rough ${Math.round(100 * c.terrain.rough)} %, slope ${Math.round(100 * c.terrain.slope)} %, step ${Math.round(100 * c.terrain.step)} %`);
      fact('Command grid falls', `${c.grid_falls} of ${c.grid_n}`);
      fact('Standing still under a command', fmt(c.standstill, 3) + ' of steps');
      fact('Policy std (mean)', fmt(c.std, 3));
      tbl.textContent = '';
      const cap = el('caption', {}, 'Course segments of this checkpoint (errors over each segment after its first second, as stored: 4 decimals)');
      const head = el('thead'), hr = el('tr');
      for (const [h, r] of [['Segment', 0], ['Command', 0], ['Speed error m/s', 1], ['Yaw-rate error rad/s', 1], ['Gait', 0], ['Stride Hz', 1]]) {
        hr.append(el('th', r ? {class: 'r'} : {}, h));
      }
      head.append(hr);
      const body = el('tbody');
      c.segs.forEach((s) => {
        const tr = el('tr');
        tr.append(el('td', {}, s.name), el('td', {}, cmdText(s.cmd)), el('td', {class: 'r'}, fmt(s.exy, 4)),
          el('td', {class: 'r'}, fmt(s.ewz, 4)), el('td', {}, s.gait === null ? 'fell' : s.gait), el('td', {class: 'r'}, fmt(s.stride, 2)));
        body.append(tr);
      });
      tbl.append(cap, head, body);
      const W = Math.max(260, Math.round(feetBox.clientWidth || 320));
      feetBox.textContent = ''; feetBox.append(footfall(c, W));
      const W2 = Math.max(260, Math.round(traces.clientWidth || 480));
      traces.textContent = '';
      traces.append(trace(c, 'vx', 0, 'vx (m/s): measured; command dashed', -0.6, 1.1, W2),
        trace(c, 'wz', 2, 'wz (rad/s): measured; command dashed', -0.3, 1.0, W2));
    }
    range.addEventListener('input', () => show(Number(range.value)));
    prev.addEventListener('click', () => show(Math.max(0, Number(range.value) - 1)));
    next.addEventListener('click', () => show(Math.min(N - 1, Number(range.value) + 1)));
    show(start);
  }

  document.addEventListener('DOMContentLoaded', () => {
    const root = document.getElementById('explorer');
    if (!root) return;
    fetch(root.dataset.src)
      .then((r) => { if (!r.ok) throw new Error(r.status + ' ' + r.statusText); return r.json(); })
      .then((data) => build(root, data))
      .catch((e) => { root.textContent = 'The explorer data could not be loaded (' + e.message + ').'; });
  });
})();
