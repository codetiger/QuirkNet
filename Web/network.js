// The network as a node-link diagram: one column per layer, one node per
// channel or unit, each showing its output for the current drawing. Lines show
// how much each connection pushed the next node up (amber) or down (violet).
//
// Nodes are HTML laid over a canvas that draws the connections.

import { paint, activityColor, maxAbs, robustMax, CSS } from './viz.js';
import { denormalize } from './model.js';

const HEAD = 52; // room for the column titles
const ROW = 16; // vertical pitch of the 37-unit columns
const MIN_WIDTH = 900;

const RAISE = [252, 180, 30];
const LOWER = [178, 120, 255];

function mean(data, offset, count) {
  let sum = 0;
  for (let i = 0; i < count; i++) sum += data[offset + i];
  return sum / count;
}

function fmt(v) {
  if (Math.abs(v) < 0.005) return '0';
  return Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(1);
}

// Black or white text, whichever reads on the node's fill.
function inkFor([r, g, b]) {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 140 ? '#140b1f' : '#f7f1e6';
}

export function createNetwork(model, root) {
  const { arch, w } = model;
  const n = arch.carrier;
  const body = n * ROW;
  const height = HEAD + body + 18; // room for the last node's score

  root.style.height = `${height}px`;
  const canvas = document.createElement('canvas');
  canvas.className = 'net-lines';
  root.append(canvas);

  const columns = [
    { title: 'Input', sub: '28 × 28 pixels', count: 1, size: 84 },
    { title: 'Edges', sub: `${arch.c1} filters, 3 × 3`, count: arch.c1, size: 44 },
    { title: 'Strokes', sub: `${arch.c2} filters, 3 × 3`, count: arch.c2, size: 22 },
    { title: 'Features', sub: `${arch.c3} averages`, count: arch.c3, size: 13 },
    { title: 'QR layer', sub: `${(n * n).toLocaleString()} weights`, count: n, size: 13 },
    { title: 'Digits', sub: 'the vote', count: arch.classes, size: 34 },
  ];

  for (const col of columns) {
    col.head = document.createElement('div');
    col.head.className = 'net-head';
    col.head.innerHTML = `<strong>${col.title}</strong><span>${col.sub}</span>`;
    root.append(col.head);
    col.nodes = [];
  }

  function node(col, cls, title) {
    const el = document.createElement('div');
    el.className = `node ${cls}`;
    el.title = title;
    root.append(el);
    columns[col].nodes.push(el);
    return el;
  }

  // Input: the 28x28 image.
  const inputEl = node(0, 'node-map node-input', 'What the model sees, 28 × 28');
  const inputCanvas = document.createElement('canvas');
  inputCanvas.className = 'cells';
  inputEl.append(inputCanvas);

  // Edges and strokes: one map per filter, its mean output underneath.
  function mapNodes(col, count, label, cls) {
    const out = [];
    for (let c = 0; c < count; c++) {
      const el = node(col, `node-map ${cls}`, `${label} ${c + 1}`);
      const map = document.createElement('canvas');
      map.className = 'cells';
      const score = document.createElement('span');
      score.className = 'score';
      el.append(map, score);
      out.push({ el, map, score, label: `${label} ${c + 1}` });
    }
    return out;
  }
  const edges = mapNodes(1, arch.c1, 'Edge filter', 'node-edge');
  const strokes = mapNodes(2, arch.c2, 'Stroke filter', 'node-stroke');

  // Features and QR outputs: pills with the value printed inside.
  function pills(col, count, label) {
    const out = [];
    for (let i = 0; i < count; i++) out.push(node(col, 'node-pill', `${label} ${i + 1}`));
    return out;
  }
  const features = pills(3, arch.c3, 'Feature');
  const outputs = pills(4, n, 'QR layer output');

  // Digits.
  const digits = [];
  for (let d = 0; d < arch.classes; d++) {
    const el = node(5, 'node-digit', `Digit ${d}`);
    el.dataset.digit = d;
    el.innerHTML = `<span class="disc">${d}</span><span class="score"></span>`;
    digits.push(el);
  }

  // ---------------------------------------------------------------- layout

  let width = 0;
  const pos = columns.map(() => []); // per column: [{x, y, half}]

  function layout() {
    width = Math.max(MIN_WIDTH, root.clientWidth);
    const xs = [48, 0.19, 0.35, 0.53, 0.77, null].map((f, i) =>
      i === 0 ? f : f === null ? width - 96 : Math.round(f * width));
    columns.forEach((col, c) => {
      const x = xs[c];
      const pitch = body / col.count;
      col.head.style.left = `${x}px`;
      pos[c] = col.nodes.map((el, k) => {
        const y = HEAD + pitch * (k + 0.5);
        el.style.left = `${x}px`;
        el.style.top = `${y}px`;
        const half = c === 3 || c === 4 ? 19 : col.size / 2;
        return { x, y, half };
      });
    });

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
  }

  // ---------------------------------------------------------------- lines

  // Draws one layer's connections. To stay readable, each target node keeps
  // only its `keep` strongest incoming lines; `keepFor` can override per target.
  function drawGroup(ctx, from, to, strengths, keep, keepFor) {
    const per = to.length;
    const chosen = [];
    for (let target = 0; target < per; target++) {
      const k = keepFor ? keepFor(target) : keep;
      const incoming = [];
      for (let source = 0; source < from.length; source++) incoming.push(source * per + target);
      incoming.sort((a, b) => Math.abs(strengths[b]) - Math.abs(strengths[a]));
      chosen.push(...incoming.slice(0, k));
    }
    const max = robustMax(chosen.map((k) => strengths[k]), 0.95);
    if (!(max > 0)) return;
    chosen.sort((a, b) => Math.abs(strengths[a]) - Math.abs(strengths[b]));
    for (const k of chosen) {
      const s = strengths[k];
      const a = Math.min(1, Math.abs(s) / max);
      if (a < 0.04) continue;
      const p = from[Math.floor(k / per)];
      const q = to[k % per];
      const x1 = p.x + p.half;
      const x2 = q.x - q.half;
      const mid = (x1 + x2) / 2;
      const [r, g, b] = s >= 0 ? RAISE : LOWER;
      ctx.strokeStyle = `rgba(${r},${g},${b},${0.12 + 0.78 * a})`;
      ctx.lineWidth = 0.6 + 2.2 * a;
      ctx.beginPath();
      ctx.moveTo(x1, p.y);
      ctx.bezierCurveTo(mid, p.y, mid, q.y, x2, q.y);
      ctx.stroke();
    }
  }

  // Strength of each connection, stored source-major: k = source * targets + target.
  function strengths(t) {
    const s1 = new Float32Array(arch.c1);
    for (let c = 0; c < arch.c1; c++) s1[c] = mean(t.conv1.data, c * 784, 784);

    // A 3x3 filter between two maps acts roughly like its summed weights times
    // the source map's average.
    const p1 = t.pool1;
    const a1 = p1.side * p1.side;
    const s2 = new Float32Array(arch.c1 * arch.c2);
    for (let ic = 0; ic < arch.c1; ic++) {
      const m = mean(p1.data, ic * a1, a1);
      for (let oc = 0; oc < arch.c2; oc++) {
        let k = 0;
        for (let j = 0; j < 9; j++) k += w.conv2_w[(oc * arch.c1 + ic) * 9 + j];
        s2[ic * arch.c2 + oc] = m * k;
      }
    }

    // 1x1 filters: exact.
    const p2 = t.pool2;
    const a2 = p2.side * p2.side;
    const s3 = new Float32Array(arch.c2 * arch.c3);
    for (let ic = 0; ic < arch.c2; ic++) {
      const m = mean(p2.data, ic * a2, a2);
      for (let oc = 0; oc < arch.c3; oc++) s3[ic * arch.c3 + oc] = m * w.conv3_w[oc * arch.c2 + ic];
    }

    // The carrier: feature j times weight (j, i). These are the QR code's cells.
    const s4 = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) s4[j * n + i] = t.g[j] * w.carrier_w[j * n + i];
    }

    const s5 = new Float32Array(n * arch.classes);
    for (let i = 0; i < n; i++) {
      for (let o = 0; o < arch.classes; o++) s5[i * arch.classes + o] = t.z[i] * w.head_w[i * arch.classes + o];
    }
    return [s1, s2, s3, s4, s5];
  }

  // ---------------------------------------------------------------- update

  let last = null;
  let lastFocus = null;

  function pill(el, v, max) {
    const color = activityColor(v, max).map(Math.round);
    el.textContent = fmt(v);
    el.style.background = `rgb(${color})`;
    el.style.color = inkFor(color);
    el.classList.toggle('off', v <= 0);
  }

  function update(t, focus) {
    last = t;
    lastFocus = focus;
    if (!width) layout();
    const ctx = canvas.getContext('2d');
    const dpr = canvas.width / width;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (!t) {
      paint(inputCanvas, null, 28, 28, activityColor, 0);
      for (const e of edges) { paint(e.map, null, 28, 28, activityColor, 0); e.score.textContent = ''; }
      for (const e of strokes) { paint(e.map, null, 14, 14, activityColor, 0); e.score.textContent = ''; }
      for (const el of [...features, ...outputs]) {
        el.textContent = '';
        el.style.background = CSS.base;
        el.classList.remove('off');
      }
      for (const el of digits) {
        el.classList.remove('win', 'focus');
        el.querySelector('.score').textContent = '';
      }
      return;
    }

    paint(inputCanvas, t.image.map(denormalize), 28, 28, activityColor, 1);

    const c1 = t.conv1;
    const c1max = maxAbs(c1.data);
    edges.forEach((e, c) => {
      paint(e.map, c1.data, 28, 28, activityColor, c1max, c * 784);
      const v = mean(c1.data, c * 784, 784);
      e.score.textContent = fmt(v);
      e.el.title = `${e.label}: average output ${fmt(v)}`;
    });

    const c2 = t.conv2;
    const a2 = c2.side * c2.side;
    const c2max = maxAbs(c2.data);
    strokes.forEach((e, c) => {
      paint(e.map, c2.data, c2.side, c2.side, activityColor, c2max, c * a2);
      const v = mean(c2.data, c * a2, a2);
      e.score.textContent = fmt(v);
      e.el.title = `${e.label}: average output ${fmt(v)}`;
    });

    const gmax = maxAbs(t.g);
    features.forEach((el, j) => {
      pill(el, t.g[j], gmax);
      el.title = `Feature ${j + 1}: ${fmt(t.g[j])}. Feeds row ${j + 1} of the QR code.`;
    });
    const zmax = maxAbs(t.z);
    outputs.forEach((el, i) => {
      pill(el, t.z[i], zmax);
      el.title = t.z[i] > 0
        ? `QR layer output ${i + 1}: ${fmt(t.z[i])}. Column ${i + 1} of the QR code.`
        : `QR layer output ${i + 1}: came out negative, switched off.`;
    });

    const winner = t.probs.indexOf(Math.max(...t.probs));
    const d = focus ?? winner;
    digits.forEach((el, k) => {
      el.classList.toggle('win', k === winner);
      el.classList.toggle('focus', k === d && k !== winner);
      const p = t.probs[k];
      el.querySelector('.score').textContent = p >= 0.005 ? `${Math.round(p * 100)}%` : '';
      el.title = `Digit ${k}: score ${t.logits[k].toFixed(1)}, ${(p * 100).toFixed(1)}%`;
    });

    const [s1, s2, s3, s4, s5] = strengths(t);
    drawGroup(ctx, pos[0], pos[1], s1, 1);
    drawGroup(ctx, pos[1], pos[2], s2, 3);
    drawGroup(ctx, pos[2], pos[3], s3, 3);
    drawGroup(ctx, pos[3], pos[4], s4, 4);
    // Into the digits: everything for the focused digit, a hint for the rest.
    ctx.globalAlpha = 0.25;
    drawGroup(ctx, pos[4], pos[5], s5, 2, (target) => (target === d ? 0 : 2));
    ctx.globalAlpha = 1;
    drawGroup(ctx, pos[4], pos[5], s5, 0, (target) => (target === d ? n : 0));
  }

  new ResizeObserver(() => {
    const next = Math.max(MIN_WIDTH, root.clientWidth);
    if (next === width) return;
    layout();
    update(last, lastFocus);
  }).observe(root);

  layout();
  return { update };
}
