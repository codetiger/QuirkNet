// Palettes and painters shared by the page, plus the QR close-up and the vote.
// Plain canvases: one canvas pixel per value, scaled up by CSS with pixelated
// rendering.

// ---------------------------------------------------------------- palettes

// An inferno-style signed heatmap for weights. The sign chooses which half of
// the palette a weight may use: negatives run from dark purple to black,
// positives from orange to pale yellow. The halves are separated on the
// luminance axis, which is what keeps the QR code decodable.
const INFERNO = [
  [0, 0, 4], [22, 11, 57], [66, 10, 104], [106, 23, 110], [147, 38, 103], [188, 55, 84],
  [221, 81, 58], [243, 120, 25], [252, 165, 10], [246, 215, 70], [252, 255, 164],
];
const NEGATIVE_ZERO = 0.35;
const POSITIVE_ZERO = 0.85;

// Activity (never negative) rises from the page background to amber to pale.
const ACTIVITY = [[30, 19, 46], [96, 34, 72], [190, 72, 42], [246, 140, 20], [252, 205, 90], [252, 255, 190]];

// Contributions and votes: violet lowers, amber raises, background is zero.
const BASE = [30, 19, 46];
const LOWER = [178, 120, 255];
const RAISE = [252, 180, 30];

function ramp(stops, t) {
  const x = Math.max(0, Math.min(0.9999, t)) * (stops.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

function mix(a, b, t) {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

export function weightColor(v, max) {
  const t = max > 0 ? Math.min(1, Math.abs(v) / max) : 0;
  return ramp(INFERNO, v < 0 ? NEGATIVE_ZERO * (1 - t) : POSITIVE_ZERO + (1 - POSITIVE_ZERO) * t);
}

export function activityColor(v, max) {
  return ramp(ACTIVITY, max > 0 ? Math.sqrt(Math.max(0, v) / max) : 0);
}

export function signedColor(v, max) {
  const t = max > 0 ? Math.min(1, Math.abs(v) / max) : 0;
  return mix(BASE, v < 0 ? LOWER : RAISE, Math.sqrt(t));
}

export const CSS = {
  base: `rgb(${BASE})`,
  lower: `rgb(${LOWER})`,
  raise: `rgb(${RAISE})`,
};

export function maxAbs(values, from = 0, to = values.length) {
  let m = 0;
  for (let i = from; i < to; i++) m = Math.max(m, Math.abs(values[i]));
  return m;
}

/** Like maxAbs, but ignores the top few values so one outlier can't wash out the rest. */
export function robustMax(values, q = 0.97) {
  const abs = Array.from(values, Math.abs).sort((a, b) => a - b);
  return abs[Math.min(abs.length - 1, Math.floor(q * abs.length))] || maxAbs(values);
}

/** Paints a w x h block of `values` (starting at `offset`) into `canvas`. */
export function paint(canvas, values, w, h, color, max, offset = 0) {
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const [r, g, b] = color(values ? values[offset + i] : 0, max);
    image.data[i * 4] = r;
    image.data[i * 4 + 1] = g;
    image.data[i * 4 + 2] = b;
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

// ---------------------------------------------------------------- QR close-up and vote

export function createSteps(model, els) {
  const { arch, w } = model;
  const n = arch.carrier;

  // The plain weights. They never change.
  paint(els.qr, w.carrier_w, n, n, weightColor, maxAbs(w.carrier_w));

  // Step 6: one row per digit.
  const voteRows = [];
  for (let d = 0; d < arch.classes; d++) {
    const row = document.createElement('div');
    row.className = 'vote-row';
    row.dataset.digit = d;
    row.innerHTML =
      `<span class="vote-digit">${d}</span>` +
      `<div class="vote-track"><div class="vote-zero"></div><div class="vote-fill"></div></div>` +
      `<span class="vote-value"></span>`;
    els.vote.append(row);
    voteRows.push(row);
  }

  const contrib = new Float32Array(n * n);
  const support = new Float32Array(n);

  /** Draws the QR close-up and the vote for one trace, or the idle state for null. */
  function update(t, focus) {
    if (!t) {
      paint(els.g, null, 1, n, activityColor, 0);
      paint(els.contrib, null, n, n, signedColor, 0);
      paint(els.z, null, n, 1, activityColor, 0);
      paint(els.support, null, n, 1, signedColor, 0);
      voteRows.forEach((row) => {
        row.classList.remove('focus', 'win');
        row.querySelector('.vote-fill').style.cssText = 'width:0';
        row.querySelector('.vote-value').textContent = '';
      });
      els.supportDigit.textContent = 'the winning digit';
      return;
    }

    // Step 5: feature j times row j of the carrier.
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) contrib[j * n + i] = t.g[j] * w.carrier_w[j * n + i];
    }
    const cmax = robustMax(contrib);
    paint(els.g, t.g, 1, n, activityColor, maxAbs(t.g));
    paint(els.contrib, contrib, n, n, signedColor, cmax);
    // Dim the columns the ReLU switched off.
    const ctx = els.contrib.getContext('2d');
    ctx.fillStyle = 'rgba(20, 11, 31, 0.72)';
    for (let i = 0; i < n; i++) if (t.z[i] <= 0) ctx.fillRect(i, 0, 1, n);
    paint(els.z, t.z, n, 1, activityColor, maxAbs(t.z));

    // Step 6.
    const winner = t.probs.indexOf(Math.max(...t.probs));
    const d = focus ?? winner;
    for (let i = 0; i < n; i++) support[i] = t.z[i] * w.head_w[i * arch.classes + d];
    paint(els.support, support, n, 1, signedColor, robustMax(support, 0.9));
    els.supportDigit.textContent = d === winner ? `the winning digit, ${d}` : `digit ${d}`;

    const lmax = maxAbs(t.logits);
    voteRows.forEach((row, k) => {
      const v = t.logits[k];
      const pct = lmax > 0 ? (Math.abs(v) / lmax) * 50 : 0;
      const fill = row.querySelector('.vote-fill');
      fill.style.cssText =
        `width:${pct}%;` +
        (v >= 0 ? 'left:50%;' : `left:${50 - pct}%;`) +
        `background:${v >= 0 ? CSS.raise : CSS.lower}`;
      row.querySelector('.vote-value').textContent = v.toFixed(1);
      row.classList.toggle('win', k === winner);
      row.classList.toggle('focus', k === d);
    });
  }

  return { update, voteRows };
}
