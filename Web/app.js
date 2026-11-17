import { parseModel, infer, normalize, argmax, decodeFloats } from './model.js';

const PAD = 280;
const GRID = 28;
const TARGET = 20;
const OFFSET = 4;

const pad = document.getElementById('pad');
const padCtx = pad.getContext('2d', { willReadFrequently: true });
const weightsCanvas = document.getElementById('weights');
const weightsCtx = weightsCanvas.getContext('2d');
const barsEl = document.getElementById('bars');
const topEl = document.getElementById('top');
const captionEl = document.getElementById('caption');
const statsEl = document.getElementById('stats');
const truthEl = document.getElementById('truth');

for (let d = 0; d < 10; d++) {
  const row = document.createElement('div');
  row.className = 'bar-row';
  row.innerHTML =
    `<span class="bar-label">${d}</span>` +
    `<div class="bar-track"><div class="bar-fill"></div></div>` +
    `<span class="bar-value">0%</span>`;
  barsEl.appendChild(row);
}

let model = null;
let golden = null;
let sampleIndex = 0;
let view = 'sign';

function clearPad() {
  padCtx.fillStyle = '#000';
  padCtx.fillRect(0, 0, PAD, PAD);
  truthEl.textContent = '';
}

function setBars(probs) {
  const rows = [...barsEl.children];
  let best = 0;
  for (let d = 0; d < 10; d++) {
    if (probs[d] > probs[best]) best = d;
  }
  for (let d = 0; d < 10; d++) {
    const row = rows[d];
    row.classList.toggle('top', d === best && probs[d] > 0.05);
    row.querySelector('.bar-fill').style.width = `${(probs[d] * 100).toFixed(1)}%`;
    row.querySelector('.bar-value').textContent = `${(probs[d] * 100).toFixed(0)}%`;
  }
  topEl.textContent = probs[best] > 0.05 ? String(best) : '—';
  topEl.classList.toggle('hit', probs[best] > 0.05);
}

function currentInput() {
  const { data } = padCtx.getImageData(0, 0, PAD, PAD);
  let minX = PAD, minY = PAD, maxX = -1, maxY = -1;
  for (let y = 0; y < PAD; y++) {
    for (let x = 0; x < PAD; x++) {
      if (data[(y * PAD + x) * 4] > 18) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) return null;

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const pixels = new Float32Array(GRID * GRID);

  if (Math.max(bw, bh) >= PAD * 0.55) {
    // The digit already fills the frame: downsample in place, exactly like the
    // 28x28 MNIST images the model was trained on. No recentring, no rescaling.
    const scale = PAD / GRID;
    for (let gy = 0; gy < GRID; gy++) {
      for (let gx = 0; gx < GRID; gx++) {
        let sum = 0;
        for (let y = gy * scale; y < (gy + 1) * scale; y++) {
          for (let x = gx * scale; x < (gx + 1) * scale; x++) {
            sum += data[(y * PAD + x) * 4];
          }
        }
        pixels[gy * GRID + gx] = sum / (scale * scale) / 255;
      }
    }
  } else {
    // A small drawing: crop, scale the long side to 20 px, centre it.
    const s = TARGET / Math.max(bw, bh, 1);
    const tw = bw * s;
    const th = bh * s;
    const offX = OFFSET + (TARGET - tw) / 2;
    const offY = OFFSET + (TARGET - th) / 2;
    for (let gy = 0; gy < GRID; gy++) {
      for (let gx = 0; gx < GRID; gx++) {
        const u0 = (gx - offX) / s;
        const v0 = (gy - offY) / s;
        const u1 = u0 + 1 / s;
        const v1 = v0 + 1 / s;
        if (u1 <= 0 || v1 <= 0 || u0 >= bw || v0 >= bh) continue;
        const x0 = minX + Math.max(0, u0);
        const x1 = minX + Math.min(bw, u1);
        const y0 = minY + Math.max(0, v0);
        const y1 = minY + Math.min(bh, v1);
        let sum = 0;
        let count = 0;
        for (let y = Math.floor(y0); y < Math.ceil(y1); y++) {
          for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
            sum += data[(y * PAD + x) * 4];
            count++;
          }
        }
        pixels[gy * GRID + gx] = count ? sum / count / 255 : 0;
      }
    }
  }
  return normalize(pixels);
}

let predictQueued = false;
function schedulePredict() {
  if (predictQueued) return;
  predictQueued = true;
  setTimeout(() => {
    predictQueued = false;
    predict();
  }, 45);
}

function predict() {
  if (!model) return;
  const input = currentInput();
  if (!input) {
    setBars(new Array(10).fill(0));
    return;
  }
  setBars(infer(model, input));
}

// ---------------------------------------------------------------- drawing

let drawing = false;
let last = null;

function point(event) {
  const rect = pad.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * PAD,
    y: ((event.clientY - rect.top) / rect.height) * PAD,
  };
}

function stroke(a, b) {
  padCtx.strokeStyle = '#fff';
  padCtx.lineWidth = 20;
  padCtx.lineCap = 'round';
  padCtx.lineJoin = 'round';
  padCtx.beginPath();
  padCtx.moveTo(a.x, a.y);
  padCtx.lineTo(b.x, b.y);
  padCtx.stroke();
}

pad.addEventListener('pointerdown', (event) => {
  drawing = true;
  pad.setPointerCapture(event.pointerId);
  last = point(event);
  stroke(last, { x: last.x + 0.01, y: last.y + 0.01 });
  schedulePredict();
});

pad.addEventListener('pointermove', (event) => {
  if (!drawing) return;
  const p = point(event);
  stroke(last, p);
  last = p;
  schedulePredict();
});

function endStroke() {
  if (!drawing) return;
  drawing = false;
  predict();
}

pad.addEventListener('pointerup', endStroke);
pad.addEventListener('pointercancel', endStroke);
pad.addEventListener('pointerleave', endStroke);

document.getElementById('clear').addEventListener('click', () => {
  clearPad();
  setBars(new Array(10).fill(0));
});

// ---------------------------------------------------------------- weights

const HEAT = [
  [0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
  [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164],
];

function heat(t) {
  const x = Math.max(0, Math.min(0.9999, t)) * (HEAT.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = HEAT[i];
  const b = HEAT[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

function signLayer(ctx, n, w) {
  const image = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const v = w[i] < 0 ? 0 : 255;
    image.data[i * 4] = v;
    image.data[i * 4 + 1] = v;
    image.data[i * 4 + 2] = v;
    image.data[i * 4 + 3] = 255;
  }
  return image;
}

function renderWeights() {
  if (!model) return;
  const n = model.arch.qr;
  const w = model.w.qr_w;
  if (view === 'sign') {
    weightsCtx.putImageData(signLayer(weightsCtx, n, w), 0, 0);
    return;
  }
  const image = weightsCtx.createImageData(n, n);
  let max = 0;
  for (let i = 0; i < n * n; i++) max = Math.max(max, Math.abs(w[i]));
  for (let i = 0; i < n * n; i++) {
    const [r, g, b] = heat(Math.abs(w[i]) / max);
    image.data[i * 4] = r;
    image.data[i * 4 + 1] = g;
    image.data[i * 4 + 2] = b;
    image.data[i * 4 + 3] = 255;
  }
  weightsCtx.putImageData(image, 0, 0);
}

function updateCaption() {
  const qr = model.qr;
  if (view === 'sign') {
    captionEl.innerHTML =
      `Each pixel is one weight: black = negative, white = positive. ` +
      `${qr.size * qr.size} data modules plus a 4-module quiet zone — ` +
      `${qr.padded * qr.padded} weights, zero module errors.`;
  } else {
    captionEl.innerHTML =
      `The same ${qr.padded * qr.padded} numbers, plotted raw. This view is intentionally ` +
      `not a QR — the code lives in the signs, not the magnitudes. ` +
      `Press <strong>Scan</strong> or switch to <strong>sign(W)</strong> to scan it.`;
  }
}

document.querySelectorAll('.tabs button').forEach((button) => {
  button.addEventListener('click', () => {
    view = button.dataset.view;
    document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b === button));
    renderWeights();
    updateCaption();
  });
});

document.getElementById('download').addEventListener('click', () => {
  const n = model.arch.qr;
  const small = document.createElement('canvas');
  small.width = n;
  small.height = n;
  const sctx = small.getContext('2d');
  sctx.putImageData(signLayer(sctx, n, model.w.qr_w), 0, 0);

  const scale = 12;
  const big = document.createElement('canvas');
  big.width = n * scale;
  big.height = n * scale;
  const bctx = big.getContext('2d');
  bctx.imageSmoothingEnabled = false;
  bctx.fillStyle = '#fff';
  bctx.fillRect(0, 0, big.width, big.height);
  bctx.drawImage(small, 0, 0, big.width, big.height);

  big.toBlob((blob) => {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'quirknet-weights.png';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  });
});

// ---------------------------------------------------------------- scan mode

const overlay = document.getElementById('overlay');
const scanCanvas = document.getElementById('scanCanvas');
const scanCtx = scanCanvas.getContext('2d');

function layoutScan() {
  if (!model) return;
  const n = model.arch.qr;
  scanCanvas.width = n;
  scanCanvas.height = n;
  scanCtx.putImageData(signLayer(scanCtx, n, model.w.qr_w), 0, 0);
  // Integer pixels per module, so the code never lands on half pixels.
  const viewport = window.visualViewport;
  const vw = viewport ? viewport.width : document.documentElement.clientWidth;
  const vh = viewport ? viewport.height : document.documentElement.clientHeight;
  const max = Math.min(vw, vh) * 0.78;
  const scale = Math.max(3, Math.floor(max / n));
  scanCanvas.style.width = `${scale * n}px`;
  scanCanvas.style.height = `${scale * n}px`;
}

function openScan() {
  if (!model) return;
  overlay.hidden = false;
  layoutScan();
  requestAnimationFrame(layoutScan);
}

function closeScan() {
  overlay.hidden = true;
}

document.getElementById('scan').addEventListener('click', openScan);
document.getElementById('closeScan').addEventListener('click', closeScan);
overlay.addEventListener('click', (event) => {
  if (event.target === overlay) closeScan();
});
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') closeScan();
});
window.addEventListener('resize', () => {
  if (!overlay.hidden) layoutScan();
});

// ---------------------------------------------------------------- samples

function drawSample(pixels) {
  const image = padCtx.createImageData(PAD, PAD);
  const scale = PAD / GRID;
  for (let y = 0; y < PAD; y++) {
    for (let x = 0; x < PAD; x++) {
      const sx = Math.floor(x / scale);
      const sy = Math.floor(y / scale);
      const raw = pixels[sy * GRID + sx] * 0.3081 + 0.1307;
      const v = Math.max(0, Math.min(1, raw)) * 255;
      const i = (y * PAD + x) * 4;
      image.data[i] = v;
      image.data[i + 1] = v;
      image.data[i + 2] = v;
      image.data[i + 3] = 255;
    }
  }
  padCtx.putImageData(image, 0, 0);
}

document.getElementById('sample').addEventListener('click', () => {
  if (!golden) return;
  const sample = golden.samples[sampleIndex % golden.samples.length];
  sampleIndex++;
  drawSample(decodeFloats(sample.image));
  predict();
  truthEl.textContent = `Test-set sample, true label ${sample.label}.`;
});

// ---------------------------------------------------------------- boot

async function boot() {
  const [modelData, goldenData] = await Promise.all([
    fetch('model.json').then((r) => r.json()),
    fetch('golden.json').then((r) => r.json()),
  ]);
  model = parseModel(modelData);
  golden = goldenData;

  const qr = model.qr;
  statsEl.textContent =
    `${model.params.toLocaleString()} parameters · ` +
    `${(model.accuracy * 100).toFixed(1)}% MNIST · ` +
    `QR v${qr.version}-${qr.correctionLevel} · ` +
    `${qr.padded * qr.padded} carrier weights`;

  weightsCanvas.width = model.arch.qr;
  weightsCanvas.height = model.arch.qr;

  const requested = new URLSearchParams(location.search).get('view');
  if (requested === 'mag' || requested === 'sign') {
    view = requested;
    document.querySelectorAll('.tabs button').forEach((b) => {
      b.classList.toggle('active', b.dataset.view === requested);
    });
  }

  renderWeights();
  updateCaption();

  drawSample(decodeFloats(golden.samples[0].image));
  predict();
  truthEl.textContent = `Test-set sample, true label ${golden.samples[0].label}.`;

  if (new URLSearchParams(location.search).get('scan') === '1') openScan();
}

boot().catch((error) => {
  console.error(error);
  captionEl.textContent = `Could not load the model: ${error.message}`;
});
