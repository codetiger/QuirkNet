import { parseModel, trace, normalize, denormalize, decodeFloats } from './model.js';
import { createSteps } from './viz.js';
import { createNetwork } from './network.js';

const PAD = 280;
const GRID = 28;
const TARGET = 20;
const OFFSET = 4;

const $ = (id) => document.getElementById(id);

const pad = $('pad');
const padCtx = pad.getContext('2d', { willReadFrequently: true });
const barsEl = $('bars');
const verdictEl = $('verdict');
const detailEl = $('detail');
const confidenceEl = $('confidence');
const meterFillEl = $('meterFill');
const confidenceTextEl = $('confidenceText');
const padHintEl = $('padHint');
const howNoteEl = $('howNote');
const statsEl = $('stats');

// Below this the answer is phrased as a guess rather than a reading.
const SURE = 0.6;

for (let d = 0; d < 10; d++) {
  const bar = document.createElement('div');
  bar.className = 'bar';
  bar.dataset.digit = d;
  bar.innerHTML =
    `<span class="bar-pct"></span>` +
    `<div class="bar-track"><div class="bar-fill"></div></div>` +
    `<span class="bar-label">${d}</span>`;
  barsEl.appendChild(bar);
}

let model = null;
let golden = null;
let steps = null;
let network = null;
let sampleIndex = 0;
// The test image currently on the pad, or null once the user has drawn.
let sample = null;
// The latest forward pass, and the digit the user is pointing at (null: the winner).
let current = null;
let focus = null;

function clearPad() {
  padCtx.fillStyle = '#000';
  padCtx.fillRect(0, 0, PAD, PAD);
  sample = null;
  padHintEl.hidden = false;
}

// ---------------------------------------------------------------- result

function showResult(t) {
  const bars = [...barsEl.children];
  if (!t) {
    bars.forEach((bar) => {
      bar.classList.remove('top', 'focus');
      bar.querySelector('.bar-fill').style.height = '0%';
      bar.querySelector('.bar-pct').textContent = '';
    });
    verdictEl.textContent = 'Waiting for a digit';
    confidenceEl.hidden = true;
    detailEl.textContent = 'Draw one on the black square, or try a test image.';
    barsEl.setAttribute('aria-label', 'No prediction yet');
    howNoteEl.textContent = 'Draw a digit to watch the network light up.';
    return;
  }

  const probs = t.probs;
  const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]);
  const [best, second] = order;
  bars.forEach((bar, d) => {
    const p = probs[d];
    bar.classList.toggle('top', d === best);
    bar.classList.toggle('focus', d === focus && d !== best);
    bar.querySelector('.bar-fill').style.height = `${(p * 100).toFixed(1)}%`;
    bar.querySelector('.bar-pct').textContent = p >= 0.01 ? `${Math.round(p * 100)}%` : '';
  });
  barsEl.setAttribute(
    'aria-label',
    order.slice(0, 3).map((d) => `${d}: ${Math.round(probs[d] * 100)}%`).join(', '),
  );

  const pct = Math.round(probs[best] * 100);
  const sure = probs[best] >= SURE;
  verdictEl.innerHTML = sure
    ? `It’s a <span class="digit">${best}</span>`
    : `<span class="unsure">Maybe</span> <span class="digit">${best}</span>`;

  confidenceEl.hidden = false;
  meterFillEl.style.width = `${probs[best] * 100}%`;
  meterFillEl.classList.toggle('unsure', !sure);
  const runnerUp = Math.round(probs[second] * 100);
  confidenceTextEl.textContent =
    `${pct}% sure. Next best: ${second}` + (runnerUp >= 1 ? ` at ${runnerUp}%.` : ', under 1%.');

  if (sample) {
    const right = best === sample.label;
    detailEl.innerHTML =
      `A real test image labelled ${sample.label}. ` +
      (right
        ? `<span class="right">The model got it right.</span>`
        : `<span class="wrong">The model got it wrong.</span>`);
  } else {
    detailEl.textContent = sure ? '' : 'Try drawing it larger, or more like a printed digit.';
  }
  howNoteEl.textContent = 'Everything below is your drawing, updated as you draw.';
}

function render() {
  showResult(current);
  steps?.update(current, focus);
  network?.update(current, focus);
}

function setFocus(d) {
  if (focus === d) return;
  focus = d;
  if (current) render();
}

// ---------------------------------------------------------------- preprocessing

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
  current = input ? trace(model, input) : null;
  render();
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
  if (!model) return;
  // Drawing over a test image would mix the two; start fresh instead.
  if (sample) clearPad();
  padHintEl.hidden = true;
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
  current = null;
  render();
});

// Point at a digit, in the result or the vote, to see where its support comes from.
function hoverDigits(container, selector) {
  container.addEventListener('pointerover', (event) => {
    const el = event.target.closest(selector);
    if (el) setFocus(Number(el.dataset.digit));
  });
  container.addEventListener('pointerleave', () => setFocus(null));
}

// ---------------------------------------------------------------- samples

function drawSample(pixels) {
  const image = padCtx.createImageData(PAD, PAD);
  const scale = PAD / GRID;
  for (let y = 0; y < PAD; y++) {
    for (let x = 0; x < PAD; x++) {
      const sx = Math.floor(x / scale);
      const sy = Math.floor(y / scale);
      const raw = denormalize(pixels[sy * GRID + sx]);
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

function showSample() {
  if (!golden) return;
  const next = golden.samples[sampleIndex % golden.samples.length];
  sampleIndex++;
  drawSample(decodeFloats(next.image));
  sample = next;
  padHintEl.hidden = true;
  predict();
}

$('sample').addEventListener('click', showSample);

// ---------------------------------------------------------------- boot

async function boot() {
  const [modelData, goldenData] = await Promise.all([
    fetch('model.json').then((r) => r.json()),
    fetch('golden.json').then((r) => r.json()),
  ]);
  model = parseModel(modelData);
  golden = goldenData;

  statsEl.textContent =
    `${model.params.toLocaleString()} parameters, ` +
    `${(model.accuracy * 100).toFixed(1)}% accurate on MNIST. ` +
    `Runs entirely in your browser.`;

  network = createNetwork(model, $('net'));
  steps = createSteps(model, {
    qr: $('vQR'),
    g: $('vG'),
    contrib: $('vContrib'),
    z: $('vZ'),
    support: $('vSupport'),
    supportDigit: $('supportDigit'),
    vote: $('vVote'),
  });
  hoverDigits(barsEl, '.bar');
  hoverDigits($('vVote'), '.vote-row');
  hoverDigits($('net'), '.node-digit');

  clearPad();
  render();
}

boot().catch((error) => {
  console.error(error);
  verdictEl.textContent = 'The model didn’t load';
  detailEl.textContent = `${error.message}. Reload the page to try again.`;
});
