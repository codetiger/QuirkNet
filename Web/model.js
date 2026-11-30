// QuirkNet inference — the whole forward pass, in about 100 lines.
// Mirrors Sources/QuirkNetCore/Forward.swift exactly.

export const MNIST_MEAN = 0.1307;
export const MNIST_STD = 0.3081;

/** base64 -> Float32Array (little-endian) */
export function decodeFloats(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function parseModel(raw) {
  const w = {};
  for (const [name, b64] of Object.entries(raw.weights)) w[name] = decodeFloats(b64);
  return { ...raw, w };
}

/** 784 floats in [0,1] -> the normalisation the model was trained with */
export function normalize(pixels) {
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) out[i] = (pixels[i] - MNIST_MEAN) / MNIST_STD;
  return out;
}

/** The inverse of normalize, for display. */
export function denormalize(value) {
  return value * MNIST_STD + MNIST_MEAN;
}

function conv(input, inCh, outCh, side, k, pad, weight, bias) {
  const os = side + 2 * pad - k + 1;
  const out = new Float32Array(outCh * os * os);
  for (let oc = 0; oc < outCh; oc++) {
    const wBase = oc * inCh * k * k;
    for (let y = 0; y < os; y++) {
      for (let x = 0; x < os; x++) {
        let sum = bias[oc];
        for (let ic = 0; ic < inCh; ic++) {
          const inBase = ic * side * side;
          const wcBase = wBase + ic * k * k;
          for (let ky = 0; ky < k; ky++) {
            const iy = y + ky - pad;
            if (iy < 0 || iy >= side) continue;
            for (let kx = 0; kx < k; kx++) {
              const ix = x + kx - pad;
              if (ix < 0 || ix >= side) continue;
              sum += input[inBase + iy * side + ix] * weight[wcBase + ky * k + kx];
            }
          }
        }
        out[(oc * os + y) * os + x] = sum > 0 ? sum : 0;
      }
    }
  }
  return { data: out, side: os, channels: outCh };
}

function maxPool(input, channels, side) {
  const os = side >> 1;
  const out = new Float32Array(channels * os * os);
  for (let c = 0; c < channels; c++) {
    const inBase = c * side * side;
    const outBase = c * os * os;
    for (let y = 0; y < os; y++) {
      for (let x = 0; x < os; x++) {
        let m = -Infinity;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            m = Math.max(m, input[inBase + (y * 2 + dy) * side + (x * 2 + dx)]);
          }
        }
        out[outBase + y * os + x] = m;
      }
    }
  }
  return { data: out, side: os, channels };
}

function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

/**
 * image: Float32Array(784), normalized. Runs the forward pass and keeps every
 * intermediate, so the page can show how the answer was reached.
 */
export function trace(model, image) {
  const { arch, w } = model;

  const conv1 = conv(image, 1, arch.c1, 28, 3, 1, w.conv1_w, w.conv1_b);
  const pool1 = maxPool(conv1.data, conv1.channels, conv1.side);

  const conv2 = conv(pool1.data, arch.c1, arch.c2, pool1.side, 3, 1, w.conv2_w, w.conv2_b);
  const pool2 = maxPool(conv2.data, conv2.channels, conv2.side);

  const conv3 = conv(pool2.data, arch.c2, arch.c3, pool2.side, 1, 0, w.conv3_w, w.conv3_b);

  const g = new Float32Array(arch.c3);
  for (let ch = 0; ch < arch.c3; ch++) {
    let sum = 0;
    for (let i = 0; i < 49; i++) sum += conv3.data[ch * 49 + i];
    g[ch] = sum / 49;
  }

  // The carrier layer. Its signs are the code; its magnitudes are the model.
  // Row j of the matrix multiplies feature g[j]; column i produces z[i].
  const z = new Float32Array(arch.carrier);
  for (let i = 0; i < arch.carrier; i++) {
    let sum = w.carrier_b[i];
    for (let j = 0; j < arch.carrier; j++) sum += g[j] * w.carrier_w[j * arch.carrier + i];
    z[i] = sum > 0 ? sum : 0;
  }

  const logits = new Float32Array(arch.classes);
  for (let o = 0; o < arch.classes; o++) {
    let sum = w.head_b[o];
    for (let i = 0; i < arch.carrier; i++) sum += z[i] * w.head_w[i * arch.classes + o];
    logits[o] = sum;
  }

  return { image, conv1, pool1, conv2, pool2, conv3, g, z, logits, probs: softmax(logits) };
}

/** image: Float32Array(784), normalized. Returns probabilities (10). */
export function infer(model, image) {
  return trace(model, image).probs;
}

export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}
