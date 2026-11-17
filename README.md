# QuirkNet

A small MNIST classifier, trained natively on Apple silicon, whose carrier weights follow a
37×37 sign matrix. For the shipped model that matrix is a scannable QR code pointing at
**https://codetiger.in**.

**3,663 parameters · 97.25% MNIST · 0 sign errors · still matches after int8**

The trainer never sees a QR code. It takes `signs.txt` — 37 rows of `+` and `-` — and pins one
weight matrix to those signs while training the rest of the network around them. Producing the
signs (with a QR encoder, a drawing, or anything else) is outside the model.

## The trick

The network has one dense layer that maps 37 features to 37 features. Its weights are
parameterised as

```
W = S ⊙ sqrt(q² + f²)
```

where `S` is the sign matrix (+1 for a light cell, −1 for a dark one), `q` is trainable, and
`f = 0.02` is a magnitude floor.

- **Signs are fixed by construction.** The plotted sign map is bit-perfect; there is no
  error-correction budget to spend and no decoder tuning. `sign error 0.0000` in every run.
- **The floor keeps the sign alive through quantization.** At `f = 0` the optimizer silences
  disagreeing weights to ~1e-7, and int8 rounding turns them into zeros — the code breaks.
  At `f = 0.02` it survives 8-bit quantization with no accuracy cost.
- **Magnitudes are free**, so the layer still does real work.

Training is three phases:

1. **Free** — train normally.
2. **Project** — `q ← S ⊙ |q|` pins the signs to the matrix. Accuracy drops to chance for one
   step.
3. **Locked** — fine-tune with the constraint on. The optimizer silences weights whose natural
   sign disagrees with the matrix, and the network adapts around them.

The locked model is not a degraded copy of the free one. The locked phase recovers the
projection loss and reaches a better number than the free checkpoint it started from.

## Results

| parameters | accuracy | sign error |
|---:|---:|---:|
| 2,455 | 95.34% | 0.0000 |
| 2,987 | 96.14% | 0.0000 |
| **3,663** | **97.20%** | **0.0000** |
| 4,483 | 97.48% | 0.0000 |
| 5,447 | 97.81% | 0.0000 |
| 7,807 | 98.24% | 0.0000 |

The shipped model is the 3,663-parameter row at the knee of the curve, seed-picked at 97.25%.
The carrier is 1,369 of those parameters; the conv stack is 2,294.

The carrier survives transformations that preserve signs:

| transformation | accuracy | sign error | matches |
|---|---:|---:|---|
| float32 | 97.25% | 0.0000 | yes |
| float16 | 97.25% | 0.0000 | yes |
| int8 symmetric | 97.12% | 0.0000 | yes |
| 50% magnitude-sparsified carrier | 94.98% | 0.0000 | yes |
| weights permuted | — | — | no (by design) |

## Layout

```
Sources/QuirkNetCore/
  SignMatrix.swift  load, save and verify the +1/-1 carrier input
  MNIST.swift       IDX loader, normalisation, seeded RNG
  Model.swift       architecture, parameter specs, He init
  StegoNet.swift    MPSGraph training graph, sign lock, Adam, evaluation
  Forward.swift     pure-Swift reference forward pass
  Export.swift      base64 weight format
Sources/quirknet/
  main.swift        CLI: train, verify, robust, parity, golden
Web/
  index.html        draw-a-digit demo
  model.js          the entire inference pass, in ~80 lines
  app.js            canvas, preprocessing, weight viewer
  parity.mjs        Node check that JS and Swift agree
Tests/              sign-matrix round-trip, model-matches-signs
Model/              quirknet.json, sweep.csv
signs.txt           the 37x37 carrier input
```

## Reproduce

Requires macOS 14+ and Xcode.

```bash
./Scripts/fetch-mnist.sh

swift run -c release quirknet train --signs signs.txt \
  --free 12 --locked 30 --cosine --floor 0.02 --seed 4 \
  --out Model/quirknet.json

swift run -c release quirknet verify --model Model/quirknet.json --signs signs.txt --limit 10000
swift run -c release quirknet robust --model Model/quirknet.json --signs signs.txt
swift test
```

Everything runs on the M2 Pro GPU through MetalPerformanceShadersGraph. There is no Python,
no PyTorch, and no model-conversion step.

## The browser demo

```bash
cd Web
python3 -m http.server 8765
# open http://localhost:8765
```

Draw a digit, or press *Sample* for a real test image. The right panel is the carrier matrix,
rendered as a **signed inferno heatmap**: negative weights run from dark purple to black,
positive weights from orange to pale yellow, and the shade shows magnitude. One matrix, one
image — the code and the weight distribution in the same pixels.

A single continuous ramp does not survive binarisation: both jsQR and OpenCV fail. The palette
is split at `0.35` / `0.85`, so the dark and bright bands never overlap in luminance. That
split is what lets the colour come back while the QR still decodes at 8 px per module.

Press **Scan** for a full-screen, integer-scaled version on white. The inline 296 px canvas is
fine on a monitor, but a phone camera prefers the big one.

The forward pass is hand-written JavaScript (`Web/model.js`), not ONNX or TensorFlow.js, so the
article can point at the whole inference implementation. `node Web/parity.mjs` checks it
against the Swift reference: max probability difference ~4e-7, 16/16 argmax agreement.

## What this is, and isn't

This is a **displayed payload**, not covert steganography. The code is meant to be seen; that is
the demo. The interesting part is the cost: a random sign pattern removes about half of one
layer's usable capacity, and the network pays for it with sparsity rather than accuracy.

The code lives in the signs, which is why the heatmap can show magnitude as colour without
losing it. Any sign-preserving transformation preserves the code; permuting the weights
destroys it — which is exactly what you would want from a provenance mark, and exactly why the
"watermark" framing needs care.
