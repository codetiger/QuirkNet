# QuirkNet

A small neural network that recognizes handwritten digits while hiding a scannable QR code inside its own weights.

**Try the live demo:** [codetiger.github.io/QuirkNet](https://codetiger.github.io/QuirkNet/)

Draw a digit from 0 to 9 and watch the network classify it layer by layer. One of those layers is a 37×37 weight matrix whose values form a working QR code pointing to [codetiger.in](https://codetiger.in). You can point your phone camera at the weight heatmap on the page and scan it.

- **3,663 parameters** (1,369 in the 37×37 carrier layer, 2,294 in the rest of the network)
- **97.25% accuracy** on the MNIST test set
- **0 sign errors** across all 1,369 carrier weights
- **Survives int8 quantization** with the QR code intact

## The idea

Every weight in a neural network has two parts: a sign (`+` or `-`) and a magnitude (how large it is). QuirkNet locks the signs of one dense layer to match a target black-and-white image, then lets gradient descent choose the magnitudes and train the rest of the network around them.

The trainer knows nothing about QR codes. It reads a square grid of `+` and `-` characters from [`signs.txt`](signs.txt), builds a matching `N×N` layer, and trains an MNIST classifier with those signs fixed. You can swap `signs.txt` for any square black-and-white image (another QR code, a logo, or pixel art) using `+`/`-`, `1`/`0`, or `#`/`.`.

## How it works

The network is a small CNN: two 3×3 conv + max-pool layers (`8` and `16` channels), a 1×1 conv to `N` channels with global average pooling, one `N×N` dense layer (the carrier), and a 10-class linear head.

During locked training, the carrier weights `W` use this parameterization:

```text
W = S ⊙ sqrt(q² + f²)
```

- `S` is the target `+1` / `-1` matrix from `signs.txt`. Because `sqrt(q² + f²)` is positive for every `q`, each weight keeps its target sign by construction.
- `q` is the trainable parameter that controls each weight's magnitude.
- `f = 0.02` is a magnitude floor. Without a floor, the optimizer shrinks disagreeing weights close to zero, and 8-bit quantization rounds them to `0`, breaking the image. With `f = 0.02`, the signs survive float16 and int8 rounding.

Training runs in two stages:

1. **Free training (12 epochs):** Train all weights with no sign constraint so the network learns digits first.
2. **Sign lock (30 epochs):** Flip the carrier weights onto the target signs (`q ← S ⊙ |q|`) and fine-tune with the lock active. Accuracy drops to chance right after the flip, then recovers and ends higher than the free checkpoint.

## What survives (and what breaks)

Because the image lives in the weight signs, any operation that preserves signs keeps the code readable. Operations that shuffle weights destroy it.

Running `quirknet robust` on the shipped model:

| Transformation | MNIST accuracy | Sign error | Pattern matches |
|---|---:|---:|---|
| float32 (original) | 97.25% | 0.0000 | yes |
| float16 | 97.25% | 0.0000 | yes |
| int8 symmetric | 97.12% | 0.0000 | yes |
| Smallest 50% of carrier weights shrunk to ±0.001 | 94.98% | 0.0000 | yes |
| Permuted weights | — | — | no |

## Honest caveats

- **Visible payload, meant to be seen.** This project demonstrates that a working model can carry an exact binary image in its weights without losing accuracy. Anyone inspecting the weight matrix will spot the pattern right away, so treat this as a visual demo rather than covert steganography.
- **Easy to strip if you try.** Permuting the rows or columns of the carrier layer (and matching the adjacent layers) produces an identical function while scrambling the image.
- **Toy scale.** MNIST is forgiving. A 3,663-parameter CNN has enough slack in its other layers to work around fixed signs in one 37×37 matrix.

## Run it yourself

Training runs on Apple GPU hardware through Swift and `MetalPerformanceShadersGraph` (macOS 14+ and Xcode). There is no Python or PyTorch dependency.

```bash
# 1. Download MNIST into Data/
./Scripts/fetch-mnist.sh

# 2. Train the model and write Web/model.json
swift run -c release quirknet train --signs signs.txt \
  --free 12 --locked 30 --cosine --floor 0.02 --seed 4

# 3. Check accuracy, sign error, and quantization robustness
swift run -c release quirknet verify
swift run -c release quirknet robust

# 4. Run unit tests and check Swift/JS inference parity
swift run -c release quirknet golden
swift test
node Web/parity.mjs
```

To hide your own image, replace `signs.txt` with any square grid of `+`/`-` (or `#`/`.`, `1`/`0`) and run `quirknet train --signs your-image.txt`.

### Local browser demo

The demo in `Web/` runs the full forward pass in ~140 lines of plain JavaScript (`Web/model.js`) with no ML framework.

```bash
cd Web
python3 -m http.server 8765
# open http://localhost:8765
```

## Project layout

```text
signs.txt                  37×37 target sign grid (+ and -)
Sources/QuirkNetCore/
  SignMatrix.swift         Load and validate square sign grids
  MNIST.swift              IDX loader, normalization, seeded RNG
  Model.swift              Network architecture and He init
  Trainer.swift            MPSGraph training loop, sign lock, Adam
  Forward.swift            Pure-Swift reference forward pass
  Export.swift             JSON + base64 weight serialization
Sources/quirknet/
  main.swift               CLI (train, verify, robust, golden)
Tests/                     Sign parsing, serialization, and model checks
Web/                       Static browser demo and JS inference engine
Scripts/fetch-mnist.sh     Downloads MNIST into Data/
```
