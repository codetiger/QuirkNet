import Foundation
import QuirkNetCore

setvbuf(stdout, nil, _IONBF, 0)

// MARK: - Tiny argument parser

func usage() {
    print("""
    quirknet — a CNN whose weights are a QR code

    usage:
      quirknet qr     --payload <url> [--out <png>] [--ascii]
      quirknet train  [--url <url>] [--free 5] [--locked 8] [--lr 0.002]
                      [--seed 1] [--c1 8] [--c2 16] [--out Model/quirknet.json]
                      [--limit N] [--augment]
      quirknet verify --model Model/quirknet.json [--limit 1000]
    """)
}

struct Flags {
    var values: [String: String] = [:]

    init(_ args: ArraySlice<String>) {
        var i = args.startIndex
        while i < args.endIndex {
            let a = args[i]
            if a.hasPrefix("--") {
                let key = String(a.dropFirst(2))
                if i + 1 < args.endIndex, !args[i + 1].hasPrefix("--") {
                    values[key] = args[i + 1]
                    i += 2
                } else {
                    values[key] = "true"
                    i += 1
                }
            } else {
                i += 1
            }
        }
    }

    func string(_ key: String, _ fallback: String) -> String { values[key] ?? fallback }
    func int(_ key: String, _ fallback: Int) -> Int { values[key].flatMap(Int.init) ?? fallback }
    func double(_ key: String, _ fallback: Double) -> Double { values[key].flatMap(Double.init) ?? fallback }
    func flag(_ key: String) -> Bool { values[key] == "true" }
}

let args = CommandLine.arguments.dropFirst()
guard let command = args.first else { usage(); exit(1) }
let flags = Flags(args.dropFirst())

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func png(_ qr: QRCode, to path: String, scale: Int = 10) {
    guard let data = qr.pngData(scale: scale) else { fail("could not render PNG") }
    try? FileManager.default.createDirectory(
        atPath: (path as NSString).deletingLastPathComponent,
        withIntermediateDirectories: true
    )
    try! data.write(to: URL(fileURLWithPath: path))
}

func ascii(_ qr: QRCode) {
    let n = qr.paddedSize
    for y in 0..<n {
        var line = ""
        for x in 0..<n {
            line += qr.isDark(x: x - qr.quietZone, y: y - qr.quietZone) ? "██" : "  "
        }
        print(line)
    }
}

// MARK: - Commands

switch command {

case "qr":
    let payload = flags.string("payload", "https://codetiger.in")
    do {
        let qr = try QRGenerator.make(payload: payload)
        print("payload:  \(qr.payload)")
        print("version:  \((qr.size - 17) / 4)   modules: \(qr.size)x\(qr.size)   padded: \(qr.paddedSize)x\(qr.paddedSize)")
        print("decoded:  \(qr.decodePayload() ?? "FAILED")")
        let out = flags.string("out", "Model/qr.png")
        png(qr, to: out)
        print("png:      \(out)")
        if flags.flag("ascii") { ascii(qr) }
    } catch {
        fail("qr: \(error)")
    }

case "train":
    let url = flags.string("url", "https://codetiger.in")
    let seed = flags.int("seed", 1)
    let freeEpochs = flags.int("free", 5)
    let lockedEpochs = flags.int("locked", 8)
    let limit = flags.values["limit"].flatMap(Int.init)
    let augment = flags.flag("augment")
    let noOpt = flags.flag("no-opt")
    let delayMs = flags.int("delay-ms", 0)
    let outPath = flags.string("out", "Model/quirknet.json")

    let qr: QRCode
    do { qr = try QRGenerator.make(payload: url) } catch { fail("qr: \(error)") }

    var arch = Arch(
        c1: flags.int("c1", 8),
        c2: flags.int("c2", 16),
        c3: qr.paddedSize,
        qr: qr.paddedSize
    )
    arch.c3 = arch.qr

    print("QuirkNet — \(url)")
    print("QR v\((qr.size - 17) / 4) · \(qr.size)x\(qr.size) · padded \(qr.paddedSize)x\(qr.paddedSize)")
    print("arch: c1=\(arch.c1) c2=\(arch.c2) c3=\(arch.c3) qr=\(arch.qr)  params=\(arch.totalParams)")

    let fullTrain: MNIST
    let testData: MNIST
    do {
        fullTrain = try MNIST.load(
            imagesPath: "Data/train-images-idx3-ubyte",
            labelsPath: "Data/train-labels-idx1-ubyte"
        )
        testData = try MNIST.load(
            imagesPath: "Data/t10k-images-idx3-ubyte",
            labelsPath: "Data/t10k-labels-idx1-ubyte"
        )
    } catch {
        fail("mnist: \(error)")
    }

    let valCount = min(flags.int("val", 5000), fullTrain.count / 4)
    let trainCount = fullTrain.count - valCount
    let trainData = MNIST(
        images: Array(fullTrain.images.prefix(trainCount * 784)),
        labels: Array(fullTrain.labels.prefix(trainCount))
    )
    let valData = MNIST(
        images: Array(fullTrain.images.suffix(valCount * 784)),
        labels: Array(fullTrain.labels.suffix(valCount))
    )
    print("split: \(trainCount) train / \(valCount) val")

    let floor = Float(flags.double("floor", 0.001))
    let net: StegoNet
    do { net = try StegoNet(arch: arch, qr: qr, batch: 64, seed: UInt64(seed), qrFloor: floor) }
    catch { fail("model: \(error)") }

    net.learningRate = Float(flags.double("lr", 0.002))
    net.debugEvery = flags.int("debug", 0)
    var rng = SplitMix64(seed: UInt64(seed) &* 7919)

    var x = [Float](repeating: 0, count: 64 * 784)
    var y = [Float](repeating: 0, count: 64 * arch.classes)

    func epoch(_ alpha: Float, _ label: String) {
        var order = Array(0..<trainData.count)
        if let limit { order = Array(order.prefix(limit)) }
        order.shuffle(using: &rng)

        let start = Date()
        var totalLoss: Float = 0
        var correct = 0
        var seen = 0
        var offset = 0

        while offset + 64 <= order.count {
            for b in 0..<64 {
                let src = order[offset + b] * 784
                for k in 0..<784 { x[b * 784 + k] = trainData.images[src + k] }
                for c in 0..<arch.classes { y[b * arch.classes + c] = 0 }
                y[b * arch.classes + Int(trainData.labels[order[offset + b]])] = 1
            }
            if augment {
                // tiny random shift, applied per sample in-place
                for b in 0..<64 {
                    let dx = Int.random(in: -1...1, using: &rng)
                    let dy = Int.random(in: -1...1, using: &rng)
                    if dx == 0 && dy == 0 { continue }
                    var shifted = [Float](repeating: 0, count: 784)
                    for yy in 0..<28 {
                        for xx in 0..<28 {
                            let sx = xx - dx, sy = yy - dy
                            guard sx >= 0, sy >= 0, sx < 28, sy < 28 else { continue }
                            shifted[yy * 28 + xx] = x[b * 784 + sy * 28 + sx]
                        }
                    }
                    for k in 0..<784 { x[b * 784 + k] = shifted[k] }
                }
            }

            let result = net.forwardBackward(x: x, y: y, alpha: alpha, collectProbs: true)
            if !noOpt { net.optimizerStep() }
            if delayMs > 0 { usleep(UInt32(delayMs) * 1000) }
            totalLoss += result.loss
            for b in 0..<64 {
                var best = 0
                for c in 1..<arch.classes
                where result.probs[b * arch.classes + c] > result.probs[b * arch.classes + best] { best = c }
                if best == Int(trainData.labels[order[offset + b]]) { correct += 1 }
            }
            seen += 64
            offset += 64
            if seen % (64 * 100) == 0 {
                print("    step \(seen/64)  \(net.debugStats())")
            }
        }

        let seconds = Date().timeIntervalSince(start)
        let acc = Double(correct) / Double(max(seen, 1))
        print(String(format: "  %@  loss %.4f  train %.4f  %.1fs", label, totalLoss / Float(max(seen / 64, 1)), acc, seconds))
    }

    print("phase 1 — free weights")
    if freeEpochs > 0 {
        for e in 1...freeEpochs { epoch(0, "free \(e)/\(freeEpochs)") }
    }

    let freeAcc = net.evaluate(testData, alpha: 0)
    print(String(format: "  test (free)   %.4f", freeAcc))

    print("phase 2 — sign-locked to the QR")
    net.projectQRToSigns()
    let preLockAcc = net.evaluate(testData, alpha: 1)
    print(String(format: "  test (projected, untuned) %.4f", preLockAcc))

    let lockedLR = Float(flags.double("lr", 0.002)) * 0.5
    net.learningRate = lockedLR
    var bestVal = -1.0
    var bestWeights: Weights?
    if lockedEpochs > 0 {
        for e in 1...lockedEpochs {
            if flags.flag("cosine") {
                net.learningRate = lockedLR * 0.5 * (1 + cos(Float.pi * Float(e - 1) / Float(lockedEpochs)))
            }
            epoch(1, "lock \(e)/\(lockedEpochs)")
            guard valCount > 0 else { continue }
            let val = net.evaluate(valData, alpha: 1)
            if val > bestVal {
                bestVal = val
                bestWeights = net.rawWeights()
                print(String(format: "    val %.4f  (best)", val))
            }
        }
    }
    if let bestWeights { net.load(bestWeights) }

    let finalAcc = net.evaluate(testData, alpha: 1)
    print(String(format: "  test (locked) %.4f", finalAcc))

    let weights = net.currentWeights()
    let symbol = WeightImage.symbol(from: weights, like: qr)
    let moduleError = WeightImage.moduleError(from: weights, template: qr)
    let decoded = symbol.decodePayload()
    let sparsity = net.qrSparsity()

    print("")
    print(String(format: "accuracy   %.4f", finalAcc))
    print(String(format: "qr error   %.4f  (0 = perfect)", moduleError))
    print("qr decode  \(decoded ?? "FAILED")")
    print(String(format: "qr dead    %.1f%% of carrier weights", sparsity * 100))
    print("params     \(arch.totalParams) (scaffold \(arch.scaffoldParams) + carrier \(arch.qr * arch.qr))")

    do {
        let file = ModelFile(arch: arch, qr: qr, accuracy: finalAcc, qrSparsity: Double(sparsity), weights: weights)
        let data = try file.jsonData()
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
        print("model      \(outPath) (\(data.count / 1024) KB)")
        let pngPath = url.deletingLastPathComponent().appendingPathComponent("weights.png").path
        png(symbol, to: pngPath, scale: 12)
        print("weights    \(pngPath)")
    } catch {
        fail("export: \(error)")
    }

case "robust":
    let path = flags.string("model", "Model/quirknet.json")
    do {
        let file = try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let qr = try QRGenerator.make(payload: file.qr.payload)
        let test = try MNIST.load(
            imagesPath: "Data/t10k-images-idx3-ubyte",
            labelsPath: "Data/t10k-labels-idx1-ubyte"
        )

        func report(_ label: String, _ weights: Weights) {
            let acc = Evaluation.accuracy(arch: file.arch, weights: weights, on: test)
            let err = WeightImage.moduleError(from: weights, template: qr)
            let pad = label.padding(toLength: 22, withPad: " ", startingAt: 0)
            print(pad + String(format: "acc %.4f   module error %.4f   scannable %@",
                               acc, err, err == 0 ? "yes" : "no"))
        }

        report("float32", file.asWeights())

        var half = file.asWeights()
        for (name, values) in half.arrays {
            half.arrays[name] = values.map { Float(Float16($0)) }
        }
        report("float16", half)

        var int8 = file.asWeights()
        for (name, values) in int8.arrays {
            let maxAbs = values.map { abs($0) }.max() ?? 0
            let scale = maxAbs / 127
            int8.arrays[name] = values.map { scale == 0 ? $0 : (($0 / scale).rounded() * scale) }
        }
        report("int8 symmetric", int8)

        var sparse = file.asWeights()
        let qrW = sparse.arrays["qr_w"]!
        let median = qrW.map { abs($0) }.sorted()[qrW.count / 2]
        sparse.arrays["qr_w"] = qrW.map { abs($0) < median ? ($0 < 0 ? -0.001 : 0.001) : $0 }
        report("qr layer 50% dead", sparse)
    } catch {
        fail("robust: \(error)")
    }

case "decode":
    let path = flags.string("png", "Web/weights.png")
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        if let text = QRCode.read(pngData: data) {
            print("decoded: \(text)")
        } else {
            fail("no QR code found in \(path)")
        }
    } catch {
        fail("decode: \(error)")
    }

case "golden":
    let modelPath = flags.string("model", "Model/cos1.json")
    let outPath = flags.string("out", "Web/golden.json")
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: modelPath))
        let file = try JSONDecoder().decode(ModelFile.self, from: data)
        let weights = file.asWeights()
        let cpu = CPUForward(arch: file.arch, weights: weights)
        let test = try MNIST.load(
            imagesPath: "Data/t10k-images-idx3-ubyte",
            labelsPath: "Data/t10k-labels-idx1-ubyte"
        )
        func b64(_ values: [Float]) -> String {
            values.withUnsafeBufferPointer { Data(buffer: $0) }.base64EncodedString()
        }
        var samples: [[String: Any]] = []
        for i in 0..<16 {
            let image = Array(test.images[i * 784..<(i * 784 + 784)])
            samples.append([
                "label": Int(test.labels[i]),
                "image": b64(image),
                "probs": b64(cpu.probabilities(image)),
            ])
        }
        let json: [String: Any] = ["format": "quirknet-golden-v1", "samples": samples]
        let out = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try out.write(to: url)
        print("golden: \(samples.count) samples -> \(outPath)")
    } catch {
        fail("golden: \(error)")
    }

case "parity":
    let path = flags.string("model", "Model/cos1.json")
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let file = try JSONDecoder().decode(ModelFile.self, from: data)
        let weights = file.asWeights()
        let qr = try QRGenerator.make(payload: file.qr.payload)
        let net = try StegoNet(arch: file.arch, qr: qr, batch: 64, seed: 1)
        net.load(weights)

        let test = try MNIST.load(
            imagesPath: "Data/t10k-images-idx3-ubyte",
            labelsPath: "Data/t10k-labels-idx1-ubyte"
        )
        var x = [Float](repeating: 0, count: 64 * 784)
        var y = [Float](repeating: 0, count: 64 * file.arch.classes)
        for b in 0..<64 {
            for k in 0..<784 { x[b * 784 + k] = test.images[b * 784 + k] }
            y[b * file.arch.classes + Int(test.labels[b])] = 1
        }
        let gpu = net.probabilities(x: x, andOneHot: y, alpha: 1)
        let cpu = CPUForward(arch: file.arch, weights: weights)
        var maxDiff: Float = 0
        var agree = 0
        for b in 0..<64 {
            let p = cpu.probabilities(Array(x[b * 784..<(b * 784 + 784)]))
            var gBest = 0, cBest = 0
            for c in 0..<file.arch.classes {
                maxDiff = max(maxDiff, abs(p[c] - gpu[b * file.arch.classes + c]))
                if gpu[b * file.arch.classes + c] > gpu[b * file.arch.classes + gBest] { gBest = c }
                if p[c] > p[cBest] { cBest = c }
            }
            if gBest == cBest { agree += 1 }
        }
        print(String(format: "max prob diff %.6f   argmax agreement %d/64", maxDiff, agree))
    } catch {
        fail("parity: \(error)")
    }

case "verify":
    let path = flags.string("model", "Model/quirknet.json")
    let limit = flags.int("limit", 1000)
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let file = try JSONDecoder().decode(ModelFile.self, from: data)
        let weights = file.asWeights()
        let qr = try QRGenerator.make(payload: file.qr.payload)

        let error = WeightImage.moduleError(from: weights, template: qr)
        let symbol = WeightImage.symbol(from: weights, like: qr)
        print("model      \(path)")
        print("arch       \(file.arch.c1)/\(file.arch.c2)/\(file.arch.c3)  params \(file.params)")
        print(String(format: "stored acc %.4f", file.accuracy))
        print(String(format: "qr error   %.4f", error))
        print("qr decode  \(symbol.decodePayload() ?? "FAILED")")

        let test = try MNIST.load(
            imagesPath: "Data/t10k-images-idx3-ubyte",
            labelsPath: "Data/t10k-labels-idx1-ubyte"
        )
        let acc = Evaluation.accuracy(arch: file.arch, weights: weights, on: test, limit: limit)
        print(String(format: "cpu acc    %.4f (%d samples)", acc, limit))
    } catch {
        fail("verify: \(error)")
    }

default:
    usage()
    exit(1)
}
