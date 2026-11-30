import Foundation
import QuirkNetCore

setvbuf(stdout, nil, _IONBF, 0)

func usage() {
    print("""
    quirknet — a CNN whose carrier weights follow a sign matrix

    usage:
      quirknet train  [--signs signs.txt] [--free 12] [--locked 30] [--lr 0.002]
                      [--seed 4] [--c1 8] [--c2 16] [--floor 0.02] [--cosine]
                      [--out Web/model.json]
      quirknet verify [--model Web/model.json] [--signs signs.txt] [--limit 10000]
      quirknet robust [--model Web/model.json] [--signs signs.txt]
      quirknet golden [--model Web/model.json] [--out Web/golden.json]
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

func loadModel(_ path: String) throws -> ModelFile {
    try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
}

func loadSigns(_ path: String) throws -> SignMatrix {
    try SignMatrix.load(path: path)
}

func loadTestSet() throws -> MNIST {
    try MNIST.load(imagesPath: "Data/t10k-images-idx3-ubyte", labelsPath: "Data/t10k-labels-idx1-ubyte")
}

let defaultModel = "Web/model.json"

// MARK: - Commands

switch command {

case "train":
    let signsPath = flags.string("signs", "signs.txt")
    let seed = flags.int("seed", 4)
    let freeEpochs = flags.int("free", 12)
    let lockedEpochs = flags.int("locked", 30)
    let outPath = flags.string("out", defaultModel)

    let carrier: SignMatrix
    do { carrier = try loadSigns(signsPath) } catch { fail("signs: \(error)") }

    var arch = Arch(
        c1: flags.int("c1", 8),
        c2: flags.int("c2", 16),
        c3: carrier.size,
        carrier: carrier.size
    )
    arch.c3 = arch.carrier

    print("QuirkNet — \(carrier.size)x\(carrier.size) carrier, \(carrier.darkCount) negative signs")
    print("arch: c1=\(arch.c1) c2=\(arch.c2) c3=\(arch.c3) carrier=\(arch.carrier)  params=\(arch.totalParams)")

    let trainData: MNIST
    let testData: MNIST
    do {
        trainData = try MNIST.load(
            imagesPath: "Data/train-images-idx3-ubyte",
            labelsPath: "Data/train-labels-idx1-ubyte"
        )
        testData = try loadTestSet()
    } catch {
        fail("mnist: \(error) (run ./Scripts/fetch-mnist.sh)")
    }

    let floor = Float(flags.double("floor", 0.02))
    let net: Trainer
    do {
        net = try Trainer(arch: arch, carrier: carrier, batch: 64,
                           seed: UInt64(seed), carrierFloor: floor)
    } catch { fail("model: \(error)") }

    net.learningRate = Float(flags.double("lr", 0.002))
    var rng = SplitMix64(seed: UInt64(seed) &* 7919)

    var x = [Float](repeating: 0, count: 64 * 784)
    var y = [Float](repeating: 0, count: 64 * arch.classes)

    func epoch(_ alpha: Float, _ label: String) {
        var order = Array(0..<trainData.count)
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
            let result = net.forwardBackward(x: x, y: y, alpha: alpha, collectProbs: true)
            net.optimizerStep()
            totalLoss += result.loss
            for b in 0..<64 {
                var best = 0
                for c in 1..<arch.classes
                where result.probs[b * arch.classes + c] > result.probs[b * arch.classes + best] { best = c }
                if best == Int(trainData.labels[order[offset + b]]) { correct += 1 }
            }
            seen += 64
            offset += 64
        }

        let seconds = Date().timeIntervalSince(start)
        let acc = Double(correct) / Double(max(seen, 1))
        print(String(format: "  %@  loss %.4f  train %.4f  %.1fs", label,
                     totalLoss / Float(max(seen / 64, 1)), acc, seconds))
    }

    print("phase 1 — free weights")
    if freeEpochs > 0 {
        for e in 1...freeEpochs { epoch(0, "free \(e)/\(freeEpochs)") }
    }

    let freeAcc = net.evaluate(testData, alpha: 0)
    print(String(format: "  test (free)   %.4f", freeAcc))

    print("phase 2 — signs locked to the carrier")
    net.projectCarrierToSigns()
    let preLockAcc = net.evaluate(testData, alpha: 1)
    print(String(format: "  test (projected, untuned) %.4f", preLockAcc))

    let lockedLR = Float(flags.double("lr", 0.002)) * 0.5
    net.learningRate = lockedLR
    if lockedEpochs > 0 {
        for e in 1...lockedEpochs {
            if flags.flag("cosine") {
                net.learningRate = lockedLR * 0.5 * (1 + cos(Float.pi * Float(e - 1) / Float(lockedEpochs)))
            }
            epoch(1, "lock \(e)/\(lockedEpochs)")
        }
    }

    let finalAcc = net.evaluate(testData, alpha: 1)
    print(String(format: "  test (locked) %.4f", finalAcc))

    let weights = net.currentWeights()
    let signError = carrier.signErrors(in: weights)
    let sparsity = net.carrierSparsity(threshold: 0.05)

    print("")
    print(String(format: "accuracy    %.4f", finalAcc))
    print(String(format: "sign error  %.4f  (0 = exact)", signError))
    print(String(format: "carrier floor %.1f%% of carrier weights", sparsity * 100))
    print("params      \(arch.totalParams) (scaffold \(arch.scaffoldParams) + carrier \(arch.carrier * arch.carrier))")

    do {
        let file = ModelFile(arch: arch, accuracy: finalAcc,
                             carrierSparsity: Double(sparsity), weights: weights)
        let data = try file.jsonData()
        let url = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try data.write(to: url)
        print("model       \(outPath) (\(data.count / 1024) KB)")
    } catch {
        fail("export: \(error)")
    }

case "robust":
    let path = flags.string("model", defaultModel)
    do {
        let file = try loadModel(path)
        let carrier = try loadSigns(flags.string("signs", "signs.txt"))
        let test = try loadTestSet()

        func report(_ label: String, _ weights: Weights) {
            let acc = Evaluation.accuracy(arch: file.arch, weights: weights, on: test)
            let err = carrier.signErrors(in: weights)
            let pad = label.padding(toLength: 22, withPad: " ", startingAt: 0)
            print(pad + String(format: "acc %.4f   sign error %.4f   matches %@",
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
        let carrierW = sparse.arrays["carrier_w"]!
        let median = carrierW.map { abs($0) }.sorted()[carrierW.count / 2]
        sparse.arrays["carrier_w"] = carrierW.map {
            abs($0) < median ? ($0 < 0 ? -0.001 : 0.001) : $0
        }
        report("carrier 50% dead", sparse)
    } catch {
        fail("robust: \(error)")
    }

case "golden":
    let modelPath = flags.string("model", defaultModel)
    let outPath = flags.string("out", "Web/golden.json")
    do {
        let file = try loadModel(modelPath)
        let cpu = CPUForward(arch: file.arch, weights: file.asWeights())
        let test = try loadTestSet()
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
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try out.write(to: url)
        print("golden: \(samples.count) samples -> \(outPath)")
    } catch {
        fail("golden: \(error)")
    }

case "verify":
    let path = flags.string("model", defaultModel)
    let limit = flags.int("limit", 10000)
    do {
        let file = try loadModel(path)
        let weights = file.asWeights()
        let carrier = try loadSigns(flags.string("signs", "signs.txt"))

        print("model      \(path)")
        print("arch       \(file.arch.c1)/\(file.arch.c2)/\(file.arch.c3)  carrier \(file.arch.carrier)  params \(file.params)")
        print(String(format: "stored acc %.4f", file.accuracy))
        print(String(format: "sign error %.4f", carrier.signErrors(in: weights)))

        let test = try loadTestSet()
        let acc = Evaluation.accuracy(arch: file.arch, weights: weights, on: test, limit: limit)
        print(String(format: "cpu acc    %.4f (%d samples)", acc, limit))
    } catch {
        fail("verify: \(error)")
    }

default:
    usage()
    exit(1)
}
