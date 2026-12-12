// Fused Qwen4 hyper-connection input for decode and short verify blocks.
//
// Ported from oMLX `hc_fused.fused_forward` (Apache-2.0,
// https://github.com/jundot/omlx); the Metal sources live verbatim in
// HyperConnectionFusedKernels.swift. One call replaces the stream RMS norm,
// the down (+ inject) projection with silu / 2·sigmoid and the up projection
// with the sigmoid stream mix:
// - up to 6 rows: two launches (norm folded into down; slice combine folded into up),
// - 7..16 rows: three launches (norm, down + inject, up + mix).
// Both geometries give the same bits, and every row uses the same arithmetic
// whatever the row count, so a verify row equals the decode step of that token.
// The FP32 epilogues round differently from the composed bf16 ops (about one
// bf16 ulp), so the output is not bit-identical to the composed path.

import Foundation
import MLX
import MLXNN

public enum HyperConnectionFused {
    /// `NOVAMLX_QWEN4_HC_KERNEL=0` turns it off.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_HC_KERNEL"] != "0"

    /// oMLX `MAX_ROWS`.
    public static let maxRows = 16

    /// Rounds where the deferred write path was taken. A measurement, not a gate:
    /// oMLX reports the same thing so a "ported" kernel can be told apart from a
    /// live one in a log.
    nonisolated(unsafe) public static var writeRounds = 0
    static let v2MaxRows = 6
    static let v2UpThreads = 320
    static let tgMemoryBytes = 32768
    static let groupSizes: Set<Int> = [32, 64]
    static let supportedBits: Set<Int> = [4, 5, 6, 8]

    /// One affine-quantized projection `[N, K]` as the kernels read it.
    public struct Projection {
        public let weight: MLXArray
        public let scales: MLXArray
        public let biases: MLXArray
        public let bits: Int
        public let groupSize: Int

        public init?(_ linear: Linear, dtype: DType) {
            guard let q = linear as? QuantizedLinear, q.mode == .affine, linear.bias == nil,
                  let b = q.biases, q.weight.dtype == .uint32,
                  q.scales.dtype == dtype, b.dtype == dtype,
                  HyperConnectionFused.groupSizes.contains(q.groupSize),
                  HyperConnectionFused.supportedBits.contains(q.bits)
            else { return nil }
            self.init(weight: q.weight, scales: q.scales, biases: b, bits: q.bits, groupSize: q.groupSize)
        }

        public init(weight: MLXArray, scales: MLXArray, biases: MLXArray, bits: Int, groupSize: Int) {
            self.weight = weight
            self.scales = scales
            self.biases = biases
            self.bits = bits
            self.groupSize = groupSize
        }

        /// Rows `range` of this projection (e.g. the inject rows of a fused down).
        public func rows(_ range: Range<Int>) -> Projection {
            Projection(
                weight: weight[range], scales: scales[range], biases: biases[range],
                bits: bits, groupSize: groupSize)
        }

        var arrays: [MLXArray] { [weight, scales, biases] }
    }

    /// Weights of one hyper connection (four streams).
    public struct Weights {
        public let normWeight: MLXArray
        public let eps: MLXArray
        public let down: Projection
        public let inject: Projection?
        public let up: Projection
        public let hc: Int
        public let hidden: Int
        public let lowrank: Int

        /// `down` may carry the inject rows after the first `lowrank` (fused
        /// layout); pass `injectFused` so they are split out once here.
        public init?(
            normWeight: MLXArray, eps: Float, down: Linear, up: Linear, hc: Int, hidden: Int,
            lowrank: Int, injectFused: Bool
        ) {
            let dtype = normWeight.dtype
            guard hc == 4, hidden % 64 == 0, lowrank % 64 == 0,
                  dtype == .bfloat16 || dtype == .float16,
                  normWeight.ndim == 1, normWeight.dim(0) == hc * hidden,
                  let d = Projection(down, dtype: dtype), let u = Projection(up, dtype: dtype),
                  d.weight.dim(0) == lowrank + (injectFused ? hc : 0),
                  d.weight.dim(1) * 32 / d.bits == hc * hidden,
                  u.weight.dim(0) == hc * hidden, u.weight.dim(1) * 32 / u.bits == lowrank
            else { return nil }
            self.normWeight = normWeight
            self.eps = MLXArray([eps])
            self.down = d
            self.inject = injectFused ? d.rows(lowrank ..< lowrank + hc) : nil
            self.up = u
            self.hc = hc
            self.hidden = hidden
            self.lowrank = lowrank
            var leaves = [self.eps]
            if let i = inject { leaves += i.arrays }
            eval(leaves)
        }
    }

    // MARK: - Kernels

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func kernel(
        _ name: String, inputs: [String], outputs: [String], source: String, header: String
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: outputs, source: source, header: header)
        kernels[name] = built
        return built
    }

    private static let k = HyperConnectionFusedKernels.self
    static let weightNames = ["down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"]

    /// oMLX `_gpu_class`: the size letter of the GPU architecture ("s" = Max).
    static let gpuClass: Character = {
        var arch = ProcessInfo.processInfo.environment["MLX_METAL_GPU_ARCH"] ?? ""
        if arch.isEmpty { arch = GPU.deviceInfo().architecture }
        return arch.last ?? " "
    }()

    static func packFactor(_ bits: Int) -> Int { bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits) }
    static func upChunks(_ bits: Int, _ lowrank: Int) -> Int { lowrank / (2 * packFactor(bits)) }
    static func downRps(_ rows: Int) -> Int {
        if gpuClass == "s" { return rows == 1 ? 1 : (rows < 4 ? 2 : 4) }
        return rows <= 2 ? 1 : 2
    }
    static func upOutputs(_ rows: Int) -> Int { rows > 1 && gpuClass == "s" ? 128 : 32 }
    static func downRowGroups(_ lowrank: Int, _ inject: Bool, _ rps: Int) -> Int {
        lowrank / (8 * rps) + (inject ? 1 : 0)
    }

    /// oMLX `_decode_v2`: whether the two-launch kernels fit this geometry.
    static func decodeV2(rows: Int, hc: Int, hidden: Int, lowrank: Int, upBits: Int, inject: Bool) -> Bool {
        let rps = downRps(rows)
        let chunks = upChunks(upBits, lowrank)
        return rows <= v2MaxRows && hc == 4 && lowrank % (8 * rps) == 0
            && (hidden + 255) / 256 <= downRowGroups(lowrank, inject, rps)
            && hidden * 2 + 32 <= tgMemoryBytes
            && lowrank * 2 + upOutputs(rows) * (chunks + 1) * 4 <= tgMemoryBytes
            && chunks <= v2UpThreads
    }

    /// oMLX `fused_forward(module, hyper_input, write=(branch, gate))`: the
    /// pending residual add is applied inside the norm launch, and the *written*
    /// stream is what the module returns as its passthrough. `(mixed, written,
    /// inject)`; nil when the write does not qualify (mixed dtypes or shapes).
    public static func forward(
        _ w: Weights, _ hyperInput: MLXArray, write: (branch: MLXArray, gate: MLXArray)
    ) -> (MLXArray, MLXArray, MLXArray?)? {
        let dtype = hyperInput.dtype
        let hc = w.hc, hidden = w.hidden, width = hc * hidden
        guard isEnabled, hyperInput.ndim == 3, dtype == w.normWeight.dtype,
            hyperInput.dim(2) == width, write.branch.ndim == 3,
            write.branch.shape == [hyperInput.dim(0), hyperInput.dim(1), hidden],
            write.gate.shape == [hyperInput.dim(0), hyperInput.dim(1), hc],
            write.branch.dtype == dtype, write.gate.dtype == dtype
        else { return nil }
        let batch = hyperInput.dim(0), seq = hyperInput.dim(1)
        let rows = batch * seq
        guard rows >= 1, rows <= maxRows else { return nil }
        let flat = hyperInput.reshaped([rows, width])
        let branch = write.branch.reshaped([rows, hidden])
        let gate = write.gate.reshaped([rows, hc])
        // Decode keeps `metal::rsqrt` so a row matches the unfused decode norm.
        let source = rows == 1
            ? HyperConnectionFusedKernels.writeNormDecode
            : HyperConnectionFusedKernels.writeNorm
        let wn = kernel(
            "nova_qwen4_hc_fused_write_norm",
            inputs: ["x", "branch", "gate", "w", "eps"], outputs: ["y_out", "xn"],
            source: source, header: "")
        let r = wn(
            [flat, branch, gate, w.normWeight, w.eps],
            template: [("T", dtype), ("K", width), ("H", hidden), ("HC", hc)],
            grid: (256, hc, rows), threadGroup: (256, 1, 1),
            outputShapes: [[rows, width], [rows, width]], outputDTypes: [dtype, dtype])
        let written = r[0].reshaped([batch, seq, width])
        // The rest of the block runs on the normed stream, which the plain
        // forward would have computed from the written input; feeding it through
        // `down` / `up` keeps every downstream bit identical.
        guard let (mixed, injection) = forwardFromNormed(w, r[1], rows: rows, batch: batch, seq: seq)
        else { return nil }
        return (mixed, written, injection)
    }

    /// The down / up launches on an already-normalized stream. Split out so the
    /// deferred-write path can reuse them without renormalizing.
    private static func forwardFromNormed(
        _ w: Weights, _ normed: MLXArray, rows: Int, batch: Int, seq: Int
    ) -> (MLXArray, MLXArray?)? {
        let dtype = normed.dtype
        let hc = w.hc, hidden = w.hidden, lowrank = w.lowrank, width = hc * hidden
        let hasInject = w.inject != nil
        let inj = w.inject ?? w.down
        let downK = kernel(
            "nova_qwen4_hc_fused_down", inputs: ["xn"] + weightNames,
            outputs: ["act", "inj"], source: k.down, header: k.header)
        let d = downK(
            [normed] + w.down.arrays + inj.arrays,
            template: [
                ("T", dtype), ("BITS_D", w.down.bits), ("BITS_I", inj.bits),
                ("GS_D", w.down.groupSize), ("GS_I", inj.groupSize), ("K", width),
                ("R", lowrank), ("HC", hc), ("INJ", hasInject ? 1 : 0),
            ],
            grid: (32, 8 * (lowrank / 8 + 1), rows), threadGroup: (32, 8, 1),
            outputShapes: [[rows, lowrank], [rows, hc]], outputDTypes: [dtype, dtype])
        let upK = kernel(
            "nova_qwen4_hc_fused_up", inputs: ["xn", "act", "up_w", "up_s", "up_b"],
            outputs: ["mixed"], source: k.up, header: k.header)
        let mixed = upK(
            [normed, d[0]] + w.up.arrays,
            template: [
                ("T", dtype), ("BITS_U", w.up.bits), ("GS_U", w.up.groupSize), ("K", width),
                ("R", lowrank), ("HC", hc), ("H", hidden),
            ],
            grid: (256, hidden / 64, rows), threadGroup: (256, 1, 1),
            outputShapes: [[rows, hidden]], outputDTypes: [dtype])[0]
        return (
            mixed.reshaped([batch, seq, hidden]),
            hasInject ? d[1].reshaped([batch, seq, hc]) : nil)
    }

    /// oMLX `fused_forward` without the deferred write: `(mixed [B, S, H],
    /// inject [B, S, hc] or nil)` for `hyperInput` `[B, S, hc * H]`, or nil when
    /// the call falls outside the kernels (disabled, rows, dtype).
    public static func forward(_ w: Weights, _ hyperInput: MLXArray) -> (MLXArray, MLXArray?)? {
        let dtype = hyperInput.dtype
        let hc = w.hc, hidden = w.hidden, lowrank = w.lowrank, width = hc * hidden
        guard isEnabled, hyperInput.ndim == 3, dtype == w.normWeight.dtype,
              hyperInput.dim(2) == width
        else { return nil }
        let batch = hyperInput.dim(0), seq = hyperInput.dim(1)
        let rows = batch * seq
        guard rows >= 1, rows <= maxRows else { return nil }
        let flat = hyperInput.reshaped(rows, width)
        let hasInject = w.inject != nil
        let inj = w.inject ?? w.down
        let mixed: MLXArray
        let injection: MLXArray
        if decodeV2(rows: rows, hc: hc, hidden: hidden, lowrank: lowrank, upBits: w.up.bits, inject: hasInject) {
            let rps = downRps(rows)
            let header = k.header + k.tgHeader
            let nd = kernel(
                "nova_qwen4_hc_decode_norm_down", inputs: ["x", "w", "eps"] + weightNames,
                outputs: ["xn", "parts"], source: k.normDown, header: header)
            let out = nd(
                [flat, w.normWeight, w.eps] + w.down.arrays + inj.arrays,
                template: [
                    ("T", dtype), ("BITS_D", w.down.bits), ("BITS_I", inj.bits),
                    ("GS_D", w.down.groupSize), ("GS_I", inj.groupSize), ("K", width),
                    ("H", hidden), ("R", lowrank), ("HC", hc), ("INJ", hasInject ? 1 : 0),
                    ("RPS", rps),
                ],
                grid: (256, hc * downRowGroups(lowrank, hasInject, rps), rows),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, width], [rows, hc, lowrank + hc]],
                outputDTypes: [dtype, .float32])
            let chunks = upChunks(w.up.bits, lowrank)
            let threads = chunks * (v2UpThreads / chunks)
            let outputs = upOutputs(rows)
            let um = kernel(
                "nova_qwen4_hc_decode_up", inputs: ["xn", "parts", "up_w", "up_s", "up_b"],
                outputs: ["mixed", "inj"], source: k.upMix, header: header)
            let r = um(
                [out[0], out[1]] + w.up.arrays,
                template: [
                    ("T", dtype), ("BITS_U", w.up.bits), ("GS_U", w.up.groupSize), ("K", width),
                    ("R", lowrank), ("HC", hc), ("H", hidden), ("INJ", hasInject ? 1 : 0),
                    ("NO", outputs), ("TGS", threads),
                ],
                grid: (threads, width / outputs, rows),
                threadGroup: (threads, 1, 1),
                outputShapes: [[rows, hidden], [rows, hc]],
                outputDTypes: [dtype, dtype])
            mixed = r[0]
            injection = r[1]
        } else {
            let normK = kernel(
                "nova_qwen4_hc_fused_norm", inputs: ["x", "w", "eps"], outputs: ["xn"],
                source: k.norm, header: "")
            let normed = normK(
                [flat, w.normWeight, w.eps],
                template: [("T", dtype), ("K", width), ("H", hidden)],
                grid: (256, hc, rows), threadGroup: (256, 1, 1),
                outputShapes: [[rows, width]], outputDTypes: [dtype])[0]
            let downK = kernel(
                "nova_qwen4_hc_fused_down", inputs: ["xn"] + weightNames,
                outputs: ["act", "inj"], source: k.down, header: k.header)
            let d = downK(
                [normed] + w.down.arrays + inj.arrays,
                template: [
                    ("T", dtype), ("BITS_D", w.down.bits), ("BITS_I", inj.bits),
                    ("GS_D", w.down.groupSize), ("GS_I", inj.groupSize), ("K", width),
                    ("R", lowrank), ("HC", hc), ("INJ", hasInject ? 1 : 0),
                ],
                grid: (32, 8 * (lowrank / 8 + 1), rows), threadGroup: (32, 8, 1),
                outputShapes: [[rows, lowrank], [rows, hc]], outputDTypes: [dtype, dtype])
            let upK = kernel(
                "nova_qwen4_hc_fused_up", inputs: ["xn", "act", "up_w", "up_s", "up_b"],
                outputs: ["mixed"], source: k.up, header: k.header)
            mixed = upK(
                [normed, d[0]] + w.up.arrays,
                template: [
                    ("T", dtype), ("BITS_U", w.up.bits), ("GS_U", w.up.groupSize), ("K", width),
                    ("R", lowrank), ("HC", hc), ("H", hidden),
                ],
                grid: (256, hidden / 64, rows), threadGroup: (256, 1, 1),
                outputShapes: [[rows, hidden]], outputDTypes: [dtype])[0]
            injection = d[1]
        }
        return (mixed.reshaped(batch, seq, hidden),
                hasInject ? injection.reshaped(batch, seq, hc) : nil)
    }
}
