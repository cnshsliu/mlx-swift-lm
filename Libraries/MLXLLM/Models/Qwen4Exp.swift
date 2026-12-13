//
//  Qwen4Exp.swift
//  mlx-swift-lm
//
//  Port of oMLX mlx_vlm.models.qwen4_exp (Qwen3.8-Flash-Next / qwen4_exp).
//  Language path: Gated DeltaNet + Qwen Sparse Attention, mHC residuals,
//  512-expert MoE, and layer-1 n-gram PLE. Resident PLE only (no SSD mmap).
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Opt-in graph dispatch counts, scoped to the profiled task. Counts are not
/// GPU completions or speculative rounds. Child tasks may share the collector.
public final class Qwen4PathTrace: @unchecked Sendable {
    @TaskLocal public static var current: Qwen4PathTrace?
    public enum Path: Hashable, Sendable { case hcWrite, hcTail, gemv, fusedAttention }
    private let lock = NSLock()
    private var counts: [Path: Int] = [:]

    public init() {}

    fileprivate func record(_ path: Path, count: Int = 1) {
        lock.withLock { counts[path, default: 0] += count }
    }

    public subscript(_ path: Path) -> Int {
        lock.withLock { counts[path] ?? 0 }
    }
}

// MARK: - Configuration

public struct Qwen4ExpTextConfiguration: Codable, Sendable {
    public var modelType: String = "qwen4_exp_text"
    public var hiddenSize: Int = 2560
    public var hiddenLayers: Int = 48
    public var attentionHeads: Int = 24
    public var kvHeads: Int = 2
    public var headDim: Int = 256
    public var linearNumValueHeads: Int = 48
    public var linearNumKeyHeads: Int = 16
    public var linearKeyHeadDim: Int = 128
    public var linearValueHeadDim: Int = 128
    public var linearConvKernelDim: Int = 4
    public var numExperts: Int = 512
    public var numExpertsPerTok: Int = 10
    public var sharedExpertIntermediateSize: Int = 640
    public var moeIntermediateSize: Int = 640
    public var rmsNormEps: Float = 1e-6
    public var vocabularySize: Int = 248_320
    public var maxPositionEmbeddings: Int = 262_144
    public var hcCount: Int = 4
    public var hcLowrank: Int = 320
    public var fullAttentionInterval: Int = 4
    public var layerTypes: [String] = []
    public var pleLayerIds: [Int] = [2]
    public var pleEmbedDim: Int = 2560
    public var pleConvKernelSize: Int = 4
    public var ngramSize: Int = 3
    public var headsPerNgram: Int = 8
    public var ngramVocabSizeBase: Int = 20_000_000
    public var makeNgramVocabSizeDivisibleBy: Int = 128
    public var splitNgramParts: Int = 128
    public var seed: Int = 1234
    public var indexerNHeads: Int = 4
    public var indexerKvHeads: Int = 1
    public var indexerHeadDim: Int = 128
    public var indexerBudget: Int = 2048
    public var indexerCompressRatio: Int = 4
    public var outputGateType: String = "sigmoid"
    public var hiddenAct: String = "silu"
    public var normTopkProb: Bool = true
    public var tieWordEmbeddings: Bool = false
    public var attentionBias: Bool = false
    public var eosTokenId: Int = 248_044
    public var ropeTheta: Float = 10_000_000
    public var partialRotaryFactor: Float = 0.25
    public var ropeScaling: [String: StringOrNumber]?
    /// MRoPE (t, h, w) sections over the rotary frequency pairs, axes interleaved.
    public var mropeSection: [Int] = [11, 11, 10]
    public var mtpNumHiddenLayers: Int = 0

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case hcCount = "hc_count"
        case hcLowrank = "hc_lowrank"
        case fullAttentionInterval = "full_attention_interval"
        case layerTypes = "layer_types"
        case pleLayerIds = "ple_layer_ids"
        case pleEmbedDim = "ple_embed_dim"
        case pleConvKernelSize = "ple_conv_kernel_size"
        case ngramSize = "ngram_size"
        case headsPerNgram = "heads_per_ngram"
        case ngramVocabSizeBase = "ngram_vocab_size_base"
        case makeNgramVocabSizeDivisibleBy = "make_ngram_vocab_size_divisible_by"
        case splitNgramParts = "split_ngram_parts"
        case seed
        case indexerNHeads = "indexer_n_heads"
        case indexerKvHeads = "indexer_kv_heads"
        case indexerHeadDim = "indexer_head_dim"
        case indexerBudget = "indexer_budget"
        case indexerCompressRatio = "indexer_compress_ratio"
        case outputGateType = "output_gate_type"
        case hiddenAct = "hidden_act"
        case normTopkProb = "norm_topk_prob"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case eosTokenId = "eos_token_id"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case ropeScaling = "rope_scaling"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
    }

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp_text"
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2560
        hiddenLayers = try c.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 48
        attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 24
        kvHeads = try c.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 2
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? max(1, hiddenSize / max(1, attentionHeads))
        linearNumValueHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 48
        linearNumKeyHeads = try c.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        linearKeyHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 128
        linearValueHeadDim = try c.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        linearConvKernelDim = try c.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 512
        numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 10
        sharedExpertIntermediateSize =
            try c.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 640
        moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 640
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        vocabularySize = try c.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 248_320
        maxPositionEmbeddings =
            try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 262_144
        hcCount = try c.decodeIfPresent(Int.self, forKey: .hcCount) ?? 4
        hcLowrank = try c.decodeIfPresent(Int.self, forKey: .hcLowrank) ?? 320
        fullAttentionInterval = try c.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        layerTypes = try c.decodeIfPresent([String].self, forKey: .layerTypes) ?? []
        pleLayerIds = try c.decodeIfPresent([Int].self, forKey: .pleLayerIds) ?? []
        pleEmbedDim = try c.decodeIfPresent(Int.self, forKey: .pleEmbedDim) ?? hiddenSize
        pleConvKernelSize = try c.decodeIfPresent(Int.self, forKey: .pleConvKernelSize) ?? 4
        ngramSize = try c.decodeIfPresent(Int.self, forKey: .ngramSize) ?? 3
        headsPerNgram = try c.decodeIfPresent(Int.self, forKey: .headsPerNgram) ?? 8
        ngramVocabSizeBase = try c.decodeIfPresent(Int.self, forKey: .ngramVocabSizeBase) ?? 20_000_000
        makeNgramVocabSizeDivisibleBy =
            try c.decodeIfPresent(Int.self, forKey: .makeNgramVocabSizeDivisibleBy) ?? 128
        splitNgramParts = try c.decodeIfPresent(Int.self, forKey: .splitNgramParts) ?? 128
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 1234
        indexerNHeads = try c.decodeIfPresent(Int.self, forKey: .indexerNHeads) ?? 4
        indexerKvHeads = try c.decodeIfPresent(Int.self, forKey: .indexerKvHeads) ?? 1
        indexerHeadDim = try c.decodeIfPresent(Int.self, forKey: .indexerHeadDim) ?? 128
        indexerBudget = try c.decodeIfPresent(Int.self, forKey: .indexerBudget) ?? 2048
        indexerCompressRatio = try c.decodeIfPresent(Int.self, forKey: .indexerCompressRatio) ?? 4
        outputGateType = try c.decodeIfPresent(String.self, forKey: .outputGateType) ?? "sigmoid"
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        if let eos = try? c.decode(Int.self, forKey: .eosTokenId) {
            eosTokenId = eos
        } else if let eosList = try? c.decode([Int].self, forKey: .eosTokenId), let first = eosList.first {
            eosTokenId = first
        } else {
            eosTokenId = 248_044
        }

        enum RopeKey: String, CodingKey { case ropeParameters = "rope_parameters" }
        if let ropeParameters = try decoder.container(keyedBy: RopeKey.self)
            .decodeIfPresent([String: StringOrNumber].self, forKey: .ropeParameters)
        {
            var rp = ropeParameters
            if rp["type"] == nil, let ropeType = rp["rope_type"] {
                rp["type"] = ropeType
            }
            ropeTheta = rp["rope_theta"]?.asFloat() ?? 10_000_000
            partialRotaryFactor = rp["partial_rotary_factor"]?.asFloat() ?? 0.25
            mropeSection = rp["mrope_section"]?.asInts() ?? [11, 11, 10]
            ropeScaling = rp
        } else {
            ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000_000
            partialRotaryFactor =
                try c.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
            ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        }
        mtpNumHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0

        if layerTypes.isEmpty {
            layerTypes = (0 ..< hiddenLayers).map { i in
                ((i + 1) % fullAttentionInterval == 0) ? "qwen_sparse_attention" : "linear_attention"
            }
        } else {
            layerTypes = layerTypes.map { $0 == "full_attention" ? "qwen_sparse_attention" : $0 }
        }
        pleLayerIds = Array(Set(pleLayerIds)).sorted()
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(modelType, forKey: .modelType)
        try c.encode(hiddenSize, forKey: .hiddenSize)
        try c.encode(hiddenLayers, forKey: .hiddenLayers)
        try c.encode(attentionHeads, forKey: .attentionHeads)
        try c.encode(kvHeads, forKey: .kvHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(vocabularySize, forKey: .vocabularySize)
        try c.encode(hcCount, forKey: .hcCount)
        try c.encode(layerTypes, forKey: .layerTypes)
        try c.encode(pleLayerIds, forKey: .pleLayerIds)
        try c.encode(eosTokenId, forKey: .eosTokenId)
    }

    public func isLinear(layerIdx: Int) -> Bool {
        layerIdx < layerTypes.count
            ? layerTypes[layerIdx] == "linear_attention"
            : ((layerIdx + 1) % fullAttentionInterval != 0)
    }
}

public struct Qwen4ExpConfiguration: Codable, Sendable {
    public var modelType: String = "qwen4_exp"
    public var textConfig: Qwen4ExpTextConfiguration
    public var imageTokenId: Int = 248_056
    public var videoTokenId: Int = 248_057
    public var visionStartTokenId: Int = 248_053
    public var visionEndTokenId: Int = 248_054
    public var vocabSize: Int = 248_320

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
        case vocabSize = "vocab_size"
    }

    public init(textConfig: Qwen4ExpTextConfiguration = Qwen4ExpTextConfiguration()) {
        self.textConfig = textConfig
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        if let nested = try c.decodeIfPresent(Qwen4ExpTextConfiguration.self, forKey: .textConfig) {
            textConfig = nested
        } else {
            textConfig = try Qwen4ExpTextConfiguration(from: decoder)
        }
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId = try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
        visionEndTokenId = try c.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248_054
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? textConfig.vocabularySize
    }
}

// MARK: - Helpers

private func isPrime(_ value: Int) -> Bool {
    if value < 2 { return false }
    if value % 2 == 0 { return value == 2 }
    var divisor = 3
    while divisor * divisor <= value {
        if value % divisor == 0 { return false }
        divisor += 2
    }
    return true
}

private func nthPrimeAfter(start: Int, count: Int) -> Int {
    var prime = start
    for _ in 0 ..< count {
        prime += 1
        while !isPrime(prime) { prime += 1 }
    }
    return prime
}

private func splitmix64(_ value: UInt64) -> UInt64 {
    var z = value &+ 0x9E3779B97F4A7C15
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}

private func buildLayerMultipliers(
    unigramVocabSize: Int, ngramSize: Int, pleLayerIndex: Int, seed: Int
) -> MLXArray {
    let maxLong = Int64.max
    let multiplierMax = maxLong / Int64(max(unigramVocabSize, 1))
    let halfBound = max(1, multiplierMax / 2)
    let baseSeed = UInt64(bitPattern: Int64(seed)) &+ 10007 &* UInt64(pleLayerIndex)
    var multipliers = [Int64]()
    multipliers.reserveCapacity(ngramSize)
    for index in 0 ..< ngramSize {
        let value = baseSeed &+ 0x9E3779B97F4A7C15 &* UInt64(index + 1)
        let odd = 2 * Int64(splitmix64(value) % UInt64(halfBound)) + 1
        multipliers.append(odd)
    }
    return MLXArray(multipliers)
}

/// The frequency pair of each MRoPE axis (t, h, w), interleaved as mlx-lm `MRoPE`.
public func qwen4MRoPEAxes(sections: [Int], half: Int) -> [Int32] {
    var axes = [Int32](repeating: 0, count: half)
    for axis in 1 ... 2 where axis < sections.count {
        for i in stride(from: axis, to: min(3 * sections[axis], half), by: 3) {
            axes[i] = Int32(axis)
        }
    }
    return axes
}

/// RoPE at explicit positions: `[B, L]`, or `[3, B, L]` (t, h, w) for MRoPE when
/// `sections` is set. `x` is `[B, H, L, D]`; only the first `rotaryDims` rotate.
func rotaryAtPositions(
    _ x: MLXArray, positions: MLXArray, theta: Float, rotaryDims: Int, sections: [Int]? = nil
) -> MLXArray {
    let dim = x.dim(-1)
    let rd = min(max(rotaryDims, 2), dim)
    let half = rd / 2
    guard half > 0 else { return x }

    let freqIdx = MLXArray(Array(0 ..< half)).asType(.float32)
    let freqs = 1.0 / MLX.pow(MLXArray(theta), freqIdx * (2.0 / Float(rd)))
    var pos = positions.asType(.float32)
    let angles: MLXArray
    if pos.ndim == 3, let sections {
        // [3, B, L] -> the axis of each pair -> [B, 1, L, half]
        let axes = MLXArray(qwen4MRoPEAxes(sections: sections, half: half))
        let perPair = take(pos, axes, axis: 0).transposed(1, 2, 0)
        angles = perPair[0..., .newAxis, 0..., 0...] * freqs
    } else {
        if pos.ndim == 3 { pos = pos[0] }
        if pos.ndim == 1 { pos = pos.expandedDimensions(axis: 0) }
        angles = pos[0..., .newAxis, 0..., .newAxis] * freqs[.newAxis, .newAxis, .newAxis, 0...]
    }
    let cos = MLX.cos(angles).asType(x.dtype)
    let sin = MLX.sin(angles).asType(x.dtype)

    let x1 = x[.ellipsis, 0 ..< half]
    let x2 = x[.ellipsis, half ..< rd]
    let rotatedOut = concatenated([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis: -1)
    if rd < dim {
        return concatenated([rotatedOut, x[.ellipsis, rd...]], axis: -1)
    }
    return rotatedOut
}

// MARK: - Cache

public final class Qwen4ExpLinearCache: ArraysCache {
    public init() {
        super.init(size: 4)
    }

    public override func copy() -> any KVCache {
        let new = Qwen4ExpLinearCache()
        let s = self.state
        if !s.isEmpty {
            new.state = s.map { $0[.ellipsis] }
        }
        new.offset = self.offset
        return new
    }
}

public final class QSAKVCache: KVCacheSimple {
    public var indexKeys: MLXArray?
    public var indexPositionIds: MLXArray?
    /// Position minus cache index for tokens after an image (MRoPE): text continues
    /// one past the image's largest position. 0 for text-only prompts.
    public var positionDelta: Int = 0

    public override var ropeOffset: RoPEOffset { .scalar(offset + positionDelta) }

    public func updateIndexer(keys: MLXArray, positionIds: MLXArray) -> (MLXArray, MLXArray) {
        if let existing = indexKeys, let existingPos = indexPositionIds {
            indexKeys = concatenated([existing, keys], axis: 1)
            var newPos = positionIds
            var cached = existingPos
            if cached.ndim == 3 && newPos.ndim == 2 {
                newPos = broadcast(newPos.expandedDimensions(axis: 0), to: [cached.dim(0), newPos.dim(0), newPos.dim(1)])
            } else if cached.ndim == 2 && newPos.ndim == 3 {
                cached = broadcast(cached.expandedDimensions(axis: 0), to: [newPos.dim(0), cached.dim(0), cached.dim(1)])
            }
            indexPositionIds = concatenated([cached, newPos], axis: -1)
        } else {
            indexKeys = keys
            indexPositionIds = positionIds
        }
        return (indexKeys!, indexPositionIds!)
    }

    public override func copy() -> any KVCache {
        let new = QSAKVCache()
        new.step = self.step
        let s = super.state
        if s.count == 2 {
            new.state = s.map { $0[.ellipsis] }
        }
        new.offset = self.offset
        new.indexKeys = indexKeys.map { $0[.ellipsis] }
        new.indexPositionIds = indexPositionIds.map { $0[.ellipsis] }
        new.positionDelta = positionDelta
        return new
    }

    public override func trim(_ n: Int) -> Int {
        let trimmed = super.trim(n)
        if trimmed > 0, let keys = indexKeys {
            let keep = keys.dim(1) - trimmed
            if keep > 0 {
                indexKeys = keys[0..., 0 ..< keep, 0...]
                if let pos = indexPositionIds {
                    indexPositionIds = pos[.ellipsis, 0 ..< keep]
                }
            }
        }
        return trimmed
    }
}

// MARK: - Constants

/// Scalar and fill constants reused every decode step. A Swift `Float` mixed with a
/// bf16 array becomes a float32 scalar plus an `AsType` GPU kernel on every call;
/// an evaluated cached array is a graph leaf and launches nothing.
enum Qwen4ExpConst {
    private struct Key: Hashable {
        let bits: UInt32
        let count: Int
        let dtype: DType
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache: [Key: MLXArray] = [:]

    static func scalar(_ value: Float, _ dtype: DType) -> MLXArray {
        fetch(Key(bits: value.bitPattern, count: 0, dtype: dtype)) { MLXArray(value).asType(dtype) }
    }

    static func ones(_ count: Int, _ dtype: DType) -> MLXArray {
        fetch(Key(bits: 0, count: count, dtype: dtype)) { MLXArray.ones([count], dtype: dtype) }
    }

    private static func fetch(_ key: Key, _ make: () -> MLXArray) -> MLXArray {
        lock.lock()
        defer { lock.unlock() }
        if let hit = cache[key] { return hit }
        let value = make()
        eval(value)
        cache[key] = value
        return value
    }
}

/// GDN decay and beta in one fused kernel (mlx-lm `compute_g` is `mx.compile`d):
/// g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b) in float32.
let qwen4ExpGateBeta: @Sendable ([MLXArray]) -> [MLXArray] = compile(shapeless: true) { xs in
    let g = exp(-exp(xs[0].asType(.float32)) * softplus(xs[1] + xs[2]))
    return [g, sigmoid(xs[3]).asType(.float32)]
}

/// Element-wise parts of the hyper connection, compiled into one kernel each for
/// single-token decode. Shapes are fixed at L == 1, so the traces are not
/// shapeless and prefill (varying L) keeps the eager path.
public enum Qwen4ExpFused {
    typealias Fn = ([MLXArray]) -> [MLXArray]

    /// Tests flip this to compare the compiled decode path against eager ops.
    /// `NOVAMLX_QWEN4_HC_FUSED=0` turns it off.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_HC_FUSED"] != "0"

    /// Longest sequence that takes the compiled kernels: decode (1) and
    /// speculative verify blocks (DFlash2 / MTP, at most 8 rows). Prefill keeps
    /// the eager ops. The kernels are shape-polymorphic in the row count.
    public static let maxRows = 16

    private struct Key: Hashable {
        let kind: Int
        let hc: Int
        let width: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var cache: [Key: Fn] = [:]

    private static func fetch(_ key: Key, _ make: () -> Fn) -> Fn {
        lock.lock()
        defer { lock.unlock() }
        if let hit = cache[key] { return hit }
        let fn = make()
        cache[key] = fn
        return fn
    }

    /// down -> [silu(down[..<lowrank] / hc), 2 * sigmoid(down[lowrank...] / hc)]
    static func gates(hc: Int, lowrank: Int) -> Fn {
        fetch(Key(kind: 0, hc: hc, width: lowrank)) {
            compile(inputs: []) { xs in
                let down = xs[0]
                let inv = 1 / Float(hc)
                return [
                    silu(down[.ellipsis, ..<lowrank] * inv),
                    2 * sigmoid(down[.ellipsis, lowrank...] * inv),
                ]
            }
        }
    }

    /// (up, normed) -> mean over streams of sigmoid(up) * normed
    static func mix(hc: Int, hidden: Int) -> Fn {
        fetch(Key(kind: 1, hc: hc, width: hidden)) {
            compile(inputs: []) { xs in
                let w = sigmoid(xs[0])
                let lead = Array(w.shape.dropLast())
                return [(w.reshaped(lead + [hc, hidden]) * xs[1].reshaped(lead + [hc, hidden]))
                    .mean(axis: -2)]
            }
        }
    }

    /// (hyper, x, inject) -> hyper + x broadcast over streams, scaled per stream
    static func inject(hc: Int, hidden: Int) -> Fn {
        fetch(Key(kind: 2, hc: hc, width: hidden)) {
            compile(inputs: []) { xs in
                [xs[0] + (xs[1].expandedDimensions(axis: -2) * xs[2].expandedDimensions(axis: -1))
                    .reshaped(xs[0].shape)]
            }
        }
    }
}

/// Commit decoder layers to the GPU while later layers' graphs are still being
/// built (decode and verify rows only), as oMLX's `_EAGER_DISPATCH`: the first
/// `warmup` layers one by one, then every `every`-th. Scheduling only; outputs
/// are unchanged. `NOVAMLX_QWEN4_EAGER=0` turns it off.
public enum Qwen4ExpEagerDispatch {
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_EAGER"] != "0"
    static let maxRows = 64
    nonisolated(unsafe) public static var warmup =
        Int(ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_EAGER_WARMUP"] ?? "") ?? 6
    nonisolated(unsafe) public static var every =
        max(1, Int(ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_EAGER_EVERY"] ?? "") ?? 3)

    static func maybeDispatch(_ hidden: MLXArray, layer: Int) {
        guard isEnabled, hidden.dim(0) * hidden.dim(1) <= maxRows else { return }
        if layer < warmup || layer % every == 0 {
            asyncEval(hidden)
        }
    }
}

// MARK: - Norms

final class Qwen4ExpRMSNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let groupSize: Int?

    init(dimensions: Int, eps: Float, groupSize: Int? = nil) {
        self.eps = eps
        self.groupSize = groupSize
        self._weight.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    /// `1 + w` and the unit weight for the grouped norm, built once per weight
    /// (not per step) so they stay leaves of the decode graph.
    private var cachedScale: (source: MLXArray, dtype: DType, scale: MLXArray, ones: MLXArray?)?

    private func scale(for dtype: DType) -> (MLXArray, MLXArray?) {
        if let c = cachedScale, c.source === weight, c.dtype == dtype { return (c.scale, c.ones) }
        let scale = 1 + weight.asType(dtype)
        let ones = groupSize.map { Qwen4ExpConst.ones($0, dtype) }
        eval([scale] + (ones.map { [$0] } ?? []))
        cachedScale = (weight, dtype, scale, ones)
        return (scale, ones)
    }

    /// The float32 `1 + w` the fused attention kernel reads.
    func floatScale() -> MLXArray {
        if let hit = fusedScale, hit.source === weight { return hit.scale }
        let scale = (1 + weight.asType(.float32)).contiguous()
        eval(scale)
        fusedScale = (weight, scale)
        return scale
    }

    private var fusedScale: (source: MLXArray, scale: MLXArray)?

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // mlx-lm qwen4_exp RMSNorm: fast rms_norm accumulates in float32 inside the
        // kernel; `1 + w` is applied in the input dtype.
        let (scale, ones) = scale(for: x.dtype)
        guard let groupSize, let ones else { return MLXFast.rmsNorm(x, weight: scale, eps: eps) }
        var shape = x.shape
        shape[shape.count - 1] = -1
        shape.append(groupSize)
        let normed = MLXFast.rmsNorm(x.reshaped(shape), weight: ones, eps: eps).reshaped(x.shape)
        return normed * scale
    }
}

final class Qwen4ExpRMSNormGated: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float
    let activation: String

    init(dimensions: Int, eps: Float, activation: String) {
        self.eps = eps
        self.activation = activation
        self._weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let y = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        var g = gate.asType(.float32)
        if activation == "sigmoid" {
            g = sigmoid(g)
        } else {
            g = silu(g)
        }
        return (y * g).asType(dtype)
    }
}

// MARK: - GDN / Attention / MoE

final class Qwen4ExpGatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4ExpRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    /// qkv/z/b/a stacked into one quantized projection (not a registered child:
    /// the checkpoint layout and quantization stay as loaded).
    private(set) var inProjStacked: QuantizedLinear?

    nonisolated(unsafe) static var stackInProjections =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_GDN_STACK"] != "0"

    /// Decode only (single row): `NOVAMLX_QWEN4_GDN_STACK=0` keeps the four
    /// separate projections. Verify 1 row 8.89 -> 8.40 ms.
    ///
    /// One launch for qkv/z/b/a instead of four. All four must be affine
    /// quantized with the same bits and group size; the rows of an affine
    /// quantized weight are independent, so stacking along the output axis is
    /// exact.
    @discardableResult
    /// Tests: drop the stacked projection so the next call runs the four.
    func dropStackedInProjections() { inProjStacked = nil }

    @discardableResult
    func fuseInProjections() -> Bool {
        guard inProjStacked == nil, Self.stackInProjections,
              let q = inProjQKV as? QuantizedLinear, let z = inProjZ as? QuantizedLinear,
              let b = inProjB as? QuantizedLinear, let a = inProjA as? QuantizedLinear,
              q.bias == nil, z.bias == nil, b.bias == nil, a.bias == nil,
              [q, z, b, a].allSatisfy({
                  $0.bits == q.bits && $0.groupSize == q.groupSize && $0.mode == q.mode
                      && ($0.biases == nil) == (q.biases == nil)
              })
        else { return false }
        let weight = concatenated([q.weight, z.weight, b.weight, a.weight], axis: 0)
        let scales = concatenated([q.scales, z.scales, b.scales, a.scales], axis: 0)
        let biases = q.biases.map { concatenated([$0, z.biases!, b.biases!, a.biases!], axis: 0) }
        eval(weight, scales, biases ?? scales)
        inProjStacked = QuantizedLinear(
            weight: weight, scales: scales, biases: biases,
            groupSize: q.groupSize, bits: q.bits, mode: q.mode)
        return true
    }

    init(_ args: Qwen4ExpTextConfiguration) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        _conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        _inProjQKV.wrappedValue = Linear(hiddenSize, keyDim * 2 + valueDim, bias: false)
        _inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        _inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        _inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        _dtBias.wrappedValue = MLXArray.ones([numVHeads])
        _aLog.wrappedValue = log(MLXRandom.uniform(low: 0, high: 16, [numVHeads]))
        _norm.wrappedValue = Qwen4ExpRMSNormGated(
            dimensions: headVDim, eps: args.rmsNormEps, activation: args.outputGateType)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, mask: MLXArray? = nil, cache: ArraysCache? = nil)
        -> MLXArray
    {
        let B = inputs.dim(0)
        let S = inputs.dim(1)

        var qkv: MLXArray
        var z: MLXArray
        var b: MLXArray
        var a: MLXArray
        if let stacked = inProjStacked, S == 1 {
            // One projection for qkv/z/b/a (oMLX's stacked `[qkv|z|b|a]` bank):
            // four quantized matmuls become one launch per layer. Decode only:
            // for several rows MLX picks a different matmul kernel per shape,
            // and the stacked bank measured slower at 8 rows (17.4 -> 18.3 ms).
            let proj = stacked(inputs)
            let parts = MLX.split(
                proj, indices: [convDim, convDim + valueDim, convDim + valueDim + numVHeads],
                axis: -1)
            qkv = parts[0]
            z = parts[1].reshaped(B, S, numVHeads, headVDim)
            b = parts[2]
            a = parts[3]
        } else {
            qkv = inProjQKV(inputs)
            z = inProjZ(inputs).reshaped(B, S, numVHeads, headVDim)
            b = inProjB(inputs)
            a = inProjA(inputs)
        }

        if mask == nil,
           Qwen4GDNStepFused.supports(
               batch: B, rows: S, dtype: inputs.dtype, headKDim: headKDim, headVDim: headVDim,
               convKernel: convKernelSize),
           conv1d.weight.dtype == inputs.dtype, norm.activation == "sigmoid",
           cache?[1].map({ $0.dtype == .float32 }) ?? true
        {
            return fusedStep(qkv: qkv, z: z, b: b, a: a, cache: cache)
        }

        let convState: MLXArray
        if let cacheState = cache?[0] {
            convState = cacheState
        } else {
            convState = MLXArray.zeros([B, convKernelSize - 1, convDim], dtype: inputs.dtype)
        }

        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let convInput = concatenated([convState, qkv], axis: 1)
        if let cache {
            cache[0] = convInput[0..., (-(convKernelSize - 1))...]
            cache.offset += S
        }

        let convOut = silu(conv1d(convInput))
        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        var q = convSplit[0].reshaped(B, S, numKHeads, headKDim)
        var k = convSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        // L2 norm via fast rms_norm (mlx-lm normalize_qk): the reference eps is
        // added to sum(x^2); rms_norm adds it to mean(x^2), so scale it by 1/Dk.
        let invScale = pow(Float(headKDim), -0.5)
        let ones = Qwen4ExpConst.ones(headKDim, q.dtype)
        let rmsEps = 1e-6 * invScale * invScale
        q = Qwen4ExpConst.scalar(invScale * invScale, q.dtype) * MLXFast.rmsNorm(q, weight: ones, eps: rmsEps)
        k = Qwen4ExpConst.scalar(invScale, k.dtype) * MLXFast.rmsNorm(k, weight: ones, eps: rmsEps)

        let state = cache?[1]
        let gb = qwen4ExpGateBeta([aLog, a, dtBias, b])
        let (out, newState) = gatedDeltaUpdate(
            q: q, k: k, v: v, g: gb[0], beta: gb[1], state: state, mask: mask)
        if let cache {
            cache[1] = newState
        }
        if isRecordingSpec {
            // Rows a partial accept needs to rebuild the recurrent state without
            // a second trunk forward (DFlash2 verify, `rollbackSpeculation`).
            lastSpecCapture = SpecCapture(convInput: convInput) { keep in
                gatedDeltaUpdate(
                    q: q[0..., ..<keep], k: k[0..., ..<keep], v: v[0..., ..<keep],
                    g: gb[0][0..., ..<keep], beta: gb[1][0..., ..<keep], state: state,
                    mask: mask.map { $0[0..., ..<keep] }).1
            }
        }

        let normalized = norm(out, gate: z)
        return outProj(normalized.reshaped(B, S, -1))
    }

    /// Verify-time GatedDeltaNet inputs. `convInput` is `[conv state ++ verify
    /// qkv]`; `stateAfter(keep)` rebuilds the recurrent state after the first
    /// `keep` verify rows from the pre-verify state.
    struct SpecCapture {
        var convInput: MLXArray
        var stateAfter: (Int) -> MLXArray
    }

    /// One fused launch for conv, SiLU, split, q/k norms, gates, recurrence and
    /// gated norm (decode and verify rows, `Qwen4GDNStepFused`).
    private func fusedStep(
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray, cache: ArraysCache?
    ) -> MLXArray {
        let dtype = qkv.dtype
        let S = qkv.dim(1)
        let convState = cache?[0] ?? MLXArray.zeros([1, convKernelSize - 1, convDim], dtype: dtype)
        let state = cache?[1] ?? MLXArray.zeros([1, numVHeads, headVDim, headKDim], dtype: .float32)
        let qScale = Qwen4ExpConst.scalar(pow(Float(headKDim), -0.5), dtype)
        let eps = Qwen4ExpConst.scalar(norm.eps, .float32)
        let (convW, aLog, dtBias, normW) = (conv1d.weight, aLog, dtBias, norm.weight)
        let (hk, hv, dk, dv) = (numKHeads, numVHeads, headKDim, headVDim)
        let r = Qwen4GDNStepFused.step(
            qkv: qkv, z: z, b: b, a: a, convState: convState, convWeight: convW, qScale: qScale,
            aLog: aLog, dtBias: dtBias, state: state, normWeight: normW, eps: eps,
            hk: hk, hv: hv, dk: dk, dv: dv)
        if let cache {
            cache[0] = r.convState
            cache[1] = r.state
            cache.offset += S
        }
        if isRecordingSpec {
            // Row t's arithmetic does not depend on the block length, so the
            // fused step on the first `keep` rows gives the state after row keep-1.
            lastSpecCapture = SpecCapture(convInput: r.window) { keep in
                Qwen4GDNStepFused.step(
                    qkv: qkv[0..., ..<keep], z: z[0..., ..<keep], b: b[0..., ..<keep],
                    a: a[0..., ..<keep], convState: convState, convWeight: convW, qScale: qScale,
                    aLog: aLog, dtBias: dtBias, state: state, normWeight: normW, eps: eps,
                    hk: hk, hv: hv, dk: dk, dv: dv
                ).state
            }
        }
        return outProj(r.out)
    }

    var isRecordingSpec = false
    var lastSpecCapture: SpecCapture?

    /// Keep the first `keep` verify rows: rerun the recurrence on them from the
    /// pre-verify state and slice the conv window that ends at row `keep`.
    func rollbackSpeculation(cache: ArraysCache, keep: Int, offsetBefore: Int) -> Bool {
        guard let cap = lastSpecCapture else { return false }
        let window = convKernelSize - 1
        let rows = cap.convInput.dim(1) - window
        guard keep >= 1, keep <= rows else { return false }
        let state = cap.stateAfter(keep)
        cache[0] = contiguous(cap.convInput[0..., keep ..< (keep + window)])
        cache[1] = state
        cache.offset = offsetBefore + keep
        return true
    }
}

final class Qwen4ExpQSAIndexer: Module {
    let nHeads: Int
    let kvHeads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int
    let blockTopk: Int
    let ropeTheta: Float
    let rotaryDims: Int
    let mropeSection: [Int]

    @ModuleInfo(key: "index_qk_proj") var indexQkProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayernorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayernorm: Qwen4ExpRMSNorm

    init(_ args: Qwen4ExpTextConfiguration) {
        self.nHeads = args.indexerNHeads
        self.kvHeads = args.indexerKvHeads
        self.headDim = args.indexerHeadDim
        self.tokenBudget = args.indexerBudget
        self.compressRatio = max(1, args.indexerCompressRatio)
        self.blockTopk = tokenBudget / compressRatio
        self.ropeTheta = args.ropeTheta
        // The attention's rotary width (head_dim, not indexer_head_dim), as mlx-lm.
        self.rotaryDims = max(2, Int(Float(args.headDim) * args.partialRotaryFactor))
        self.mropeSection = args.mropeSection

        _indexQkProj.wrappedValue = Linear(
            args.hiddenSize, (nHeads + kvHeads) * headDim, bias: false)
        _qLayernorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kLayernorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray, cache: QSAKVCache?, positionIds: MLXArray?
    ) -> QSASelection {
        fromProjected(indexQkProj(hiddenStates), cache: cache, positionIds: positionIds)
    }

    /// The QSA row mask, plus (single-row calls only) the selected blocks as
    /// token indices, so the attention can gather instead of scanning the whole
    /// cache (oMLX `contiguous_causal_gathered_qsa_decode`).
    struct QSASelection {
        let mask: MLXArray?
        /// [1, tokenBudget] int32, chronological; nil when the call is dense.
        let gatheredTokens: MLXArray?
        /// Verify windows (S > 1): the same rows per query plus the validity of
        /// each slot, because the selection width is fixed while a row may own
        /// fewer complete blocks.
        var gatheredRows: MLXArray?
        var gatheredValid: MLXArray?
    }

    func fromProjected(
        _ qk: MLXArray, cache: QSAKVCache?, positionIds: MLXArray?
    ) -> QSASelection {
        let B = qk.dim(0)
        let S = qk.dim(1)
        let pastLen = cache?.offset ?? 0
        var pos = positionIds
        if pos == nil {
            // Text after an image continues at its position delta.
            let base = pastLen + (cache?.positionDelta ?? 0)
            let positions = MLXArray(Array(base ..< (base + S)))
            pos = broadcast(positions.expandedDimensions(axis: 0), to: [B, S])
        }

        let split = qk.reshaped(B, S, nHeads + kvHeads, headDim)
        var query = split[0..., 0..., 0 ..< nHeads, 0...]
        var rawKeys = split[0..., 0..., nHeads..., 0...].squeezed(axis: 2)
        query = qLayernorm(query).transposed(0, 2, 1, 3)

        let fullPositionIds: MLXArray
        if let cache {
            (rawKeys, fullPositionIds) = cache.updateIndexer(keys: rawKeys, positionIds: pos!)
        } else {
            fullPositionIds = pos!
        }

        let keyLen = rawKeys.dim(1)
        let maxCompleteBlocks = keyLen / compressRatio
        if maxCompleteBlocks <= blockTopk {
            return QSASelection(mask: nil, gatheredTokens: nil)
        }

        query = rotaryAtPositions(
            query, positions: pos!, theta: ropeTheta, rotaryDims: rotaryDims, sections: mropeSection)

        let completeKeyLen = maxCompleteBlocks * compressRatio
        var pooled = rawKeys[0..., 0 ..< completeKeyLen, 0...]
            .reshaped(B, maxCompleteBlocks, compressRatio, headDim)
        pooled = kLayernorm(pooled.asType(.float32).mean(axis: 2).asType(rawKeys.dtype))
            .expandedDimensions(axis: 1)

        let blockStarts = MLXArray(Array(0 ..< maxCompleteBlocks).map { $0 * compressRatio })
        let blockPos: MLXArray
        if fullPositionIds.ndim == 3 {
            blockPos = takeAlong(fullPositionIds, blockStarts.reshaped([1, 1, maxCompleteBlocks]), axis: -1)
        } else {
            blockPos = takeAlong(
                fullPositionIds, broadcast(blockStarts.expandedDimensions(axis: 0), to: [B, maxCompleteBlocks]),
                axis: -1)
        }
        pooled = rotaryAtPositions(
            pooled, positions: blockPos, theta: ropeTheta, rotaryDims: rotaryDims,
            sections: mropeSection)

        // Sum over heads of relu(q.k), as mlx-lm and mlx-vlm.
        var scores = MLX.maximum(
            query.asType(.float32).matmul(pooled.asType(.float32).transposed(0, 1, 3, 2)),
            MLXArray(Float(0))
        ).sum(axis: 1)
        scores = scores / sqrt(Float(headDim))

        let queryEnds = MLXArray(Array((pastLen + 1) ... (pastLen + S)))
        let completeCounts = queryEnds / compressRatio
        let blockIdx = MLXArray(Array(0 ..< maxCompleteBlocks))
        let validBlocks =
            blockIdx.reshaped([1, 1, maxCompleteBlocks])
            .< completeCounts.reshaped([1, S, 1])
        scores = MLX.where(validBlocks, scores, MLXArray(-Float.greatestFiniteMagnitude))

        let kth = max(0, scores.dim(-1) - blockTopk)
        let selected = MLX.argPartition(scores, kth: kth, axis: -1)[.ellipsis, kth...]
        // oMLX's indexer keeps exactly `block_topk` blocks (language.py:1870,
        // `mx.argpartition(scores, kth=-block_topk)[..., -block_topk:]`), not
        // every block tied at the k-th score. Building the mask from the same
        // set is what makes the gathered window (`gatheredRows` below) equal the
        // masked dense path; the previous `scores .>= kthScores` kept ties, so
        // the two sets differed whenever scores tied.
        let selectedCount = selected.dim(-1)
        let rowsFlat = broadcast(
            MLXArray(Array(0 ..< (B * S))).reshaped([B, S, 1]), to: [B, S, selectedCount])
        // Only blocks the row has completed; argPartition's top-k can reach past
        // the causal end when scores tie at the minimum.
        let slot = (rowsFlat * maxCompleteBlocks
            + MLX.where(selected .< completeCounts.reshaped([B, S, 1]), selected, maxCompleteBlocks))
            .flattened()
        // Out-of-range slots land on a trailing dummy element, so they cannot
        // clobber a real hit at index 0.
        let total = B * S * maxCompleteBlocks
        let inRange = (slot .< total) .&& (slot .>= 0)
        let clamped = MLX.where(inRange, slot, total)
        var blockHits = MLXArray.zeros([total + 1], dtype: .bool)
        blockHits[clamped] = inRange
        blockHits = blockHits[0 ..< total]
        var selectedTokens = MLX.repeated(
            blockHits.reshaped([B, S, maxCompleteBlocks]), count: compressRatio, axis: -1)
        if completeKeyLen < keyLen {
            let pad = MLXArray.zeros([B, S, keyLen - completeKeyLen], dtype: selectedTokens.dtype)
            selectedTokens = concatenated([selectedTokens, pad], axis: -1)
        }

        let tokenIndices = MLXArray(Array(0 ..< keyLen))
        let tailStarts = completeCounts * compressRatio
        let tail =
            (tokenIndices.reshaped([1, 1, keyLen]) .>= tailStarts.reshaped([1, S, 1]))
            .&& (tokenIndices.reshaped([1, 1, keyLen]) .< queryEnds.reshaped([1, S, 1]))
        let causal = tokenIndices.reshaped([1, 1, keyLen]) .< queryEnds.reshaped([1, S, 1])
        let useSparse = completeCounts .> blockTopk
        selectedTokens = MLX.where(useSparse.reshaped([1, S, 1]), selectedTokens .|| tail, causal)
        // oMLX `_row_exact_gathered_verify_eligible`: the selection is built from
        // the index cache, so it is only usable while that cache and the row cache
        // agree. When they diverge (a caller that advanced KV without the indexer,
        // or a rolled-back cache) the gathered row list would be shorter than the
        // keys and the mask cannot broadcast - measured as a hard
        // `broadcast_shapes (1,1,2,3002) vs (1,16,2,3004)` trap at a 3000-token
        // cache. Decline instead.
        if let cache, cache.offset > 0,
            cache.indexKeys?.dim(1) != cache.offset
                || cache.indexPositionIds?.dim(-1) != cache.offset
        {
            return QSASelection(mask: selectedTokens.expandedDimensions(axis: 1), gatheredTokens: nil)
        }
        let pastBudget = (cache?.offset ?? 0) + S > tokenBudget
        // oMLX `batched_causal_block_selection`: every row gets its own
        // chronological token list plus the validity of each slot (a row early in
        // the window owns fewer complete blocks). For one row this is the list the
        // decode gather uses (`gatheredTokens`), kept for that call site.
        let blockOffsets = MLXArray(Int32(0) ..< Int32(compressRatio))
        let chosen = MLX.sorted(selected, axis: -1).asType(.int32)  // [B, S, blockTopk]
        let chosenCount = chosen.dim(-1)
        let blockTokens = (chosen.reshaped([B, S, chosenCount, 1]) * Int32(compressRatio)
            + blockOffsets).reshaped([B, S, chosenCount * compressRatio])
        let tailWidth = compressRatio - 1
        let blockTail = completeCounts.reshaped([B, S, 1]) * Int32(compressRatio)
            + MLXArray(Int32(0) ..< Int32(tailWidth))
        let rows = concatenated([blockTokens, blockTail], axis: -1)
        let rowValid = concatenated(
            [
                MLX.repeated(
                    chosen .< completeCounts.reshaped([B, S, 1]), count: compressRatio, axis: -1),
                blockTail .< queryEnds.reshaped([B, S, 1]),
            ], axis: -1)
        // `0` alone would promote the result to float32, and `take` rejects
        // non-integral indices.
        // oMLX `_row_exact_gathered_verify_eligible`: the gather only pays past
        // the token budget. Below it the selection is "everything the row can
        // see", so gathering materialises a [rows, budget, kvHeads, headDim]
        // tensor to attend the same keys the dense mask already covers - measured
        // on Qwen4-35B-A3B at a 900-token context (budget 2048), that turned the
        // verify forward from 12.4 ms into 23.0 ms at 4 rows.
        guard pastBudget else {
            return QSASelection(mask: selectedTokens.expandedDimensions(axis: 1), gatheredTokens: nil)
        }
        let flatRows = MLX.where(rowValid, rows, MLXArray(Int32(0)))
            .asType(.int32).reshaped([B * S, rows.dim(-1)])
        let flatValid = rowValid.reshaped([B * S, rows.dim(-1)])
        return QSASelection(
            mask: selectedTokens.expandedDimensions(axis: 1),
            // The single-row decode gather reads `gatheredTokens`.
            gatheredTokens: S == 1 ? flatRows[0 ..< 1, 0...] : nil,
            gatheredRows: flatRows, gatheredValid: flatValid)
    }
}

final class Qwen4ExpAttention: Module {
    /// `NOVAMLX_QWEN4_QSA_GATHER=0` keeps the dense masked attention.
    nonisolated(unsafe) static var qsaGatherEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_QSA_GATHER"] != "0"

    /// OFF: not because the kernel measured wrong, but because I could not build
    /// a fixture that says the same thing twice. With seeded replays into separate
    /// caches the same test measured maxDiff 0.0 (offsets 126/126) in one run and
    /// 0.132 (offsets 126/132) in another, i.e. the two "identical" caches were
    /// not identical, so neither reading is trustworthy. Until the fixture is
    /// provably isolated, the window gather stays opt-in
    /// (`NOVAMLX_QWEN4_QSA_GATHER_WINDOW=1`); the single-row decode gather, which
    /// is bit-identical on a stable fixture, is on.
    nonisolated(unsafe) static var qsaGatherWindowEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_QSA_GATHER_WINDOW"] == "1"

    let attentionHeads: Int
    let kvHeads: Int
    let scale: Float
    let headDim: Int

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4ExpQSAIndexer

    let rope: RoPELayer
    let ropeTheta: Float
    let rotaryDims: Int
    let mropeSection: [Int]

    init(_ args: Qwen4ExpTextConfiguration) {
        let headDim = args.headDim
        self.headDim = headDim
        self.attentionHeads = args.attentionHeads
        self.kvHeads = args.kvHeads
        self.scale = pow(Float(headDim), -0.5)

        _qProj.wrappedValue = Linear(
            args.hiddenSize, args.attentionHeads * headDim * 2, bias: args.attentionBias)
        _kProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _vProj.wrappedValue = Linear(
            args.hiddenSize, args.kvHeads * headDim, bias: args.attentionBias)
        _oProj.wrappedValue = Linear(
            args.attentionHeads * headDim, args.hiddenSize, bias: args.attentionBias)
        _qNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = Qwen4ExpRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _indexer.wrappedValue = Qwen4ExpQSAIndexer(args)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
        self.ropeTheta = args.ropeTheta
        self.rotaryDims = max(1, ropeDims)
        self.mropeSection = args.mropeSection
        self.rope = initializeRope(
            dims: max(1, ropeDims),
            base: args.ropeTheta,
            traditional: false,
            scalingConfig: args.ropeScaling,
            maxPositionEmbeddings: args.maxPositionEmbeddings
        )
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        positionIds: MLXArray?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)
        let qsaCache = cache as? QSAKVCache
        // Try before indexer(): it appends to the cache even on a dense row.
        if Qwen4AttnFused.available,
            let result = fusedCall(x, mask: mask, cache: cache, positionIds: positionIds)
        {
            Qwen4PathTrace.current?.record(.fusedAttention)
            return result
        }
        let selection = indexer(x, cache: qsaCache, positionIds: positionIds)
        var attnMask = mask
        if let qsa = selection.mask {
            switch mask {
            case .none, .causal:
                attnMask = .array(qsa)
            case .array(let existing):
                if existing.dtype == .bool {
                    attnMask = .array(existing .&& qsa)
                } else {
                    let bias = MLX.where(
                        qsa, MLXArray(0, dtype: existing.dtype),
                        MLXArray(-Float.greatestFiniteMagnitude, dtype: existing.dtype))
                    attnMask = .array(existing + bias)
                }
            case .arrays(let arrays):
                if let existing = arrays.first {
                    attnMask = .array(existing.dtype == .bool ? existing .&& qsa : existing)
                } else {
                    attnMask = .array(qsa)
                }
            }
        }

        let qProjOutput = qProj(x)
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)
        var keys = kProj(x)
        var values = vProj(x)

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        if let positionIds, positionIds.ndim == 3 {
            // Image prompt: MRoPE at the (t, h, w) positions [3, B, L].
            queries = rotaryAtPositions(
                queries, positions: positionIds, theta: ropeTheta, rotaryDims: rotaryDims,
                sections: mropeSection)
            keys = rotaryAtPositions(
                keys, positions: positionIds, theta: ropeTheta, rotaryDims: rotaryDims,
                sections: mropeSection)
        } else {
            let offset = cache?.ropeOffset
            queries = applyRotaryPosition(rope, to: queries, offset: offset)
            keys = applyRotaryPosition(rope, to: keys, offset: offset)
        }

        // oMLX `contiguous_causal_gathered_qsa_decode`: a decode row attends to
        // the selected blocks only, so its cost is bounded by the token budget
        // instead of the cache length.
        if L == 1, let tokens = selection.gatheredTokens,
            Self.qsaGatherEnabled, let qsa = cache as? QSAKVCache,
            type(of: qsa) == QSAKVCache.self,
            qsa.positionDelta == 0
        {
            let (cachedKeys, cachedValues) = qsa.update(keys: keys, values: values)
            let rows = tokens.flattened()
            let gathered = attentionWithCacheUpdate(
                queries: queries,
                keys: cachedKeys.transposed(0, 2, 1, 3)[0..., rows, 0..., 0...]
                    .transposed(0, 2, 1, 3),
                values: cachedValues.transposed(0, 2, 1, 3)[0..., rows, 0..., 0...]
                    .transposed(0, 2, 1, 3),
                cache: nil, scale: scale, mask: .none
            )
            return oProj(sigmoidMultiply(gathered.transposed(0, 2, 1, 3).reshaped(B, L, -1), gate))
        }

        let output = attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: scale, mask: attnMask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        // oMLX `contiguous_causal_gathered_qsa`: a verify window attends to the
        // rows each of its queries selected, so the gather width is the token
        // budget rather than the cache length.
        if L >= 1, Self.qsaGatherEnabled, (L == 1 || Self.qsaGatherWindowEnabled), B == 1, L <= Qwen4AttnFused.maxRows,
            let selected = selection.gatheredRows, let valid = selection.gatheredValid,
            let qsa = cache as? QSAKVCache, type(of: qsa) == QSAKVCache.self,
            qsa.positionDelta == 0
        {
            let (cachedKeys, cachedValues) = qsa.update(keys: keys, values: values)
            let gathered = gatheredAttention(
                queries: queries, keys: cachedKeys, values: cachedValues,
                selected: selected, valid: valid)
            return oProj(sigmoidMultiply(gathered.reshaped(B, L, -1), gate))
        }

        return oProj(sigmoidMultiply(output, gate))
    }

    /// oMLX `_gather_kv_rows_stored` at batch one: take along the stored token
    /// axis, then lay the result out as [rows, kvHeads, width, headDim].
    private func gatherRows(_ cache: MLXArray, indices: MLXArray) -> MLXArray {
        let rows = indices.dim(0)
        let width = indices.dim(1)
        let taken = MLX.take(cache[0], indices.flattened().asType(.int32), axis: 1)
        return taken.reshaped([kvHeads, rows, width, headDim]).transposed(1, 0, 2, 3)
    }

    /// oMLX `contiguous_causal_gathered_qsa`, the portable branch: grouped fp32
    /// score matmul, divide by sqrt(headDim), invalid slots to the float minimum,
    /// softmax over the gathered axis, cast back to the activation dtype, then
    /// the value product.
    func gatheredAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        selected: MLXArray, valid: MLXArray
    ) -> MLXArray {
        let rows = selected.dim(0)
        let groups = attentionHeads / kvHeads
        let gk = gatherRows(keys, indices: selected)
        let gv = gatherRows(values, indices: selected)
        let q = queries.transposed(0, 2, 1, 3)[0]
            .reshaped([rows, kvHeads, groups, headDim]).asType(.float32)
        var scores = MLX.matmul(q, gk.asType(.float32).transposed(0, 1, 3, 2))
        scores = scores / sqrt(Float(headDim))
        scores = MLX.where(
            valid[0..., .newAxis, .newAxis, 0...], scores,
            MLXArray(-Float.greatestFiniteMagnitude))
        let probs = softmax(scores, axis: -1).asType(queries.dtype)
        return MLX.matmul(probs, gv).reshaped([rows, attentionHeads * headDim])
    }

    /// `inv_freq` and the MRoPE axis of every frequency pair, built once.
    private var attnTables: (invFreq: MLXArray, selector: MLXArray)?
    private func frequencyTables() -> (MLXArray, MLXArray) {
        if let hit = attnTables { return hit }
        let half = max(1, rotaryDims / 2)
        let idx = MLXArray(Array(0 ..< half)).asType(.float32)
        let invFreq = (1.0 / MLX.pow(MLXArray(ropeTheta), idx * (2.0 / Float(rotaryDims))))
            .contiguous()
        let selector = MLXArray(qwen4MRoPEAxes(sections: mropeSection, half: half)).contiguous()
        eval(invFreq, selector)
        attnTables = (invFreq, selector)
        return (invFreq, selector)
    }

    /// oMLX `_fused_tile`.
    static func fusedTile(rows: Int) -> (Int, Int) {
        if rows == 1 { return (1, 2) }
        return rows % 2 == 0 ? (2, 4) : (1, 4)
    }

    /// The four projections of a row group in one launch (oMLX runs
    /// `row_exact_qmv.quantized_linears_tiled` over the stacked q/k/v/index
    /// bank). Nil when they do not share a transcribed layout.
    func projectedTogether(_ x: MLXArray, rows: Int) -> [MLXArray]? {
        let banks = [qProj, kProj, vProj, indexer.indexQkProj]
        let linears = banks.compactMap { $0 as? QuantizedLinear }
        if linears.isEmpty {
            // QuantizedLinear subclasses Linear. Only exact, bias-free Linear
            // instances have the raw weight semantics of the GEMV kernel.
            guard banks.allSatisfy({ type(of: $0) == Linear.self && $0.bias == nil }) else {
                return nil
            }
            var outputs = [MLXArray]()
            for bank in banks {
                guard let out = RowExactGemv.linear(weight: bank.weight, x: x) else { return nil }
                outputs.append(out)
            }
            Qwen4PathTrace.current?.record(.gemv, count: outputs.count)
            return outputs
        }
        guard linears.count == banks.count else { return nil }
        // oMLX arms `vk_group_sg8` for 4..8 rows before the row-exact tile group:
        // one pass over all four weight banks, and it also folds the gate/up-style
        // second matrix. Falls through to `RowExactQMV` when the tuple is not one
        // of the captured group kernels.
        if rows >= Qwen4VerifyQMM.sg8MinRows, rows <= Qwen4VerifyQMM.sg8MaxRows,
            let grouped = Qwen4VerifyQMM.sg8Group(linears, x.reshaped([rows, x.dim(-1)])),
            grouped.count == linears.count
        {
            return grouped
        }
        let (rowsPerGroup, rps) = Self.fusedTile(rows: rows)
        let unrolled = rows > 1
            && RowExactQMV.unrolledTileOk(
                bits: linears[0].bits, rps: rps, rowsPerGroup: rowsPerGroup)
        let out = RowExactQMV.linearsTiled(
            linears, x, rowsPerGroup: rowsPerGroup, rps: rps, unrolled: unrolled)
        if out == nil {
            let k = x.dim(-1)
            Self.lastDecline = "rowExactGroup[qn=\(linears[0].weight.dim(0)) bits=\(linears.map { $0.bits })"
                + " supported=\(linears.map { RowExactQMV.kernelSupported($0, k: k, dtype: x.dtype) })"
                + " w=\(linears[0].weight.shape)\(linears[0].weight.dtype)"
                + " sc=\(linears[0].scales.shape)\(linears[0].scales.dtype)"
                + " bi=\(String(describing: linears[0].biases?.dtype)) mode=\(linears[0].mode) ndim=\(linears[0].weight.ndim)"
                + " tile=(\(rowsPerGroup),\(rps)) rows=\(rows)]"
        }
        return out
    }

    /// oMLX `_fused_forward`: for 1..16 dense rows, the q/k norms and MRoPE in
    /// one launch and SDPA with the gate in a pair, with the projections and
    /// `o_proj` row-exact through `RowExactQMV`. Nil when the call must take the
    /// composed path.
    /// Why the fused path declined last, for tests and the profiler.
    nonisolated(unsafe) public static var lastDecline = "n/a"

    func fusedCall(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?, positionIds: MLXArray?
    ) -> MLXArray? {
        let rows = x.dim(1)
        switch mask {
        case .causal: break
        case .none where rows == 1: break
        default: return nil
        }
        guard Qwen4AttnFused.available, x.dim(0) == 1, rows >= 1,
            rows <= Qwen4AttnFused.maxRows,
            qNorm.groupSize == nil, kNorm.groupSize == nil, qNorm.eps == kNorm.eps,
            positionIds == nil || positionIds!.ndim != 3,
            x.dtype == .bfloat16 || x.dtype == .float16,
            let qsa = cache as? QSAKVCache, type(of: qsa) == QSAKVCache.self,
            qsa.positionDelta == 0,
            headDim == 256, rotaryDims == 64, kvHeads > 0, attentionHeads % (2 * kvHeads) == 0,
            (qsa.indexKeys?.dim(1) ?? 0) == qsa.offset,
            (qsa.indexPositionIds?.dim(-1) ?? 0) == qsa.offset,
            // Mirror fromProjected's dense decision before mutating either cache.
            (qsa.offset + rows) / indexer.compressRatio <= indexer.blockTopk
        else {
            Self.lastDecline = "gate"
            return nil
        }
        let past = qsa.offset
        guard let plan = Qwen4AttnFused.rowPlan(firstKeys: past + 1, lastKeys: past + rows) else {
            Self.lastDecline = "rowPlan"
            return nil
        }
        guard let projected = projectedTogether(x.reshaped([rows, x.dim(-1)]), rows: rows) else {
            return nil  // projectedTogether recorded the reason
        }
        guard projected.count == 4 else {
            Self.lastDecline = "projectedCount"
            return nil
        }
        let qOut = projected[0]
        let kOut = projected[1]
        let vOut = projected[2]
        let indexOut = projected[3]
        // Commit point: no fallback after appending the projected index keys.
        _ = indexer.fromProjected(
            indexOut.reshaped([1, rows, -1]), cache: qsa, positionIds: positionIds)
        let (invFreq, selector) = frequencyTables()
        let positions = broadcast(
            MLXArray(Array((past ..< (past + rows)).map(Int32.init))).reshaped([1, rows]),
            to: [3, 1, rows])
        let (queries, keys) = Qwen4AttnFused.prepQK(
            qProj: qOut, kProj: kOut, qScale: qNorm.floatScale(), kScale: kNorm.floatScale(),
            eps: qNorm.eps, positionIds: positions, invFreq: invFreq, positionSelector: selector,
            heads: attentionHeads, kvHeads: kvHeads, headDim: headDim, rotaryDim: rotaryDims)
        let gate = sigmoid(
            qOut.reshaped([rows, attentionHeads, 2 * headDim]).split(parts: 2, axis: -1)[1]
                .reshaped([rows, -1]))
        let (cachedKeys, cachedValues) = qsa.update(
            keys: keys, values: vOut.reshaped([1, rows, kvHeads, headDim]).transposed(0, 2, 1, 3))
        let attn = Qwen4AttnFused.denseSDPAGate(
            queries: queries, keys: cachedKeys, values: cachedValues, gate: gate, scale: scale,
            plan: plan)
        // `o_proj`, row-exact (oMLX `_fused_output`).
        let (rowsPerGroup, rps) = Self.fusedTile(rows: rows)
        if let o = oProj as? QuantizedLinear,
            let y = RowExactQMV.linearsTiled(
                [o], attn, rowsPerGroup: rowsPerGroup, rps: rps,
                unrolled: rows > 1
                    && RowExactQMV.unrolledTileOk(
                        bits: o.bits, rps: rps, rowsPerGroup: rowsPerGroup))?.first
        {
            return y.reshaped([1, rows, o.weight.dim(0)])
        }
        return oProj(attn.reshaped([1, rows, attentionHeads * headDim]))
    }
}

final class Qwen4ExpSparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen4ExpTextConfiguration) {
        self.normTopkProb = args.normTopkProb
        self.numExperts = max(args.numExperts, 1)
        self.topK = max(1, min(args.numExpertsPerTok, max(args.numExperts, 1)))
        _gate.wrappedValue = Linear(args.hiddenSize, self.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: self.numExperts
        )
        _sharedExpert.wrappedValue = Qwen3NextMLP(
            dimensions: args.hiddenSize, hiddenDimensions: args.sharedExpertIntermediateSize)
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // One-token decode replays a traced graph (oMLX compiles its decode
        // paths): the Swift->C per-op cost of ~2200 ops disappears, and the
        // launch sequence is issued from C++ instead.
        // Debug: kept for reference. Custom Metal kernels do not replay inside
        // `compile` (a 4-row verify went 12.4 -> 19.2 ms), so only the plain
        // one-token decode is traced, where it is a pure win (107 -> 122 tok/s).
        if Self.compileDecode, x.ndim == 3, x.dim(1) == 1,
           x.dtype == .bfloat16 || x.dtype == .float16,
           let fn = compiledShortRows(rows: x.dim(1))
        {
            return fn([x])[0]
        }
        return composedCall(x)
    }

    /// `NOVAMLX_QWEN4_MOE_COMPILE=0` keeps the per-op path.
    nonisolated(unsafe) static var compileDecode =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_MOE_COMPILE"] != "0"

    private let compileLock = NSLock()
    /// One trace per row count (`compile` re-traces on a new shape).
    private var compiledFns: [Int: ([MLXArray]) -> [MLXArray]] = [:]
    private var compiledWeights: [ObjectIdentifier] = []

    private func compiledShortRows(rows: Int) -> (([MLXArray]) -> [MLXArray])? {
        compileLock.lock()
        defer { compileLock.unlock() }
        var key = [ObjectIdentifier(gate), ObjectIdentifier(sharedExpert)]
        if let fused = switchMLP.fusedGateUp { key.append(ObjectIdentifier(fused)) }
        if key != compiledWeights {
            compiledFns.removeAll()
            compiledWeights = key
        }
        if let f = compiledFns[rows], key == compiledWeights { return f }
        let fn = `compile`(inputs: []) { [unowned self] xs -> [MLXArray] in
            [self.composedCall(xs[0])]
        }
        compiledFns[rows] = fn
        return fn
    }

    func composedCall(_ x: MLXArray) -> MLXArray {
        let flat = x.reshaped(-1, x.dim(-1))
        // oMLX `routed_window_logits` / `routed_decode_logits`: up to
        // `_TOPK_FOLD_MAX_ROWS` rows, the router softmax + top-k runs inside the
        // gate+up launch, so the block is gate+up+down in two launches instead
        // of three. Same bits as the routed path (`Qwen4GateUpTopkTests`).
        let rows = flat.dim(0)
        if let fused = fusedWeights, rows <= MoERoutedDecode.topkFoldMaxRows,
           Self.gateUpTopkEnabled, normTopkProb, MoERouterFused.isEnabled, type(of: gate) == Linear.self,
           gate.bias == nil, gate.weight.dim(0) % 128 == 0, gate.weight.dim(0) <= 4096,
           gate.weight.dtype == flat.dtype,
           let y = MoERoutedDecode.run(
               fused, x: flat, logits: gate(flat), topK: topK)
        {
            return y.reshaped(x.shape)
        }
        let (inds, scores) = route(x)
        // Decode and short verify windows (≤ 16 rows): two fused launches, one-token
        // arithmetic per row, so a verified row equals that token's decode step.
        if let fused = fusedWeights, x.size / x.dim(-1) <= MoERoutedDecode.maxRows,
           let y = MoERoutedDecode.run(
               fused, x: x.reshaped(-1, x.dim(-1)), inds: inds.reshaped(-1, topK),
               scores: scores.reshaped(-1, topK))
        {
            return y.reshaped(x.shape)
        }
        let y = switchMLP(x, inds)
        let combined = (y * scores[.ellipsis, .newAxis]).sum(axis: -2)
        var sharedY = sharedExpert(x)
        sharedY = sigmoid(sharedExpertGate(x)) * sharedY
        return combined + sharedY
    }

    /// `NOVAMLX_QWEN4_GATE_UP_TOPK=0` routes first and skips the folded launch.
    nonisolated(unsafe) static var gateUpTopkEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_GATE_UP_TOPK"] != "0"

    /// Expert indices and top-k scores. Short bf16/fp16 rows with a plain
    /// bias-free gate take the fused router (MoERouterFused, oMLX
    /// qwen35_moe_router): same selected set, scores within a reduction-order ulp.
    func route(_ x: MLXArray) -> (MLXArray, MLXArray) {
        if normTopkProb, MoERouterFused.isEnabled, type(of: gate) == Linear.self, gate.bias == nil,
           x.size / x.dim(-1) <= MoERouterFused.maxRows,
           let r = MoERouterFused.route(
               x: x.reshaped(-1, x.dim(-1)), weight: gate.weight, topK: topK)
        {
            var lead = Array(x.shape.dropLast())
            lead.append(topK)
            return (r.inds.reshaped(lead), r.scores.reshaped(lead))
        }
        return composedRoute(x)
    }

    func composedRoute(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let gates = softmax(gate(x), axis: -1, precise: true)
        let kth = gates.dim(-1) - topK
        let inds = MLX.argPartition(gates, kth: kth, axis: -1)[.ellipsis, kth...]
        var scores = takeAlong(gates, inds, axis: -1)
        if normTopkProb {
            scores = scores / scores.sum(axis: -1, keepDims: true)
        }
        return (inds, scores)
    }

    /// Set by ``prepareFusedRouting()`` once gate/up are fused and every weight
    /// is affine quantized.
    private(set) var fusedWeights: MoERoutedDecode.Weights?

    /// Tests: swap the fused weights (nil runs the composed path). Returns the old value.
    func fusedWeightsForTest(_ value: MoERoutedDecode.Weights?) -> MoERoutedDecode.Weights? {
        let old = fusedWeights
        fusedWeights = value
        return old
    }

    func prepareFusedRouting() {
        guard MoERoutedDecode.isEnabled, let gateUp = switchMLP.fusedGateUp,
              let down = switchMLP.downProj as? QuantizedSwitchLinear,
              let sg = sharedExpert.gateProj as? QuantizedLinear,
              let su = sharedExpert.upProj as? QuantizedLinear,
              let sd = sharedExpert.downProj as? QuantizedLinear,
              let eg = sharedExpertGate as? QuantizedLinear
        else { return }
        fusedWeights = MoERoutedDecode.Weights(
            gateUp: gateUp, down: down, sharedGate: sg, sharedUp: su, sharedDown: sd, expertGate: eg)
    }
}

/// A residual write that has not been applied yet (oMLX `write=(branch, gate)`):
/// `branch` [B, S, hidden] scaled per stream by `gate` [B, S, hc_count].
public struct Qwen4PendingWrite {
    public let branch: MLXArray
    public let gate: MLXArray
}

final class Qwen4ExpGatedResidual: Module {
    let hcCount: Int
    let hiddenSize: Int
    let useCombine: Bool

    @ModuleInfo(key: "hc_norm") var hcNorm: Qwen4ExpRMSNorm
    @ModuleInfo(key: "input_mix_weight_down") var inputMixDown: Linear
    @ModuleInfo(key: "input_mix_weight_up") var inputMixUp: Linear
    @ModuleInfo(key: "block_inject_weight") var blockInject: Linear?

    init(_ args: Qwen4ExpTextConfiguration, useCombine: Bool = true) {
        self.hcCount = args.hcCount
        self.hiddenSize = args.hiddenSize
        self.useCombine = useCombine
        let hcHidden = hcCount * hiddenSize
        _hcNorm.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps, groupSize: hiddenSize)
        _inputMixDown.wrappedValue = Linear(hcHidden, args.hcLowrank, bias: false)
        _inputMixUp.wrappedValue = Linear(args.hcLowrank, hcHidden, bias: false)
        if useCombine {
            _blockInject.wrappedValue = Linear(hcHidden, hcCount, bias: false)
        }
        super.init()
    }

    /// Weights for the fused HC kernels (oMLX `hc_fused`), rebuilt when a
    /// projection or the norm weight is replaced; nil inner = layout unsupported.
    private var hcKernelCache: (down: Linear, up: Linear, norm: MLXArray, w: HyperConnectionFused.Weights?)?

    private func hcKernelWeights(_ dtype: DType) -> HyperConnectionFused.Weights? {
        if let c = hcKernelCache, c.down === inputMixDown, c.up === inputMixUp, c.norm === hcNorm.weight {
            return c.w?.normWeight.dtype == dtype ? c.w : nil
        }
        let lowrank = inputMixUp.weight.dim(1) * 32 / ((inputMixUp as? QuantizedLinear)?.bits ?? 32)
        let w = HyperConnectionFused.Weights(
            normWeight: hcNorm.weight, eps: hcNorm.eps, down: inputMixDown, up: inputMixUp,
            hc: hcCount, hidden: hiddenSize, lowrank: lowrank, injectFused: isInjectFused)
        hcKernelCache = (inputMixDown, inputMixUp, hcNorm.weight, w)
        return w?.normWeight.dtype == dtype ? w : nil
    }

    func mixOnly(_ hyperInput: MLXArray) -> MLXArray {
        if !isInjectFused, blockInject == nil, HyperConnectionFused.isEnabled,
           hyperInput.ndim == 3, hyperInput.dim(0) * hyperInput.dim(1) <= HyperConnectionFused.maxRows,
           let w = hcKernelWeights(hyperInput.dtype),
           let (mixed, _) = HyperConnectionFused.forward(w, hyperInput)
        {
            return mixed
        }
        let normed = hcNorm(hyperInput)
        let down = inputMixDown(normed)
        var mix = silu(down * Qwen4ExpConst.scalar(1 / Float(hcCount), down.dtype))
        mix = sigmoid(inputMixUp(mix))
        mix = mix.reshaped(mix.shape.dropLast() + [hcCount, hiddenSize])
        let streams = normed.reshaped(normed.shape.dropLast() + [hcCount, hiddenSize])
        return (mix * streams).mean(axis: -2)
    }

    /// mlx-lm checkpoints store block inject as the last `hcCount` rows of
    /// `input_mix_weight_down`; keep them fused so one matmul serves both.
    private(set) var isInjectFused = false

    func useFusedInject(lowrank: Int) {
        guard useCombine, !isInjectFused else { return }
        isInjectFused = true
        update(modules: ModuleChildren.unflattened([
            "input_mix_weight_down": Linear(hcCount * hiddenSize, lowrank + hcCount, bias: false)
        ]))
        _blockInject.wrappedValue = nil
    }

    /// oMLX `write=`: the pending write is applied inside the norm kernel and the
    /// *written* stream is the passthrough. Falls back to the eager write plus the
    /// ordinary path when the kernels decline.
    func callAsFunction(
        _ hyperInput: MLXArray, write pending: Qwen4PendingWrite?, isLayerTail: Bool = false
    ) -> (MLXArray, MLXArray, MLXArray) {
        guard let pending else { return callAsFunction(hyperInput) }
        if HyperConnectionFused.isEnabled, hyperInput.ndim == 3,
            hyperInput.dim(0) * hyperInput.dim(1) <= HyperConnectionFused.maxRows,
            let w = hcKernelWeights(hyperInput.dtype),
            let r = HyperConnectionFused.forward(w, hyperInput, write: (pending.branch, pending.gate))
        {
            if let trace = Qwen4PathTrace.current {
                trace.record(.hcWrite)
                if isLayerTail { trace.record(.hcTail) }
            }
            return (r.0, r.1, r.2 ?? hyperInput[0..., 0..., 0 ..< 1] * 0)
        }
        let written = Qwen4ExpDecoderLayer.write(hyperInput, pending.branch, pending.gate)
        let (mixed, _, inject) = callAsFunction(written)
        return (mixed, written, inject)
    }

    func callAsFunction(_ hyperInput: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        if Self.compiledDecode, hyperInput.ndim == 3, hyperInput.dim(0) * hyperInput.dim(1) == 1,
           hyperInput.dtype == hcNorm.weight.dtype, let fn = compiledSingleRow()
        {
            let out = fn([hyperInput])
            return (out[0], hyperInput, out[1])
        }
        return composedCall(hyperInput)
    }

    /// `NOVAMLX_QWEN4_HC_COMPILE=0` keeps the per-op path.
    nonisolated(unsafe) static var compiledDecode =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_HC_COMPILE"] != "0"

    private let compileLock = NSLock()
    private var compiledFn: (([MLXArray]) -> [MLXArray])?
    private var compiledKey: [ObjectIdentifier] = []

    /// One-token decode traced once (oMLX `compile_hyper_connections`): the
    /// elementwise epilogues stop costing a dispatch each. The trace bakes the
    /// projections' parameters, so a swapped weight retraces.
    private func compiledSingleRow() -> (([MLXArray]) -> [MLXArray])? {
        compileLock.lock()
        defer { compileLock.unlock() }
        let key = [ObjectIdentifier(inputMixDown), ObjectIdentifier(inputMixUp), ObjectIdentifier(hcNorm)]
        if let f = compiledFn, key == compiledKey { return f }
        let fn = `compile`(inputs: []) { [unowned self] xs -> [MLXArray] in
            let (mixed, _, inject) = self.composedCall(xs[0])
            return [mixed, inject]
        }
        compiledFn = fn
        compiledKey = key
        return fn
    }

    /// The elementwise body both paths run.
    private func composedCall(_ hyperInput: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        if isInjectFused, HyperConnectionFused.isEnabled, hyperInput.ndim == 3,
           hyperInput.dim(0) * hyperInput.dim(1) <= HyperConnectionFused.maxRows,
           let w = hcKernelWeights(hyperInput.dtype),
           let (mixed, inject) = HyperConnectionFused.forward(w, hyperInput), let inject
        {
            return (mixed, hyperInput, inject)
        }
        let normed = hcNorm(hyperInput)
        if isInjectFused, Qwen4ExpFused.isEnabled, hyperInput.ndim == 3, hyperInput.dim(1) <= Qwen4ExpFused.maxRows {
            // Decode: one compiled kernel for the gates and one for the mix.
            let down = inputMixDown(normed)
            let lowrank = down.dim(-1) - hcCount
            let gates = Qwen4ExpFused.gates(hc: hcCount, lowrank: lowrank)([down])
            let up = inputMixUp(gates[0])
            let mixedInput = Qwen4ExpFused.mix(hc: hcCount, hidden: hiddenSize)([up, normed])[0]
            return (mixedInput, hyperInput, gates[1])
        }
        if isInjectFused {
            let down = inputMixDown(normed)
            let lowrank = down.dim(-1) - hcCount
            let invHc = Qwen4ExpConst.scalar(1 / Float(hcCount), down.dtype)
            var mix = silu(down[.ellipsis, ..<lowrank] * invHc)
            mix = sigmoid(inputMixUp(mix))
            mix = mix.reshaped(mix.shape.dropLast() + [hcCount, hiddenSize])
            let streams = normed.reshaped(normed.shape.dropLast() + [hcCount, hiddenSize])
            let mixedInput = (mix * streams).mean(axis: -2)
            let inject = Qwen4ExpConst.scalar(2, down.dtype) * sigmoid(down[.ellipsis, lowrank...] * invHc)
            return (mixedInput, hyperInput, inject)
        }
        var mix = silu(inputMixDown(normed) / Float(hcCount))
        mix = sigmoid(inputMixUp(mix))
        mix = mix.reshaped(mix.shape.dropLast() + [hcCount, hiddenSize])
        let streams = normed.reshaped(normed.shape.dropLast() + [hcCount, hiddenSize])
        let mixedInput = (mix * streams).mean(axis: -2)
        guard let blockInject else {
            return (mixedInput, hyperInput, MLXArray.ones(mixedInput.shape.dropLast() + [hcCount]))
        }
        let injectionWeights = 2 * sigmoid(blockInject(normed) / Float(hcCount))
        return (mixedInput, hyperInput, injectionWeights)
    }
}

// MARK: - PLE

final class Qwen4ExpShardedEmbedding: Module {
    let shardOffsets: [Int]
    let dims: Int
    @ModuleInfo(key: "shards") var shards: [Embedding]
    let weightScale: MLXArray

    init(numEmbeddings: Int, dims: Int, numShards: Int) {
        let shardsCount = max(1, min(numShards, numEmbeddings))
        let base = numEmbeddings / shardsCount
        let remainder = numEmbeddings % shardsCount
        var sizes = (0 ..< shardsCount).map { $0 < remainder ? base + 1 : base }
        if sizes.contains(0) {
            sizes = [numEmbeddings]
        }
        var offsets = [0]
        for size in sizes { offsets.append(offsets.last! + size) }
        self.shardOffsets = offsets
        self.dims = dims
        self.isPerHead = false
        self._shards.wrappedValue = sizes.map { Embedding(embeddingCount: max($0, 1), dimensions: dims) }
        self.weightScale = MLXArray.ones([1])
        super.init()
    }

    /// One table per n-gram head (mlx-lm layout, e.g. mlx-community Qwen4-35B-A3B):
    /// `shards[h]` holds exactly head `h`'s prime-sized vocabulary.
    let isPerHead: Bool

    init(headSizes: [Int], dims: Int) {
        var offsets = [0]
        for size in headSizes { offsets.append(offsets.last! + size) }
        self.shardOffsets = offsets
        self.dims = dims
        self.isPerHead = true
        self._shards.wrappedValue = headSizes.map { Embedding(embeddingCount: max($0, 1), dimensions: dims) }
        self.weightScale = MLXArray.ones([1])
        super.init()
    }

    /// Official FP8 checkpoints keep the n-gram tables as E4M3 bytes (uint8): decode
    /// only the gathered rows, so the 20 GB of tables stay 1 byte per value.
    static func decoded(_ rows: MLXArray) -> MLXArray {
        rows.dtype == .uint8 ? fromFP8(rows, dtype: .bfloat16) : rows
    }

    func callAsFunction(_ indices: MLXArray) -> MLXArray {
        if isPerHead, indices.dim(-1) == shards.count {
            // indices [..., H] carry global ids (head offset included).
            let local = indices.asType(.int32)
            var heads = [MLXArray]()
            heads.reserveCapacity(shards.count)
            for h in 0 ..< shards.count {
                let ids = local[.ellipsis, h] - Int32(shardOffsets[h])
                heads.append(Self.decoded(shards[h](ids)) * weightScale)
            }
            return stacked(heads, axis: -2)
        }
        let shape = indices.shape
        let flat = indices.reshaped([-1]).asType(.int32)
        if flat.size == 0 {
            return MLXArray.zeros(shape + [dims], dtype: weightScale.dtype)
        }
        let offs = MLXArray(shardOffsets.map { Int32($0) })
        let ge = expandedDimensions(flat, axis: 1) .>= expandedDimensions(offs, axis: 0)
        let shardIdx = clip(ge.asType(.int32).sum(axis: 1) - 1, min: 0, max: shards.count - 1)
        let starts = takeAlong(
            expandedDimensions(offs, axis: 0), expandedDimensions(shardIdx, axis: 1), axis: 1
        ).reshaped([-1])
        let local = flat - starts
        var result = MLXArray.zeros([flat.size, dims], dtype: weightScale.dtype)
        for s in 0 ..< shards.count {
            let mask = shardIdx .== MLXArray(Int32(s))
            let vals = Self.decoded(shards[s](local)) * weightScale
            result = MLX.which(expandedDimensions(mask, axis: 1), vals, result)
        }
        return result.reshaped(shape + [dims])
    }
}

final class Qwen4ExpNGramEmbedding: Module {
    let ngramSize: Int
    let contextLen: Int
    let headsPerNgram: Int
    let ngramHeads: Int
    let eosTokenId: Int
    @ParameterInfo(key: "layer_multipliers") var layerMultipliers: MLXArray
    @ParameterInfo(key: "ngram_heads_vocab_sizes") var ngramHeadsVocabSizes: MLXArray
    @ParameterInfo(key: "ngram_heads_offsets") var ngramHeadsOffsets: MLXArray

    @ModuleInfo(key: "ngram_embedding") var ngramEmbedding: Qwen4ExpShardedEmbedding
    let headVocabSizes: [Int]
    let perHeadDim: Int
    /// Verify recording: `[history before ++ verify ids]` (cache slot 3 input).
    var isRecordingSpec = false
    var lastSpecHistory: MLXArray?

    /// Slot 3 after keeping only the first `keep` verify ids.
    func rollbackSpeculation(cache: ArraysCache, keep: Int, rows: Int) -> Bool {
        guard let history = lastSpecHistory else { return false }
        let end = history.dim(1) - (rows - keep)
        guard end > 0 else { return false }
        cache[3] = history[0..., max(0, end - contextLen) ..< end].asType(.int64)
        return true
    }

    /// Switch to one table per head (mlx-lm checkpoint layout). Call before
    /// quantization and weight update.
    func usePerHeadTables() {
        guard !ngramEmbedding.isPerHead else { return }
        let replacement = Qwen4ExpShardedEmbedding(headSizes: headVocabSizes, dims: perHeadDim)
        update(modules: ModuleChildren.unflattened(["ngram_embedding": replacement]))
    }

    init(_ args: Qwen4ExpTextConfiguration, embeddingDim: Int, layerIdx: Int, pleLayerIndex: Int) {
        self.ngramSize = max(args.ngramSize, 2)
        self.contextLen = ngramSize - 1
        self.headsPerNgram = args.headsPerNgram
        self.ngramHeads = contextLen * headsPerNgram
        self.eosTokenId = args.eosTokenId
        self._layerMultipliers.wrappedValue = buildLayerMultipliers(
            unigramVocabSize: args.vocabularySize,
            ngramSize: ngramSize,
            pleLayerIndex: pleLayerIndex,
            seed: args.seed
        )

        var headVocabSizes = [Int]()
        var headOffsets = [Int]()
        var total = 0
        for headIdx in 0 ..< ngramHeads {
            let globalHead = pleLayerIndex * ngramHeads + headIdx
            let size = nthPrimeAfter(start: args.ngramVocabSizeBase - 1, count: globalHead + 1)
            headVocabSizes.append(size)
            headOffsets.append(total)
            total += size
        }
        self._ngramHeadsVocabSizes.wrappedValue = MLXArray(headVocabSizes.map { Int64($0) })
        self._ngramHeadsOffsets.wrappedValue = MLXArray(headOffsets.map { Int64($0) })

        let divisor = max(args.makeNgramVocabSizeDivisibleBy, 1)
        let padded = ((total + divisor - 1) / divisor) * divisor
        let perHeadDim = max(1, embeddingDim / max(ngramHeads, 1))
        self.headVocabSizes = headVocabSizes
        self.perHeadDim = perHeadDim
        _ngramEmbedding.wrappedValue = Qwen4ExpShardedEmbedding(
            numEmbeddings: max(padded, 1),
            dims: perHeadDim,
            numShards: max(1, args.splitNgramParts)
        )
        super.init()
        _ = layerIdx
    }

    private func shiftRightIgnoreEos(_ tokenIds: MLXArray, shift: Int) -> MLXArray {
        if shift == 0 { return tokenIds }
        let B = tokenIds.dim(0)
        let L = tokenIds.dim(1)
        let positions = MLXArray(Array(0 ..< L)).asType(.int64)
        let eosPositions = MLX.where(
            tokenIds .== MLXArray(Int64(eosTokenId)), positions, MLXArray(Int64(-1)))
        let previousInclusive = eosPositions.cummax(axis: 1)
        let prefix = MLXArray.full([B, 1], values: MLXArray(Int64(-1)), dtype: .int64)
        let previousEos = concatenated([prefix, previousInclusive[0..., 0 ..< (L - 1)]], axis: 1)
        let segmentStart = previousEos + 1
        let positionInSegment = positions.expandedDimensions(axis: 0) - segmentStart
        let sourcePositions = positions - shift
        let gather = MLX.maximum(sourcePositions, 0)
        let shifted = takeAlong(
            tokenIds, broadcast(gather.expandedDimensions(axis: 0), to: [B, L]), axis: 1)
        let valid =
            (positionInSegment .>= shift) .&& (sourcePositions.expandedDimensions(axis: 0) .>= 0)
        return MLX.where(valid, shifted, MLXArray(Int64(eosTokenId)))
    }

    func callAsFunction(_ inputIds: MLXArray, cache: ArraysCache?) -> MLXArray {
        let ids = inputIds.asType(.int64)
        let B = ids.dim(0)
        let S = ids.dim(1)
        let previous: MLXArray
        if let cached = cache?[3] {
            previous = cached
        } else {
            previous = MLXArray.full(
                [B, contextLen], values: MLXArray(Int64(eosTokenId)), dtype: .int64)
        }
        let tokenHistory = concatenated([previous, ids], axis: -1)
        if let cache {
            let histLen = tokenHistory.dim(1)
            cache[3] = tokenHistory[0..., max(0, histLen - contextLen)...].asType(.int64)
        }
        if isRecordingSpec { lastSpecHistory = tokenHistory }

        var shifted = [MLXArray]()
        for shift in 0 ..< ngramSize {
            shifted.append(shiftRightIgnoreEos(tokenHistory, shift: shift))
        }

        var blocks = [MLXArray]()
        for ngram in 2 ... ngramSize {
            let start = (ngram - 2) * headsPerNgram
            let end = start + headsPerNgram
            var mixed = shifted[0] * layerMultipliers[0]
            for position in 1 ..< ngram {
                mixed = mixed ^ (shifted[position] * layerMultipliers[position])
            }
            let sizes = ngramHeadsVocabSizes[start ..< end]
            let offsets = ngramHeadsOffsets[start ..< end]
            let ngramIds = mixed.expandedDimensions(axis: -1) % sizes.reshaped([1, 1, -1])
            blocks.append(ngramIds + offsets.reshaped([1, 1, -1]))
        }
        let ngramIds = concatenated(blocks, axis: -1)[0..., (-S)...]
        let embeddings = ngramEmbedding(ngramIds)
        return embeddings.reshaped(embeddings.shape.dropLast(2) + [-1])
    }
}

final class Qwen4ExpPLELayer: Module {
    let hiddenSize: Int
    let hcCount: Int
    let convDilation: Int
    let shortConvStateLen: Int

    @ModuleInfo(key: "ple_embedding") var pleEmbedding: Qwen4ExpNGramEmbedding
    @ModuleInfo(key: "key_proj") var keyProj: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "norm_key") var normKey: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_query") var normQuery: Qwen4ExpRMSNorm
    @ModuleInfo(key: "norm_conv") var normConv: Qwen4ExpRMSNorm
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d

    init(_ args: Qwen4ExpTextConfiguration, layerIdx: Int, pleLayerIndex: Int) {
        self.hiddenSize = args.hiddenSize
        self.hcCount = args.hcCount
        let hcHidden = hiddenSize * hcCount
        self.convDilation = args.ngramSize
        self.shortConvStateLen = (args.pleConvKernelSize - 1) * convDilation
        _pleEmbedding.wrappedValue = Qwen4ExpNGramEmbedding(
            args, embeddingDim: args.pleEmbedDim, layerIdx: layerIdx, pleLayerIndex: pleLayerIndex)
        _keyProj.wrappedValue = Linear(args.pleEmbedDim, hcHidden, bias: false)
        _valueProj.wrappedValue = Linear(args.pleEmbedDim, hiddenSize, bias: false)
        _normKey.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps, groupSize: hiddenSize)
        _normQuery.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps, groupSize: hiddenSize)
        _normConv.wrappedValue = Qwen4ExpRMSNorm(
            dimensions: hcHidden, eps: args.rmsNormEps, groupSize: hiddenSize)
        _conv1d.wrappedValue = Conv1d(
            inputChannels: hcHidden,
            outputChannels: hcHidden,
            kernelSize: args.pleConvKernelSize,
            stride: 1,
            padding: 0,
            dilation: convDilation,
            groups: hcHidden,
            bias: false
        )
        super.init()
    }

    private func shortConv(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let B = x.dim(0)
        let state: MLXArray
        if let cached = cache?[2] {
            state = cached
        } else {
            state = MLXArray.zeros([B, shortConvStateLen, x.dim(-1)], dtype: x.dtype)
        }
        let convInput = concatenated([state, x], axis: 1)
        if let cache {
            cache[2] = convInput[0..., (-shortConvStateLen)...]
        }
        if isRecordingSpec { lastSpecConvInput = convInput }
        return silu(conv1d(convInput))
    }

    var isRecordingSpec = false {
        didSet { pleEmbedding.isRecordingSpec = isRecordingSpec }
    }
    var lastSpecConvInput: MLXArray?

    /// Slots 2 and 3 after keeping only the first `keep` of `rows` verify rows.
    func rollbackSpeculation(cache: ArraysCache, keep: Int, rows: Int) -> Bool {
        guard let convInput = lastSpecConvInput, shortConvStateLen > 0 else { return false }
        let end = convInput.dim(1) - (rows - keep)
        guard end >= shortConvStateLen else { return false }
        cache[2] = contiguous(convInput[0..., (end - shortConvStateLen) ..< end])
        return pleEmbedding.rollbackSpeculation(cache: cache, keep: keep, rows: rows)
    }

    func clearSpeculation() {
        lastSpecConvInput = nil
        pleEmbedding.lastSpecHistory = nil
    }

    func callAsFunction(
        _ hiddenStates: MLXArray, inputIds: MLXArray, cache: ArraysCache?, mask: MLXArray?
    ) -> MLXArray {
        let embeddings = pleEmbedding(inputIds, cache: cache)
        let keys = normKey(keyProj(embeddings)).reshaped(
            hiddenStates.shape.dropLast() + [hcCount, hiddenSize])
        let values = valueProj(embeddings)
        let queries = normQuery(hiddenStates).reshaped(
            hiddenStates.shape.dropLast() + [hcCount, hiddenSize])
        var gate = (keys * queries).sum(axis: -1, keepDims: true)
            * Qwen4ExpConst.scalar(1 / sqrt(Float(hiddenSize)), queries.dtype)
        gate = MLX.sign(gate) * sqrt(MLX.maximum(MLX.abs(gate), Qwen4ExpConst.scalar(1e-6, gate.dtype)))
        var gatedValues = sigmoid(gate) * values.expandedDimensions(axis: -2)
        gatedValues = gatedValues.reshaped(hiddenStates.shape)
        var normed = normConv(gatedValues)
        if let mask, mask.ndim == 2 {
            gatedValues = MLX.where(mask[.ellipsis, .newAxis], gatedValues, 0)
            normed = MLX.where(mask[.ellipsis, .newAxis], normed, 0)
        }
        return gatedValues + shortConv(normed, cache: cache)
    }
}

// MARK: - Decoder / Model

public final class Qwen4ExpDecoderLayer: Module {
    /// Synchronous diagnostic sink: residual streams after attention and after
    /// the MoE. Scoped to a forward so no checkpoint retains diagnostic arrays.
    @TaskLocal static var residualProbe: (@Sendable (MLXArray, MLXArray) -> Void)?

    public let isLinear: Bool
    public let hasPLE: Bool

    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen4ExpGatedDeltaNet?
    @ModuleInfo(key: "self_attn") var selfAttn: Qwen4ExpAttention?
    @ModuleInfo(key: "mlp") var mlp: Qwen4ExpSparseMoeBlock
    @ModuleInfo(key: "ple") var ple: Qwen4ExpPLELayer?
    @ModuleInfo(key: "attn_hyper_connection") var attnHyper: Qwen4ExpGatedResidual
    @ModuleInfo(key: "mlp_hyper_connection") var mlpHyper: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration, layerIdx: Int) {
        self.isLinear = args.isLinear(layerIdx: layerIdx)
        if isLinear {
            _linearAttn.wrappedValue = Qwen4ExpGatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen4ExpAttention(args)
        }
        _mlp.wrappedValue = Qwen4ExpSparseMoeBlock(args)
        let pleIndex = args.pleLayerIds.firstIndex(of: layerIdx + 1)
        self.hasPLE = pleIndex != nil
        if let pleIndex {
            _ple.wrappedValue = Qwen4ExpPLELayer(args, layerIdx: layerIdx, pleLayerIndex: pleIndex)
        }
        _attnHyper.wrappedValue = Qwen4ExpGatedResidual(args)
        _mlpHyper.wrappedValue = Qwen4ExpGatedResidual(args)
        super.init()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionIds: MLXArray?
    ) -> MLXArray {
        forward(
            hiddenStates, inputIds: inputIds, attentionMask: attentionMask, ssmMask: ssmMask,
            cache: cache, positionIds: positionIds, attentionInputSink: nil)
    }

    /// `NOVAMLX_QWEN4_HC_WRITE=1` keeps each layer's tail residual write pending
    /// and applies it inside the next hyper-connection norm (oMLX
    /// `hc_fused.write_enabled()`). Off by default: the kernel is ported and
    /// bit-exact (`Qwen4HCDeferredWriteTests`), but threading the pending write
    /// through the layer loop changes when PLE sees the residual, so it needs the
    /// real-checkpoint output comparison before it can be the default.
    nonisolated(unsafe) public static var deferredWriteEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_HC_WRITE"] == "1"

    /// `hyper + branch * gate` on every stream (mlx-lm `_hc_write`).
    public static func write(_ hyper: MLXArray, _ branch: MLXArray, _ gate: MLXArray) -> MLXArray {
        hyper + (branch.expandedDimensions(axis: -2) * gate.expandedDimensions(axis: -1))
            .reshaped(hyper.shape)
    }

    /// `attentionInputSink` receives this layer's mixed attention input `[B, L, D]`
    /// (after PLE). DFlash2 drafters for Qwen4 MoE are trained on that feature of
    /// layer `id + 1` for a capture id `id` (oMLX `qwen4_exp/language.py`).
    func forward(
        _ hiddenStates: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionIds: MLXArray?,
        attentionInputSink: ((MLXArray) -> Void)?,
        write pending: Qwen4PendingWrite? = nil,
        deferWrite: Bool = false
    ) -> (MLXArray, Qwen4PendingWrite?) {
        var h = hiddenStates
        var pending = pending
        if let ple {
            if let p = pending {  // the PLE block reads the full residual
                h = Self.write(h, p.branch, p.gate)
                pending = nil
            }
            h = h + ple(h, inputIds: inputIds, cache: cache as? ArraysCache, mask: ssmMask)
        }
        let (mixedAttn, hyperAttn, injectAttn) = attnHyper(h, write: pending, isLayerTail: true)
        attentionInputSink?(mixedAttn)
        let branchAttn: MLXArray
        if isLinear {
            branchAttn = linearAttn!(mixedAttn, mask: ssmMask, cache: cache as? ArraysCache)
        } else {
            branchAttn = selfAttn!(
                mixedAttn, mask: attentionMask, cache: cache, positionIds: positionIds)
        }
        // The attention write is consumed by the mlp mixer's norm; only this
        // layer's own tail write can still be pending when it returns.
        let (mixedMlp, hyperMlp, injectMlp) = mlpHyper(
            hyperAttn, write: Qwen4PendingWrite(branch: branchAttn, gate: injectAttn))
        let branchMlp = mlp(mixedMlp)
        if deferWrite {
            Self.residualProbe?(hyperMlp, Self.write(hyperMlp, branchMlp, injectMlp))
            return (hyperMlp, Qwen4PendingWrite(branch: branchMlp, gate: injectMlp))
        }
        let output = Self.write(hyperMlp, branchMlp, injectMlp)
        Self.residualProbe?(hyperMlp, output)
        return (output, nil)
    }

    func forward(
        _ hiddenStates: MLXArray,
        inputIds: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionIds: MLXArray?,
        attentionInputSink: ((MLXArray) -> Void)?
    ) -> MLXArray {
        forward(
            hiddenStates, inputIds: inputIds, attentionMask: attentionMask, ssmMask: ssmMask,
            cache: cache, positionIds: positionIds, attentionInputSink: attentionInputSink,
            write: nil, deferWrite: false).0
    }


    /// hyper + x on every hyper-connection stream, scaled per stream (mlx-lm `_inject`).
    private static func inject(_ hyper: MLXArray, _ x: MLXArray, _ weights: MLXArray, hc: Int)
        -> MLXArray
    {
        if Qwen4ExpFused.isEnabled, hyper.ndim == 3, hyper.dim(1) <= Qwen4ExpFused.maxRows, x.dtype == hyper.dtype {
            return Qwen4ExpFused.inject(hc: hc, hidden: x.dim(-1))([hyper, x, weights])[0]
        }
        return hyper + (x.expandedDimensions(axis: -2) * weights.expandedDimensions(axis: -1))
            .reshaped(hyper.shape)
    }
}

public final class Qwen4ExpTextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    public let layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var mixer: Qwen4ExpGatedResidual
    let args: Qwen4ExpTextConfiguration
    public let ssmIdx: Int
    public let faIdx: Int

    init(_ args: Qwen4ExpTextConfiguration) {
        self.args = args
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0 ..< args.hiddenLayers).map { Qwen4ExpDecoderLayer(args, layerIdx: $0) }
        _mixer.wrappedValue = Qwen4ExpGatedResidual(args, useCombine: false)
        self.ssmIdx = layers.firstIndex(where: \.isLinear) ?? 0
        self.faIdx = layers.firstIndex(where: { !$0.isLinear }) ?? 0
        super.init()
    }

    public func callAsFunction(
        _ inputs: MLXArray,
        inputsEmbeds: MLXArray? = nil,
        cache: [KVCache?]? = nil,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        mixer.mixOnly(forwardPreMixer(inputs, inputsEmbeds: inputsEmbeds, cache: cache, positionIds: positionIds))
    }

    /// Un-mixed hyper-connection streams `[B, S, hc_count * hidden]`. Lightning MTP fuses these.
    public func forwardPreMixer(
        _ inputs: MLXArray,
        inputsEmbeds: MLXArray? = nil,
        cache: [KVCache?]? = nil,
        positionIds: MLXArray? = nil
    ) -> MLXArray {
        var tokens = inputs
        if tokens.ndim == 1 {
            tokens = tokens.expandedDimensions(axis: 0)
        }
        var hidden = inputsEmbeds ?? embedTokens(tokens)
        hidden = tiled(hidden, repetitions: [1, 1, args.hcCount])

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }
        let faMask = createAttentionMask(h: hidden, cache: cacheArray?[faIdx])
        let ssmMask = (cacheArray?[ssmIdx] as? ArraysCache)?.makeMask(N: hidden.dim(1))

        let deferWrite = Qwen4ExpDecoderLayer.deferredWriteEnabled
        var pending: Qwen4PendingWrite?
        for (i, layer) in layers.enumerated() {
            let attnMask: MLXFast.ScaledDotProductAttentionMaskMode =
                layer.isLinear ? .none : faMask
            let step = layer.forward(
                hidden,
                inputIds: tokens,
                attentionMask: attnMask,
                ssmMask: layer.isLinear ? ssmMask : nil,
                cache: cacheArray?[i],
                positionIds: positionIds,
                attentionInputSink: nil,
                write: pending,
                deferWrite: deferWrite
            )
            hidden = step.0
            pending = step.1
            Qwen4ExpEagerDispatch.maybeDispatch(hidden, layer: i)
        }
        if let p = pending { hidden = Qwen4ExpDecoderLayer.write(hidden, p.branch, p.gate) }
        return hidden
    }

    /// DFlash2 verify forward. Returns the final mixed hidden `[B, L, D]` and the
    /// drafter context `[B, L, taps * D]`. Tap id `t` is the mixed attention input
    /// of layer `t + 1` (after its PLE), the feature Qwen4 MoE drafters train on;
    /// the last layer's tap is the final mixed output. Taps keep `tapLayerIds` order.
    public func dflashForward(
        _ inputs: MLXArray, cache: [KVCache?]?, tapLayerIds: [Int]
    ) -> (mixed: MLXArray, fused: MLXArray) {
        var tokens = inputs
        if tokens.ndim == 1 {
            tokens = tokens.expandedDimensions(axis: 0)
        }
        var hidden = tiled(embedTokens(tokens), repetitions: [1, 1, args.hcCount])
        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }
        let faMask = createAttentionMask(h: hidden, cache: cacheArray?[faIdx])
        let ssmMask = (cacheArray?[ssmIdx] as? ArraysCache)?.makeMask(N: hidden.dim(1))
        var captured: [Int: MLXArray] = [:]
        let wanted = Set(tapLayerIds)
        let deferWrite = Qwen4ExpDecoderLayer.deferredWriteEnabled
        var pending: Qwen4PendingWrite?
        for (i, layer) in layers.enumerated() {
            let attnMask: MLXFast.ScaledDotProductAttentionMaskMode =
                layer.isLinear ? .none : faMask
            let sink: ((MLXArray) -> Void)? =
                wanted.contains(i - 1) ? { captured[i - 1] = $0 } : nil
            let step = layer.forward(
                hidden, inputIds: tokens, attentionMask: attnMask,
                ssmMask: layer.isLinear ? ssmMask : nil,
                cache: cacheArray?[i], positionIds: nil, attentionInputSink: sink,
                write: pending, deferWrite: deferWrite)
            hidden = step.0
            pending = step.1
            Qwen4ExpEagerDispatch.maybeDispatch(hidden, layer: i)
        }
        if let p = pending { hidden = Qwen4ExpDecoderLayer.write(hidden, p.branch, p.gate) }
        let mixed = mixer.mixOnly(hidden)
        if wanted.contains(layers.count - 1) {
            captured[layers.count - 1] = mixed
        }
        let parts = tapLayerIds.compactMap { captured[$0] }
        let fused: MLXArray
        if parts.isEmpty {
            fused = mixed
        } else if parts.count == 1 {
            fused = parts[0]
        } else {
            fused = concatenated(parts, axis: -1)
        }
        return (mixed, fused)
    }

    /// Record GatedDeltaNet and PLE verify inputs on the next forward, so
    /// `dflashRollback` can keep a prefix without replaying the trunk.
    public func dflashSetRecording(_ on: Bool) {
        for layer in layers {
            layer.linearAttn?.isRecordingSpec = on
            layer.ple?.isRecordingSpec = on
            if !on {
                layer.linearAttn?.lastSpecCapture = nil
                layer.ple?.clearSpeculation()
            }
        }
    }

    /// Keep the first `keep` of `rows` verify rows. `offsetsBefore[i]` is cache i's
    /// offset before the verify. Returns false when any layer lacks a capture;
    /// the caller then restores its snapshot and replays.
    public func dflashRollback(
        cache: [KVCache], keep: Int, rows: Int, offsetsBefore: [Int]
    ) -> Bool {
        guard keep < rows else { return true }
        for (i, (layer, c)) in zip(layers, cache).enumerated() {
            if let arrays = c as? ArraysCache {
                if let gdn = layer.linearAttn,
                   !gdn.rollbackSpeculation(cache: arrays, keep: keep, offsetBefore: offsetsBefore[i])
                {
                    return false
                }
                if let ple = layer.ple, !ple.rollbackSpeculation(cache: arrays, keep: keep, rows: rows) {
                    return false
                }
                if layer.linearAttn == nil { arrays.offset = offsetsBefore[i] + keep }
            } else {
                _ = c.trim(rows - keep)
            }
        }
        return true
    }
}

/// Native Flash-Next Lightning MTP head (mlx-vlm `qwen4_exp_mtp`).
/// Fuses token embeddings with un-mixed hyper-connection streams `[B, S, hc*H]`.
final class Qwen4ExpMTPPredictor: Module {
    let args: Qwen4ExpTextConfiguration

    @ModuleInfo(key: "pre_fc_norm_embedding") var preFcNormEmbedding: Qwen4ExpRMSNorm
    @ModuleInfo(key: "pre_fc_norm_hidden") var preFcNormHidden: Qwen4ExpRMSNorm
    @ModuleInfo(key: "fc_embedding") var fcEmbedding: Linear
    @ModuleInfo(key: "fc_hidden") var fcHidden: Linear
    @ModuleInfo(key: "layers") var layers: [Qwen4ExpDecoderLayer]
    @ModuleInfo(key: "hyper_connection_mixer") var mixer: Qwen4ExpGatedResidual

    init(_ args: Qwen4ExpTextConfiguration) {
        self.args = args
        let hidden = args.hiddenSize
        let hcHidden = args.hcCount * hidden
        _preFcNormEmbedding.wrappedValue = Qwen4ExpRMSNorm(dimensions: hidden, eps: args.rmsNormEps)
        _preFcNormHidden.wrappedValue = Qwen4ExpRMSNorm(dimensions: hcHidden, eps: args.rmsNormEps)
        _fcEmbedding.wrappedValue = Linear(hidden, hidden, bias: false)
        _fcHidden.wrappedValue = Linear(hidden, hidden, bias: false)
        var layerArgs = args
        let depth = max(args.mtpNumHiddenLayers, 1)
        layerArgs.hiddenLayers = depth
        layerArgs.layerTypes = Array(repeating: "qwen_sparse_attention", count: depth)
        layerArgs.fullAttentionInterval = 1
        layerArgs.pleLayerIds = []
        _layers.wrappedValue = (0 ..< depth).map { Qwen4ExpDecoderLayer(layerArgs, layerIdx: $0) }
        _mixer.wrappedValue = Qwen4ExpGatedResidual(layerArgs, useCombine: false)
        super.init()
    }

    func fuse(tokenEmbed: MLXArray, hidden: MLXArray) -> MLXArray {
        let hc = args.hcCount
        let d = args.hiddenSize
        var h = hidden
        if h.ndim == 2 {
            h = h.reshaped(1, h.dim(0), h.dim(1))
        }
        let expected = hc * d
        if h.dim(-1) == d {
            h = tiled(h, repetitions: [1, 1, hc])
        }
        precondition(
            h.ndim == 3 && h.dim(-1) == expected,
            "Qwen4 Lightning MTP expects hidden shape [batch, tokens, hc_count * hidden_size]"
        )
        let projectedEmbedding = fcEmbedding(preFcNormEmbedding(tokenEmbed))
        var streams = preFcNormHidden(h)
        streams = streams.reshaped(streams.shape.dropLast() + [hc, d])
        let projectedHidden = fcHidden(streams)
        return (projectedEmbedding.expandedDimensions(axis: -2) + projectedHidden).reshaped(h.shape)
    }

    func callAsFunction(
        tokenEmbed: MLXArray,
        hidden: MLXArray,
        tokens: MLXArray,
        cache: [KVCache]?
    ) -> MLXArray {
        var h = fuse(tokenEmbed: tokenEmbed, hidden: hidden)
        let caches: [KVCache?] = cache.map { $0.map { Optional($0) } } ?? Array(repeating: nil, count: layers.count)
        let faMask = createAttentionMask(h: h, cache: caches.first ?? nil)
        for (i, layer) in layers.enumerated() {
            h = layer(
                h,
                inputIds: tokens,
                attentionMask: faMask,
                ssmMask: nil,
                cache: i < caches.count ? caches[i] : nil,
                positionIds: nil
            )
        }
        return h
    }
}

public class Qwen4ExpTextModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let model: Qwen4ExpTextModelInner
    public let configuration: Qwen4ExpTextConfiguration
    public var nativeMtpAvailable = false

    @ModuleInfo(key: "lm_head") public var lmHead: Linear?
    @ModuleInfo(key: "mtp") var mtp: Qwen4ExpMTPPredictor?

    public init(_ args: Qwen4ExpTextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen4ExpTextModelInner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func attachNativeMtp(from weights: [String: MLXArray]) {
        let hasMtp = weights.keys.contains { key in
            key.contains(".mtp.") || key.hasPrefix("mtp.")
        }
        guard hasMtp else { return }
        if mtp == nil {
            _mtp.wrappedValue = Qwen4ExpMTPPredictor(configuration)
        }
        nativeMtpAvailable = true
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let typed: [KVCache?]? = cache.map { $0.map { Optional($0) } }
        var out = model(inputs, inputsEmbeds: nil, cache: typed, positionIds: nil)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    /// Stack each MoE layer's quantized gate/up experts into one gather
    /// (oMLX `qwen35_moe_gate_up`): one fewer launch per layer per step.
    /// `NOVAMLX_QWEN4_FUSE_GATE_UP=0` keeps the checkpoint layout.
    public func prepare() throws {
        guard ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_FUSE_GATE_UP"] != "0" else { return }
        for layer in model.layers {
            layer.mlp.switchMLP.fuseGateUp()
            layer.mlp.prepareFusedRouting()
            layer.linearAttn?.fuseInProjections()
        }
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        model.layers.map { layer in
            if layer.isLinear {
                return ArraysCache(size: 4)
            }
            if let maxKV = parameters?.maxKVSize {
                return RotatingKVCache(maxSize: maxKV, keep: 4)
            }
            return QSAKVCache()
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = Qwen4ExpModel.remapWeights(weights, layerCount: configuration.hiddenLayers)
        if configuration.tieWordEmbeddings {
            weights["lm_head.weight"] = nil
        }
        weights = Qwen4ExpModel.adaptMlxLmLayout(weights, text: self)
            ?? Qwen4ExpModel.fuseInjectIfUniform(Qwen4ExpModel.canonicalizeRMSNorm(weights), text: self)
        attachNativeMtp(from: weights)
        return weights
    }

    private static func mtpTokenBatch(_ tokens: MLXArray) -> MLXArray {
        tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
    }
}

extension Qwen4ExpTextModel: MtpTarget, MtpDrafter {
    public var mtpBlockSize: Int {
        guard nativeMtpAvailable, mtp != nil else { return 0 }
        return max(configuration.mtpNumHiddenLayers, 1) + 1
    }

    public func mtpEmbed(_ tokens: MLXArray) -> MLXArray {
        model.embedTokens(Self.mtpTokenBatch(tokens))
    }

    public func mtpLmHead(_ hidden: MLXArray) -> MLXArray {
        var h = hidden
        if let mtp, h.dim(-1) == configuration.hiddenSize * configuration.hcCount {
            h = mtp.mixer.mixOnly(h)
        }
        if let lmHead {
            return lmHead(h)
        }
        return model.embedTokens.asLinear(h)
    }

    public func mtpHiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (
        hidden: MLXArray, logits: MLXArray
    ) {
        let ids = Self.mtpTokenBatch(tokens)
        let typed: [KVCache?]? = cache.map { $0.map { Optional($0) } }
        let preMixer = model.forwardPreMixer(ids, inputsEmbeds: nil, cache: typed, positionIds: nil)
        let mixed = model.mixer.mixOnly(preMixer)
        let logits: MLXArray
        if let lmHead {
            logits = lmHead(mixed)
        } else {
            logits = model.embedTokens.asLinear(mixed)
        }
        return (preMixer, logits)
    }

    public func bindMtp(
        embed: @escaping (MLXArray) -> MLXArray, lmHead: @escaping (MLXArray) -> MLXArray
    ) {}

    public func mtpForward(tokenEmbed: MLXArray, hidden: MLXArray, cache: [KVCache]?) -> MLXArray {
        guard let mtp else {
            return hidden
        }
        var embed = tokenEmbed
        if embed.ndim == 1 {
            embed = embed.reshaped(1, -1)
        }
        if embed.ndim == 2 && embed.dim(-1) != configuration.hiddenSize {
            embed = model.embedTokens(embed)
        }
        let dummyIds = MLXArray.zeros([embed.dim(0), embed.dim(1)], dtype: .int32)
        return mtp(tokenEmbed: embed, hidden: hidden, tokens: dummyIds, cache: cache)
    }

    public func mtpNewCache(parameters: GenerateParameters?) -> [KVCache] {
        (mtp?.layers ?? []).map { _ in QSAKVCache() }
    }
}

extension Qwen4ExpTextModel: LoRAModel {
    public var loraLayers: [Module] { model.layers }
}

/// DFlash2 hooks (NovaMLX `DFlashHooks`). Logits come from the final mixed hidden.
extension Qwen4ExpTextModel {
    public var dflashEmbedding: Embedding { model.embedTokens }

    public func dflashLmHead(_ hidden: MLXArray) -> MLXArray {
        let rows = hidden.dim(1)
        // oMLX's `msg` verify kernel targets exactly this shape (N >= 100000,
        // M = 3..6): one threadgroup of 8 barrier-free simdgroups instead of
        // stock qmm's per-row penalty.
        if let head = lmHead as? QuantizedLinear, head.bias == nil, head.biases != nil,
            head.mode == .affine, rows >= 3, rows <= 6,
            let y = Qwen4VerifyQMM.qmm(
                hidden.reshaped([rows, hidden.dim(-1)]), weight: head.weight,
                scales: head.scales, biases: head.biases, bits: head.bits,
                groupSize: head.groupSize)
        {
            return y.reshaped([hidden.dim(0), rows, head.weight.dim(0)])
        }
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func dflashVerify(
        _ tokens: MLXArray, cache: [KVCache]?, tapLayerIds: [Int]
    ) -> (logits: MLXArray, fused: MLXArray) {
        let ids = tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
        let typed: [KVCache?]? = cache.map { $0.map { Optional($0) } }
        let (mixed, fused) = model.dflashForward(ids, cache: typed, tapLayerIds: tapLayerIds)
        // Prefill chunks (more rows than a verify block) only need the last
        // row's logits; a [rows, 248k] head over the prompt is wasted work.
        if mixed.dim(1) > Qwen4ExpFused.maxRows {
            return (dflashLmHead(mixed[0..., (-1)..., 0...]), fused)
        }
        return (dflashLmHead(mixed), fused)
    }

    public func dflashSetRecording(_ on: Bool) { model.dflashSetRecording(on) }

    public func dflashRollback(cache: [KVCache], keep: Int, rows: Int, offsetsBefore: [Int]) -> Bool {
        model.dflashRollback(cache: cache, keep: keep, rows: rows, offsetsBefore: offsetsBefore)
    }
}

extension Qwen4ExpModel {
    public var dflashText: Qwen4ExpTextModel { languageModel }
}

public class Qwen4ExpModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "language_model") var languageModel: Qwen4ExpTextModel

    public init(_ args: Qwen4ExpConfiguration) {
        let text = Qwen4ExpTextModel(args.textConfig)
        self.vocabularySize = text.vocabularySize
        self.kvHeads = text.kvHeads
        _languageModel.wrappedValue = text
    }

    public init(_ args: Qwen4ExpTextConfiguration) {
        let text = Qwen4ExpTextModel(args)
        self.vocabularySize = text.vocabularySize
        self.kvHeads = text.kvHeads
        _languageModel.wrappedValue = text
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func prepare() throws { try languageModel.prepare() }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        Self.languageModelWeights(weights, text: languageModel)
    }

    /// Text weights under `language_model.` in this port's layout; vision keys dropped.
    /// Shared with the VLM wrapper, which holds the same `language_model` module.
    public static func languageModelWeights(
        _ weights: [String: MLXArray], text: Qwen4ExpTextModel
    ) -> [String: MLXArray] {
        let isFP8 = weights.keys.contains { $0.hasSuffix(".weight_scale_inv") }
        let mapped = remapWeights(weights, layerCount: text.configuration.hiddenLayers)
        var nested = [String: MLXArray]()
        for (key, value) in mapped {
            nested[key.hasPrefix("language_model.") ? key : "language_model." + key] = value
        }
        if text.configuration.tieWordEmbeddings {
            nested["language_model.lm_head.weight"] = nil
        }
        nested = adaptMlxLmLayout(nested, text: text)
            ?? fuseInjectIfUniform(canonicalizeRMSNorm(nested), text: text)
        text.attachNativeMtp(from: nested)
        if isFP8 { quantizeRequantizedExperts(text: text, weights: nested) }
        if ProcessInfo.processInfo.environment["NOVA_Q4_SANITIZE_DEBUG"] == "1" {
            let injectKeys = nested.keys.filter { $0.contains("block_inject_weight") }.count
            let layers = text.model.layers
            let moduleInject = [layers.first?.attnHyper.blockInject != nil,
                                layers.first?.mlpHyper.blockInject != nil]
            print("Q4-SANITIZE-DEBUG keys=\(nested.count) injectKeys=\(injectKeys)"
                + " moduleHasInject(attn,mlp)=\(moduleInject)"
                + " isFP8=\(isFP8) mlxLm=\(nested.keys.contains { $0.contains(".ngram_embedding.") })"
                + " text=\(ObjectIdentifier(text)) model=\(ObjectIdentifier(text.model))")
        }
        return nested
    }

    public static func remapWeights(_ weights: [String: MLXArray], layerCount: Int) -> [String: MLXArray] {
        var out = [String: MLXArray]()
        let shard = try! NSRegularExpression(pattern: #"\.ngram_embedding\.shard_(\d+)(?=\.)"#)
        for (rawKey, rawValue) in weights {
            if rawKey.contains("vision_tower") || rawKey.contains("model.visual")
                || rawKey.contains("patch_embed")
            {
                continue
            }
            var key = rawKey
            if rawKey.contains("ngram_embedding")
                && (rawKey.hasSuffix("weight_scale") || rawKey.hasSuffix("weightScale"))
            {
                // The FP8 checkpoint's table scale (bf16 [1]); multiplies every row.
                guard rawValue.size == 1 else { continue }
                key = String(rawKey.dropLast(rawKey.hasSuffix("weight_scale") ? 12 : 11)) + "weightScale"
            }
            if key.hasPrefix("model.language_model") {
                key = key.replacingOccurrences(of: "model.language_model", with: "language_model.model")
            }
            // pipenetwork mixed quant stores a 1-vector scale; ModuleInfo loads it.
            let nsKey = key as NSString
            let range = NSRange(location: 0, length: nsKey.length)
            key = shard.stringByReplacingMatches(
                in: key, options: [], range: range, withTemplate: ".ngram_embedding.shards.$1")
            var value = rawValue
            if key.contains("conv1d.weight") && value.dim(-1) != 1 {
                value = value.movedAxis(source: 2, destination: 1)
            }
            out[key] = value
        }

        for layer in 0 ..< layerCount {
            let prefixes = [
                "language_model.model.layers.\(layer).mlp",
                "model.language_model.layers.\(layer).mlp",
                "layers.\(layer).mlp",
            ]
            for prefix in prefixes {
                stackExperts(prefix: prefix, weights: &out)
            }
        }
        var mtpLayer = 0
        while true {
            let prefixes = [
                "language_model.mtp.layers.\(mtpLayer).mlp",
                "mtp.layers.\(mtpLayer).mlp",
            ]
            let found = prefixes.contains { prefix in
                out["\(prefix).experts.gate_up_proj"] != nil
                    || out["\(prefix).experts.gate_up_proj.weight"] != nil
                    || out["\(prefix).experts.0.gate_proj.weight"] != nil
            }
            guard found else { break }
            for prefix in prefixes {
                stackExperts(prefix: prefix, weights: &out)
            }
            mtpLayer += 1
        }
        return out
    }

    static func stackExperts(prefix: String, weights: inout [String: MLXArray]) {
        if weights["\(prefix).switch_mlp.gate_proj.weight"] != nil { return }
        if let gateUp = weights["\(prefix).experts.gate_up_proj"]
            ?? weights["\(prefix).experts.gate_up_proj.weight"]
        {
            weights["\(prefix).experts.gate_up_proj"] = nil
            weights["\(prefix).experts.gate_up_proj.weight"] = nil
            let mid = gateUp.dim(-2) / 2
            weights["\(prefix).switch_mlp.gate_proj.weight"] = gateUp[.ellipsis, ..<mid, 0...]
            weights["\(prefix).switch_mlp.up_proj.weight"] = gateUp[.ellipsis, mid..., 0...]
            if let down = weights["\(prefix).experts.down_proj"]
                ?? weights["\(prefix).experts.down_proj.weight"]
            {
                weights["\(prefix).experts.down_proj"] = nil
                weights["\(prefix).experts.down_proj.weight"] = nil
                weights["\(prefix).switch_mlp.down_proj.weight"] = down
            }
            return
        }
        guard weights["\(prefix).experts.0.gate_proj.weight"] != nil else { return }
        var expertCount = 0
        while weights["\(prefix).experts.\(expertCount).gate_proj.weight"] != nil {
            expertCount += 1
        }
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            if weights["\(prefix).experts.0.\(projection).weight_scale_inv"] != nil {
                stackFP8Experts(
                    prefix: prefix, projection: projection, count: expertCount, weights: &weights)
                continue
            }
            for suffix in ["weight", "scales", "biases"] {
                let first = "\(prefix).experts.0.\(projection).\(suffix)"
                guard weights[first] != nil else { continue }
                var stacked: [MLXArray] = []
                for expert in 0 ..< expertCount {
                    let k = "\(prefix).experts.\(expert).\(projection).\(suffix)"
                    if let value = weights[k] {
                        stacked.append(value)
                        weights[k] = nil
                    }
                }
                if !stacked.isEmpty {
                    weights["\(prefix).switch_mlp.\(projection).\(suffix)"] = MLX.stacked(stacked)
                }
            }
        }
    }

    /// Bits and group size the official FP8 experts are requantized to at load.
    /// 8-bit affine keeps the FP8 precision (E4M3 has 3 mantissa bits) at about the
    /// same size; dense bf16 experts would need 66 GB.
    static let fp8ExpertBits = 8
    static let fp8ExpertGroupSize = 64

    /// Official FP8 layout (`Qwen/Qwen4-35B-A3B-FP8`): per-expert E4M3 weights (loaded
    /// as uint8) with a 128x128 block `weight_scale_inv` grid. Stack, dequantize
    /// (`w * scale_inv` per block, as mlx-vlm `_dequantize_fp8_weight`) and requantize
    /// to affine so the experts run on `gatherQuantizedMM`. Lazy: nothing is evaluated here.
    static func stackFP8Experts(
        prefix: String, projection: String, count: Int, weights: inout [String: MLXArray]
    ) {
        var raw = [MLXArray]()
        var scales = [MLXArray]()
        for expert in 0 ..< count {
            let base = "\(prefix).experts.\(expert).\(projection)"
            guard let w = weights.removeValue(forKey: "\(base).weight"),
                let s = weights.removeValue(forKey: "\(base).weight_scale_inv")
            else { continue }
            raw.append(w)
            scales.append(s)
        }
        guard !raw.isEmpty else { return }
        let dense = dequantizeFP8Blocks(MLX.stacked(raw), scaleInv: MLX.stacked(scales))
        let (wq, sq, bq) = MLX.quantized(
            dense, groupSize: fp8ExpertGroupSize, bits: fp8ExpertBits, mode: .affine)
        // One projection at a time: a single eval over all 123 would hold every
        // float32 intermediate (about 1 GB each) at once.
        eval(wq, sq, bq ?? wq)
        let out = "\(prefix).switch_mlp.\(projection)"
        weights["\(out).weight"] = wq
        weights["\(out).scales"] = sq
        if let bq { weights["\(out).biases"] = bq }
    }

    /// FP8 checkpoints carry no MLX `quantization` block, so the loader quantizes
    /// nothing; swap in quantized expert layers wherever sanitize produced `.scales`.
    /// Call only for FP8 sources: MLX packs also carry `.scales` and get their own
    /// bits from the `quantization` block.
    static func quantizeRequantizedExperts(text: Qwen4ExpTextModel, weights: [String: MLXArray]) {
        guard weights.keys.contains(where: { $0.hasSuffix("switch_mlp.gate_proj.scales") }) else {
            return
        }
        quantize(model: text) { path, module -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            guard module is SwitchLinear, !(module is Quantized),
                weights["language_model.\(path).scales"] != nil
            else { return nil }
            return (fp8ExpertGroupSize, fp8ExpertBits, .affine)
        }
    }

    /// `[..., R, C]` E4M3 bytes times a `[..., ceil(R/128), ceil(C/128)]` scale grid, in bf16.
    static func dequantizeFP8Blocks(_ weight: MLXArray, scaleInv: MLXArray, block: Int = 128)
        -> MLXArray
    {
        let rows = weight.dim(-2)
        let cols = weight.dim(-1)
        let lead = Array(weight.shape.dropLast(2))
        var w = fromFP8(weight, dtype: .bfloat16)
        let padR = (block - rows % block) % block
        let padC = (block - cols % block) % block
        if padR > 0 || padC > 0 {
            let widths = Array(repeating: IntOrPair(0), count: lead.count) + [IntOrPair((0, padR)), IntOrPair((0, padC))]
            w = padded(w, widths: widths)
        }
        let br = (rows + padR) / block
        let bc = (cols + padC) / block
        w = w.reshaped(lead + [br, block, bc, block])
        let s = scaleInv.asType(.float32).reshaped(lead + [br, 1, bc, 1])
        w = (w.asType(.float32) * s).reshaped(lead + [br * block, bc * block])
        if padR > 0 || padC > 0 {
            w = w[.ellipsis, ..<rows, ..<cols]
        }
        return w.asType(.bfloat16)
    }

    /// mlx-lm `qwen4_exp` conversions (mlx-community Qwen4-35B-A3B, `qwen4_moe`) differ
    /// from the HF/mlx-vlm layout: one n-gram table per head (`ngram_embedding.<h>.`),
    /// `1 + w` norms already folded, and block inject merged into the mix-down rows.
    /// Returns the weights in this port's layout and switches PLE tables to per-head.
    static func adaptMlxLmLayout(
        _ weights: [String: MLXArray], text: Qwen4ExpTextModel
    ) -> [String: MLXArray]? {
        let perHead = try! NSRegularExpression(pattern: #"\.ngram_embedding\.\d+\.(weight|scales|biases)$"#)
        let isMlxLm = weights.keys.contains { key in
            let ns = key as NSString
            return perHead.firstMatch(in: key, range: NSRange(location: 0, length: ns.length)) != nil
        }
        guard isMlxLm else { return nil }
        for layer in text.model.layers { layer.ple?.pleEmbedding.usePerHeadTables() }

        let args = text.configuration
        let foldOne = [
            "q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
            "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight",
        ]
        var out = [String: MLXArray]()
        for (rawKey, value) in weights {
            let ns = rawKey as NSString
            let key = perHead.stringByReplacingMatches(
                in: rawKey, range: NSRange(location: 0, length: ns.length),
                withTemplate: "") == rawKey
                ? rawKey
                : rawKey.replacingOccurrences(of: ".ngram_embedding.", with: ".ngram_embedding.shards.")
            if foldOne.contains(where: { key.hasSuffix($0) }) && !key.contains("linear_attn.norm") {
                out[key] = (value.asType(.float32) - 1).asType(value.dtype)
            } else {
                out[key] = value
            }
        }
        // `input_mix_weight_down` [lowrank + hc, in] carries block inject in its last
        // hc rows. Keep it fused (one matmul, as mlx-lm does) when every layer has it.
        let lowrank = args.hcLowrank
        out = fuseSeparateBlockInject(out, lowrank: lowrank)
        let fusedDowns = out.filter { $0.key.hasSuffix("_hyper_connection.input_mix_weight_down.weight") }
        if !fusedDowns.isEmpty, fusedDowns.values.allSatisfy({ $0.dim(0) == lowrank + args.hcCount }) {
            for layer in text.model.layers {
                layer.attnHyper.useFusedInject(lowrank: lowrank)
                layer.mlpHyper.useFusedInject(lowrank: lowrank)
            }
        }
        // mlx-lm checkpoints carry no n-gram scale and no hash constants (they are
        // rebuilt from config); take the model's own values so verify(.all) passes.
        let own = Dictionary(uniqueKeysWithValues: text.parameters().flattened())
        let modelPrefix = weights.keys.contains { $0.hasPrefix("language_model.") } ? "language_model." : ""
        let floatType = out.first { $0.key.hasSuffix("hc_norm.weight") }?.value.dtype ?? .bfloat16
        for (key, value) in own where key.contains(".ple.ple_embedding.") && !key.contains(".shards.") {
            // weightScale multiplies the table output; float32 ones would promote the
            // whole residual stream to float32.
            let filled = key.hasSuffix("weightScale") ? value.asType(floatType) : value
            if out[modelPrefix + key] == nil { out[modelPrefix + key] = filled }
        }
        return out
    }

    /// Fuse separate block-inject weights (oQ layout) and switch every trunk
    /// layer to the fused module tree, only when all 2 × layers pairs fused.
    static func fuseInjectIfUniform(
        _ weights: [String: MLXArray], text: Qwen4ExpTextModel
    ) -> [String: MLXArray] {
        let lowrank = text.configuration.hcLowrank
        let hc = text.configuration.hcCount
        let fused = fuseSeparateBlockInject(weights, lowrank: lowrank)
        let downs = fused.filter {
            $0.key.hasSuffix("_hyper_connection.input_mix_weight_down.weight") && !$0.key.contains("mtp.")
        }
        guard downs.count == 2 * text.model.layers.count,
              downs.values.allSatisfy({ $0.dim(0) == lowrank + hc })
        else { return weights }
        for layer in text.model.layers {
            layer.attnHyper.useFusedInject(lowrank: lowrank)
            layer.mlpHyper.useFusedInject(lowrank: lowrank)
        }
        return fused
    }

    /// oMLX oQ quants keep `block_inject_weight` as its own Linear. When it and
    /// `input_mix_weight_down` share bits and group size, stack them into the
    /// mlx-lm fused layout (inject rows last) so decode takes the compiled path:
    /// one matmul for both, then the fused gate kernel. Mismatched quant leaves
    /// the weights alone.
    static func fuseSeparateBlockInject(
        _ weights: [String: MLXArray], lowrank: Int
    ) -> [String: MLXArray] {
        var out = weights
        let suffix = "_hyper_connection.block_inject_weight.weight"
        for key in weights.keys where key.hasSuffix(suffix) && !key.contains("mtp.") {
            let base = String(key.dropLast("block_inject_weight.weight".count))
            let down = base + "input_mix_weight_down."
            let inject = base + "block_inject_weight."
            guard let dw = weights[down + "weight"], let iw = weights[key], dw.dim(0) == lowrank,
                  dw.dim(-1) == iw.dim(-1), dw.dtype == iw.dtype
            else { continue }
            let ds = weights[down + "scales"], isc = weights[inject + "scales"]
            let db = weights[down + "biases"], ib = weights[inject + "biases"]
            guard (ds == nil) == (isc == nil), ds == nil || ds!.dim(-1) == isc!.dim(-1) else { continue }
            out[down + "weight"] = concatenated([dw, iw], axis: 0)
            if let ds, let isc { out[down + "scales"] = concatenated([ds, isc], axis: 0) }
            if let db, let ib { out[down + "biases"] = concatenated([db, ib], axis: 0) }
            for part in ["weight", "scales", "biases"] { out[inject + part] = nil }
        }
        return out
    }

    public static func canonicalizeRMSNorm(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let anchors = weights.compactMap { key, value -> MLXArray? in
            guard key.contains(".attn_hyper_connection.hc_norm.weight") else { return nil }
            return value
        }
        guard anchors.count >= 4 else { return weights }
        let means = stacked(anchors.map { $0.asType(.float32).mean() })
        eval(means)
        let meanValues = means.asArray(Float.self)
        guard !meanValues.isEmpty else { return weights }
        let sorted = meanValues.sorted()
        let median = sorted[sorted.count / 2]
        let onesVote = Float(meanValues.filter { $0 > 0.5 }.count) / Float(meanValues.count)
        let onesCentered = onesVote >= 0.9 && median >= 0.75 && median <= 1.5
        guard onesCentered else { return weights }

        var out = weights
        for (key, value) in weights where key.hasSuffix(".weight") && value.ndim == 1 {
            if key.contains("hc_norm") || key.contains("q_norm") || key.contains("k_norm")
                || key.contains("q_layernorm") || key.contains("k_layernorm")
                || key.contains("norm_key") || key.contains("norm_query")
                || key.contains("norm_conv") || key.contains("pre_fc_norm")
            {
                out[key] = (value.asType(.float32) - 1).asType(value.dtype)
            }
        }
        return out
    }
}

extension Qwen4ExpModel: LoRAModel {
    public var loraLayers: [Module] { languageModel.model.layers }
}

extension Qwen4ExpModel: MtpTarget, MtpDrafter {
    public var mtpBlockSize: Int { languageModel.mtpBlockSize }

    public func mtpEmbed(_ tokens: MLXArray) -> MLXArray {
        languageModel.mtpEmbed(tokens)
    }

    public func mtpLmHead(_ hidden: MLXArray) -> MLXArray {
        languageModel.mtpLmHead(hidden)
    }

    public func mtpHiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (
        hidden: MLXArray, logits: MLXArray
    ) {
        languageModel.mtpHiddenAndLogits(tokens, cache: cache)
    }

    public func bindMtp(
        embed: @escaping (MLXArray) -> MLXArray, lmHead: @escaping (MLXArray) -> MLXArray
    ) {
        languageModel.bindMtp(embed: embed, lmHead: lmHead)
    }

    public func mtpForward(tokenEmbed: MLXArray, hidden: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel.mtpForward(tokenEmbed: tokenEmbed, hidden: hidden, cache: cache)
    }

    public func mtpNewCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.mtpNewCache(parameters: parameters)
    }
}

// MARK: - Profiling (tests only)

/// Times each part of one decoder pass at `rows` rows on random inputs. Each part
/// is evaluated on its own, so the sum is above a fused forward: compare parts,
/// not totals.
public enum Qwen4ExpProfiling {
    public static func profileBlocks(_ text: Qwen4ExpTextModel, rows: Int) -> String {
        let args = text.configuration
        let d = args.hiddenSize
        let hc = args.hcCount
        let dtype = (text.model.embedTokens as? QuantizedEmbedding)?.scales.dtype ?? .bfloat16
        func time(_ n: Int = 30, _ f: () -> MLXArray) -> Double {
            for _ in 0 ..< 5 { eval(f()) }
            let t0 = Date()
            for _ in 0 ..< n { eval(f()) }
            return Date().timeIntervalSince(t0) / Double(n) * 1000
        }
        let stream = MLXRandom.normal([1, rows, hc * d]).asType(dtype)
        let mixed = MLXRandom.normal([1, rows, d]).asType(dtype)
        let ids = MLXArray((0 ..< rows).map { Int32(1000 + $0) }).reshaped(1, rows)
        var gdn = 0.0, attn = 0.0, moe = 0.0, hcIn = 0.0, ple = 0.0
        var nGdn = 0, nAttn = 0
        for layer in text.model.layers {
            hcIn += time { layer.attnHyper(stream).0 } + time { layer.mlpHyper(stream).0 }
            moe += time { layer.mlp(mixed) }
            if let gd = layer.linearAttn {
                let c = ArraysCache(size: 4)
                gdn += time { gd(mixed, mask: nil, cache: c) }
                nGdn += 1
            } else if let sa = layer.selfAttn {
                attn += time { sa(mixed, mask: .causal, cache: nil, positionIds: nil) }
                nAttn += 1
            }
            if let p = layer.ple {
                ple += time { p(stream, inputIds: ids, cache: nil, mask: nil) }
            }
        }
        let head = time { text.dflashLmHead(mixed) }
        // Batched: every layer's call in one graph, one sync (true GPU cost).
        func timeAll(_ n: Int = 20, _ f: () -> [MLXArray]) -> Double {
            for _ in 0 ..< 3 { eval(f()) }
            let t0 = Date()
            for _ in 0 ..< n { eval(f()) }
            return Date().timeIntervalSince(t0) / Double(n) * 1000
        }
        let hcAll = timeAll {
            text.model.layers.flatMap { l -> [MLXArray] in
                let a = l.attnHyper(stream), m = l.mlpHyper(stream)
                return [a.0, a.2, m.0, m.2]
            }
        }
        let moeAll = timeAll { text.model.layers.map { $0.mlp(mixed) } }
        let gdnAll = timeAll {
            var caches: [ArraysCache] = []
            return text.model.layers.compactMap { l -> MLXArray? in
                guard let g = l.linearAttn else { return nil }
                let c = ArraysCache(size: 4); caches.append(c)
                return g(mixed, mask: nil, cache: c)
            }
        }
        let attnAll = timeAll {
            text.model.layers.compactMap { l -> MLXArray? in
                guard let a = l.selfAttn else { return nil }
                return a(mixed, mask: .causal, cache: nil, positionIds: nil)
            }
        }
        let pleAll = timeAll {
            text.model.layers.compactMap { l -> MLXArray? in
                guard let p = l.ple else { return nil }
                return p(stream, inputIds: ids, cache: nil, mask: nil)
            }
        }
        let headAll = timeAll { [text.dflashLmHead(mixed)] }
        let fmt = { (x: Double) in String(format: "%.2f", x) }
        let batched = " | batched: hc=\(fmt(hcAll))ms moe=\(fmt(moeAll))ms gdn=\(fmt(gdnAll))ms "
            + "attn=\(fmt(attnAll))ms ple=\(fmt(pleAll))ms head=\(fmt(headAll))ms"
        return "rows=\(rows) hc=\(fmt(hcIn))ms moe=\(fmt(moe))ms gdn(\(nGdn))=\(fmt(gdn))ms "
            + "attn(\(nAttn))=\(fmt(attn))ms ple=\(fmt(ple))ms lm_head=\(fmt(head))ms" + batched
    }
}

extension Qwen4ExpProfiling {
    /// Fused routed-experts output vs the composed path on layer `layer`'s real
    /// weights, for `rows` random rows. Returns max |difference| and equality.
    public static func compareFusedMoE(_ text: Qwen4ExpTextModel, layer: Int, rows: Int)
        -> (equal: Bool, maxDiff: Float)
    {
        let moe = text.model.layers[layer].mlp
        let x = (MLXRandom.normal([1, rows, text.configuration.hiddenSize]) * 0.3)
            .asType(moe.fusedWeights?.gateUp.scales.dtype ?? .bfloat16)
        MoERoutedDecode.isEnabled = true
        let fused = moe(x)
        MoERoutedDecode.isEnabled = false
        let saved = moe.fusedWeightsForTest(nil)
        let composed = moe(x)
        _ = moe.fusedWeightsForTest(saved)
        MoERoutedDecode.isEnabled = true
        eval(fused, composed)
        let diff = abs(fused.asType(.float32) - composed.asType(.float32)).max().item(Float.self)
        return (MLX.arrayEqual(fused, composed).item(Bool.self), diff)
    }

    /// Row-exactness: each row of a fused `rows`-row call equals a fused one-row
    /// call on that row (what decode computes for the token).
    /// Fused router vs composed routing on `rows` random rows of `layer`:
    /// whether the selected sets match (sorted per row), the max |score diff|,
    /// and whether the fused gemv logits equal the composed gate linear.
    public static func compareFusedRouter(_ text: Qwen4ExpTextModel, layer: Int, rows: Int, scale: Float = 0.3)
        -> (setsEqual: Bool, maxScoreDiff: Float, logitsEqual: Bool, engaged: Bool)
    {
        let moe = text.model.layers[layer].mlp
        let x = (MLXRandom.normal([rows, text.configuration.hiddenSize]) * scale).asType(moe.gate.weight.dtype)
        guard let f = MoERouterFused.route(x: x, weight: moe.gate.weight, topK: moe.topK) else {
            return (false, .infinity, false, false)
        }
        let (ci, cs) = moe.composedRoute(x)
        let logits = MoERouterFused.gemv(x: x, weight: moe.gate.weight)
        let ref = moe.gate(x)
        let setsEqual = MLX.arrayEqual(sorted(f.inds.asType(.int32), axis: -1), sorted(ci.asType(.int32), axis: -1))
        // Scores compared per expert: align composed scores to the fused order.
        let order = argSort(f.inds.asType(.int32), axis: -1)
        let corder = argSort(ci.asType(.int32), axis: -1)
        let fs = takeAlong(f.scores, order, axis: -1).asType(.float32)
        let cs2 = takeAlong(cs, corder, axis: -1).asType(.float32)
        let diff = abs(fs - cs2).max()
        let le = MLX.arrayEqual(logits, ref)
        eval(setsEqual, diff, le)
        return (setsEqual.item(Bool.self), diff.item(Float.self), le.item(Bool.self), true)
    }

    public static func fusedMoERowExact(_ text: Qwen4ExpTextModel, layer: Int, rows: Int) -> Bool {
        let moe = text.model.layers[layer].mlp
        let x = (MLXRandom.normal([1, rows, text.configuration.hiddenSize]) * 0.3)
            .asType(moe.fusedWeights?.gateUp.scales.dtype ?? .bfloat16)
        let block = moe(x)
        let single = concatenated((0 ..< rows).map { moe(x[0..., $0 ..< ($0 + 1), 0...]) }, axis: 1)
        eval(block, single)
        return MLX.arrayEqual(block, single).item(Bool.self)
    }
}

extension Qwen4ExpProfiling {
    /// Fused HC kernels (HyperConnectionFused) vs the composed path on every
    /// attn/mlp hyper connection, for `rows` random rows (std `scale`). Returns
    /// the largest |difference| of the mixed input and of the inject weights,
    /// how many modules were bit-equal, and whether each fused row equals the
    /// fused one-row call on that row.
    /// Fused GDN step vs the composed path on every linear-attention layer:
    /// a random conv/recurrent state, then `rows` rows. Returns the max abs
    /// output / state diffs over layers, per-layer output diffs, and whether
    /// the fused n-row call equals n chained fused 1-row calls (outputs and
    /// final caches bit for bit).
    public static func compareFusedGDN(_ text: Qwen4ExpTextModel, rows: Int, scale: Float = 1)
        -> (outMax: Float, stateMax: Float, perLayer: [Float], rowExact: Bool, kernelRowExact: Bool,
            outAbsMax: Float, rollbackExact: Bool, rollbackStateMaxVsComposed: Float, prefixExactOn: Bool, prefixExactOff: Bool)
    {
        let args = text.configuration
        var kernelRowExact = true, outAbsMax: Float = 0
        var rollbackExact = true, rollbackVsComposed: Float = 0
        var prefixOn = true, prefixOff = true
        let saved = Qwen4GDNStepFused.isEnabled
        defer { Qwen4GDNStepFused.isEnabled = saved }
        var outMax: Float = 0, stateMax: Float = 0, per: [Float] = [], rowExact = true
        for layer in text.model.layers {
            guard let gdn = layer.linearAttn else { continue }
            let dtype = gdn.conv1d.weight.dtype
            let x = (MLXRandom.normal([1, rows, args.hiddenSize]) * scale).asType(dtype)
            let conv0 = MLXRandom.normal([1, gdn.convKernelSize - 1, gdn.convDim]).asType(dtype)
            let st0 = MLXRandom.normal([1, gdn.numVHeads, gdn.headVDim, gdn.headKDim]) * 0.05
            func fresh() -> ArraysCache {
                let c = ArraysCache(size: 2)
                c[0] = conv0
                c[1] = st0
                return c
            }
            Qwen4GDNStepFused.isEnabled = true
            let cf = fresh()
            let fo = gdn(x, cache: cf)
            let cs = fresh()
            let so = concatenated((0 ..< rows).map { gdn(x[0..., $0 ..< ($0 + 1)], cache: cs) }, axis: 1)
            Qwen4GDNStepFused.isEnabled = false
            let cc = fresh()
            let co = gdn(x, cache: cc)
            eval(fo, so, co, cf[0]!, cf[1]!, cs[0]!, cs[1]!, cc[0]!, cc[1]!)
            let d = abs(fo.asType(.float32) - co.asType(.float32)).max().item(Float.self)
            per.append(d)
            outMax = max(outMax, d)
            outAbsMax = max(outAbsMax, abs(co.asType(.float32)).max().item(Float.self))
            // Kernel alone on the same projection rows: S-row launch vs S chained 1-row launches.
            let qkv = gdn.inProjQKV(x), z = gdn.inProjZ(x), b = gdn.inProjB(x), a = gdn.inProjA(x)
            let qs = Qwen4ExpConst.scalar(pow(Float(gdn.headKDim), -0.5), dtype)
            let eps = Qwen4ExpConst.scalar(gdn.norm.eps, .float32)
            func run(_ r: Range<Int>, _ conv: MLXArray, _ st: MLXArray) -> Qwen4GDNStepFused.Output {
                Qwen4GDNStepFused.step(
                    qkv: qkv[0..., r], z: z[0..., r], b: b[0..., r], a: a[0..., r], convState: conv,
                    convWeight: gdn.conv1d.weight, qScale: qs, aLog: gdn.aLog, dtBias: gdn.dtBias,
                    state: st, normWeight: gdn.norm.weight, eps: eps, hk: gdn.numKHeads,
                    hv: gdn.numVHeads, dk: gdn.headKDim, dv: gdn.headVDim)
            }
            let whole = run(0 ..< rows, conv0, st0)
            var conv = conv0, st = st0, outs: [MLXArray] = []
            for t in 0 ..< rows {
                let o = run(t ..< (t + 1), conv, st)
                conv = o.convState
                st = o.state
                outs.append(o.out)
            }
            let chained = concatenated(outs, axis: 1)
            // Rollback: record an S-row call, keep `keep` rows; caches must equal
            // the 1-row chain after `keep` rows (fused) and be close to composed rollback.
            let keep = max(1, rows / 2)
            var rolled: [(MLXArray, MLXArray)] = []
            for on in [true, false] {
                Qwen4GDNStepFused.isEnabled = on
                let c = fresh()
                gdn.isRecordingSpec = true
                _ = gdn(x, cache: c)
                gdn.isRecordingSpec = false
                _ = gdn.rollbackSpeculation(cache: c, keep: keep, offsetBefore: 0)
                gdn.lastSpecCapture = nil
                eval(c[0]!, c[1]!)
                rolled.append((c[0]!, c[1]!))
            }
            var rc = conv0, rs = st0
            for t in 0 ..< keep {
                let o = run(t ..< (t + 1), rc, rs)
                rc = o.convState
                rs = o.state
            }
            if !(MLX.arrayEqual(rolled[0].0, rc).item(Bool.self) && MLX.arrayEqual(rolled[0].1, rs).item(Bool.self)
                && MLX.arrayEqual(rolled[0].0, rolled[1].0).item(Bool.self))
            {
                rollbackExact = false
            }
            rollbackVsComposed = max(rollbackVsComposed, abs(rolled[0].1 - rolled[1].1).max().item(Float.self))
            // Whole layer: a keep-row call vs the first keep rows of the S-row call.
            for on in [true, false] {
                Qwen4GDNStepFused.isEnabled = on
                let full = gdn(x, cache: fresh())
                let pre = gdn(x[0..., ..<keep], cache: fresh())
                if !MLX.arrayEqual(full[0..., ..<keep], pre).item(Bool.self) {
                    if on { prefixOn = false } else { prefixOff = false }
                }
            }
            if !(MLX.arrayEqual(whole.out, chained).item(Bool.self)
                && MLX.arrayEqual(whole.state, st).item(Bool.self)
                && MLX.arrayEqual(whole.convState, conv).item(Bool.self))
            {
                kernelRowExact = false
            }
            stateMax = max(stateMax, abs(cf[1]! - cc[1]!).max().item(Float.self))
            if !(MLX.arrayEqual(fo, so).item(Bool.self) && MLX.arrayEqual(cf[0]!, cs[0]!).item(Bool.self)
                && MLX.arrayEqual(cf[1]!, cs[1]!).item(Bool.self)
                && MLX.arrayEqual(cf[0]!, cc[0]!).item(Bool.self))
            {
                rowExact = false
            }
        }
        return (outMax, stateMax, per, rowExact, kernelRowExact, outAbsMax, rollbackExact, rollbackVsComposed, prefixOn, prefixOff)
    }

    public static func compareFusedHC(_ text: Qwen4ExpTextModel, rows: Int, scale: Float = 1)
        -> (mixedMaxDiff: Float, injectMaxDiff: Float, equalModules: Int, modules: Int, rowExact: Bool)
    {
        let args = text.configuration
        let dtype = text.model.layers[0].attnHyper.hcNorm.weight.dtype
        let x = (MLXRandom.normal([1, rows, args.hcCount * args.hiddenSize]) * scale).asType(dtype)
        var dm: Float = 0, di: Float = 0, equal = 0, n = 0, rowExact = true
        let saved = HyperConnectionFused.isEnabled
        defer { HyperConnectionFused.isEnabled = saved }
        for layer in text.model.layers {
            for m in [layer.attnHyper, layer.mlpHyper] {
                HyperConnectionFused.isEnabled = true
                let (fm, _, fi) = m(x)
                let single = (0 ..< rows).map { m(x[0..., $0 ..< ($0 + 1), 0...]) }
                HyperConnectionFused.isEnabled = false
                let (cm, _, ci) = m(x)
                let sm = concatenated(single.map { $0.0 }, axis: 1)
                let si = concatenated(single.map { $0.2 }, axis: 1)
                eval(fm, fi, cm, ci, sm, si)
                dm = max(dm, abs(fm.asType(.float32) - cm.asType(.float32)).max().item(Float.self))
                di = max(di, abs(fi.asType(.float32) - ci.asType(.float32)).max().item(Float.self))
                if MLX.arrayEqual(fm, cm).item(Bool.self) && MLX.arrayEqual(fi, ci).item(Bool.self) { equal += 1 }
                if !(MLX.arrayEqual(fm, sm).item(Bool.self) && MLX.arrayEqual(fi, si).item(Bool.self)) {
                    rowExact = false
                }
                n += 1
            }
        }
        return (dm, di, equal, n, rowExact)
    }
}

extension Qwen4ExpProfiling {
    /// Stacked qkv/z/b/a projection vs the four separate ones, on every GDN layer:
    /// max |difference| of the output and of the recurrent state.
    public static func compareStackedGDN(_ text: Qwen4ExpTextModel, rows: Int = 4) -> String {
        let gdn = text.model.layers.compactMap(\.linearAttn)
        guard !gdn.isEmpty else { return "no gdn" }
        let x = (MLXRandom.normal([1, rows, text.configuration.hiddenSize]) * 0.5)
            .asType(text.model.embedTokens.weight.dtype)
        func run(_ g: Qwen4ExpGatedDeltaNet) -> (MLXArray, MLXArray) {
            let c = ArraysCache(size: 4)
            let y = g(x, mask: nil, cache: c)
            eval(y)
            return (y, c[1] ?? y)
        }
        Qwen4ExpGatedDeltaNet.stackInProjections = true
        for g in gdn { g.fuseInProjections() }
        let fused = gdn.map { run($0) }
        var maxOut: Float = 0, maxState: Float = 0
        for (i, g) in gdn.enumerated() {
            g.dropStackedInProjections()
            let (y, s) = run(g)
            maxOut = max(maxOut, abs(fused[i].0.asType(.float32) - y.asType(.float32)).max().item(Float.self))
            maxState = max(maxState, abs(fused[i].1.asType(.float32) - s.asType(.float32)).max().item(Float.self))
            g.fuseInProjections()
        }
        Qwen4ExpGatedDeltaNet.stackInProjections = true
        return String(format: "layers=%d rows=%d maxOutDiff=%.6g maxStateDiff=%.6g",
                      gdn.count, rows, maxOut, maxState)
    }

    /// Host time to build (not evaluate) each part of one decoder pass at `rows` rows.
    public static func buildCost(_ text: Qwen4ExpTextModel, rows: Int, iterations: Int = 50) -> String {
        let args = text.configuration
        let d = args.hiddenSize
        let dtype = (text.model.embedTokens as? QuantizedEmbedding)?.scales.dtype ?? .bfloat16
        let stream = MLXRandom.normal([1, rows, args.hcCount * d]).asType(dtype)
        let mixed = MLXRandom.normal([1, rows, d]).asType(dtype)
        eval(stream, mixed)
        func build(_ f: () -> [MLXArray]) -> Double {
            var total = 0.0
            for _ in 0 ..< iterations {
                let t0 = Date()
                let outs = f()
                total += Date().timeIntervalSince(t0)
                eval(outs)
            }
            return total / Double(iterations) * 1000
        }
        var hc = 0.0, moe = 0.0, gdn = 0.0, attn = 0.0, inj = 0.0
        for layer in text.model.layers {
            hc += build { let r = layer.attnHyper(stream); return [r.0, r.2] }
            moe += build { [layer.mlp(mixed)] }
            if let g = layer.linearAttn {
                let c = ArraysCache(size: 4)
                gdn += build { [g(mixed, mask: nil, cache: c)] }
            } else if let a = layer.selfAttn {
                attn += build { [a(mixed, mask: .causal, cache: nil, positionIds: nil)] }
            }
        }
        _ = inj
        let f = { (x: Double) in String(format: "%.2f", x) }
        return "rows=\(rows) build ms: hc(40)=\(f(hc)) moe(40)=\(f(moe)) gdn(30)=\(f(gdn)) attn(10)=\(f(attn))"
    }
}
