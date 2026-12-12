//
//  Qwen35.swift
//  mlx-swift-lm
//
//  Created by John Mai on 2026/2/9.
//
//  Port of https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Single-token decode uses one compiled function for the whole model.
/// NOVAMLX_QWEN35_EAGER=1 forces the general path. NOVAMLX_QWEN35_FUSED=0
/// keeps the 17-segment schedule. The segment path evaluates every piece,
/// and on a busy GPU those syncs give the machine back between layers.
private let qwen35ForceEagerDecode: Bool =
    ProcessInfo.processInfo.environment["NOVAMLX_QWEN35_EAGER"] == "1"
/// Off unless requested. A whole-model or 16-layer fused step matches a cold
/// chunk for a few tokens, then falls behind the segmented schedule.
private let qwen35FusedDecode: Bool =
    ProcessInfo.processInfo.environment["NOVAMLX_QWEN35_FUSED"] == "1"
/// Layers per compiled S=1 chunk. A single 64-layer graph ran, then slowed
/// within the request (about 60 ms, then past 90 ms). Chunks stay on the
/// flat part of that curve. `NOVAMLX_QWEN35_FUSED_CHUNK` overrides the size.
private let qwen35FusedChunkLayers: Int = {
    if let raw = ProcessInfo.processInfo.environment["NOVAMLX_QWEN35_FUSED_CHUNK"],
        let n = Int(raw), n > 0
    {
        return n
    }
    return 16
}()
/// How many compiled segments share one eval. Stride 4 was slower than
/// evaluating every segment (decode 8.4 vs 10.0 tok/s on the same boot).
private let qwen35SegmentEvalStride: Int = {
    if let raw = ProcessInfo.processInfo.environment["NOVAMLX_QWEN35_SEGMENT_STRIDE"],
        let n = Int(raw), n > 0
    {
        return n
    }
    return 1
}()

// MARK: - Configuration

private enum RopeParametersCodingKey: String, CodingKey {
    case ropeParameters = "rope_parameters"
}

public struct Qwen35TextConfiguration: Codable, Sendable {
    var modelType: String = ""
    var hiddenSize: Int = 4096
    var hiddenLayers: Int = 32
    var intermediateSize: Int = 14336
    var attentionHeads: Int = 32
    var kvHeads: Int = 8
    var linearNumValueHeads: Int = 64
    var linearNumKeyHeads: Int = 16
    var linearKeyHeadDim: Int = 192
    var linearValueHeadDim: Int = 128
    var linearConvKernelDim: Int = 4
    var rmsNormEps: Float = 1e-6
    var vocabularySize: Int = 151_936
    var ropeTheta: Float = 100000.0
    var partialRotaryFactor: Float = 0.25
    var maxPositionEmbeddings: Int = 131072
    var tieWordEmbeddings: Bool = false
    var attentionBias: Bool = false
    var headDim: Int?
    var ropeScaling: [String: StringOrNumber]?
    var fullAttentionInterval: Int = 4
    var mtpNumHiddenLayers: Int = 0
    var mtpUseDedicatedEmbeddings: Bool = false

    // MoE fields
    var numExperts: Int = 0
    var numExpertsPerTok: Int = 0
    var decoderSparseStep: Int = 1
    var sharedExpertIntermediateSize: Int = 0
    var moeIntermediateSize: Int = 0
    var normTopkProb: Bool = true

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case linearNumValueHeads = "linear_num_value_heads"
        case linearNumKeyHeads = "linear_num_key_heads"
        case linearKeyHeadDim = "linear_key_head_dim"
        case linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case ropeTheta = "rope_theta"
        case partialRotaryFactor = "partial_rotary_factor"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case headDim = "head_dim"
        case ropeScaling = "rope_scaling"
        case fullAttentionInterval = "full_attention_interval"
        case mtpNumHiddenLayers = "mtp_num_hidden_layers"
        case mtpUseDedicatedEmbeddings = "mtp_use_dedicated_embeddings"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case decoderSparseStep = "decoder_sparse_step"
        case sharedExpertIntermediateSize = "shared_expert_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case normTopkProb = "norm_topk_prob"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaultRopeParameters: [String: StringOrNumber] = [
            "type": .string("default"),
            "mrope_section": .ints([11, 11, 10]),
            "rope_theta": .float(100000.0),
            "partial_rotary_factor": .float(0.25),
        ]

        self.modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? ""
        self.hiddenSize = try container.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 4096
        self.hiddenLayers = try container.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 32
        self.intermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 14336
        self.attentionHeads = try container.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 32
        self.kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? 8
        self.linearNumValueHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumValueHeads) ?? 64
        self.linearNumKeyHeads =
            try container.decodeIfPresent(Int.self, forKey: .linearNumKeyHeads) ?? 16
        self.linearKeyHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearKeyHeadDim) ?? 192
        self.linearValueHeadDim =
            try container.decodeIfPresent(Int.self, forKey: .linearValueHeadDim) ?? 128
        self.linearConvKernelDim =
            try container.decodeIfPresent(Int.self, forKey: .linearConvKernelDim) ?? 4
        self.rmsNormEps = try container.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        self.vocabularySize =
            try container.decodeIfPresent(Int.self, forKey: .vocabularySize) ?? 151_936
        self.maxPositionEmbeddings =
            try container.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 131072
        self.tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.attentionBias =
            try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        self.headDim = try container.decodeIfPresent(Int.self, forKey: .headDim)
        self.fullAttentionInterval =
            try container.decodeIfPresent(Int.self, forKey: .fullAttentionInterval) ?? 4
        self.mtpNumHiddenLayers =
            try container.decodeIfPresent(Int.self, forKey: .mtpNumHiddenLayers) ?? 0
        self.mtpUseDedicatedEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .mtpUseDedicatedEmbeddings) ?? false

        // MoE fields
        self.numExperts = try container.decodeIfPresent(Int.self, forKey: .numExperts) ?? 0
        self.numExpertsPerTok =
            try container.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 0
        self.decoderSparseStep =
            try container.decodeIfPresent(Int.self, forKey: .decoderSparseStep) ?? 1
        self.sharedExpertIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .sharedExpertIntermediateSize) ?? 0
        self.moeIntermediateSize =
            try container.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 0
        self.normTopkProb = try container.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true

        let ropeContainer = try decoder.container(keyedBy: RopeParametersCodingKey.self)
        let ropeParameters = try ropeContainer.decodeIfPresent(
            [String: StringOrNumber].self, forKey: .ropeParameters)

        if var ropeParameters {
            if ropeParameters["type"] == nil, let ropeType = ropeParameters["rope_type"] {
                ropeParameters["type"] = ropeType
            }
            self.ropeTheta = ropeParameters["rope_theta"]?.asFloat() ?? 100000.0
            self.partialRotaryFactor =
                ropeParameters["partial_rotary_factor"]?.asFloat() ?? 0.25
            self.ropeScaling = ropeParameters
        } else {
            self.ropeTheta =
                try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 100000.0
            self.partialRotaryFactor =
                try container.decodeIfPresent(Float.self, forKey: .partialRotaryFactor) ?? 0.25
            self.ropeScaling =
                try container.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
                ?? defaultRopeParameters
        }

        if self.headDim == nil {
            self.headDim = self.hiddenSize / self.attentionHeads
        }
    }
}

// MARK: - GatedDeltaNet

final class Qwen35GatedDeltaNet: Module {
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

    // Inference-only physical projection. The four registered modules remain
    // as views so checkpoint, adapter, and parameter paths do not change.
    private let fusedInputProjection = FusedQuantizedLinearProjectionCache()
    var fusedInputProjectionEnabled = qwen35FourGDNEnabled

    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray

    @ModuleInfo(key: "norm") var norm: Qwen3NextRMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ args: Qwen35TextConfiguration) {
        self.hiddenSize = args.hiddenSize
        self.numVHeads = args.linearNumValueHeads
        self.numKHeads = args.linearNumKeyHeads
        self.headKDim = args.linearKeyHeadDim
        self.headVDim = args.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = args.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        precondition(
            numVHeads % numKHeads == 0,
            "num_v_heads (\(numVHeads)) must be divisible by num_k_heads (\(numKHeads))"
        )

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
        let a = MLXRandom.uniform(low: 0, high: 16, [numVHeads])
        _aLog.wrappedValue = log(a)

        _norm.wrappedValue = Qwen3NextRMSNormGated(dimensions: headVDim, eps: args.rmsNormEps)
        _outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)

        super.init()
    }

    @discardableResult
    override func update(
        parameters: ModuleParameters, verify: VerifyUpdate,
        path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        let inputProjectionPrefixes = [
            "in_proj_qkv.", "in_proj_z.", "in_proj_b.", "in_proj_a.",
        ]
        let replacesInputProjection = parameters.flattened().contains { key, _ in
            inputProjectionPrefixes.contains(where: key.hasPrefix)
        }
        defer {
            // Parameter updates are incremental and can throw after changing an
            // earlier tensor. Invalidate on both success and failure so a stale
            // physical projection can never remain published.
            if replacesInputProjection {
                fusedInputProjection.invalidate()
            }
        }
        return try super.update(
            parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    override func updateModule(key: String, _ value: Any) throws {
        let replacesInputProjection =
            key == "in_proj_qkv" || key == "in_proj_z"
            || key == "in_proj_b" || key == "in_proj_a"
        defer {
            // This is conservative when the setter itself rejects the value,
            // and necessary when a bulk update changed an earlier key first.
            if replacesInputProjection {
                fusedInputProjection.invalidate()
            }
        }
        try super.updateModule(key: key, value)
    }

    var hasFusedInputProjection: Bool { fusedInputProjection.isPrepared }

    /// Build one physical quantized projection while retaining the four named
    /// module paths as storage-sharing views. This runs at most once between
    /// parameter/module updates; failed eligibility checks are not repeated on
    /// every token. The model loader calls this before publishing the model;
    /// forward passes never invoke it.
    @discardableResult
    func prepareFusedInputProjection() throws -> Bool {
        try fusedInputProjection.prepare(
            enabled: fusedInputProjectionEnabled,
            linears: [
                inProjQKV, inProjZ, inProjB, inProjA,
            ]
        ) { sourceViews in
            try update(
                modules: ModuleChildren(values: [
                    "in_proj_qkv": .value(sourceViews[0]),
                    "in_proj_z": .value(sourceViews[1]),
                    "in_proj_b": .value(sourceViews[2]),
                    "in_proj_a": .value(sourceViews[3]),
                ]), verify: [])
        }
    }

    func projectInputs(_ inputs: MLXArray, batch: Int, sequence: Int) -> (
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray
    ) {
        guard fusedInputProjectionEnabled, let fusedInProj = fusedInputProjection.fused else {
            return (
                inProjQKV(inputs),
                inProjZ(inputs).reshaped(batch, sequence, numVHeads, headVDim),
                inProjB(inputs),
                inProjA(inputs)
            )
        }

        let projected = fusedInProj(inputs)
        let qkvEnd = keyDim * 2 + valueDim
        let zEnd = qkvEnd + valueDim
        let bEnd = zEnd + numVHeads
        let aEnd = bEnd + numVHeads
        return (
            projected[0..., 0..., ..<qkvEnd],
            projected[0..., 0..., qkvEnd ..< zEnd].reshaped(
                batch, sequence, numVHeads, headVDim),
            projected[0..., 0..., zEnd ..< bEnd],
            projected[0..., 0..., bEnd ..< aEnd]
        )
    }

    /// Sequence tensors a compiled verify must return so rollback can rebuild
    /// GDN state. Recurrent state and the pre-step offset stay outside the trace.
    struct GDNCaptureTensors {
        var q: MLXArray
        var k: MLXArray
        var v: MLXArray
        var a: MLXArray
        var b: MLXArray
        var convInput: MLXArray
    }

    /// Inputs captured during a speculative verify so GDN state can be rebuilt
    /// at an arbitrary accept length (mlx-dspark capture-and-rerun).
    struct SpecCapture {
        var q: MLXArray
        var k: MLXArray
        var v: MLXArray
        var a: MLXArray
        var b: MLXArray
        var recState: MLXArray?
        var mask: MLXArray?
        var convInput: MLXArray
        var aLog: MLXArray
        var dtBias: MLXArray
        /// Cache offset before the round advanced — rollback restores
        /// `offsetBefore + keep` so positions stay aligned.
        var offsetBefore: Int = 0
    }

    var lastSpecCapture: SpecCapture?
    var isRecordingSpec = false

    func callAsFunction(
        _ inputs: MLXArray,
        mask: MLXArray? = nil,
        cache: MambaCache? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        let convState =
            cache?[0] ?? zeroStates(batch: inputs.dim(0), dtype: inputs.dtype).conv
        let (out, newConvState, newRecState, checkpoint, _) = forward(
            inputs, convState: convState, recState: cache?[1], mask: mask,
            checkpointAfter: checkpointAfter,
            offsetBefore: cache?.offset ?? 0)
        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            // The spec-capture rewind (rollbackDFlash) restores state by
            // recomputation; a split checkpoint would be redundant bookkeeping.
            if let checkpoint, let checkpointAfter, !isRecordingSpec {
                cache.saveSpeculativeCheckpoint(
                    convState: checkpoint.conv,
                    recurrentState: checkpoint.recurrent,
                    advancedBy: checkpointAfter)
            }
            cache.advance(inputs.dim(1))
        }
        return out
    }

    /// Zero conv/recurrent state — the shapes `callAsFunction` and
    /// `gatedDeltaUpdate` otherwise build implicitly, made explicit for the
    /// traced decode path.
    func zeroStates(batch: Int, dtype: DType) -> (conv: MLXArray, rec: MLXArray) {
        (
            MLXArray.zeros([batch, convKernelSize - 1, convDim], dtype: dtype),
            MLXArray.zeros([batch, numVHeads, headVDim, headKDim], dtype: .float32)
        )
    }

    /// The GDN body with state passed explicitly in and out so it can be
    /// traced. When `isRecordingSpec` is set the full round's GDN inputs and
    /// the pre-round recurrent state are captured (in both the split and
    /// unsplit paths) so a rollback can recompute the state at any acceptance
    /// point, not just the checkpoint index.
    func forward(
        _ x: MLXArray,
        convState: MLXArray,
        recState: MLXArray?,
        mask: MLXArray?,
        checkpointAfter: Int? = nil,
        offsetBefore: Int = 0,
        emitCapture: Bool = false
    ) -> (
        output: MLXArray,
        convState: MLXArray,
        recurrentState: MLXArray,
        checkpoint: (conv: MLXArray, recurrent: MLXArray)?,
        capture: GDNCaptureTensors?
    ) {
        let B = x.dim(0)
        let S = x.dim(1)

        var (qkv, z, b, a) = projectInputs(x, batch: B, sequence: S)

        if let mask {
            qkv = MLX.where(mask[.ellipsis, .newAxis], qkv, 0)
        }

        let fusedDecode =
            S == 1 && mask == nil && (qkv.dtype == .float16 || qkv.dtype == .bfloat16)
        let (convPre, newConvState) =
            fusedDecode
            ? decodeConv(convState: convState, qkv: qkv)
            : generalConv(convState: convState, qkv: qkv)
        let convOut = silu(convPre)

        let convSplit = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let q = convSplit[0].reshaped(B, S, numKHeads, headKDim)
        let k = convSplit[1].reshaped(B, S, numKHeads, headKDim)
        let v = convSplit[2].reshaped(B, S, numVHeads, headVDim)

        let dtype = q.dtype
        let invScale = pow(Float(headKDim), -0.5)
        let qNormed =
            MLXArray(pow(invScale, 2)).asType(dtype)
            * MLXFast.rmsNorm(q, weight: MLXArray.mlxNone, eps: 1e-6)
        let kNormed =
            MLXArray(invScale).asType(dtype)
            * MLXFast.rmsNorm(k, weight: MLXArray.mlxNone, eps: 1e-6)

        let out: MLXArray
        let newRecState: MLXArray
        let checkpoint: (conv: MLXArray, recurrent: MLXArray)?
        if let split = checkpointAfter, split > 0, split < S {
            let prefixMask = mask.map { $0[0..., ..<split] }
            let suffixMask = mask.map { $0[0..., split...] }
            let (prefixOut, prefixState) = gatedDeltaUpdate(
                q: qNormed[0..., ..<split, 0..., 0...],
                k: kNormed[0..., ..<split, 0..., 0...],
                v: v[0..., ..<split, 0..., 0...],
                a: a[0..., ..<split, 0...],
                b: b[0..., ..<split, 0...],
                aLog: aLog,
                dtBias: dtBias,
                state: recState,
                mask: prefixMask)
            let (suffixOut, suffixState) = gatedDeltaUpdate(
                q: qNormed[0..., split..., 0..., 0...],
                k: kNormed[0..., split..., 0..., 0...],
                v: v[0..., split..., 0..., 0...],
                a: a[0..., split..., 0...],
                b: b[0..., split..., 0...],
                aLog: aLog,
                dtBias: dtBias,
                state: prefixState,
                mask: suffixMask)
            out = concatenated([prefixOut, suffixOut], axis: 1)
            newRecState = suffixState

            let checkpointConv: MLXArray
            if convKernelSize > 1 {
                let convInput = concatenated([convState, qkv], axis: 1)
                checkpointConv = contiguous(
                    convInput[
                        0..., split ..< (split + convKernelSize - 1), 0...])
            } else {
                checkpointConv = MLXArray.zeros([B, 0, convDim], dtype: qkv.dtype)
            }
            checkpoint = (checkpointConv, prefixState)
            if isRecordingSpec {
                lastSpecCapture = SpecCapture(
                    q: qNormed, k: kNormed, v: v, a: a, b: b,
                    recState: recState, mask: mask,
                    convInput: concatenated([convState, qkv], axis: 1),
                    aLog: aLog, dtBias: dtBias,
                    offsetBefore: offsetBefore)
            }
        } else {
            (out, newRecState) = gatedDeltaUpdate(
                q: qNormed,
                k: kNormed,
                v: v,
                a: a,
                b: b,
                aLog: aLog,
                dtBias: dtBias,
                state: recState,
                mask: mask)
            checkpoint = nil
            if isRecordingSpec {
                lastSpecCapture = SpecCapture(
                    q: qNormed, k: kNormed, v: v, a: a, b: b,
                    recState: recState, mask: mask,
                    convInput: concatenated([convState, qkv], axis: 1),
                    aLog: aLog, dtBias: dtBias,
                    offsetBefore: offsetBefore)
            }
        }

        let capture: GDNCaptureTensors? =
            emitCapture
            ? GDNCaptureTensors(
                q: qNormed, k: kNormed, v: v, a: a, b: b,
                convInput: concatenated([convState, qkv], axis: 1))
            : nil
        let gated = norm(out, gate: z)
        return (outProj(gated.reshaped(B, S, -1)), newConvState, newRecState, checkpoint, capture)
    }

    /// The S == 1 depthwise conv as elementwise multiply-adds, so `compile`
    /// folds it into the surrounding segment. f32 accumulation with a single
    /// final round matches `generalConv`'s `Convolution` kernel bit-for-bit
    /// for f16/bf16 (pinned by `Qwen35GDNDecodeBitwiseTests`); the kernel's
    /// own f32 accumulation orders differently, so f32 input stays on
    /// `generalConv`.
    func decodeConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        var acc =
            convState[0..., 0, 0...].asType(.float32)
            * conv1d.weight[0..., 0, 0].asType(.float32)
        for tap in 1 ..< convKernelSize {
            let row =
                tap < convKernelSize - 1
                ? convState[0..., tap, 0...] : qkv[0..., 0, 0...]
            acc = acc + row.asType(.float32) * conv1d.weight[0..., tap, 0].asType(.float32)
        }
        return (
            acc.asType(qkv.dtype).reshaped(convState.dim(0), 1, convDim),
            concatenated([convState[0..., 1..., 0...], qkv], axis: 1)
        )
    }

    /// The sliding-window conv via MLX's `Convolution` kernel — the reference
    /// `decodeConv` is pinned against.
    func generalConv(
        convState: MLXArray, qkv: MLXArray
    ) -> (conv: MLXArray, state: MLXArray) {
        let convInput = concatenated([convState, qkv], axis: 1)
        return (
            conv1d(convInput),
            contiguous(convInput[0..., (-(convKernelSize - 1))..., 0...])
        )
    }
}

// MARK: - Attention

final class Qwen35Attention: Module {
    let attentionHeads: Int
    let kvHeads: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    let rope: RoPELayer

    init(_ args: Qwen35TextConfiguration) {
        let headDim = args.headDim ?? (args.hiddenSize / args.attentionHeads)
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

        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let ropeDims = Int(Float(headDim) * args.partialRotaryFactor)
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
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?,
        positionOffset: Int? = nil
    ) -> MLXArray {
        let (q, gate, k, values) = projectPreRope(x)

        let offset = positionOffset.map(RoPEOffset.scalar) ?? cache?.ropeOffset
        let queries = applyRotaryPosition(rope, to: q, offset: offset)
        let keys = applyRotaryPosition(rope, to: k, offset: offset)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )

        return mergeHeadsAndProject(attention: output, gate: gate)
    }

    /// Projections up to (not including) rope: `x` → (queries, gate, keys,
    /// values). Rope stays outside the traced decode path on purpose: its
    /// offset moves every token, and a trace would bake it in as a constant.
    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let B = x.dim(0)
        let L = x.dim(1)

        let qProjOutput = qProj(x)
        let qSplit = qProjOutput.reshaped(B, L, attentionHeads, -1).split(parts: 2, axis: -1)
        var queries = qSplit[0]
        let gate = qSplit[1].reshaped(B, L, -1)

        var keys = kProj(x)
        var values = vProj(x)

        queries = qNorm(queries).transposed(0, 2, 1, 3)
        keys = kNorm(keys.reshaped(B, L, kvHeads, -1)).transposed(0, 2, 1, 3)
        values = values.reshaped(B, L, kvHeads, -1).transposed(0, 2, 1, 3)

        return (queries, gate, keys, values)
    }

    /// Attention tail: head merge → output gate → output projection.
    func mergeHeadsAndProject(attention: MLXArray, gate: MLXArray) -> MLXArray {
        let merged =
            attention
            .transposed(0, 2, 1, 3)
            .reshaped(attention.dim(0), attention.dim(2), -1)
        return oProj(sigmoidMultiply(merged, gate))
    }
}

// MARK: - SparseMoeBlock

final class Qwen35SparseMoeBlock: Module, UnaryLayer {
    let normTopkProb: Bool
    let numExperts: Int
    let topK: Int

    @ModuleInfo(key: "gate") var gate: Linear
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

    @ModuleInfo(key: "shared_expert") var sharedExpert: Qwen3NextMLP
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear

    init(_ args: Qwen35TextConfiguration) {
        self.normTopkProb = args.normTopkProb
        self.numExperts = args.numExperts
        self.topK = args.numExpertsPerTok

        _gate.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: args.hiddenSize,
            hiddenDims: args.moeIntermediateSize,
            numExperts: args.numExperts
        )

        _sharedExpert.wrappedValue = Qwen3NextMLP(
            dimensions: args.hiddenSize,
            hiddenDimensions: args.sharedExpertIntermediateSize
        )
        _sharedExpertGate.wrappedValue = Linear(args.hiddenSize, 1, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Decode (S == 1) runs through a compiled trace: fusion merges the
        // elementwise chains into fewer kernels, bit-identically. Prefill
        // stays unfused — it is GEMM-bound and would pay a trace per shape.
        if x.dim(1) != 1 {
            return forward(x)
        }
        compileLock.lock()
        if compiledForward == nil {
            // [unowned self]: stored only on self, so it cannot outlive self;
            // a strong capture would cycle and leak the module, weights and
            // compiled tape (pinned by Qwen35CompiledDecodeLifecycleTests).
            // The trace bakes the weights it captured — recreate the module
            // rather than swapping parameters on a live one.
            compiledForward = compile(inputs: []) { [unowned self] x in forward(x) }
        }
        let fn = compiledForward!
        compileLock.unlock()
        return fn(x)
    }

    /// Compiled functions are created on first decode, not at init (the
    /// weights aren't loaded yet), so the lazy assignment needs a lock.
    private let compileLock = NSLock()
    private var compiledForward: ((MLXArray) -> MLXArray)?

    /// The uncompiled body; an enclosing layer trace inlines it rather than
    /// nesting this block's own compiled wrapper.
    func forward(_ x: MLXArray) -> MLXArray {
        var gates = gate(x)
        gates = MLX.softmax(gates, axis: -1, precise: true)

        let (inds, scores) = moeRouterTopK(
            gates, k: topK, normalize: normTopkProb)

        let tokenCount = x.size / x.dim(-1)
        let flatX = x.reshaped(tokenCount, x.dim(-1))
        let flatIndices = inds.reshaped(tokenCount, topK)
        let flatScores = scores.reshaped(tokenCount, topK)
        let combined = switchMLP.callAndWeightedReduce(
            flatX, flatIndices, weights: flatScores, fuseSortedReduction: true
        ).reshaped(x.shape)

        var sharedY = sharedExpert(x)
        sharedY = sigmoid(sharedExpertGate(x)) * sharedY

        return combined + sharedY
    }
}

// MARK: - Decoder Layer

final class Qwen35DecoderLayer: Module {
    let isLinear: Bool

    @ModuleInfo(key: "self_attn") var selfAttn: Qwen35Attention?
    @ModuleInfo(key: "linear_attn") var linearAttn: Qwen35GatedDeltaNet?

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    @ModuleInfo(key: "mlp") var mlp: Module

    init(_ args: Qwen35TextConfiguration, layerIdx: Int, forceFullAttention: Bool = false) {
        self.isLinear =
            forceFullAttention ? false : (layerIdx + 1) % args.fullAttentionInterval != 0

        if isLinear {
            _linearAttn.wrappedValue = Qwen35GatedDeltaNet(args)
        } else {
            _selfAttn.wrappedValue = Qwen35Attention(args)
        }

        if args.numExperts > 0 {
            _mlp.wrappedValue = Qwen35SparseMoeBlock(args)
        } else {
            _mlp.wrappedValue = Qwen3NextMLP(
                dimensions: args.hiddenSize,
                hiddenDimensions: args.intermediateSize
            )
        }

        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize,
            eps: args.rmsNormEps
        )

        super.init()
    }

    public func callAsFunction(
        _ x: MLXArray,
        attentionMask: MLXFast.ScaledDotProductAttentionMaskMode,
        ssmMask: MLXArray?,
        cache: KVCache?,
        positionOffset: Int? = nil,
        checkpointAfter: Int? = nil
    ) -> MLXArray {
        // Single-token unmasked decode runs the layer as one traced function
        // (two for full attention, split at the KV write). Everything else
        // takes the general body below.
        if !qwen35ForceEagerDecode, x.dim(1) == 1, ssmMask == nil {
            if isLinear, let mambaCache = cache as? MambaCache {
                return decodeLinearLayer(x, cache: mambaCache)
            }
            if !isLinear, let cache, usesPlainAttentionCacheRoute(cache) {
                return decodeAttentionLayer(x, mask: attentionMask, cache: cache)
            }
        }

        let r: MLXArray
        if isLinear {
            r = linearAttn!(
                inputLayerNorm(x), mask: ssmMask, cache: cache as? MambaCache,
                checkpointAfter: checkpointAfter)
        } else {
            r = selfAttn!(
                inputLayerNorm(x), mask: attentionMask, cache: cache,
                positionOffset: positionOffset)
        }

        let h = x + r
        return h + (mlp as! UnaryLayer)(postAttentionLayerNorm(h))
    }

    // MARK: - Compiled decode blocks

    // Lock rationale: see Qwen35SparseMoeBlock.compileLock.
    private let compileLock = NSLock()
    private var compiledLinearLayer: (([MLXArray]) -> [MLXArray])?
    private var compiledAttentionPre: (([MLXArray]) -> [MLXArray])?
    private var compiledAttentionPost: (([MLXArray]) -> [MLXArray])?

    /// GDN decode layer as one traced function. A compiled function must be
    /// pure, so conv/recurrent state crosses the boundary explicitly.
    private func decodeLinearLayer(_ x: MLXArray, cache: MambaCache) -> MLXArray {
        let zero = linearAttn!.zeroStates(batch: x.dim(0), dtype: x.dtype)
        let convState = cache[0] ?? zero.conv
        let recState = cache[1] ?? zero.rec

        compileLock.lock()
        if compiledLinearLayer == nil {
            // [unowned self]: see Qwen35SparseMoeBlock.callAsFunction.
            compiledLinearLayer = compile(inputs: []) { [unowned self] args in
                let (out, newConvState, newRecState) = linearLayerBody(
                    x: args[0], convState: args[1], recState: args[2])
                return [out, newConvState, newRecState]
            }
        }
        let fn = compiledLinearLayer!
        compileLock.unlock()

        let out = fn([x, convState, recState])
        cache[0] = out[1]
        cache[1] = out[2]
        cache.advance(1)
        return out[0]
    }

    /// Full-attention decode layer: two traced functions around the KV write,
    /// which cannot live inside a trace because the cache grows every token.
    private func decodeAttentionLayer(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache
    ) -> MLXArray {
        compileLock.lock()
        if compiledAttentionPre == nil {
            compiledAttentionPre = compile(inputs: []) { [unowned self] args in
                let (queries, gate, keys, values) = attentionPreBody(x: args[0])
                return [queries, gate, keys, values]
            }
        }
        if compiledAttentionPost == nil {
            compiledAttentionPost = compile(inputs: []) { [unowned self] args in
                [attentionPostBody(x: args[0], attention: args[1], gate: args[2])]
            }
        }
        let pre = compiledAttentionPre!
        let post = compiledAttentionPost!
        compileLock.unlock()

        let projected = pre([x])
        let attention = attentionCacheStep(
            queries: projected[0], keys: projected[2], values: projected[3],
            cache: cache, mask: mask)
        return post([x, attention, projected[1]])[0]
    }

    /// The part of a full-attention decode step that cannot be traced: rope
    /// (its offset moves every token), the KV write, and the SDPA over the
    /// grown cache.
    func attentionCacheStep(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCache, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let attn = selfAttn!
        let offset = cache.ropeOffset
        return attentionWithCacheUpdate(
            queries: applyRotaryPosition(attn.rope, to: queries, offset: offset),
            keys: applyRotaryPosition(attn.rope, to: keys, offset: offset),
            values: values,
            cache: cache,
            scale: attn.scale,
            mask: mask
        )
    }

    /// Attention inside one compiled step. The KV buffers stay at a fixed
    /// capacity; `offset` is a traced scalar so the write moves every token
    /// without a new trace. Padding past `offset + S` is masked.
    func fusedAttentionBody(
        x: MLXArray, offset: MLXArray, keys keyBuffer: MLXArray, values valueBuffer: MLXArray
    ) -> (MLXArray, MLXArray, MLXArray) {
        let attn = selfAttn!
        let (queries, gate, rawKeys, rawValues) = attentionPreBody(x: x)
        let rotatedQueries = attn.rope(queries, offset: offset)
        let rotatedKeys = attn.rope(rawKeys, offset: offset)
        let start = offset.reshaped([1]).asType(.int32)
        let updatedKeys = sliceUpdateDynamic(
            keyBuffer, update: rotatedKeys, start: start, axes: [2])
        let updatedValues = sliceUpdateDynamic(
            valueBuffer, update: rawValues, start: start, axes: [2])

        let sequence = x.dim(1)
        let capacity = updatedKeys.dim(2)
        let keyPos = MLXArray(0 ..< capacity).asType(.int32).reshaped([1, 1, 1, capacity])
        let queryPos =
            (offset.asType(.int32) + MLXArray(0 ..< sequence).asType(.int32))
            .reshaped([1, 1, sequence, 1])
        let allow = keyPos .<= queryPos
        let mask = MLX.where(
            allow,
            MLXArray.zeros([1], dtype: queries.dtype),
            MLXArray(-1e4).asType(queries.dtype))
        let attention = MLXFast.scaledDotProductAttention(
            queries: rotatedQueries, keys: updatedKeys, values: updatedValues,
            scale: attn.scale, mask: mask)
        let out = attentionPostBody(x: x, attention: attention, gate: gate)
        return (out, updatedKeys, updatedValues)
    }

    /// Multi-token variant: the [S, O+S] causal mask array covers the cached
    /// keys plus the causal prefix among the S new queries.
    func attentionCacheStepMasked(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCache, mask: MLXArray
    ) -> MLXArray {
        let attn = selfAttn!
        let offset = cache.ropeOffset
        let rotatedQueries = applyRotaryPosition(attn.rope, to: queries, offset: offset)
        let rotatedKeys = applyRotaryPosition(attn.rope, to: keys, offset: offset)
        let (updatedKeys, updatedValues) = cache.update(
            keys: rotatedKeys, values: values)
        return MLXFast.scaledDotProductAttention(
            queries: rotatedQueries, keys: updatedKeys, values: updatedValues,
            scale: attn.scale, mask: mask)
    }

    // MARK: - Layer bodies

    func linearLayerBody(x: MLXArray, convState: MLXArray, recState: MLXArray) -> (
        MLXArray, MLXArray, MLXArray
    ) {
        let (r, newConvState, newRecState, _, _) = linearAttn!.forward(
            inputLayerNorm(x), convState: convState, recState: recState, mask: nil)
        let h = x + r
        return (h + mlpForward(postAttentionLayerNorm(h)), newConvState, newRecState)
    }

    /// Same as `linearLayerBody`, plus the GDN inputs rollback needs. Only the
    /// speculative compile returns those tensors; serial decode does not.
    func linearLayerBodyCapturing(x: MLXArray, convState: MLXArray, recState: MLXArray) -> (
        MLXArray, MLXArray, MLXArray, Qwen35GatedDeltaNet.GDNCaptureTensors
    ) {
        let (r, newConvState, newRecState, _, capture) = linearAttn!.forward(
            inputLayerNorm(x), convState: convState, recState: recState, mask: nil,
            emitCapture: true)
        let h = x + r
        let out = h + mlpForward(postAttentionLayerNorm(h))
        return (out, newConvState, newRecState, capture!)
    }

    func attentionPreBody(x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        selfAttn!.projectPreRope(inputLayerNorm(x))
    }

    /// `x` is the layer input — the residual branch around the attention block.
    func attentionPostBody(x: MLXArray, attention: MLXArray, gate: MLXArray) -> MLXArray {
        let r = selfAttn!.mergeHeadsAndProject(attention: attention, gate: gate)
        let h = x + r
        return h + mlpForward(postAttentionLayerNorm(h))
    }

    private func mlpForward(_ x: MLXArray) -> MLXArray {
        if let moe = mlp as? Qwen35SparseMoeBlock {
            return moe.forward(x)
        }
        return (mlp as! UnaryLayer)(x)
    }
}

// MARK: - Text Model

public class Qwen35TextModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    fileprivate let layers: [Qwen35DecoderLayer]
    let norm: RMSNorm

    let ssmIdx: Int
    let faIdx: Int

    init(_ args: Qwen35TextConfiguration) {
        precondition(args.vocabularySize > 0)

        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize,
            dimensions: args.hiddenSize
        )

        let layers = (0 ..< args.hiddenLayers).map { layerIdx in
            Qwen35DecoderLayer(args, layerIdx: layerIdx)
        }
        self.layers = layers

        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)

        self.ssmIdx = 0
        self.faIdx = args.fullAttentionInterval - 1

        let segments = CompiledDecodeSegment.schedule(
            linearLayers: layers.map(\.isLinear))
        self.decodeSegments = segments
        self.compiledSegments = CompiledDecodeSegmentCache(count: segments.count)
        self.verifyCompiledSegments = CompiledDecodeSegmentCache(count: segments.count)
        self.tapCompiledSegments = CompiledDecodeSegmentCache(count: segments.count)

        super.init()
    }

    /// Number of scheduled single-token compiled segments (traced lazily on first decode).
    var compiledDecodeSegmentCount: Int { decodeSegments.count }

    /// Segments whose trace was actually built (see Qwen3Next's comment).
    var compiledDecodeTraceCount: Int { compiledSegments.compiledCount }

    func releaseCompiledDecode() {
        compiledSegments.release()
        verifyCompiledSegments.release()
        tapCompiledSegments.release()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache?]? = nil) -> MLXArray {
        forward(inputs, cache: cache, applyFinalNorm: true)
    }

    /// Backbone hidden states with optional final normalization.
    ///
    /// MTP state emission needs access to both the residual and the final
    /// normalized representation. The paired Qwen MTP head consumes the same
    /// post-final-norm hidden representation used by the target LM head.
    func forward(
        _ inputs: MLXArray,
        cache: [KVCache?]? = nil,
        applyFinalNorm: Bool,
        checkpointAfter: Int? = nil,
        recordSpec: Bool = false
    ) -> MLXArray {
        // TokenIterator inserts a leading axis. A token that was already
        // `[batch, seq]` becomes rank 3, and `dim(1) == 1` then describes the
        // batch axis rather than the sequence. Fold that axis away.
        let inputs: MLXArray = {
            if inputs.ndim == 1 {
                return inputs.expandedDimensions(axis: 0)
            }
            if inputs.ndim == 3, inputs.dim(0) == 1 {
                return inputs.reshaped([inputs.dim(1), inputs.dim(2)])
            }
            return inputs
        }()

        if !qwen35ForceEagerDecode, qwen35FusedDecode, applyFinalNorm, inputs.dim(1) == 1,
            let caches = cache, let step = fusedDecodeStep(inputs, caches)
        {
            return step
        }
        if !qwen35ForceEagerDecode, applyFinalNorm, inputs.dim(1) == 1, let caches = cache,
            let step = decodeStep(inputs, caches)
        {
            return step
        }
        // Multi-token decode (MTP verify): compiled segment path at S>1.
        // No recordSpec capture inside compiled segments — the checkpoint
        // mechanism handles rejection rollback instead. Returns UN-normed
        // hidden (the MTP path norms separately; the normed callers do too
        // since segmentBody's last-segment norm is skipped here).
        if !qwen35ForceEagerDecode, !recordSpec, inputs.dim(1) > 1, inputs.dim(1) <= 8, let caches = cache,
            let step = verifyStep(inputs, caches)
        {
            return applyFinalNorm ? norm(step) : step
        }

        if recordSpec {
            for layer in layers {
                layer.linearAttn?.isRecordingSpec = true
                layer.linearAttn?.lastSpecCapture = nil
            }
        }
        defer {
            if recordSpec {
                for layer in layers { layer.linearAttn?.isRecordingSpec = false }
            }
        }

        var hiddenStates = embedTokens(inputs)

        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }

        let faMask = createAttentionMask(h: hiddenStates, cache: cacheArray?[faIdx])
        let ssmMask = createSSMMask(h: hiddenStates, cache: cacheArray?[ssmIdx] as? MambaCache)

        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask =
                layer.isLinear
                ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask, cache: cacheArray?[i],
                checkpointAfter: checkpointAfter)
        }

        return applyFinalNorm ? norm(hiddenStates) : hiddenStates
    }

    func forwardTapped(
        _ inputs: MLXArray,
        cache: [KVCache?]?,
        tapLayerIds: Set<Int>,
        recordSpec: Bool
    ) -> (normed: MLXArray, fused: MLXArray) {
        if recordSpec {
            for layer in layers {
                layer.linearAttn?.isRecordingSpec = true
                layer.linearAttn?.lastSpecCapture = nil
            }
        }
        defer {
            if recordSpec {
                for layer in layers { layer.linearAttn?.isRecordingSpec = false }
            }
        }

        var hiddenStates = embedTokens(inputs)
        var cacheArray = cache
        if cacheArray == nil {
            cacheArray = Array(repeating: nil as KVCache?, count: layers.count)
        }
        let faMask = createAttentionMask(h: hiddenStates, cache: cacheArray?[faIdx])
        let ssmMask = createSSMMask(h: hiddenStates, cache: cacheArray?[ssmIdx] as? MambaCache)
        var captured: [MLXArray] = []
        for (i, layer) in layers.enumerated() {
            let mask = layer.isLinear ? ssmMask : nil
            let attnMask =
                layer.isLinear
                ? MLXFast.ScaledDotProductAttentionMaskMode.none : faMask
            hiddenStates = layer(
                hiddenStates, attentionMask: attnMask, ssmMask: mask, cache: cacheArray?[i],
                checkpointAfter: nil)
            if tapLayerIds.contains(i) {
                captured.append(hiddenStates)
            }
        }
        let fused: MLXArray
        if captured.isEmpty {
            fused = hiddenStates
        } else if captured.count == 1 {
            fused = captured[0]
        } else {
            fused = concatenated(captured, axis: -1)
        }
        return (norm(hiddenStates), fused)
    }

    func rollbackDFlash(cache: [KVCache], nRejected: Int, specWidth: Int) {
        // Captures are round-scoped: drop them even on the nothing-rejected
        // fast path so the next round starts clean.
        guard nRejected > 0 else {
            for layer in layers { layer.linearAttn?.lastSpecCapture = nil }
            return
        }
        for (layer, c) in zip(layers, cache) {
            if layer.isLinear, let mamba = c as? MambaCache, let cap = layer.linearAttn?.lastSpecCapture
            {
                let capturedWidth = cap.q.dim(1)
                let keep = min(max(1, specWidth - nRejected), capturedWidth)
                let window = cap.convInput.dim(1) - capturedWidth
                guard window >= 0, keep + window <= cap.convInput.dim(1) else { continue }
                let prefixMask = cap.mask.map { $0[0..., ..<keep] }
                let (_, newState) = gatedDeltaUpdate(
                    q: cap.q[0..., ..<keep, 0..., 0...],
                    k: cap.k[0..., ..<keep, 0..., 0...],
                    v: cap.v[0..., ..<keep, 0..., 0...],
                    a: cap.a[0..., ..<keep, 0...],
                    b: cap.b[0..., ..<keep, 0...],
                    aLog: cap.aLog,
                    dtBias: cap.dtBias,
                    state: cap.recState,
                    mask: prefixMask)
                mamba[0] = contiguous(cap.convInput[0..., keep ..< (keep + window), 0...])
                mamba[1] = newState
                // The recurrent cache advanced by the full round during verify;
                // align it with the kept prefix.
                mamba.offset = cap.offsetBefore + keep
            } else if c.isTrimmable {
                _ = c.trim(nRejected)
            }
        }
        for layer in layers { layer.linearAttn?.lastSpecCapture = nil }
    }

    // MARK: - Whole-step decode schedule

    /// One traced piece of a decode step: the tail of the previous
    /// full-attention layer, a run of GDN layers, then the head of the next
    /// one (whose SDPA runs between this segment and the next).
    private let decodeSegments: [CompiledDecodeSegment]
    private let compiledSegments: CompiledDecodeSegmentCache
    /// Separate compiled cache for the multi-token verify shape (MLX compile
    /// is shape-specialized; mixing S=1 and S=4 in one cache would reuse the
    /// wrong function).
    private let verifyCompiledSegments: CompiledDecodeSegmentCache
    /// Shape-cached compile for DSpark/DFlash verify. Separate from the serial
    /// decode cache: each linear layer also returns its rollback inputs.
    private let tapCompiledSegments: CompiledDecodeSegmentCache
    /// Compiled S=1 chunks. Keyed by layer range and KV capacity so a buffer
    /// growth (every 256 tokens) retraces, and a token step does not.
    private let fusedLock = NSLock()
    private var fusedCompiledChunks: [String: ([MLXArray]) -> [MLXArray]] = [:]
    private var fusedNotesRemaining = 8

    /// Flat argument/result lists because `compile` takes `[MLXArray]`.
    /// In: `[x]` (token ids for segment 0), then `[attention, gate]` when
    /// opening with a full-attention tail, then `[convState, recState]` per
    /// GDN layer. Out: `[x]`, then `[newConvState, newRecState]` per GDN
    /// layer, then `[queries, gate, keys, values]` when closing with a head.
    private func segmentBody(at index: Int, _ args: [MLXArray]) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attention: args[1], gate: args[2])
        }

        var states: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let slot = segment.stateInputOffset + 2 * i
            let (out, newConvState, newRecState) = layers[layerIndex].linearLayerBody(
                x: hiddenStates, convState: args[slot], recState: args[slot + 1])
            hiddenStates = out
            states.append(newConvState)
            states.append(newRecState)
        }

        if let pre = segment.attentionPreLayer {
            let (queries, gate, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            // The next segment needs the attention layer's input for its residual.
            return [hiddenStates] + states + [queries, gate, keys, values]
        }

        if index == decodeSegments.count - 1 {
            hiddenStates = norm(hiddenStates)
        }
        return [hiddenStates] + states
    }

    /// Whole-model S=1 decode. KV writes use a dynamic start index into a
    /// fixed-capacity buffer, so attention stays inside the trace. Nil falls
    /// back to the segmented schedule (empty cache, quantized KV, a mask).
    private func fusedNote(_ text: String) {
        guard fusedNotesRemaining > 0 else { return }
        fusedNotesRemaining -= 1
        let line = "fused-decode \(text)\n"
        try? FileHandle.standardError.write(contentsOf: Data(line.utf8))
    }

    private func fusedDecodeStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        guard inputs.ndim == 2, inputs.dim(0) == 1, inputs.dim(1) == 1 else {
            fusedNote("shape \(inputs.shape)")
            return nil
        }
        guard cache.count == layers.count else {
            fusedNote("cache count \(cache.count)")
            return nil
        }
        if createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil {
            fusedNote("ssm mask")
            return nil
        }
        guard let faCache = cache[faIdx] else {
            fusedNote("no fa cache")
            return nil
        }
        if case .none = createAttentionMask(h: inputs, cache: faCache) {
        } else {
            fusedNote("attn mask")
            return nil
        }

        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        var attentionCaches = [KVCacheSimple?](repeating: nil, count: layers.count)
        var capacity = 0
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else {
                    fusedNote("mamba \(i) \(String(describing: cache[i].map { type(of: $0) }))")
                    return nil
                }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i] as? KVCacheSimple, usesPlainAttentionCacheRoute(kv),
                    kv.reserve(sequenceLength: 1),
                    let reservedKeys = kv.reservedKeys, let reservedValues = kv.reservedValues
                else {
                    fusedNote(
                        "kv \(i) \(String(describing: cache[i].map { type(of: $0) })) plain=\(cache[i].map { usesPlainAttentionCacheRoute($0) } ?? false)"
                    )
                    return nil
                }
                if capacity == 0 {
                    capacity = reservedKeys.dim(2)
                } else if reservedKeys.dim(2) != capacity || reservedValues.dim(2) != capacity {
                    fusedNote("cap \(capacity) vs \(reservedKeys.dim(2))")
                    return nil
                }
                attentionCaches[i] = kv
            }
        }
        guard capacity > 0, let anchor = attentionCaches.compactMap({ $0 }).first else { return nil }

        let offset = MLXArray([Int32(anchor.offset)])
        let chunk = qwen35FusedChunkLayers
        var hidden = inputs
        let started = DispatchTime.now().uptimeNanoseconds
        var chunkMs: [Double] = []
        var layerStart = 0
        while layerStart < layers.count {
            let layerEnd = min(layerStart + chunk, layers.count)
            var args: [MLXArray] = [hidden, offset]
            for i in layerStart ..< layerEnd {
                if layers[i].isLinear {
                    args.append(mambaCaches[i]![0]!)
                    args.append(mambaCaches[i]![1]!)
                } else {
                    args.append(attentionCaches[i]!.reservedKeys!)
                    args.append(attentionCaches[i]!.reservedValues!)
                }
            }
            let function = fusedChunkFunction(
                start: layerStart, end: layerEnd, capacity: capacity)
            let chunkStarted = DispatchTime.now().uptimeNanoseconds
            let outputs = function(args)
            eval(outputs)
            chunkMs.append(Double(DispatchTime.now().uptimeNanoseconds &- chunkStarted) / 1e6)

            hidden = outputs[0]
            var cursor = 1
            for i in layerStart ..< layerEnd {
                if layers[i].isLinear {
                    mambaCaches[i]![0] = outputs[cursor]
                    mambaCaches[i]![1] = outputs[cursor + 1]
                } else {
                    attentionCaches[i]!.adoptReservedStorage(
                        keys: outputs[cursor], values: outputs[cursor + 1])
                }
                cursor += 2
            }
            layerStart = layerEnd
        }

        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                mambaCaches[i]!.advance(1)
            } else {
                attentionCaches[i]!.offset += 1
            }
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds &- started) / 1e6
        let parts = chunkMs.map { String(format: "%.1f", $0) }.joined(separator: "+")
        fusedNote(String(format: "ran cap=%d chunk=%d %@ total %.1fms", capacity, chunk, parts, ms))
        return hidden
    }

    private func fusedChunkFunction(
        start: Int, end: Int, capacity: Int
    ) -> ([MLXArray]) -> [MLXArray] {
        let key = "\(start)-\(end)-cap\(capacity)"
        return fusedLock.withLock {
            if let compiled = fusedCompiledChunks[key] {
                return compiled
            }
            let embed = start == 0
            let applyNorm = end == layers.count
            let compiled = compile(inputs: []) { [unowned self] segmentArgs in
                self.fusedDecodeBody(
                    segmentArgs, layerStart: start, layerEnd: end, embed: embed, applyNorm: applyNorm)
            }
            fusedCompiledChunks[key] = compiled
            return compiled
        }
    }

    /// Output is the hidden state (normed on the last chunk), then each
    /// layer's `[conv, rec]` or `[keys, values]` for this chunk only.
    private func fusedDecodeBody(
        _ args: [MLXArray], layerStart: Int, layerEnd: Int, embed: Bool, applyNorm: Bool
    ) -> [MLXArray] {
        let offset = args[1]
        var hidden = embed ? embedTokens(args[0]) : args[0]
        var cursor = 2
        var states: [MLXArray] = []
        for index in layerStart ..< layerEnd {
            let layer = layers[index]
            if layer.isLinear {
                let (out, conv, rec) = layer.linearLayerBody(
                    x: hidden, convState: args[cursor], recState: args[cursor + 1])
                hidden = out
                states.append(conv)
                states.append(rec)
            } else {
                let (out, keys, values) = layer.fusedAttentionBody(
                    x: hidden, offset: offset, keys: args[cursor], values: args[cursor + 1])
                hidden = out
                states.append(keys)
                states.append(values)
            }
            cursor += 2
        }
        if applyNorm {
            hidden = norm(hidden)
        }
        return [hidden] + states
    }

    /// One decode step through the compiled segments, or nil when this is not
    /// the plain single-token case the schedule assumes — the caller then
    /// takes the general path. Segments split at each KV write: the cache
    /// update's in-place slice_update cannot live inside a trace, and
    /// everything else on a decode step is static-shaped, so the segments
    /// compile concretely.
    private func decodeStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        guard cache.count == layers.count else { return nil }
        // The schedule is only valid when the masks the general path would
        // build both come out empty.
        if createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil {
            return nil
        }
        guard let faCache = cache[faIdx] else { return nil }
        if case .none = createAttentionMask(h: inputs, cache: faCache) {
        } else {
            return nil
        }

        // Cache kinds can change mid-generation (`maybeQuantizeKVCache` swaps
        // array entries), so eligibility is re-checked every step.
        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                // No GDN state yet (a single-token prompt): the general path
                // builds the zero states.
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else { return nil }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i], usesPlainAttentionCacheRoute(kv) else { return nil }
            }
        }

        var carry = inputs
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                args.append(mambaCache[0]!)
                args.append(mambaCache[1]!)
            }

            let outputs = compiledSegments.call(
                at: segmentIndex, arguments: args
            ) { [unowned self] segmentArgs in
                segmentBody(at: segmentIndex, segmentArgs)
            }
            // Realize a group of segments together. Evaluating all 17
            // separately spends the step on syncs; leaving every segment in
            // one lazy graph was ~40 ms, then about twice that once live.
            let endOfGroup =
                (segmentIndex + 1) % qwen35SegmentEvalStride == 0
                || segmentIndex == decodeSegments.count - 1
            if endOfGroup {
                eval(outputs)
            }

            carry = outputs[0]
            for (i, layerIndex) in segment.linearLayers.enumerated() {
                let mambaCache = mambaCaches[layerIndex]!
                mambaCache[0] = outputs[1 + 2 * i]
                mambaCache[1] = outputs[2 + 2 * i]
                mambaCache.advance(1)
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let head = segment.attentionOutputOffset
                let attention = layers[pre].attentionCacheStep(
                    queries: outputs[head], keys: outputs[head + 2],
                    values: outputs[head + 3], cache: cache[pre]!, mask: .none)
                if endOfGroup {
                    eval(attention)
                }
                pendingAttention = [attention, outputs[head + 1]]
            }
        }

        return carry
    }

    /// Compiled multi-token forward for MTP verify (S = block width, 2-8).
    /// Mirrors decodeStep but: causal mask for the attention queries (they
    /// attend to all cached keys plus their causal prefix among themselves),
    /// mamba advances by S, and a shape-separate compile cache. No recordSpec
    /// capture — the checkpoint mechanism handles rejection rollback.
    private func verifyStep(_ inputs: MLXArray, _ cache: [KVCache?]) -> MLXArray? {
        let S = inputs.dim(1)
        guard cache.count == layers.count else { return nil }
        if createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil { return nil }

        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else { return nil }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i], usesPlainAttentionCacheRoute(kv) else {
                    return nil
                }
            }
        }

        var carry = inputs
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                args.append(mambaCache[0]!)
                args.append(mambaCache[1]!)
            }

            let outputs = verifyCompiledSegments.call(
                at: segmentIndex, arguments: args
            ) { [unowned self] segmentArgs in
                self.verifySegmentBody(at: segmentIndex, segmentArgs)
            }

            carry = outputs[0]
            for (i, layerIndex) in segment.linearLayers.enumerated() {
                let mambaCache = mambaCaches[layerIndex]!
                mambaCache[0] = outputs[1 + 2 * i]
                mambaCache[1] = outputs[2 + 2 * i]
                mambaCache.advance(S)
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let head = segment.attentionOutputOffset
                // Multi-token queries attend to all cached keys plus the
                // causal prefix among the S new keys: an explicit [S, O+S]
                // mask built from the cache offset.
                let attnCache = cache[pre]!
                let offset = attnCache.offset
                let maskArray = createCausalMask(
                    n: S, offset: offset)
                let attention = layers[pre].attentionCacheStepMasked(
                    queries: outputs[head], keys: outputs[head + 2],
                    values: outputs[head + 3], cache: attnCache, mask: maskArray)
                pendingAttention = [attention, outputs[head + 1]]
            }
        }

        return carry
    }

    /// Segment body for the verify path: identical to segmentBody but the
    /// final segment does NOT apply the output norm — the MTP caller norms
    /// separately, and the general forward's applyFinalNorm handles it too.
    private func verifySegmentBody(at index: Int, _ args: [MLXArray]) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attention: args[1], gate: args[2])
        }

        var states: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let slot = segment.stateInputOffset + 2 * i
            let (out, newConvState, newRecState) = layers[layerIndex].linearLayerBody(
                x: hiddenStates, convState: args[slot], recState: args[slot + 1])
            hiddenStates = out
            states.append(newConvState)
            states.append(newRecState)
        }

        if let pre = segment.attentionPreLayer {
            let (queries, gate, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            return [hiddenStates] + states + [queries, gate, keys, values]
        }

        // No final norm — verify callers handle it.
        return [hiddenStates] + states
    }

    /// Compiled forward that also returns hidden states at `tapLayerIds` and
    /// installs `lastSpecCapture` so `rollbackDFlash` can drop rejected tokens.
    /// Nil when the cache is not the plain single-step kind; the caller uses
    /// the uncompiled walk. Sequence length is capped by the caller.
    func compiledTappedForward(
        _ inputs: MLXArray,
        cache: [KVCache?],
        tapLayerIds: Set<Int>
    ) -> (normed: MLXArray, fused: MLXArray)? {
        let S = inputs.dim(1)
        guard S >= 1, S <= 16, cache.count == layers.count else { return nil }
        if createSSMMask(h: inputs, cache: cache[ssmIdx] as? MambaCache) != nil { return nil }
        guard let faCache = cache[faIdx] else { return nil }
        if S == 1 {
            if case .none = createAttentionMask(h: inputs, cache: faCache) {
            } else {
                return nil
            }
        }

        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (i, layer) in layers.enumerated() {
            if layer.isLinear {
                guard let mambaCache = cache[i] as? MambaCache, mambaCache[0] != nil,
                    mambaCache[1] != nil
                else { return nil }
                mambaCaches[i] = mambaCache
            } else {
                guard let kv = cache[i], usesPlainAttentionCacheRoute(kv) else { return nil }
            }
        }

        var carry = inputs
        var pendingAttention: [MLXArray] = []
        var collected: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var args: [MLXArray] = [carry] + pendingAttention
            var offsetBefore: [Int: Int] = [:]
            var recBefore: [Int: MLXArray] = [:]
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                offsetBefore[layerIndex] = mambaCache.offset
                recBefore[layerIndex] = mambaCache[1]!
                args.append(mambaCache[0]!)
                args.append(mambaCache[1]!)
            }

            let outputs = tapCompiledSegments.call(
                at: segmentIndex, arguments: args
            ) { [unowned self] segmentArgs in
                self.tapSegmentBody(at: segmentIndex, segmentArgs, taps: tapLayerIds)
            }
            eval(outputs)

            carry = outputs[0]
            var cursor = 1
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                let gdn = layers[layerIndex].linearAttn!
                mambaCache[0] = outputs[cursor]
                mambaCache[1] = outputs[cursor + 1]
                gdn.lastSpecCapture = Qwen35GatedDeltaNet.SpecCapture(
                    q: outputs[cursor + 2], k: outputs[cursor + 3], v: outputs[cursor + 4],
                    a: outputs[cursor + 5], b: outputs[cursor + 6],
                    recState: recBefore[layerIndex], mask: nil,
                    convInput: outputs[cursor + 7],
                    aLog: gdn.aLog, dtBias: gdn.dtBias,
                    offsetBefore: offsetBefore[layerIndex] ?? 0)
                mambaCache.advance(S)
                cursor += 8
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let queries = outputs[cursor]
                let gate = outputs[cursor + 1]
                let keys = outputs[cursor + 2]
                let values = outputs[cursor + 3]
                cursor += 4
                let attention: MLXArray
                if S == 1 {
                    attention = layers[pre].attentionCacheStep(
                        queries: queries, keys: keys, values: values,
                        cache: cache[pre]!, mask: .none)
                } else {
                    let attnCache = cache[pre]!
                    let maskArray = createCausalMask(n: S, offset: attnCache.offset)
                    attention = layers[pre].attentionCacheStepMasked(
                        queries: queries, keys: keys, values: values,
                        cache: attnCache, mask: maskArray)
                }
                eval(attention)
                pendingAttention = [attention, gate]
            }
            if cursor < outputs.count {
                collected.append(contentsOf: outputs[cursor...])
            }
        }

        let fused: MLXArray
        if collected.isEmpty {
            fused = carry
        } else if collected.count == 1 {
            fused = collected[0]
        } else {
            fused = concatenated(collected, axis: -1)
        }
        return (norm(carry), fused)
    }

    /// Compiled segment plus rollback tensors and any tapped hidden states.
    /// Output: `[hidden]`, then per linear layer `[conv, rec, q, k, v, a, b, conv]`,
    /// then `[queries, gate, keys, values]` when the segment ends at attention,
    /// then tapped hiddens in layer order.
    private func tapSegmentBody(at index: Int, _ args: [MLXArray], taps: Set<Int>) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = index == 0 ? embedTokens(args[0]) : args[0]
        var tapOut: [MLXArray] = []

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attention: args[1], gate: args[2])
            if taps.contains(post) { tapOut.append(hiddenStates) }
        }

        var packed: [MLXArray] = []
        for (i, layerIndex) in segment.linearLayers.enumerated() {
            let slot = segment.stateInputOffset + 2 * i
            let (out, newConv, newRec, cap) = layers[layerIndex].linearLayerBodyCapturing(
                x: hiddenStates, convState: args[slot], recState: args[slot + 1])
            hiddenStates = out
            packed.append(contentsOf: [
                newConv, newRec, cap.q, cap.k, cap.v, cap.a, cap.b, cap.convInput,
            ])
            if taps.contains(layerIndex) { tapOut.append(hiddenStates) }
        }

        var head: [MLXArray] = []
        if let pre = segment.attentionPreLayer {
            let (queries, gate, keys, values) = layers[pre].attentionPreBody(x: hiddenStates)
            head = [queries, gate, keys, values]
        }
        return [hiddenStates] + packed + head + tapOut
    }
}

public class Qwen35TextModel: Module, LLMModel, KVCacheDimensionProvider, CompiledDecodeReporting {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    public let model: Qwen35TextModelInner
    let configuration: Qwen35TextConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: Qwen35TextConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in args.kvHeads }
        self.model = Qwen35TextModelInner(args)

        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public var compiledDecodeSegmentCount: Int { model.compiledDecodeSegmentCount }

    public var compiledDecodeTraceCount: Int { model.compiledDecodeTraceCount }

    public func releaseCompiledDecode() { model.releaseCompiledDecode() }

    fileprivate static func mtpTokenBatch(_ tokens: MLXArray) -> MLXArray {
        tokens.ndim == 1 ? tokens.reshaped(1, -1) : tokens
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var out = model(inputs, cache: cache)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        let emitDrafterState = state?[mtpEmitFlagKey] ?? false
        let hiddenStates: MLXArray
        if emitDrafterState {
            let recordSpec = state?[mtpRecordSpecCaptureKey] ?? false
            let hidden = model.forward(
                input.tokens, cache: cache, applyFinalNorm: false,
                checkpointAfter: recordSpec ? nil : state?[mtpCacheCheckpointIndexKey],
                recordSpec: recordSpec)
            hiddenStates = model.norm(hidden)
        } else {
            hiddenStates = model(input.tokens, cache: cache)
        }

        let logits: MLXArray
        if let lmHead {
            logits = lmHead(hiddenStates)
        } else {
            logits = model.embedTokens.asLinear(hiddenStates)
        }

        guard emitDrafterState else {
            return LMOutput(logits: logits)
        }

        var outState = state ?? LMOutput.State()
        outState[mtpLastHiddenStatesKey] = hiddenStates
        outState[mtpSharedKVStatesKey] = qwen35SharedKVState(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVOffsetsKey] = qwen35SharedKVOffsets(
            cache: cache, fullAttentionIndex: model.faIdx)
        outState[mtpSharedKVSourceIndicesKey] = ["full_attention": model.faIdx]
        return LMOutput(logits: logits, state: outState)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try model.layers.map { layer in
            if layer.isLinear {
                return MambaCache()
            }
            // Full-attention layers honor maxKVSize; GDN / linear layers keep
            // a fixed recurrent state that cannot be token-windowed.
            return try makeAttentionKVCache(parameters: parameters)
        }
    }

    public func prepare() throws {
        for layer in model.layers {
            if let linearAttn = layer.linearAttn {
                _ = try linearAttn.prepareFusedInputProjection()
            }
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let hasMTPWeights = weights.keys.contains { $0.contains("mtp.") }
        let hasUnsanitizedConv1d = weights.contains { key, value in
            key.contains("conv1d.weight") && value.dim(-1) != 1
        }
        let shouldShiftNormWeights = hasMTPWeights || hasUnsanitizedConv1d

        var weights = weights.filter { !$0.key.contains("mtp.") }

        weights = filterLMHeadWeights(
            from: weights, tiedWordEmbeddings: configuration.tieWordEmbeddings)

        let normKeys = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        for k in Array(weights.keys) {
            guard let v = weights[k] else { continue }
            if k.contains("conv1d.weight") && v.dim(-1) != 1 {
                weights[k] = v.movedAxis(source: 2, destination: 1)
                continue
            }
            if shouldShiftNormWeights
                && normKeys.contains(where: { k.hasSuffix($0) })
                && v.ndim == 1
            {
                weights[k] = v + MLXArray(1, dtype: v.dtype)
            }
        }

        return weights
    }
}

private func qwen35SharedKVState(
    cache: [KVCache]?,
    fullAttentionIndex: Int
) -> [String: (MLXArray, MLXArray)] {
    guard let cache, fullAttentionIndex < cache.count else {
        return [:]
    }
    let state = cache[fullAttentionIndex].state
    guard state.count == 2 else {
        return [:]
    }
    return ["full_attention": (state[0], state[1])]
}

private func qwen35SharedKVOffsets(
    cache: [KVCache]?,
    fullAttentionIndex: Int
) -> [String: Int]? {
    guard let cache, fullAttentionIndex < cache.count else {
        return nil
    }
    return ["full_attention": cache[fullAttentionIndex].offset]
}

extension Qwen35TextModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}

extension Qwen35TextModel: SpeculativeCacheRewindModel {
    // Depth-4 native rewind: GDN layers capture the round's inputs and
    // rollbackDFlash recomputes state at any acceptance point.
    public var maximumNativeTargetCacheRewind: Int { 4 }
}

extension Qwen35TextModel: DFlashTarget {
    public var dflashEmbedding: Embedding { model.embedTokens }

    public func dflashEmbed(_ tokens: MLXArray) -> MLXArray {
        model.embedTokens(Self.mtpTokenBatch(tokens))
    }

    public func dflashLmHead(_ hidden: MLXArray) -> MLXArray {
        mtpLmHead(hidden)
    }

    public func dflashVerify(
        _ tokens: MLXArray, cache: [KVCache]?, tapLayerIds: [Int]
    ) -> (logits: MLXArray, fused: MLXArray) {
        let ids = Self.mtpTokenBatch(tokens)
        // Short verify is where DSpark spends its time. Compiled segments, same
        // body as serial decode, plus the drafter's tap hiddens.
        if ids.dim(1) <= 16, let cache,
            let tapped = model.compiledTappedForward(
                ids, cache: cache, tapLayerIds: Set(tapLayerIds))
        {
            return (mtpLmHead(tapped.normed), tapped.fused)
        }
        let record = DFlashLimits.shouldRecordSpec(sequenceLength: ids.dim(1))
        let (normed, fused) = model.forwardTapped(
            ids, cache: cache, tapLayerIds: Set(tapLayerIds), recordSpec: record)
        return (mtpLmHead(normed), fused)
    }

    public func dflashRollback(cache: [KVCache], nRejected: Int, specWidth: Int) {
        model.rollbackDFlash(cache: cache, nRejected: nRejected, specWidth: specWidth)
    }
}

extension Qwen35TextModel: MtpTarget {
    public func mtpEmbed(_ tokens: MLXArray) -> MLXArray {
        model.embedTokens(Self.mtpTokenBatch(tokens))
    }

    public func mtpLmHead(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func mtpHiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (
        hidden: MLXArray, logits: MLXArray
    ) {
        let hidden = model(Self.mtpTokenBatch(tokens), cache: cache)
        return (hidden, mtpLmHead(hidden))
    }
}

// MARK: - Top-level Model

public class Qwen35Model: Module, LLMModel, KVCacheDimensionProvider, CompiledDecodeReporting {
    public let vocabularySize: Int
    public let kvHeads: [Int]

    @ModuleInfo(key: "language_model") var languageModel: Qwen35TextModel

    public init(_ args: Qwen35Configuration) {
        let textModel = Qwen35TextModel(args.textConfig)
        self.vocabularySize = textModel.vocabularySize
        self.kvHeads = textModel.kvHeads
        _languageModel.wrappedValue = textModel
    }

    public var compiledDecodeSegmentCount: Int { languageModel.compiledDecodeSegmentCount }

    public func releaseCompiledDecode() { languageModel.releaseCompiledDecode() }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
    ) -> LMOutput {
        languageModel(input, cache: cache, state: state)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func prepare() throws {
        try languageModel.prepare()
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized = [String: MLXArray]()
        for (key, value) in weights {
            if key.hasPrefix("vision_tower") || key.hasPrefix("model.visual") {
                continue
            }

            var key = key
            if key.hasPrefix("model.language_model") {
                key = key.replacingOccurrences(
                    of: "model.language_model", with: "language_model.model")
            } else if !key.hasPrefix("language_model.") {
                key = "language_model." + key
            }
            sanitized[key] = value
        }

        return languageModel.sanitize(weights: sanitized)
    }
}

extension Qwen35Model: LoRAModel {
    public var loraLayers: [Module] {
        languageModel.model.layers
    }
}

extension Qwen35Model: SpeculativeCacheRewindModel {
    public var maximumNativeTargetCacheRewind: Int { 4 }
}

extension Qwen35Model: MtpTarget {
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
}

extension Qwen35Model: DFlashTarget {
    public var dflashEmbedding: Embedding { languageModel.dflashEmbedding }

    public func dflashEmbed(_ tokens: MLXArray) -> MLXArray {
        languageModel.dflashEmbed(tokens)
    }

    public func dflashLmHead(_ hidden: MLXArray) -> MLXArray {
        languageModel.dflashLmHead(hidden)
    }

    public func dflashVerify(
        _ tokens: MLXArray, cache: [KVCache]?, tapLayerIds: [Int]
    ) -> (logits: MLXArray, fused: MLXArray) {
        languageModel.dflashVerify(tokens, cache: cache, tapLayerIds: tapLayerIds)
    }

    public func dflashRollback(cache: [KVCache], nRejected: Int, specWidth: Int) {
        languageModel.dflashRollback(cache: cache, nRejected: nRejected, specWidth: specWidth)
    }
}

// MARK: - Chat conventions

// `Qwen35MoEModel` subclasses `Qwen35Model` and inherits both declarations.
extension Qwen35Model {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

extension Qwen35TextModel {
    public var toolCallFormat: ToolCallFormat? { .qwen35 }
    public var reasoningConfig: ReasoningConfig? { QwenReasoningProtocol.tagged }
}

// NOVAMLX_DFLASH_HOOK
extension Qwen35TextModel {
    public var novamlxDFlashEmbedding: Embedding { dflashEmbedding }

    public func novamlxDFlashLmHead(_ hidden: MLXArray) -> MLXArray {
        dflashLmHead(hidden)
    }

    public func novamlxDFlashVerify(
        _ tokens: MLXArray, cache: [KVCache]?, tapLayerIds: [Int]
    ) -> (logits: MLXArray, fused: MLXArray) {
        dflashVerify(tokens, cache: cache, tapLayerIds: tapLayerIds)
    }
}

extension Qwen35Model {
    public var novamlxDFlashEmbedding: Embedding { dflashEmbedding }

    public func novamlxDFlashLmHead(_ hidden: MLXArray) -> MLXArray {
        dflashLmHead(hidden)
    }

    public func novamlxDFlashVerify(
        _ tokens: MLXArray, cache: [KVCache]?, tapLayerIds: [Int]
    ) -> (logits: MLXArray, fused: MLXArray) {
        dflashVerify(tokens, cache: cache, tapLayerIds: tapLayerIds)
    }
}
