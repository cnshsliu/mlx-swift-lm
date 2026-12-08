//
//  Qwen4Exp.swift
//  mlx-swift-lm
//
//  VLM wrapper for Qwen3.8-Flash-Next (qwen4_exp) and Qwen4-35B-A3B (qwen4_moe).
//  Language path lives in MLXLLM.Qwen4ExpModel; vision reuses the Qwen3-VL ViT,
//  which matches the mlx-lm qwen4_exp tower (PR #2141). Image prompts take
//  interleaved MRoPE (t, h, w) positions; the text after them continues at a
//  position delta kept on each QSAKVCache.
//

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

private enum Qwen4ExpVLError: Error {
    case featureTokenMismatch(expected: Int, actual: Int)
}

public struct Qwen4ExpVLMConfiguration: Codable, Sendable {
    public var modelType: String = "qwen4_exp"
    public var textConfig: Qwen4ExpTextConfiguration
    public var visionConfig: Qwen3VLConfiguration.VisionConfiguration
    public var imageTokenId: Int = 248_056
    public var videoTokenId: Int = 248_057
    public var visionStartTokenId: Int = 248_053
    public var visionEndTokenId: Int = 248_054
    public var vocabSize: Int = 248_320

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case imageTokenId = "image_token_id"
        case videoTokenId = "video_token_id"
        case visionStartTokenId = "vision_start_token_id"
        case visionEndTokenId = "vision_end_token_id"
        case vocabSize = "vocab_size"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen4_exp"
        textConfig = try c.decode(Qwen4ExpTextConfiguration.self, forKey: .textConfig)
        visionConfig = try c.decode(Qwen3VLConfiguration.VisionConfiguration.self, forKey: .visionConfig)
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 248_056
        videoTokenId = try c.decodeIfPresent(Int.self, forKey: .videoTokenId) ?? 248_057
        visionStartTokenId = try c.decodeIfPresent(Int.self, forKey: .visionStartTokenId) ?? 248_053
        visionEndTokenId = try c.decodeIfPresent(Int.self, forKey: .visionEndTokenId) ?? 248_054
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? textConfig.vocabularySize
    }
}

public class Qwen4Exp: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_tower") var visionModel: Qwen3VLVision.VisionModel
    @ModuleInfo(key: "language_model") var languageModel: Qwen4ExpTextModel

    public let config: Qwen4ExpVLMConfiguration
    public var vocabularySize: Int { config.vocabSize }
    public var kvHeads: [Int] { languageModel.kvHeads }

    public init(_ config: Qwen4ExpVLMConfiguration) {
        self.config = config
        _visionModel.wrappedValue = Qwen3VLVision.VisionModel(config.visionConfig)
        _languageModel.wrappedValue = Qwen4ExpTextModel(config.textConfig)
        super.init()
    }

    public var loraLayers: [Module] { languageModel.model.layers }

    public func prepare() throws { try languageModel.prepare() }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try languageModel.newCache(parameters: parameters)
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        var inputIds = input.text.tokens
        if inputIds.ndim == 1 {
            inputIds = inputIds.expandedDimensions(axis: 0)
        }

        var pixelValues: MLXArray?
        var frames: [THW] = []
        let visionDType = visionModel.patchEmbed.proj.weight.dtype
        var pixelParts: [MLXArray] = []
        if let image = input.image {
            pixelParts.append(image.pixels.asType(visionDType))
            if let imageFrames = image.frames { frames.append(contentsOf: imageFrames) }
        }
        if let video = input.video {
            pixelParts.append(video.pixels.asType(visionDType))
            if let videoFrames = video.frames { frames.append(contentsOf: videoFrames) }
        }
        if !pixelParts.isEmpty {
            pixelValues = concatenated(pixelParts)
        }

        var inputEmbeddings: MLXArray?
        var positionIds: MLXArray?
        let firstQSA = cache.first { $0 is QSAKVCache } as? QSAKVCache
        // An earlier image in the cache shifts this prompt's positions too.
        var positionDelta = firstQSA?.positionDelta ?? 0
        if let pixelValues, !frames.isEmpty {
            let textEmbeds = languageModel.model.embedTokens(inputIds)
            let (visionHidden, _) = visionModel(pixelValues, gridTHW: frames)
            inputEmbeddings = try spliceImageRows(
                visionHidden.asType(textEmbeds.dtype), into: textEmbeds, inputIds: inputIds)
            let merge = config.visionConfig.spatialMergeSize
            let grids = frames.map { ($0.t * $0.h / merge, $0.w / merge) }
            let (positions, delta) = try Self.imagePositions(
                ids: inputIds[0].asArray(Int.self), grids: grids,
                imageTokenId: config.imageTokenId, videoTokenId: config.videoTokenId,
                offset: (firstQSA?.offset ?? 0) + positionDelta)
            positionIds = positions
            positionDelta += delta
        }
        // Text after the image continues past the image's largest position.
        for case let qsa as QSAKVCache in cache {
            qsa.positionDelta = qsa.offset == 0 && positionIds == nil ? 0 : positionDelta
        }

        let typed: [KVCache?] = cache.map { Optional($0) }
        var hidden = languageModel.model(
            inputIds, inputsEmbeds: inputEmbeddings, cache: typed, positionIds: positionIds)
        if let lmHead = languageModel.lmHead {
            hidden = lmHead(hidden)
        } else {
            hidden = languageModel.model.embedTokens.asLinear(hidden)
        }
        let total = inputIds.dim(-1)
        prefill.progress?(total, total)
        return .logits(LMOutput(logits: hidden))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var text = [String: MLXArray]()
        var vision = [String: MLXArray]()
        for (key, value) in weights {
            if let rest = Self.visionKey(key) {
                vision["vision_tower." + rest] = patchEmbedConv(
                    rest, value, isMlxVlm: key.hasPrefix("vision_tower."))
            } else {
                text[key] = value
            }
        }
        var out = Qwen4ExpModel.languageModelWeights(text, text: languageModel)
        out.merge(vision) { _, new in new }
        return out
    }

    /// The tower-relative key of a vision weight: `model.vision_tower.` (mlx-lm),
    /// `model.visual.` (HF) or `vision_tower.` (mlx-vlm); nil for text weights.
    static func visionKey(_ key: String) -> String? {
        for prefix in ["model.vision_tower.", "model.visual.", "vision_tower.", "visual."]
        where key.hasPrefix(prefix) {
            return String(key.dropFirst(prefix.count))
        }
        return nil
    }

    /// The patch embedding as the Qwen3-VL Conv3d `[O, T, P, P, C]`. mlx-lm stores it as
    /// a Linear `[O, C*T*P*P]` (C, T, P, P order, as `QwenVL.patchify`) and HF as a
    /// Conv3d `[O, C, T, P, P]`; mlx-vlm is already channels-last. A Conv3d whose
    /// kernel spans the whole patch is the same dot product as the Linear.
    private func patchEmbedConv(_ key: String, _ value: MLXArray, isMlxVlm: Bool) -> MLXArray {
        guard key == "patch_embed.proj.weight" else { return value }
        let v = config.visionConfig
        if value.ndim == 2 {
            return value.reshaped(
                v.hiddenSize, v.inChannels, v.temporalPatchSize, v.patchSize, v.patchSize
            ).movedAxis(source: 1, destination: 4)
        }
        if value.ndim == 5, !isMlxVlm {
            return value.movedAxis(source: 1, destination: 4)
        }
        return value
    }

    /// The embeddings with the vision rows, in order, at the image/video token positions.
    private func spliceImageRows(
        _ rows: MLXArray, into embeds: MLXArray, inputIds: MLXArray
    ) throws -> MLXArray {
        let mask = (inputIds .== MLXArray(config.imageTokenId))
            .|| (inputIds .== MLXArray(config.videoTokenId))
        let count = mask.asType(.int32).sum().item(Int.self)
        guard count == rows.dim(0) else {
            throw Qwen4ExpVLError.featureTokenMismatch(expected: count, actual: rows.dim(0))
        }
        let index = clip(mask.asType(.int32).cumsum(axis: -1) - 1, min: 0, max: max(count - 1, 0))
        return MLX.where(mask[.ellipsis, .newAxis], rows[index], embeds)
    }

    /// MRoPE positions `[3, 1, L]` (t, h, w) of a prompt whose image runs are `grids`
    /// (merged rows, cols), as mlx-lm `_image_deltas`, plus the position delta of the
    /// text after the last token. `offset` is the position of the prompt's first token.
    public static func imagePositions(
        ids: [Int], grids: [(Int, Int)], imageTokenId: Int, videoTokenId: Int, offset: Int
    ) throws -> (MLXArray, Int) {
        let isImage = ids.map { $0 == imageTokenId || $0 == videoTokenId }
        let starts = isImage.indices.filter { isImage[$0] && ($0 == 0 || !isImage[$0 - 1]) }
        guard starts.count == grids.count else {
            throw Qwen4ExpVLError.featureTokenMismatch(expected: grids.count, actual: starts.count)
        }
        var t = [Int32](repeating: 0, count: ids.count)
        var h = t
        var w = t
        var shift = 0
        var end = 0
        for (start, (gh, gw)) in zip(starts, grids) {
            for i in end ..< start { (t[i], h[i], w[i]) = (Int32(i + shift), Int32(i + shift), Int32(i + shift)) }
            let pos = start + shift
            for k in 0 ..< gh * gw where start + k < ids.count {
                t[start + k] = Int32(pos)
                h[start + k] = Int32(pos + k / gw)
                w[start + k] = Int32(pos + k % gw)
            }
            end = start + gh * gw
            shift = pos + max(gh, gw) - end
        }
        for i in end ..< ids.count { (t[i], h[i], w[i]) = (Int32(i + shift), Int32(i + shift), Int32(i + shift)) }
        // Decode continues one past the largest position of the last token.
        let last = ids.count - 1
        let delta = last >= 0 ? Int(max(t[last], h[last], w[last])) - last : shift
        let positions = MLXArray(t + h + w).reshaped(3, 1, ids.count) + MLXArray(Int32(offset))
        return (positions, delta)
    }
}

extension Qwen4Exp {
    /// Text backbone for DFlash2 taps (NovaMLX `DFlashHooks`).
    public var dflashText: Qwen4ExpTextModel { languageModel }
}

extension Qwen4Exp: MtpTarget, MtpDrafter {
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
