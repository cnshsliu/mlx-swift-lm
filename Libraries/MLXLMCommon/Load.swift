// Copyright © 2024 Apple Inc.

import Foundation
import MLX
import MLXNN

// MARK: - Concurrent weight loading

// MLX's safetensors loader is lazy: `loadArraysAndMetadata` reads only the header, and a
// tensor's bytes are read when its array is evaluated. A single `eval` of everything
// serializes that I/O and the copies into unified memory no matter how fast the disk is.
// Splitting each file into contiguous byte-balanced ranges and evaluating the ranges from
// concurrent `eval` calls overlaps read, copy, and allocation. Measured on an M4 Pro
// (14 cores, 5 GB shards, NVMe at ~6.1 GB/s sequential): the serial loader moves ~3-4.5 GB/s
// while the concurrent one reaches the disk ceiling cold (~5.9 GB/s) and >10 GB/s from the
// page cache -- a 30-45% faster cold load, about 2x warm. `F_RDADVISE`/read-ahead variants
// measured *slower* than the serial baseline because the advised I/O competes with the
// loader's own reads.

/// One tensor's byte range in a safetensors file, from the file's own header.
struct SafetensorSpan {
    let name: String
    let byteCount: Int64
}

/// The tensors of the safetensors file at `url`, ordered by their position in the file.
///
/// Reads the 8-byte header length and the JSON header only. Throws when the file is not a
/// well-formed safetensors file; callers fall back to loading the file whole.
func safetensorSpansInFileOrder(url: URL) throws -> [SafetensorSpan] {
    struct Malformed: Error {}

    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }

    guard let lengthData = try handle.read(upToCount: 8), lengthData.count == 8 else {
        throw Malformed()
    }
    let headerLength = lengthData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        .littleEndian
    // a header bigger than this is not a header
    guard headerLength > 0, headerLength <= 512 * 1024 * 1024 else { throw Malformed() }
    guard let headerData = try handle.read(upToCount: Int(headerLength)),
        headerData.count == headerLength,
        let header = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
    else {
        throw Malformed()
    }

    var spans = [(name: String, begin: Int64, byteCount: Int64)]()
    for (name, value) in header {
        guard name != "__metadata__" else { continue }
        guard let entry = value as? [String: Any],
            let offsets = entry["data_offsets"] as? [Any], offsets.count == 2,
            let begin = (offsets[0] as? NSNumber)?.int64Value,
            let end = (offsets[1] as? NSNumber)?.int64Value,
            end >= begin
        else {
            throw Malformed()
        }
        spans.append((name, begin, end - begin))
    }
    spans.sort { $0.begin < $1.begin }
    return spans.map { SafetensorSpan(name: $0.name, byteCount: $0.byteCount) }
}

/// Contiguous index ranges of `byteCounts` whose byte totals are balanced around
/// `total / groupCount`, preserving order.
func contiguousLoadGroups(byteCounts: [Int64], groupCount: Int) -> [Range<Int>] {
    guard !byteCounts.isEmpty else { return [] }
    let total = byteCounts.reduce(0, +)
    guard groupCount > 1, total > 0 else { return [0 ..< byteCounts.count] }

    let groups = Int64(groupCount)
    var ranges = [Range<Int>]()
    var start = 0
    var cumulative: Int64 = 0
    var boundary: Int64 = 1
    for (index, byteCount) in byteCounts.enumerated() {
        cumulative += byteCount
        if boundary < groups, cumulative >= total * boundary / groups {
            ranges.append(start ..< index + 1)
            start = index + 1
            boundary += 1
        }
    }
    if start < byteCounts.count {
        ranges.append(start ..< byteCounts.count)
    }
    return ranges
}

/// How many concurrent evaluations to spread a model's weight loading across.
///
/// Throughput rises with concurrent readers until the disk (cold) or the memory system (warm)
/// saturates -- around 8-16 in-flight readers on Apple silicon. More workers than cores only
/// adds contention.
func weightLoadConcurrency(processorCount: Int = ProcessInfo.processInfo.activeProcessorCount)
    -> Int
{
    max(4, min(16, processorCount))
}

/// Below this size a file is loaded whole: splitting cannot beat a single sequential read.
private let minimumBytesPerLoadGroup: Int64 = 256 * 1024 * 1024

/// Lock-guarded shared state for the concurrent load.
private final class ConcurrentLoadState: @unchecked Sendable {
    private let lock = NSLock()
    private var perFile: [[String: MLXArray]]
    private var perFileMetadata: [[String: String]]
    private var firstError: Error?

    init(fileCount: Int) {
        perFile = Array(repeating: [:], count: fileCount)
        perFileMetadata = Array(repeating: [:], count: fileCount)
    }

    func merge(file: Int, weights: [String: MLXArray], metadata: [String: String]) {
        lock.lock()
        defer { lock.unlock() }
        perFile[file].merge(weights) { _, new in new }
        perFileMetadata[file] = metadata
    }

    func record(error: Error) {
        lock.lock()
        defer { lock.unlock() }
        if firstError == nil { firstError = error }
    }

    /// Weights merged in file order (a later file overwrites a duplicate name, matching the
    /// serial loader) and the first file's metadata.
    func result() throws -> (weights: [String: MLXArray], metadata: [String: String]) {
        lock.lock()
        defer { lock.unlock() }
        if let firstError { throw firstError }
        var weights = [String: MLXArray]()
        for fileWeights in perFile {
            weights.merge(fileWeights) { _, new in new }
        }
        let metadata = perFileMetadata.first { !$0.isEmpty } ?? [:]
        return (weights, metadata)
    }
}

/// Load and materialize the weights of every file in `urls`, evaluating contiguous byte
/// ranges of each file concurrently.
///
/// Each work item lazily opens its file, evaluates only its assigned tensors (forcing that
/// range's I/O inside the work item), and the results are merged in file order. A file whose
/// header cannot be parsed is loaded whole by one work item, which is exactly the serial
/// loader's behavior for that file.
func loadWeightArrays(urls: [URL]) throws -> (
    weights: [String: MLXArray], metadata: [String: String]
) {
    struct WorkItem {
        let file: Int
        let url: URL
        /// tensors this item evaluates; nil evaluates the whole file
        let names: [String]?
    }

    let items: [WorkItem] = {
        var spansPerFile = [[SafetensorSpan]?]()
        var totalBytes: Int64 = 0
        for url in urls {
            let spans = try? safetensorSpansInFileOrder(url: url)
            spansPerFile.append(spans)
            totalBytes += spans?.reduce(0) { $0 + $1.byteCount } ?? 0
        }

        let concurrency = weightLoadConcurrency()
        let groupBytes = max(minimumBytesPerLoadGroup, totalBytes / Int64(concurrency))
        var items = [WorkItem]()
        for (file, url) in urls.enumerated() {
            if let spans = spansPerFile[file], !spans.isEmpty {
                let bytes = spans.reduce(0) { $0 + $1.byteCount }
                let groupCount = max(1, Int(bytes / groupBytes))
                for range in contiguousLoadGroups(
                    byteCounts: spans.map(\.byteCount), groupCount: groupCount)
                {
                    items.append(
                        WorkItem(file: file, url: url, names: spans[range].map(\.name)))
                }
            } else {
                items.append(WorkItem(file: file, url: url, names: nil))
            }
        }
        return items
    }()

    let state = ConcurrentLoadState(fileCount: urls.count)
    DispatchQueue.concurrentPerform(iterations: items.count) { index in
        let item = items[index]
        do {
            // Explicitly the CPU stream: `Load` has no GPU implementation and the arrays
            // land in unified memory either way. The concurrency comes from evaluating
            // disjoint groups from many threads, not from the stream itself.
            let (all, metadata) = try loadArraysAndMetadata(url: item.url, stream: .cpu)

            var selected = [String: MLXArray]()
            if let names = item.names {
                for name in names {
                    if let array = all[name] { selected[name] = array }
                }
            } else {
                selected = all
            }

            // force this range's I/O here, on this stream, in file-offset order
            if !selected.isEmpty { eval(Array(selected.values)) }
            state.merge(file: item.file, weights: selected, metadata: metadata)
        } catch {
            state.record(error: error)
        }
    }
    return try state.result()
}

private struct SafetensorsIndex: Decodable {
    let weightMap: [String: String]

    enum CodingKeys: String, CodingKey {
        case weightMap = "weight_map"
    }
}

/// How the safetensors files holding a model's weights are chosen.
///
/// ## See Also
/// - ``ModelConfiguration/weightFileSelection``
public enum WeightFileSelection: Sendable, Equatable {
    /// Use `model.safetensors.index.json` when it names files that exist, otherwise the
    /// conventional `model*.safetensors` (then `weight*.safetensors`) names.
    ///
    /// This is what a well-packaged checkpoint wants and it is the default.
    case automatic

    /// Load every safetensors file in the model directory.
    ///
    /// This is an escape hatch for a checkpoint whose index is known to be wrong in a way
    /// ``automatic`` cannot detect -- an index that names files that all exist but omits
    /// weights the model needs. It loads files that may not belong to this model, and a
    /// stray tensor whose name collides with one the model's `sanitize(weights:)` rewrites
    /// is loaded silently rather than reported, so prefer a model that declares its own
    /// extra files (see ``AdditionalWeightFilesProviding``) where that is possible.
    case allFilesPresent
}

/// The safetensors files in `modelDirectory` that hold the model's weights.
///
/// Only the top level of the directory is considered. Checkpoints keep auxiliary weights that
/// belong to a different module in subdirectories (for example `mlx-community/Qwen3.5-4B-OptiQ-4bit`
/// and its `optiq/mtp.safetensors`), and a nested Hugging Face snapshot cache under a local
/// checkpoint directory would otherwise be pulled in as well.
///
/// With ``WeightFileSelection/automatic`` the files are chosen in this order:
///
/// 1. The files named by `model.safetensors.index.json`, when it exists and every file it names
///    exists. The index is precise about which of several weight files belong to the model, which
///    matters for a repo that ships both a consolidated file and shards.
/// 2. The conventional `model*.safetensors` names, matching `mlx_lm.utils.load_model`. Uploads
///    regularly ship an index carried over from an unquantized source repo that names shards the
///    repo does not contain, and the convention is what those repos actually follow.
/// 3. `weight*.safetensors`, then every safetensors file present, so a directory that follows no
///    convention at all still loads.
///
/// `additionalFiles` names files the model requires that no rule above selects, for example the
/// Jina reranker's `projector.safetensors`. They are appended, so a file the index already names
/// is not loaded twice, and names that are not present are ignored.
///
/// - Parameters:
///   - modelDirectory: directory holding the weight files
///   - selection: how to choose the files, see ``WeightFileSelection``
///   - additionalFiles: file names, relative to `modelDirectory`, to load in addition to the
///     selected ones. See ``AdditionalWeightFilesProviding/additionalWeightFiles``.
package func safetensorWeightURLs(
    in modelDirectory: URL,
    selection: WeightFileSelection = .automatic,
    additionalFiles: [String] = []
) throws -> [URL] {
    let present = topLevelSafetensorURLs(in: modelDirectory)

    let selected: [URL]
    switch selection {
    case .allFilesPresent:
        selected = present
    case .automatic:
        selected = try indexedWeightURLs(in: modelDirectory) ?? conventionalWeightURLs(in: present)
    }

    var seen = Set(selected.map(\.standardizedFileURL.path))
    var urls = selected
    for name in additionalFiles {
        let url = modelDirectory.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path),
            seen.insert(url.standardizedFileURL.path).inserted
        else {
            continue
        }
        urls.append(url)
    }
    return urls
}

/// The files named by `model.safetensors.index.json`, or `nil` when there is no index or it
/// names a file the directory does not contain.
///
/// Existence is checked against the file system rather than the top-level listing: an index may
/// legitimately map weights into a subdirectory, and that is a deliberate statement about where
/// this model's weights live rather than an unrelated file that happens to be nearby.
private func indexedWeightURLs(in modelDirectory: URL) throws -> [URL]? {
    let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
    guard FileManager.default.fileExists(atPath: indexURL.path) else {
        return nil
    }

    let data = try Data(contentsOf: indexURL)
    let index = try JSONDecoder().decode(SafetensorsIndex.self, from: data)
    let urls = Set(index.weightMap.values)
        .sorted()
        .map { modelDirectory.appendingPathComponent($0) }

    guard !urls.isEmpty,
        urls.allSatisfy({ FileManager.default.fileExists(atPath: $0.path) })
    else {
        return nil
    }
    return urls
}

/// The conventionally named weight files among `present`, matching `mlx_lm.utils.load_model`'s
/// `model*.safetensors` glob, with `weight*.safetensors` and then everything as fallbacks.
private func conventionalWeightURLs(in present: [URL]) -> [URL] {
    for prefix in ["model", "weight"] {
        let matches = present.filter { $0.lastPathComponent.hasPrefix(prefix) }
        if !matches.isEmpty {
            return matches
        }
    }
    return present
}

private func topLevelSafetensorURLs(in modelDirectory: URL) -> [URL] {
    let contents =
        (try? FileManager.default.contentsOfDirectory(
            at: modelDirectory, includingPropertiesForKeys: nil)) ?? []
    return
        contents
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
}

/// Load model weights.
///
/// This is typically called via ``GenericModelFactory/load(from:using:configuration:useLatest:progressHandler:)``.
/// This function loads model weight `safetensor` files in the given `modelDirectory`,
/// calls ``BaseLanguageModel/sanitize(weights:metadata:)`` to allow per-model preprocessing,
/// applies optional quantization, and
/// updates the model with the weights. Derived inference-only state is prepared after the
/// checkpoint update and before the model is evaluated and returned to callers.
///
/// The weight files are chosen from `model.safetensors.index.json` when it names files that
/// exist, and otherwise by the conventional `model*.safetensors` names. A model can name extra
/// files it needs by conforming to ``AdditionalWeightFilesProviding``, and a caller can override
/// the choice with ``ModelConfiguration/weightFileSelection``.
/// Optional interceptor: return true when the model was fully loaded.
/// Recover affine `(groupSize, bits)` from packed `weight` + `scales` when the
/// config's per-layer table does not match this tensor (e.g. a 4-bit MTP mixer
/// living next to an 8-bit backbone mixer with the same suffix).
/// What the TIE shards hold, from `tier-manifest.json`: the module paths whose
/// tensors carry `.scales` (quantized), every module path the shards list, and
/// the affine spec the converter recorded for them.
private struct TierShardIndex {
    var quantized: Set<String>
    var known: Set<String>
    var quantization: (bits: Int, groupSize: Int)?
}

/// Hook contexts and shard names disagree on the SwitchLinear prefix for some
/// models (`model.layers.N.mlp.switch_mlp.` vs the shard's
/// `model.layers.N.switch_mlp.`), so compare without the `mlp.` segment.
private func tierPathKey(_ path: String) -> String {
    path.replacingOccurrences(of: ".mlp.switch_mlp.", with: ".switch_mlp.")
}

private func tierShardIndex(modelDirectory: URL) -> TierShardIndex? {
    let url = modelDirectory.appendingPathComponent("tier-manifest.json")
    guard let data = try? Data(contentsOf: url),
        let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return nil }
    var index = TierShardIndex(quantized: [], known: [], quantization: nil)
    var quantized: Set<String> = []
    var known: Set<String> = []
    func record(_ tensors: [String]) {
        for name in tensors {
            for suffix in [".weight", ".scales", ".biases", ".bias"] where name.hasSuffix(suffix) {
                known.insert(tierPathKey(String(name.dropLast(suffix.count))))
                if suffix == ".scales" { quantized.insert(tierPathKey(String(name.dropLast(suffix.count)))) }
            }
        }
    }
    func tensorList(_ entry: Any) -> [String] {
        (entry as? [String: Any])?["tensors"] as? [String] ?? []
    }
    for entry in (json["experts"] as? [Any]) ?? [] { record(tensorList(entry)) }
    for entry in (json["layers"] as? [Any]) ?? [] { record(tensorList(entry)) }
    if let q = (json["quantization"] as? [String: Any]), let bits = q["bits"] as? Int,
        let group = q["group_size"] as? Int
    {
        index.quantization = (bits, group)
    }
    index.quantized = quantized
    index.known = known
    return index
}

private func inferAffineQuantSpec(
    lastDim: Int,
    packedWeight: MLXArray,
    scales: MLXArray,
    mode: QuantizationMode
) -> (Int, Int, QuantizationMode)? {
    let nGroups = scales.dim(-1)
    let packed = packedWeight.dim(-1)
    guard nGroups > 0, packed > 0, lastDim % nGroups == 0, lastDim % packed == 0 else {
        return nil
    }
    let groupSize = lastDim / nGroups
    let packFactor = lastDim / packed
    guard packFactor > 0, 32 % packFactor == 0 else { return nil }
    let bits = 32 / packFactor
    guard [2, 4, 8].contains(bits), groupSize >= 32, lastDim % groupSize == 0 else {
        return nil
    }
    return (groupSize, bits, mode)
}

public nonisolated(unsafe) var customWeightLoader: ((URL, Module) throws -> Bool)?

public func loadWeights(
    modelDirectory: URL, model: BaseLanguageModel,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil,
    weightFileSelection: WeightFileSelection = .automatic
) throws {
    if let customWeightLoader, try customWeightLoader(modelDirectory, model) {
        _ = prepareInferenceState(in: model)
        return
    }
    // load the weights and collect metadata from the first safetensor file
    var weights = [String: MLXArray]()
    var metadata = [String: String]()
    let additionalFiles = (model as? any AdditionalWeightFilesProviding)?.additionalWeightFiles
    let weightURLs = try safetensorWeightURLs(
        in: modelDirectory,
        selection: weightFileSelection,
        additionalFiles: additionalFiles ?? []
    ).filter { !$0.path.contains("/tie-shards/") }

    if weightURLs.isEmpty, hasGGUFWeights(in: modelDirectory) {
        weights = try loadGGUFWeights(modelDirectory: modelDirectory)
    } else {
        (weights, metadata) = try loadWeightArrays(urls: weightURLs)
    }

    // per-model cleanup (models can inspect metadata to customize behavior)
    weights = model.sanitize(weights: weights, metadata: metadata)
    // Qwen3.8-Flash-Next mixed quant: n-gram tables use group 32; vision keys
    // do not map onto the current PatchEmbed. Drop them so text load can finish.
    if modelDirectory.path.contains("Flash-Next") {
        weights = weights.filter { key, _ in
            if key.contains("vision_tower") || key.contains("patch_embed") { return false }
            if key.contains("ngram_embedding")
                && (key.contains("weight_scale") || key.contains("weightScale"))
            {
                return false
            }
            return true
        }
    }

    // NovaMLX-TIE: when manifest exists, per-shard scales are in tie-shards/
    // (not in the in-memory weights dict). The standard quantize() check
    // (`if weights["\(path).scales"] != nil`) returns false for all layer
    // Linears → they stay as base Linear → uint32 weight assignment crashes
    // matmul. Quantize the modules whose shard tensors carry `.scales` (the
    // manifest lists them); with a `quantization` config every Linear, Embedding
    // and SwitchLinear as before. A pre-quantized pack without a config block
    // (Ling-3.2-air) takes bits/group from the manifest and leaves its bf16
    // Linears (gate projections, b_proj, ...) as Linear for the bf16 shards.
    let manifestExists = FileManager.default.fileExists(
        atPath: modelDirectory.appendingPathComponent("tier-manifest.json").path)
    let tierShards = manifestExists ? tierShardIndex(modelDirectory: modelDirectory) : nil

    // quantize if needed
    if quantization != nil || perLayerQuantization != nil || manifestExists {
        quantize(model: model) { path, module in
            var spec: (Int, Int, QuantizationMode)?
            if weights["\(path).scales"] != nil {
                if let perLayerQuantization {
                    spec = perLayerQuantization.quantization(layer: path)?.asTuple
                } else {
                    spec = quantization?.asTuple
                }
            } else if manifestExists,
                module is Linear || module is Embedding || module is SwitchLinear
            {
                // The manifest lists which shard tensors carry `.scales`. Quantize
                // exactly those (bits/group from the config, or from the manifest
                // for a pre-quantized pack without a config block) and leave a
                // bf16 shard module a plain Linear for the hook to fill. A module
                // with no shard record at all keeps the legacy rule: the config
                // spec, if any.
                let key = tierPathKey(path)
                let shardQuantized = tierShards?.quantized.contains(key) ?? false
                let shardKnown = tierShards?.known.contains(key) ?? false
                if shardQuantized {
                    if let perLayerQuantization {
                        spec = perLayerQuantization.quantization(layer: path)?.asTuple
                            ?? quantization?.asTuple
                    } else if let q = tierShards?.quantization {
                        spec = (q.groupSize, q.bits, .affine)
                    } else {
                        spec = quantization?.asTuple
                    }
                } else if !shardKnown, weights["\(path).weight"] == nil, weights["\(path).scales"] == nil {
                    // Legacy manifest without tensor lists: everything lives in
                    // shards and the config spec applies. A tier-0 module with
                    // bf16 weights in hand (lm_head, embeddings, a router) is
                    // left alone.
                    if let perLayerQuantization {
                        spec = perLayerQuantization.quantization(layer: path)?.asTuple
                            ?? quantization?.asTuple
                    } else {
                        spec = quantization?.asTuple
                    }
                }
            }
            guard var spec else { return nil }
            let lastDim: Int?
            if let embedding = module as? Embedding {
                lastDim = embedding.weight.dim(-1)
            } else if let linear = module as? Linear {
                lastDim = linear.weight.dim(-1)
            } else if let sw = module as? SwitchLinear {
                lastDim = sw.weight.dim(-1)
            } else {
                lastDim = nil
            }
            // Checkpoint scales/packed weight win over config: Flash-Next MTP
            // tensors can be 4-bit/gs32 while the backbone mixer is 8-bit/gs64,
            // and suffix matching would otherwise apply the wrong spec.
            if let lastDim,
               let packed = weights["\(path).weight"],
               let scales = weights["\(path).scales"],
               let inferred = inferAffineQuantSpec(
                   lastDim: lastDim, packedWeight: packed, scales: scales, mode: spec.2)
            {
                spec = inferred
            } else if let lastDim, lastDim % spec.0 != 0 {
                if lastDim % 32 == 0 {
                    spec.0 = 32
                } else {
                    return nil
                }
            }
            return spec
        }
    }

    // apply the loaded weights
    let parameters = ModuleParameters.unflattened(weights)
    if manifestExists {
        // TIE: skip verify (per-shard weights are missing on purpose) and do
        // not materialize random quantized init into unified memory.
        model.update(parameters: parameters)
        // Still fuse GDN / compiled-decode segments; do not eval the whole tree.
        _ = prepareInferenceState(in: model)
    } else {
        if modelDirectory.path.contains("Flash-Next") {
            try model.update(parameters: parameters, verify: .none)
        } else {
            try model.update(parameters: parameters, verify: [.all])
        }
        materializeModelForInference(model)
    }
}
