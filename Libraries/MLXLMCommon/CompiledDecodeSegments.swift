import Foundation
import MLX

/// One static-shaped piece of a hybrid model's single-token decode graph.
///
/// Full-attention cache writes split segments because the cache grows at every
/// token and cannot be mutated inside an MLX compiled function. Linear-layer
/// state is passed explicitly through the compiled function instead.
public struct CompiledDecodeSegment: Sendable, Equatable {
    public var attentionPostLayer: Int?
    public var linearLayers: [Int]
    public var attentionPreLayer: Int?

    public init(
        attentionPostLayer: Int? = nil,
        linearLayers: [Int] = [],
        attentionPreLayer: Int? = nil
    ) {
        self.attentionPostLayer = attentionPostLayer
        self.linearLayers = linearLayers
        self.attentionPreLayer = attentionPreLayer
    }

    /// First linear-state input, after the hidden state and an optional
    /// `[attention, gate]` pair.
    public var stateInputOffset: Int { attentionPostLayer == nil ? 1 : 3 }

    /// First `[queries, gate, keys, values]` output after the hidden state and
    /// two updated state tensors per linear layer.
    public var attentionOutputOffset: Int { 1 + 2 * linearLayers.count }

    /// Build the maximal segments separated by full-attention cache writes.
    public static func schedule(linearLayers: [Bool]) -> [Self] {
        var segments: [Self] = []
        var current = Self()
        for (index, isLinear) in linearLayers.enumerated() {
            if isLinear {
                current.linearLayers.append(index)
            } else {
                current.attentionPreLayer = index
                segments.append(current)
                current = Self(attentionPostLayer: index)
            }
        }
        segments.append(current)
        return segments
    }
}

/// Lazily compiles and retains one MLX function for every decode segment.
///
/// Models create this after their schedule is known. Compilation remains lazy
/// because model weights are loaded after initialization. The lock ensures two
/// concurrent first decode calls cannot install different traces.
///
/// Set `NOVAMLX_TRACE_RELEASE=1` to log, per segment, the active MLX memory
/// before and after its trace is erased, and to have every live segment
/// registered so an unload can report which traces outlived the model.
public final class CompiledDecodeSegmentCache {
    private let lock = NSLock()
    private var functions: [SegmentFunction?]

    /// Per-segment release diagnostics (`NOVAMLX_TRACE_RELEASE=1`).
    public static let traceReleaseEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_TRACE_RELEASE"] == "1"

    public init(count: Int) {
        precondition(count > 0, "compiled decode requires at least one segment")
        self.functions = Array(repeating: nil, count: count)
    }

    public var compiledCount: Int {
        lock.withLock { functions.compactMap { $0 }.count }
    }

    /// Drop the compiled functions so their traces stop referencing the weights.
    ///
    /// A compiled trace keeps every array it captured alive until its entry is
    /// erased from MLX's compile cache, which happens in the compiled function's
    /// deinit. The cache is process-global and the erase takes MLX's eval lock,
    /// so this works from any thread; it still runs on the MLX executor thread
    /// in the server so it cannot interleave with a decode.
    ///
    /// Each segment is erased on its own and, with `NOVAMLX_TRACE_RELEASE=1`,
    /// the active memory is logged around the erase. Weights stay resident here
    /// (the model still owns them), so a drop at this point is memory the trace
    /// alone pinned: typically a request's KV cache that the trace captured as an
    /// input.
    public func release() {
        let segments = lock.withLock {
            let old = functions
            functions = []
            return old.compactMap { $0 }
        }
        for segment in segments {
            let before = Memory.activeMemory
            segment.erase()
            if Self.traceReleaseEnabled {
                NovaMLXReleaseTrace.log(
                    "segment \(segment.index) trace erased: active \(before / 1_048_576)MB -> \(Memory.activeMemory / 1_048_576)MB")
            }
        }
    }

    /// Segments whose compiled trace is still registered as live, for unload
    /// diagnostics. Empty when every trace was erased.
    public static func liveSegmentDescription() -> String {
        SegmentFunction.liveDescription()
    }

    public func call(
        at index: Int,
        arguments: [MLXArray],
        body: @escaping ([MLXArray]) -> [MLXArray]
    ) -> [MLXArray] {
        let segment = lock.withLock {
            if let segment = functions[index] {
                return segment
            }
            let segment = SegmentFunction(index: index, body: body)
            functions[index] = segment
            return segment
        }
        return segment.call(arguments)
    }
}

/// One compiled segment: the eager `body`, its compiled closure once traced,
/// and a slot in the live registry that `deinit` clears.
private final class SegmentFunction {
    private static let registryLock = NSLock()
    nonisolated(unsafe) private static var live: [(cache: ObjectIdentifier, index: Int)] = []

    let index: Int
    private let lock = NSLock()
    private let body: ([MLXArray]) -> [MLXArray]
    private var compiled: (([MLXArray]) -> [MLXArray])?

    init(index: Int, body: @escaping ([MLXArray]) -> [MLXArray]) {
        self.index = index
        self.body = body
        Self.registryLock.withLock { Self.live.append((ObjectIdentifier(self), index)) }
    }

    deinit {
        let id = ObjectIdentifier(self)
        Self.registryLock.withLock { Self.live.removeAll { $0.cache == id } }
    }

    static func liveDescription() -> String {
        registryLock.withLock {
            guard !live.isEmpty else { return "none" }
            return live
                .map { "\($0.cache)#\($0.index)" }
                .sorted().joined(separator: ", ")
        }
    }

    /// Drop the compiled closure (its deinit erases the trace). An in-flight
    /// `call` keeps its own reference to the closure, so it finishes untouched.
    func erase() {
        let old = lock.withLock {
            let old = compiled
            compiled = nil
            return old
        }
        _ = old
    }

    func call(_ arguments: [MLXArray]) -> [MLXArray] {
        let function = lock.withLock { () -> ([MLXArray]) -> [MLXArray] in
            if let compiled {
                return compiled
            }
            let compiled = compile(body)
            self.compiled = compiled
            return compiled
        }
        return function(arguments)
    }
}

/// Logging for the opt-in release diagnostics. Goes through `stderr` so it does
/// not depend on a logger the library does not own; the host greps it from the
/// worker's stderr in its log file.
enum NovaMLXReleaseTrace {
    static func log(_ message: String) {
        FileHandle.standardError.write(Data("[ReleaseTrace] \(message)\n".utf8))
    }
}
