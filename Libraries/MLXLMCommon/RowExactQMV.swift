// Row-exact quantized projections for short verify windows.
//
// Ported from oMLX `omlx/patches/row_exact_qmv.py` (Apache-2.0,
// https://github.com/jundot/omlx). The Metal sources come verbatim from
// `RowExactQMVKernels.swift` and build on the qmv header that
// `MoEVerifyGatherKernels` already carries.
//
// Stock `quantizedMatmul` changes kernels with the row count (`qmv_fast` at one
// row, `qmv_wide` and tiled qmm beyond), so a verify row and the serial decode
// step for the same token get different bits from the same projection. Here
// every row runs MLX 0.32.4's one-row `qmv_fast` / `qmv` traversal, so row `r`
// of a multi-row call equals `quantizedMatmul(x[r:r+1])` bit for bit. Several
// same-input projections also run in one launch (`linearsTiled`).

import Foundation
import MLX
import MLXNN

public enum RowExactQMV {
    /// Only `Qwen4AttnFused` calls in here today, and that path is off by
    /// default; `NOVAMLX_QWEN4_ROW_EXACT=0` disables the kernels themselves.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_ROW_EXACT"] != "0"

    public static let maxRows = 16  // oMLX MAX_ROWS
    static let supportedBits: Set<Int> = [2, 3, 4, 5, 6, 8]  // oMLX _BITS
    static let supportedGroupSizes: Set<Int> = [32, 64, 128]  // moe_verify_gather _GROUP_SIZES
    static let defaultRPS = 4  // oMLX _RPS
    static let sharedRowsMinTiles = 2048
    static let rowValuesBudget = 32
    static let paddedRowsMinWeightBytes = 128 * 1024 * 1024
    static let unrolledAccumulators = 16
    static let unrolledRowValues = 80

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]
    nonisolated(unsafe) private static var unrolledVerdicts: [String: Bool] = [:]

    // MARK: - oMLX's small helpers

    /// oMLX `_values_per_thread`: one pack per thread at 2 bits, two otherwise.
    public static func valuesPerThread(bits: Int, fast: Bool) -> Int {
        let pack = (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits)
        return pack * (fast && bits > 2 ? 2 : 1)
    }

    /// oMLX `unrolled_tile_ok`.
    public static func unrolledTileOk(bits: Int, rps: Int, rowsPerGroup: Int) -> Bool {
        rps * rowsPerGroup <= unrolledAccumulators
            && rowsPerGroup * valuesPerThread(bits: bits, fast: true) <= unrolledRowValues
    }

    /// oMLX `_header`. mlx-swift puts the generated `template <...>` line right
    /// after the header, so it must end in a newline.
    private static func header(bits: Int, groupSize: Int, fast: Bool, unrolled: Bool) -> String {
        let unroll = unrolled ? "_Pragma(\"clang loop unroll(full)\")" : ""
        let body = (MoEVerifyGatherKernels.header
            + RowExactQMVKernels.decodedDot + RowExactQMVKernels.tile)
            .replacingOccurrences(of: "__BITS__", with: String(bits))
            .replacingOccurrences(of: "__GS__", with: String(groupSize))
            .replacingOccurrences(of: "__FAST__", with: fast ? "1" : "0")
        return "#define ROW_EXACT_UNROLL \(unroll)\n" + body + "\n"
    }

    /// oMLX `_group_source`: same-input projections in one launch. The tile axis
    /// walks each projection's tiles in turn and every projection writes its own
    /// output.
    private static func groupSource(_ count: Int) -> String {
        var lines = [
            "    const int tile = int(threadgroup_position_in_grid.z);",
            "    const int row0 = int(threadgroup_position_in_grid.y) * ROWS;",
            "    const uint sg = simdgroup_index_in_threadgroup;",
            "    const uint sl = thread_index_in_simdgroup;",
            "    int start = 0;",
        ]
        for i in 0 ..< count {
            lines.append("    constexpr int TILES_\(i) = (N_\(i) + 2 * RPS - 1) / (2 * RPS);")
            lines.append("    if (tile < start + TILES_\(i)) {")
            lines.append("      row_exact_tile<T, K_SIZE, N_\(i), ROWS, RPS>(")
            lines.append("          x, w\(i), scales\(i), biases\(i), y\(i), tile - start, row0, sg, sl);")
            lines.append("      return;")
            lines.append("    }")
            lines.append("    start += TILES_\(i);")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// oMLX `_kernel` / `_group_kernel`.
    private static func kernel(
        bits: Int, groupSize: Int, fast: Bool, unrolled: Bool, groupCount: Int
    ) -> MLXFast.MLXFastKernel {
        let name = "omlx_row_exact_qmv" + (groupCount > 1 ? "_group\(groupCount)" : "")
            + "_b\(bits)_gs\(groupSize)_\(fast ? 1 : 0)" + (unrolled ? "_u" : "")
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        var inputs = ["x"]
        var outputs = ["y"]
        if groupCount > 1 {
            inputs = ["x"]
            outputs = []
            for i in 0 ..< groupCount {
                inputs += ["w\(i)", "scales\(i)", "biases\(i)"]
                outputs.append("y\(i)")
            }
        } else {
            inputs += ["w", "scales", "biases"]
        }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: outputs,
            source: groupCount > 1 ? groupSource(groupCount) : RowExactQMVKernels.source,
            header: header(bits: bits, groupSize: groupSize, fast: fast, unrolled: unrolled))
        kernels[name] = built
        return built
    }

    // MARK: - Eligibility and geometry

    /// oMLX `_kernel_supported`, on the shapes rather than the module.
    public static func kernelSupported(_ linear: QuantizedLinear, k: Int, dtype: DType) -> Bool {
        guard linear.mode == .affine, supportedBits.contains(linear.bits),
            supportedGroupSizes.contains(linear.groupSize), linear.biases != nil,
            dtype == .bfloat16 || dtype == .float16,
            linear.scales.dtype == dtype, linear.biases!.dtype == dtype,
            linear.weight.dtype == .uint32, linear.weight.ndim == 2
        else { return false }
        let n = linear.weight.dim(0)
        let groupSize = linear.groupSize
        if (k == 64 || k == 128) && [2, 4, 8].contains(linear.bits) {
            // One-row calls of this width run MLX's qmv_quad, not this order.
            return false
        }
        let fast = MoEVerifyGather.qmvFastLayout(k: k, n: n, bits: linear.bits, gathered: false)
        return linear.scales.dim(0) == n && linear.scales.dim(1) == k / groupSize
            && linear.weight.dim(1) * 32 == k * linear.bits
            && k % 8 == 0 && groupSize % valuesPerThread(bits: linear.bits, fast: fast) == 0
    }

    /// oMLX `_launch_geometry`: (rows per threadgroup, columns per simdgroup).
    public static func launchGeometry(bits: Int, fast: Bool, n: Int, rows: Int, k: Int)
        -> (rowsPerGroup: Int, rps: Int)
    {
        if (n + 2 * defaultRPS - 1) / (2 * defaultRPS) < sharedRowsMinTiles { return (1, defaultRPS) }
        let limit = max(1, rowValuesBudget / valuesPerThread(bits: bits, fast: fast))
        var rowsPerGroup = 1
        var candidate = min(rows, limit)
        while candidate > 1 {
            if rows % candidate == 0 { rowsPerGroup = candidate; break }
            candidate -= 1
        }
        if rowsPerGroup == 1, bits == 8, fast, n * k * bits / 8 >= paddedRowsMinWeightBytes {
            rowsPerGroup = min(rows, limit)
        }
        return (rowsPerGroup, defaultRPS)
    }

    // MARK: - Launches

    /// Static launch parameters of one projection group on a tile.
    public struct Plan {
        public let linears: [QuantizedLinear]
        public let k: Int
        public var rows: Int
        public let dtype: DType
        public let rowsPerGroup: Int
        public let rps: Int
        public var unrolled: Bool
        public var padding: Int
        let fast: Bool
        var shapes: [[Int]]
        var grid: (Int, Int, Int)

        /// The same tile for a smaller row count: oMLX's verification probe runs
        /// one threadgroup's worth of rows.
        func withRows(_ r: Int) -> Plan {
            var copy = self
            copy.rows = r
            copy.padding = (rowsPerGroup - r % rowsPerGroup) % rowsPerGroup
            let padded = r + copy.padding
            copy.shapes = linears.map { [padded, $0.weight.dim(0)] }
            copy.grid = (32, 2 * (padded / rowsPerGroup), copy.grid.2)
            return copy
        }

        func withUnrolled(_ u: Bool) -> Plan {
            var copy = self
            copy.unrolled = u
            return copy
        }

        var template: [(String, any KernelTemplateArg)] {
            var t: [(String, any KernelTemplateArg)] = [("T", dtype), ("K_SIZE", k)]
            if linears.count == 1 {
                t.append(("N_SIZE", linears[0].weight.dim(0)))
            } else {
                for (i, linear) in linears.enumerated() {
                    t.append(("N_\(i)", linear.weight.dim(0)))
                }
            }
            t.append(("ROWS", rowsPerGroup))
            t.append(("RPS", rps))
            return t
        }

        func launch(_ x: MLXArray) -> [MLXArray] {
            let kept = x.dim(0)
            let widths: [IntOrPair] = [IntOrPair((0, padding)), IntOrPair((0, 0))]
            let input: MLXArray = padding > 0 ? padded(x, widths: widths) : x
            var inputs: [any ScalarOrArray] = [input]
            for linear in linears {
                inputs.append(linear.weight)
                inputs.append(linear.scales)
                inputs.append(linear.biases ?? linear.scales)
            }
            let out = kernel(
                bits: linears[0].bits, groupSize: linears[0].groupSize, fast: fast,
                unrolled: unrolled, groupCount: linears.count
            )(
                inputs, template: template, grid: grid, threadGroup: (32, 2, 1),
                outputShapes: shapes, outputDTypes: Array(repeating: dtype, count: linears.count))
            return padding > 0 ? out.map { $0[0 ..< kept, 0...] } : out
        }
    }

    /// oMLX `_plan` / `_GroupPlan` construction: nil outside the transcribed layout.
    static func plan(_ linears: [QuantizedLinear], x: MLXArray, rows: Int, geometry: (Int, Int, Bool)? = nil)
        -> Plan?
    {
        guard isEnabled, rows >= 1, rows <= maxRows, !linears.isEmpty,
            x.dtype == .bfloat16 || x.dtype == .float16, x.ndim >= 2
        else { return nil }
        let k = x.dim(-1)
        let first = linears[0]
        let fastFlags = linears.map {
            MoEVerifyGather.qmvFastLayout(
                k: k, n: $0.weight.dim(0), bits: $0.bits, gathered: false)
        }
        guard linears.allSatisfy({ kernelSupported($0, k: k, dtype: x.dtype) }),
            linears.allSatisfy({ $0.bits == first.bits && $0.groupSize == first.groupSize }),
            linears.allSatisfy({ $0.bias == nil }),
            allSatisfy(fastFlags) == anySatisfy(fastFlags)
        else { return nil }
        let fast = fastFlags[0]
        let sizes = linears.map { $0.weight.dim(0) }
        let (rowsPerGroup, rps): (Int, Int)
        var unrolled = false
        if let geometry {
            guard rows % geometry.0 == 0,
                !geometry.2 || unrolledTileOk(bits: first.bits, rps: geometry.1, rowsPerGroup: geometry.0)
            else { return nil }
            (rowsPerGroup, rps) = (geometry.0, geometry.1)
            unrolled = geometry.2
        } else {
            let g = launchGeometry(bits: first.bits, fast: fast, n: sizes.max() ?? 0, rows: rows, k: k)
            (rowsPerGroup, rps) = g
        }
        let padding = (rowsPerGroup - rows % rowsPerGroup) % rowsPerGroup
        let padded = rows + padding
        let tiles = sizes.reduce(0) { $0 + ($1 + 2 * rps - 1) / (2 * rps) }
        var p = Plan(
            linears: linears, k: k, rows: rows, dtype: x.dtype, rowsPerGroup: rowsPerGroup,
            rps: rps, unrolled: unrolled, padding: padding, fast: fast,
            shapes: sizes.map { [padded, $0] },
            grid: (32, 2 * (padded / rowsPerGroup), tiles))
        // oMLX prefers the unrolled tile when the shape fits and this GPU gets it
        // right; the probe runs once per compiled shape.
        if !unrolled, fast, rowsPerGroup > 1, unrolledTileOk(bits: first.bits, rps: rps, rowsPerGroup: rowsPerGroup) {
            let candidate = p.withUnrolled(true)
            if unrolledVerified(candidate, x: x) { return candidate }
        }
        return p
    }

    /// oMLX `unrolled_tile_verified`.
    private static func unrolledVerified(_ plan: Plan, x: MLXArray) -> Bool {
        let first = plan.linears[0]
        let shape = "\(plan.linears.count)|\(first.bits)|\(first.groupSize)|\(plan.fast)"
            + "|\(plan.k)|\(plan.linears.map { $0.weight.dim(0) })|\(plan.rows)"
            + "|\(plan.rowsPerGroup)|\(plan.rps)|\(plan.dtype)"
        lock.lock()
        if let hit = unrolledVerdicts[shape] {
            lock.unlock()
            return hit
        }
        lock.unlock()
        let probeX = (MLXRandom.normal([plan.rowsPerGroup, plan.k]) * 0.5).asType(plan.dtype)
        let got = plan.withRows(plan.rowsPerGroup).launch(probeX)
        var verdict = true
        for (index, linear) in plan.linears.enumerated() {
            let n = linear.weight.dim(0)
            for row in 0 ..< plan.rowsPerGroup where verdict {
                let want = quantizedMatmul(
                    probeX[row ..< (row + 1), 0...], linear.weight, scales: linear.scales,
                    biases: linear.biases, transpose: true, groupSize: linear.groupSize,
                    bits: linear.bits).reshaped([n])
                let have = got[index][row, 0...]
                eval(want, have)
                if !MLX.arrayEqual(want, have).item(Bool.self) { verdict = false }
            }
            if !verdict { break }
        }
        lock.lock()
        unrolledVerdicts[shape] = verdict
        lock.unlock()
        return verdict
    }

    // MARK: - Public entry points

    /// `linear(x)` with one-row arithmetic per row (oMLX `quantized_linear`).
    public static func linear(_ linear: QuantizedLinear, _ x: MLXArray) -> MLXArray? {
        let k = x.dim(-1)
        let rows = x.size / k
        let flat = x.reshaped([rows, k])
        guard rows > 1, let p = plan([linear], x: flat, rows: rows) else { return nil }
        let outs = p.launch(flat)
        guard outs.count == 1, let y = outs.first else { return nil }
        var out = y[0 ..< rows, 0...]
        if let bias = linear.bias { out = out + bias }
        return out.reshaped([rows, linear.weight.dim(0)])
    }

    /// `linears.map { $0(x) }` in one launch when the group qualifies
    /// (oMLX `quantized_linears`).
    public static func linears(_ linears: [QuantizedLinear], _ x: MLXArray) -> [MLXArray]? {
        let k = x.dim(-1)
        let rows = x.size / k
        guard rows > 1, linears.count > 1, linears.count <= 4,
            let p = plan(linears, x: x.reshaped([rows, k]), rows: rows) else { return nil }
        return launch(p, x: x, k: k)
    }

    /// The group's outputs reshaped back to the caller's leading dimensions.
    private static func launch(_ p: Plan, x: MLXArray, k: Int) -> [MLXArray] {
        let rows = x.size / k
        return p.launch(x.reshaped([rows, k])).enumerated().map { index, y in
            y[0 ..< rows, 0...].reshaped(Array(x.shape.dropLast()) + [p.linears[index].weight.dim(0)])
        }
    }

    /// oMLX `quantized_linears_tiled`: the group launch on an explicit tile.
    public static func linearsTiled(
        _ linears: [QuantizedLinear], _ x: MLXArray, rowsPerGroup: Int, rps: Int, unrolled: Bool = false
    ) -> [MLXArray]? {
        let k = x.dim(-1)
        let rows = x.size / k
        guard let p = plan(
            linears, x: x.reshaped([rows, k]), rows: rows,
            geometry: (rowsPerGroup, rps, unrolled)) else { return nil }
        return launch(p, x: x, k: k)
    }

    /// oMLX `_qmv_fast_layout` / `one_row_qmv` / `rows_qmv` eligibility: the
    /// stock one-row path is `qmv_fast` and `2 * rps` divides N.
    public static func qmvFastLayout(
        _ linear: QuantizedLinear, k: Int, dtype: DType, rps: Int
    ) -> Bool {
        guard kernelSupported(linear, k: k, dtype: dtype) else { return false }
        let n = linear.weight.dim(0)
        return MoEVerifyGather.qmvFastLayout(k: k, n: n, bits: linear.bits, gathered: false)
            && n % (2 * rps) == 0
    }

    /// oMLX `OneRowQmv`: one row of `qmv_fast` with a narrower column tile than
    /// stock MLX uses, which streams the weights better on the GDN projections.
    public static func oneRowQmv(_ linear: QuantizedLinear, x: MLXArray, rps: Int) -> MLXArray? {
        let k = x.dim(-1)
        let n = linear.weight.dim(0)
        guard qmvFastLayout(linear, k: k, dtype: x.dtype, rps: rps), n % (2 * rps) == 0
        else { return nil }
        let out = kernel(
            bits: linear.bits, groupSize: linear.groupSize, fast: true, unrolled: false,
            groupCount: 1
        )(
            [x, linear.weight, linear.scales, linear.biases ?? linear.scales],
            template: [("T", x.dtype), ("K_SIZE", k), ("N_SIZE", n), ("ROWS", 1), ("RPS", rps)],
            grid: (32, 2, n / (2 * rps)), threadGroup: (32, 2, 1),
            outputShapes: [x.shape.dropLast() + [n]].map { Array($0) },
            outputDTypes: [x.dtype]
        )
        return out[0]
    }

    private static func allSatisfy(_ flags: [Bool]) -> Bool { flags.allSatisfy { $0 } }
    private static func anySatisfy(_ flags: [Bool]) -> Bool { flags.contains(true) }
}
