// Verify-shape quantized matmul: the `sg8` kernels.
//
// Ported from oMLX `omlx/patches/qwen35_verify_qmm.py` (Apache-2.0,
// https://github.com/jundot/omlx), whose sg8 kernels are adapted from MTPLX
// (Copyright 2026 Youssof Altoukhi, Apache-2.0) and Splash (Apache-2.0,
// https://github.com/incoai/splash).
//
// Stock affine `quantizedMatmul` reads each weight once per 5-row tile and then
// switches to a general qmm, so a DFlash / MTP verify block of 4..8 rows pays a
// per-row penalty. `sg8` computes C^T = W X^T with simdgroup matrices whose A
// operands are built in registers from one packed weight word per 32 inputs,
// encoding `128 + q` exactly; the group fold removes `128 * sum(x)` and applies
// scale and bias, so one pass over the weights serves every row. Two matrices
// in one launch give the dense MLP's gate/up/SiLU.
//
// Ported: `sg8` only. Not ported (oMLX has them, this file says so rather than
// pretending otherwise): the `split-K` and `msg` morphologies, the `mma` tile
// kernel for 7..24 rows, the M1-class routes (`m1_verify_qmm` / `m1_verify_mma`
// — `_m1_route` below always says no), the NAX skinny tensor-unit kernel
// (M5-only), `vk_group_sg8`'s multi-projection single launch, and oMLX's
// thread-local "armed verifier" that also fuses the residual add with the next
// RMSNorm. `NOVAMLX_QWEN4_VERIFY_QMM=0` turns this off.

import Foundation
import MLX
import MLXNN

public enum Qwen4VerifyQMM {
    /// Off by default, like `Qwen4AttnFused`: the kernels are ported and match
    /// stock `quantizedMatmul` within the bf16 tail-ULP class oMLX documents, but
    /// routing the verify lm_head through them did not pay on this M4 Max
    /// (rows 4/6/8 at 12.47 / 15.46 / 17.59 ms vs 12.48-12.62 / 15.17-15.23 /
    /// 17.08-17.39 ms without), and the first call pays a ~40 ms graph build for
    /// the extra kernels. oMLX tuned these on M3/M5 Ultra and M5 Max shapes.
    /// `NOVAMLX_QWEN4_VERIFY_QMM=1` turns them on.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_VERIFY_QMM"] == "1"

    /// oMLX `_MIN_SG8_ROUTE_N`, `_SG8_MIN_ROWS`, `_SUM_GROUP`.
    static let minSG8RouteN = 1024
    public static let sg8MinRows = 4
    public static let sg8MaxRows = 8
    static let sumGroup = 64

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    /// oMLX `_sg8_geometry`: simdgroups per threadgroup (the K split) and the
    /// number of 8-column tiles each simdgroup owns.
    public static func geometry(k: Int, n: Int) -> (nsg: Int, ct: Int) {
        if n >= 65536 { return (4, 4) }
        return (8, k >= 16384 ? 2 : 1)
    }

    /// oMLX `sg8_eligible`, with `_m1_route` treated as false (the M1-class
    /// kernels are not ported, so nothing competes with sg8 here).
    public static func sg8Eligible(m: Int, k: Int, n: Int, bits: Int, groupSize: Int, dtype: DType)
        -> Bool
    {
        let (nsg, ct) = geometry(k: k, n: n)
        return [2, 3, 4, 5, 6].contains(bits) && [32, 64, 128].contains(groupSize)
            && (dtype == .bfloat16 || dtype == .float16)
            && sg8MinRows <= m && m <= sg8MaxRows
            && k % (groupSize * nsg) == 0 && n % (8 * ct) == 0 && n >= minSG8RouteN
    }

    private static func kernel(mats: Int, sums: Bool, half: Bool) -> MLXFast.MLXFastKernel {
        let name = "omlx_vk_sg8_m\(mats)" + (sums ? "_xs" : "") + (half ? "_fp16" : "")
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let entry = Qwen4VerifyQMMKernels.sg8.first {
            $0.mats == mats && $0.sums == sums && $0.half == half
        }!
        var inputs = ["x", "w_q", "scales", "biases"]
        if mats == 2 { inputs += ["w_q2", "scales2", "biases2"] }
        if sums { inputs.append("xs") }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: ["y"], source: entry.source)
        kernels[name] = built
        return built
    }

    /// `(M, K) x (N, K)^T -> (M, N)` on the sg8 kernel. `x` is row-contiguous.
    static func call(
        _ x: MLXArray, mats: Int, weights: [MLXArray], groupSize: Int, bits: Int, sums: MLXArray?
    ) -> MLXArray {
        let m = x.dim(0)
        let k = x.dim(1)
        let n = weights[0].dim(0)
        let (nsg, ct) = geometry(k: k, n: n)
        let useSums = sums != nil && groupSize == sumGroup
        let half = x.dtype == .float16
        let out = kernel(mats: mats, sums: useSums, half: half)(
            [x] + weights + (useSums ? [sums!] : []),
            template: [
                ("T", x.dtype), ("K", k), ("N", n), ("M", m), ("BITS", bits), ("GS", groupSize),
                ("NSG", nsg), ("CT", ct),
            ],
            grid: (32 * nsg, n / (8 * ct), 1), threadGroup: (32 * nsg, 1, 1),
            outputShapes: [[m, n]], outputDTypes: [x.dtype])
        return out[0]
    }

    /// oMLX `vk_qmm_sg8`: one projection, 4..8 rows.
    public static func qmm(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?,
        groupSize: Int, bits: Int, sums: MLXArray? = nil
    ) -> MLXArray? {
        guard isEnabled, x.ndim == 2, let biases,
            sg8Eligible(
                m: x.dim(0), k: x.dim(1), n: weight.dim(0), bits: bits, groupSize: groupSize,
                dtype: x.dtype)
        else { return nil }
        return call(
            x.contiguous(), mats: 1, weights: [weight, scales, biases], groupSize: groupSize,
            bits: bits, sums: sums)
    }

    /// oMLX `vk_swiglu_sg8`: `silu(x @ gate^T) * (x @ up^T)` in one pass over
    /// both weight banks.
    public static func swiglu(
        gate: QuantizedLinear, up: QuantizedLinear, x: MLXArray, sums: MLXArray? = nil
    ) -> MLXArray? {
        guard isEnabled, x.ndim == 2,
            gate.bits == up.bits, gate.groupSize == up.groupSize,
            gate.mode == .affine, up.mode == .affine,
            gate.bias == nil, up.bias == nil,
            let gw = gate.biases, let uw = up.biases,
            sg8Eligible(
                m: x.dim(0), k: x.dim(1), n: gate.weight.dim(0), bits: gate.bits,
                groupSize: gate.groupSize, dtype: x.dtype),
            up.weight.dim(0) == gate.weight.dim(0)
        else { return nil }
        _ = gw
        _ = uw
        return call(
            x.contiguous(), mats: 2,
            weights: [gate.weight, gate.scales, gate.biases!, up.weight, up.scales, up.biases!],
            groupSize: gate.groupSize, bits: gate.bits, sums: sums)
    }

    /// oMLX `sg8_swiglu_eligible`.
    public static func swigluEligible(gate: QuantizedLinear, up: QuantizedLinear, x: MLXArray)
        -> Bool
    {
        gate.bits == up.bits && gate.groupSize == up.groupSize && gate.bias == nil
            && up.bias == nil && gate.weight.dim(0) == up.weight.dim(0)
            && sg8Eligible(
                m: x.dim(0) * x.dim(1), k: x.dim(-1), n: gate.weight.dim(0), bits: gate.bits,
                groupSize: gate.groupSize, dtype: x.dtype)
    }

    // MARK: - split-K and msg (oMLX `vk_qmm`)

    /// oMLX `_MIN_ROUTE_N` and `_MSG_NSG`.
    static let minRouteN = 16384
    static let msgNSG = 8

    /// oMLX `vk_eligible`. At M = 2 the dispatch overhead eats the GPU win and
    /// skipping it keeps depth-1 greedy output bit-identical to the unrouted path.
    public static func vkEligible(m: Int, k: Int, n: Int, bits: Int, groupSize: Int, dtype: DType)
        -> Bool
    {
        [4, 8].contains(bits) && [32, 64, 128].contains(groupSize)
            && (dtype == .bfloat16 || dtype == .float16)
            && 3 <= m && m <= 6 && k % 64 == 0 && n % 4 == 0 && n >= minRouteN
    }

    private static let capLock = NSLock()
    nonisolated(unsafe) private static var captured: [String: MLXFast.MLXFastKernel] = [:]

    /// The kernel behind oMLX's captured name, compiled once.
    private static func captured(_ name: String) -> MLXFast.MLXFastKernel? {
        capLock.lock()
        defer { capLock.unlock() }
        if let hit = captured[name] { return hit }
        guard let entry = Qwen4VerifyQMM2Kernels.all.first(where: { $0.name == name })
        else { return nil }
        let built = MLXFast.metalKernel(
            name: entry.name, inputNames: entry.inputs, outputNames: entry.outputs,
            source: entry.source, header: entry.header + "\n")
        captured[name] = built
        return built
    }

    /// oMLX `vk_qmm`: `(M, K) x (N, K)^T -> (M, N)` for M in 3..6, split-K for
    /// regular shapes and the msg tile for huge N (lm_head). Rows are padded up
    /// to the kernel's M template.
    public static func qmm(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?,
        bits: Int, groupSize: Int
    ) -> MLXArray? {
        guard isEnabled, x.ndim == 2, let biases,
            vkEligible(
                m: x.dim(0), k: x.dim(1), n: weight.dim(0), bits: bits, groupSize: groupSize,
                dtype: x.dtype)
        else { return nil }
        let m0 = x.dim(0)
        let k = x.dim(1)
        let n = weight.dim(0)
        let rows = x.contiguous()

        func launch(_ name: String, m: Int, kParts: Int, gridY: Int, threadgroups: Int)
            -> MLXArray?
        {
            guard let kernel = captured(name) else { return nil }
            let input = m0 < m ? concatenated([rows, MLXArray.zeros([m - m0, k], dtype: rows.dtype)], axis: 0) : rows
            let out = kernel(
                [input, weight, scales, biases, MLXArray(Int32(k)), MLXArray(Int32(n))],
                template: [("T", rows.dtype)],
                grid: (32 * threadgroups, gridY, 1), threadGroup: (32 * threadgroups, 1, 1),
                outputShapes: [[m, n]], outputDTypes: [rows.dtype])
            return out[0]
        }

        if n >= 100_000, n % (4 * msgNSG) == 0 {
            let m = m0 <= 4 ? 4 : 6
            let name = "omlx_vk_m\(m)_q\(bits)_nsg\(msgNSG)_gs\(groupSize)_\(x.dtype == .float16 ? "fp16" : "bf16")"
            guard let y = launch(name, m: m, kParts: 1, gridY: (n + 4 * msgNSG - 1) / (4 * msgNSG), threadgroups: msgNSG) else { return nil }
            return m0 < m ? y[0 ..< m0, 0...] : y
        }

        let m = max(2, min(6, m0))
        let kParts = n >= 4096 ? 2 : 4
        let name = "omlx_vk_ks_m\(m)_q\(bits)_kp\(kParts)_gs\(groupSize)_\(x.dtype == .float16 ? "fp16" : "bf16")"
        guard let y = launch(name, m: m, kParts: kParts, gridY: n / 4, threadgroups: kParts) else { return nil }
        return m0 < m ? y[0 ..< m0, 0...] : y
    }

    // MARK: - mma (oMLX `vk_qmm_mma`, 7..24 rows)

    /// oMLX `_MMA_BN`, `_MMA_BK`, `_MMA_NSG`, `_MIN_MMA_ROUTE_N`, `_NAX_MMA_MAX_ROWS`.
    static let mmaBN = 16
    static let mmaBK = 32
    static let mmaNSG = 8
    static let minMmaRouteN = 4096
    static let mmaMaxRows = 24  // `_NAX_MMA_MAX_ROWS` (16) applies to NAX GPUs only

    /// oMLX `mma_eligible`.
    public static func mmaEligible(m: Int, k: Int, n: Int, bits: Int, groupSize: Int, dtype: DType)
        -> Bool
    {
        [2, 3, 4, 5, 6, 8].contains(bits) && [32, 64, 128].contains(groupSize)
            && (dtype == .bfloat16 || dtype == .float16)
            && 7 <= m && m <= mmaMaxRows
            && k % (mmaBK * mmaNSG) == 0 && n % mmaBN == 0 && n >= minMmaRouteN
    }

    /// oMLX `vk_qmm_mma`: `(M, K) x (N, K)^T -> (M, N)` for 7..24 rows. Each
    /// simdgroup dequantizes its own K chunk of a 16-column weight tile into
    /// threadgroup memory once and multiplies it against every row tile, so a
    /// batch of rows is one pass over the weights.
    public static func mma(
        _ x: MLXArray, weight: MLXArray, scales: MLXArray, biases: MLXArray?,
        bits: Int, groupSize: Int
    ) -> MLXArray? {
        guard isEnabled, x.ndim == 2, let biases,
            mmaEligible(
                m: x.dim(0), k: x.dim(1), n: weight.dim(0), bits: bits, groupSize: groupSize,
                dtype: x.dtype)
        else { return nil }
        let m0 = x.dim(0)
        let k = x.dim(1)
        let n = weight.dim(0)
        let rowTiles = (m0 + 7) / 8
        let bm = 8 * rowTiles
        let rows = m0 < bm
            ? concatenated([x.contiguous(), MLXArray.zeros([bm - m0, k], dtype: x.dtype)], axis: 0)
            : x.contiguous()
        let name = "omlx_vk_mma_rt\(rowTiles)_k\(k)_q\(bits)_gs\(groupSize)_\(x.dtype == .float16 ? "fp16" : "bf16")"
        guard let entry = Qwen4VerifyQMMMmaKernels.all.first(where: {
            $0.rowTiles == rowTiles && $0.bits == bits && $0.groupSize == groupSize
        }) else { return nil }
        let kernel = mmaKernel(name, entry: entry)
        let out = kernel(
            [rows, weight, scales, biases, MLXArray(Int32(n))],
            template: [("T", x.dtype), ("K", k)],
            grid: (32 * mmaNSG, n / mmaBN, 1), threadGroup: (32 * mmaNSG, 1, 1),
            outputShapes: [[bm, n]], outputDTypes: [x.dtype])
        return m0 < bm ? out[0][0 ..< m0, 0...] : out[0]
    }

    private static func mmaKernel(
        _ name: String, entry: Qwen4VerifyQMMMmaKernels.Entry
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let built = MLXFast.metalKernel(
            name: name, inputNames: ["x", "w_q", "scales", "biases", "N_size"],
            outputNames: ["y"], source: entry.source, header: entry.header + "\n")
        kernels[name] = built
        return built
    }

    // MARK: - vk_group_sg8 (one launch for every projection of an input)

    /// oMLX `_SG8_GROUP_NSG`.
    static let sg8GroupNSG = 8
    /// oMLX `sg8_group_eligible`, without the armed-verifier precondition (this
    /// is called explicitly, not from a patched `nn.QuantizedLinear`).
    public static func sg8GroupEligible(_ linears: [QuantizedLinear], rows: Int, k: Int) -> Bool {
        guard linears.count > 1, rows >= 4, rows <= sg8MaxRows, k % (sg8GroupNSG * 64) == 0,
            let first = linears.first
        else { return false }
        guard linears.allSatisfy({
            $0.bits == 4 || $0.bits == 5
        }) else { return false }
        for linear in linears {
            guard linear.mode == .affine, linear.bias == nil, linear.biases != nil,
                linear.groupSize == first.groupSize,
                linear.weight.dim(1) * 32 / linear.bits == k,
                linear.weight.dim(0) % 8 == 0,
                linear.scales.dtype == first.scales.dtype,
                linear.biases!.dtype == first.biases!.dtype
            else { return false }
        }
        return [32, 64, 128].contains(first.groupSize)
            && linears.map { $0.weight.dim(0) }.max()! >= minMmaRouteN
    }

    /// oMLX `vk_group_sg8`: every projection of `x` `[rows, K]` in one launch.
    /// Nil when the tuple has no captured kernel or the layout declines.
    public static func sg8Group(
        _ linears: [QuantizedLinear], _ x: MLXArray
    ) -> [MLXArray]? {
        guard isEnabled, x.ndim == 2, let first = linears.first,
            x.dtype == .bfloat16 || x.dtype == .float16,
            sg8GroupEligible(linears, rows: x.dim(0), k: x.dim(1))
        else { return nil }
        let ns = linears.map { $0.weight.dim(0) }
        let bits = linears.map { $0.bits }
        let half = x.dtype == .float16
        guard let entry = Qwen4VerifyQMMGroupKernels.all.first(where: {
            $0.ns == ns && $0.bits == bits && $0.half == half
        }) else { return nil }
        let rows = x.dim(0)
        let k = x.dim(1)
        let name = "omlx_vk_sg8_group_"
            + zip(ns, bits).map { "\($0.0)q\($0.1)" }.joined(separator: "_")
            + (half ? "_fp16" : "")
        let kernel = groupedKernel(name, entry: entry, outputs: linears.count)
        var inputs: [MLXArray] = [x.contiguous()]
        for linear in linears {
            inputs.append(linear.weight)
            inputs.append(linear.scales)
            inputs.append(linear.biases ?? linear.scales)
        }
        let out = kernel(
            inputs,
            template: [
                ("T", x.dtype), ("K", k), ("M", rows), ("GS", first.groupSize),
                ("NSG", sg8GroupNSG),
            ],
            grid: (32 * sg8GroupNSG, ns.reduce(0, +) / 8, 1),
            threadGroup: (32 * sg8GroupNSG, 1, 1),
            outputShapes: ns.map { [rows, $0] },
            outputDTypes: Array(repeating: x.dtype, count: ns.count))
        return out
    }

    private static func groupedKernel(
        _ name: String, entry: Qwen4VerifyQMMGroupKernels.Entry, outputs: Int
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        var inputNames = ["x"]
        var outputNames: [String] = []
        for i in 0 ..< outputs {
            inputNames += ["w\(i)", "s\(i)", "b\(i)"]
            outputNames.append("y\(i)")
        }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputNames, outputNames: outputNames, source: entry.source)
        kernels[name] = built
        return built
    }
}
