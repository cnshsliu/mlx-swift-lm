// Fused Qwen4 dense-arm attention rows (decode and short verify windows).
//
// Ported from oMLX
// `patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/attn_fused.py`
// (Apache-2.0, https://github.com/jundot/omlx); the Metal sources are verbatim
// in `Qwen4AttnFusedKernels.swift`. They transcribe MLX vector SDPA and
// `rms_norm` (MIT, Copyright © 2023 Apple Inc.).
//
// Below the QSA block budget a decode row (and every row of a verify window)
// runs plain attention: four projections, the q/k RMS norms, MRoPE, the cache
// appends, one SDPA per row, the sigmoid gate and `o_proj` — about twenty
// dependent launches per layer. These kernels replace most of them with the
// same float operations in the same order:
// 1. `prepQK`: both norms and the partial MRoPE of every head and row, one launch.
// 2. `denseSDPAGate`: MLX's vector SDPA plan of each row (one pass below 1024
//    keys, the 128-partition two-pass plan above) plus the gate's multiply.
//
// oMLX enables these on GPU class "d" only, where the plans it transcribed are
// the ones its MLX build picks. On another class the kernels still run and are
// still a correct causal SDPA, but MLX may reduce in a different order, so a
// row is not bit-identical to its serial decode step; `gpuClassIsD` records that
// and `NOVAMLX_QWEN4_ATTN_FUSED=0` turns the whole path off.

import Foundation
import MLX
import MLXNN

public enum Qwen4AttnFused {
    /// Off by default: the kernels are ported and bit-exact against the composed
    /// path (Qwen4AttnFusedTests), but on this M4 Max a verify forward got
    /// *slower* with them on (rows 1/4/6/8: 8.2/12.2/14.5/16.7 ms -> 8.9/16.1/31/73
    /// ms across two runs, machine load included), because oMLX's plans and the
    /// unrolled row-exact tiles it pairs them with were measured on class "d"
    /// GPUs. `NOVAMLX_QWEN4_ATTN_FUSED=1` turns them on.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_ATTN_FUSED"] == "1"

    public static let maxRows = 16  // oMLX MAX_ROWS
    static let twoPassKeys = 1024  // oMLX _TWO_PASS_KEYS
    static let twoPassBlocks = 128  // oMLX _TWO_PASS_BLOCKS
    static let twoPassMaxKeys = 16384  // oMLX _TWO_PASS_MAX_KEYS
    static let onePassHPT = 2  // oMLX _ONE_PASS_HPT
    static let onePassSG = 4  // oMLX _ONE_PASS_SG

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    /// oMLX `_gpu_class`: the size letter of the Metal architecture.
    static let gpuClass: Character = {
        var arch = ProcessInfo.processInfo.environment["MLX_METAL_GPU_ARCH"] ?? ""
        if arch.isEmpty { arch = GPU.deviceInfo().architecture }
        return arch.last ?? " "
    }()

    /// oMLX `rows_available`, minus its hard "d" requirement: the kernels build
    /// and run elsewhere too, they just are not bit-identical to MLX there.
    public static var available: Bool {
        isEnabled && !disabledGlobally
    }

    /// oMLX returns the composed path after any kernel failure; same here.
    nonisolated(unsafe) private static var disabledGlobally = false

    /// Turn the path off process-wide after a compile or launch failure.
    public static func disable(_ reason: String) {
        lock.lock()
        disabledGlobally = true
        lock.unlock()
        print("[nova] Qwen4 fused attention disabled: \(reason)")
    }

    /// oMLX `row_plan`.
    public static func rowPlan(firstKeys: Int, lastKeys: Int) -> Int? {
        if lastKeys < twoPassKeys { return 1 }
        if firstKeys >= twoPassKeys && lastKeys < twoPassMaxKeys { return 2 }
        return nil
    }

    private static func cached(
        _ name: String, inputs: [String], outputs: [String], source: String, header: String
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: outputs, source: source,
            header: header + "\n")
        kernels[name] = built
        return built
    }

    nonisolated(unsafe) private static var scalars: [Float: MLXArray] = [:]

    /// An evaluated `[value]` float32 leaf (MLX hands its kernels the FP32 value).
    private static func scalar(_ value: Float) -> MLXArray {
        lock.lock()
        defer { lock.unlock() }
        if let hit = scalars[value] { return hit }
        let array = MLXArray([value])
        eval(array)
        scalars[value] = array
        return array
    }

    /// oMLX `prep_qk`.
    ///
    /// - `qProj` [rows, heads * 2 * headDim]: each head's query then its gate.
    /// - `kProj` [rows, kvHeads * headDim].
    /// - `qScale` / `kScale`: the float32 `1 + w` of each norm.
    /// - `positionIds` [1, rows] or [3, 1, rows] (MRoPE) with `positionSelector`.
    ///
    /// Returns queries [1, heads, rows, headDim] and keys [1, kvHeads, rows, headDim].
    public static func prepQK(
        qProj: MLXArray, kProj: MLXArray, qScale: MLXArray, kScale: MLXArray, eps: Float,
        positionIds: MLXArray, invFreq: MLXArray, positionSelector: MLXArray,
        heads: Int, kvHeads: Int, headDim: Int, rotaryDim: Int, ropeScale: Float = 1
    ) -> (MLXArray, MLXArray) {
        let rows = qProj.dim(0)
        let dtype = qProj.dtype
        let k = cached(
            "omlx_qwen4_attn_prep_qk",
            inputs: [
                "q_proj", "k_proj", "q_scale", "k_scale", "eps", "position_ids", "inv_freq",
                "position_selector", "rope_scale",
            ],
            outputs: ["queries", "keys"], source: Qwen4AttnFusedKernels.prep_source, header: "")
        let out = k(
            [
                qProj, kProj, qScale, kScale, scalar(eps), positionIds, invFreq, positionSelector,
                scalar(ropeScale),
            ],
            template: [
                ("T", dtype), ("QH", heads), ("KH", kvHeads), ("D", headDim), ("ROT", rotaryDim),
                ("POS_NDIM", positionIds.ndim),
            ],
            grid: (64 * (heads + kvHeads), rows, 1), threadGroup: (64, 1, 1),
            outputShapes: [[1, heads, rows, headDim], [1, kvHeads, rows, headDim]],
            outputDTypes: [dtype, dtype])
        return (out[0], out[1])
    }

    /// oMLX `dense_sdpa_gate`: `sdpa(row) * gate` for the causal rows of
    /// `queries` [1, heads, rows, D] over the cache views `keys`/`values`
    /// [1, kvHeads, N, D] (row r sees `N - rows + r + 1` keys), as [rows, heads * D].
    public static func denseSDPAGate(
        queries: MLXArray, keys: MLXArray, values: MLXArray, gate: MLXArray, scale: Float, plan: Int
    ) -> MLXArray {
        let heads = queries.dim(1), rows = queries.dim(2), headDim = queries.dim(3)
        let kvHeads = keys.dim(1)
        let gqa = heads / kvHeads
        let dtype = queries.dtype
        let nKeys = MLXArray([Int32(keys.dim(2))])
        let scaleArray = scalar(scale)

        if plan == 1 {
            let chains = 32 * (gqa / onePassHPT)
            let one = cached(
                "omlx_qwen4_attn_sdpa1_chains",
                inputs: ["queries", "keys", "values", "n_keys", "scale"],
                outputs: ["maxs", "sums", "outs"],
                source: Qwen4AttnFusedKernels.one_pass_chains,
                header: Qwen4AttnFusedKernels.chain_macros).self
            let parts = one(
                [queries, keys, values, nKeys, scaleArray],
                template: [
                    ("T", dtype), ("D", headDim), ("GQA", gqa), ("HPT", onePassHPT),
                    ("SG", onePassSG),
                ],
                grid: (32 * chains, kvHeads, rows), threadGroup: (32 * onePassSG, 1, 1),
                outputShapes: [[rows * heads * 32], [rows * heads * 32], [rows * heads * headDim * 32]],
                outputDTypes: [.float32, .float32, .float32])
            return cached(
                "omlx_qwen4_attn_sdpa1_gate", inputs: ["maxs", "sums", "outs", "gate"],
                outputs: ["out"], source: Qwen4AttnFusedKernels.one_pass_combine, header: "")(
                [parts[0], parts[1], parts[2], gate],
                template: [("T", dtype), ("D", headDim)],
                grid: (heads * 1024, rows, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[rows, heads * headDim]], outputDTypes: [dtype]
            )[0]
        }

        let blocks = twoPassBlocks
        let two = cached(
            "omlx_qwen4_attn_sdpa2_chains",
            inputs: ["queries", "keys", "values", "n_keys", "scale"],
            outputs: ["partials", "sums", "maxs"], source: Qwen4AttnFusedKernels.two_pass_chains,
            header: Qwen4AttnFusedKernels.chain_macros)
        let parts = two(
            [queries, keys, values, nKeys, scaleArray],
            template: [("T", dtype), ("D", headDim), ("GQA", gqa), ("BLOCKS", blocks)],
            grid: (32 * kvHeads, gqa, blocks * rows), threadGroup: (32, gqa, 1),
            outputShapes: [
                [rows * heads * blocks * headDim], [rows * heads * blocks], [rows * heads * blocks],
            ],
            outputDTypes: [dtype, .float32, .float32])
        return cached(
            "omlx_qwen4_attn_sdpa2_gate", inputs: ["partials", "sums", "maxs", "gate"],
            outputs: ["out"], source: Qwen4AttnFusedKernels.two_pass_combine, header: "")(
            [parts[0], parts[1], parts[2], gate],
            template: [("T", dtype), ("D", headDim), ("BLOCKS", blocks)],
            grid: (heads * 1024, rows, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[rows, heads * headDim]], outputDTypes: [dtype]
        )[0]
    }
}
