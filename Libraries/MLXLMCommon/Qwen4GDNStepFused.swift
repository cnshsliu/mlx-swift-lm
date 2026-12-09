// Fused Qwen4 GatedDeltaNet step for decode and short verify blocks.
//
// Ported from oMLX `omlx/patches/qwen35_gdn_prework.py` (Apache-2.0,
// https://github.com/jundot/omlx): `_QWEN4_DECODE_HEADER`, `_L2_SUM_HEADER` and
// `_QWEN4_VERIFY_STEP_SOURCE` (B1 speculative verify step, no per-step state
// history). oMLX adapted parts of the prework from mlx-serve
// (src/transformer.zig, GDN_PREWORK_SOURCE); the recurrence keeps the thread
// layout of mlx-lm's `gated_delta_step_packed_btree` (MIT).
//
// One launch between the in-projections and `out_proj` replaces the conv-state
// concat, depthwise conv1d, SiLU, q/k/v split, q/k L2 norms, gates, the
// recurrence and the gated RMS norm. Every row uses one-row arithmetic, so a
// row of an S-row block equals the 1-row step of that token bit for bit.
//
// NovaMLX change to the Metal source: oMLX reads one stacked projection row
// `proj = [qkv | z | b | a]` (stride P); here qkv, z, b and a are separate
// inputs (`qkv[t*C + c]`, `z[t*HV*DV + …]`, `b_in[t*HV + h]`, `a_in[t*HV + h]`),
// so the four stock projections are used unchanged. Arithmetic is untouched.
// The L2 norm follows mlx-lm `normalize_qk` (x * rsqrt(sum(x²) + 1e-6)), while
// the composed Swift path uses `rmsNorm` with a rescaled eps, so outputs differ
// from the composed path by bf16 rounding.

import Foundation
import MLX

public enum Qwen4GDNStepFused {
    /// `NOVAMLX_QWEN4_GDN_KERNEL=0` turns it off.
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_GDN_KERNEL"] != "0"

    /// oMLX `_QWEN4_VERIFY_MAX_ROWS` (16 simdgroups run the norm-gate rows).
    public static let maxRows = 16

    /// Launch preconditions: B = 1, 1...16 rows, bf16/fp16, 4-tap conv,
    /// Dk = Dv = 128 (32 lanes × 4 values).
    public static func supports(
        batch: Int, rows: Int, dtype: DType, headKDim: Int, headVDim: Int, convKernel: Int
    ) -> Bool {
        isEnabled && batch == 1 && rows >= 1 && rows <= maxRows
            && (dtype == .bfloat16 || dtype == .float16)
            && headKDim == 128 && headVDim == 128 && convKernel == 4
    }

    public struct Output {
        /// Next conv state `[1, 3, C]`.
        public let convState: MLXArray
        /// `[conv state ++ qkv rows]`, `[1, 3 + S, C]` (rollback window).
        public let window: MLXArray
        /// Recurrent state after the last row, `[1, HV, DV, DK]` float32.
        public let state: MLXArray
        /// Gated norm output `[1, S, HV * DV]`, ready for `out_proj`.
        public let out: MLXArray
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernelCache: MLXFast.MLXFastKernel?

    private static var kernel: MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let k = kernelCache { return k }
        let k = MLXFast.metalKernel(
            name: "nova_qwen4_gdn_verify_step",
            inputNames: [
                "qkv", "z", "b_in", "a_in", "conv_state", "conv_w", "q_scale", "A_log",
                "dt_bias", "state_in", "norm_w", "eps",
            ],
            outputNames: ["conv_out", "window", "state_out", "out"],
            source: Qwen4GDNStepFusedKernels.verifyStep,
            header: Qwen4GDNStepFusedKernels.decodeHeader)
        kernelCache = k
        return k
    }

    /// S = qkv.dim(1) steps from (convState, state) in one launch.
    /// - qkv `[1, S, C]`, z `[1, S, HV, DV]` (or `[1, S, HV*DV]`), b/a `[1, S, HV]`
    /// - convState `[1, 3, C]`, convWeight `[C, 4, 1]`, state `[1, HV, DV, DK]` float32
    /// - qScale: 0-d array of Dk^-0.5 in the compute dtype; eps: 0-d float32
    public static func step(
        qkv: MLXArray, z: MLXArray, b: MLXArray, a: MLXArray,
        convState: MLXArray, convWeight: MLXArray, qScale: MLXArray,
        aLog: MLXArray, dtBias: MLXArray, state: MLXArray, normWeight: MLXArray, eps: MLXArray,
        hk: Int, hv: Int, dk: Int, dv: Int
    ) -> Output {
        let steps = qkv.dim(1)
        let c = qkv.dim(-1)
        let dtype = qkv.dtype
        let r = kernel(
            [qkv, z, b, a, convState, convWeight, qScale, aLog, dtBias, state, normWeight, eps],
            template: [
                ("T", dtype), ("HK", hk), ("HV", hv), ("DK", dk), ("DV", dv), ("C", c),
                ("S", steps),
            ],
            grid: (32, dv / 8, hv),
            threadGroup: (32, dv / 8, 1),
            outputShapes: [[1, 3, c], [1, 3 + steps, c], [1, hv, dv, dk], [1, steps, hv * dv]],
            outputDTypes: [dtype, dtype, state.dtype, dtype])
        return Output(convState: r[0], window: r[1], state: r[2], out: r[3])
    }
}
