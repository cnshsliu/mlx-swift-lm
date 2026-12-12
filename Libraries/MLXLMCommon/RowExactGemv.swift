// Row-exact dense projections.
//
// Ported from oMLX `omlx/patches/row_exact_gemv.py` (Apache-2.0,
// https://github.com/jundot/omlx); the Metal source is in
// `RowExactGemvKernels.swift`. A decode step's `x @ w.T` runs MLX 0.32.4's
// one-row `gemv`, while more rows take `gemv_wide` or a GEMM tile that sums in
// another order. Here every row follows the one-row traversal, so row `r`
// equals `x[r:r+1] @ w.T` bit for bit.

import Foundation
import MLX
import MLXNN

public enum RowExactGemv {
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_ROW_EXACT"] != "0"

    public static let maxRows = 16  // oMLX MAX_ROWS

    private static let kernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "omlx_row_exact_gemv", inputNames: ["x", "w"], outputNames: ["y"],
        source: RowExactGemvKernels.source,
        header: "#define UNROLL _Pragma(\"clang loop unroll(full)\")\n")

    /// `x @ weight.T` for a row-major `weight` [N, K], each row with the bits of
    /// its own one-row product. Nil for layouts the kernel does not cover.
    /// Launch counter for the trace, so a run can show the row-exact gemv fired.
    public nonisolated(unsafe) static var traceCount = 0

    public static func linear(weight: MLXArray, x: MLXArray) -> MLXArray? {
        let n = weight.dim(0), k = weight.dim(1)
        let rows = x.size / k
        guard isEnabled, weight.ndim == 2,
            weight.dtype == .bfloat16 || weight.dtype == .float16, x.dtype == weight.dtype,
            k % 128 == 0, k < 16 * n, n >= 4, rows > 1, rows <= maxRows
        else { return nil }
        let groups = (rows + 3) / 4
        let y = kernel(
            [x.reshaped([rows, k]), weight], template: [("T", x.dtype)],
            grid: (32, (n + 3) / 4, groups), threadGroup: (32, 8 / groups, groups),
            outputShapes: [[rows, n]], outputDTypes: [x.dtype]
        )[0]
        return y.reshaped(Array(x.shape.dropLast()) + [n])
    }
}
