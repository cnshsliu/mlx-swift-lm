import Foundation
import Testing
@testable import MLXLMCommon
import MLX
import MLXNN

/// oMLX `row_exact_gemv.py`: a row-major plain-`Linear` tile whose per-row product
/// equals the same product taken one row at a time. `row_exact_qmv` covers the
/// quantized banks; this covers the bf16 / fp16 ones that the fused attention
/// prologue and `o_proj` now route through.
@Suite("RowExactGemv Tests", .serialized)
struct RowExactGemvTests {

    /// oMLX `test_row_exact_gemv`: each tile row equals `x[i] @ W.T` alone.
    @Test("every tile row matches its own one-row product", arguments: [2, 3, 4, 7, 8, 16])
    func rowsMatchOneRowAtATime(rows: Int) throws {
        // Off means the whole path is inert, which is the default on this host
        // only through the env knob; a disabled run must not read as a failure.
        guard RowExactGemv.isEnabled else { return }
        // The kernel wants k % 128 == 0, k < 16n, n >= 4 and rows <= 16.
        let hidden = 512, out = 256
        let x = (MLXRandom.normal([rows, hidden]) * 0.05).asType(.bfloat16)
        let weight = (MLXRandom.normal([out, hidden]) * 0.05).asType(.bfloat16)
        guard let fused = RowExactGemv.linear(weight: weight, x: x) else {
            Issue.record("row_exact_gemv declined rows=\(rows), hidden=\(hidden)")
            return
        }
        for row in 0..<rows {
            let one = MLX.matmul(x[row ..< row + 1], weight.transposed())
            let diff = MLX.max(MLX.abs(fused[row ..< row + 1] - one)).item(Float.self)
            #expect(diff == 0, "row \(rows)-tile row \(row) differs by \(diff)")
        }
    }

    /// The gate is the safety property: a shape the kernel was not captured for
    /// must return nil rather than approximate, and a single row must stay on the
    /// ordinary path (oMLX only fires it for multi-row verifies).
    @Test("unsupported shapes decline instead of approximating")
    func unsupportedShapesDecline() {
        let hidden = 512
        let weight = (MLXRandom.normal([256, hidden]) * 0.05).asType(.bfloat16)
        let one = MLXRandom.normal([1, hidden]).asType(.bfloat16)
        #expect(RowExactGemv.linear(weight: weight, x: one) == nil)

        // k not a multiple of 128.
        let oddWeight = (MLXRandom.normal([256, 500]) * 0.05).asType(.bfloat16)
        let oddX = MLXRandom.normal([3, 500]).asType(.bfloat16)
        #expect(RowExactGemv.linear(weight: oddWeight, x: oddX) == nil)

        // rows past the captured ceiling.
        let wide = MLXRandom.normal([20, hidden]).asType(.bfloat16)
        #expect(RowExactGemv.linear(weight: weight, x: wide) == nil)
    }
}
