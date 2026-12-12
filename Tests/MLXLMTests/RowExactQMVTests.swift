import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMCommon

/// Row-exact projections: every row of a multi-row call must equal the stock
/// one-row `quantizedMatmul` of the same weights, bit for bit (oMLX
/// `row_exact_qmv`).
@Test(.serialized)
func testRowExactQMVRowsMatchOneRowQuantizedMatmul() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let hidden = 512
    let n = 1024
    for bits in [4, 8] {
        for groupSize in [64, 128] {
            let q = quantized(
                MLXRandom.normal([n, hidden]).asType(.bfloat16), groupSize: groupSize, bits: bits)
            let linear = QuantizedLinear(
                weight: q.wq, scales: q.scales, biases: q.biases,
                groupSize: groupSize, bits: bits)
            let x = (MLXRandom.normal([16, hidden]) * 0.5).asType(.bfloat16)
            for rows in [1, 2, 5, 8, 16] {
                guard let out = RowExactQMV.linear(linear, x[0 ..< rows, 0...]) else {
                    // One row is the stock call already (oMLX `quantized_linear`
                    // returns `linear(x)` at rows <= 1).
                    #expect(rows == 1)
                    print("Q4-ROW-EXACT b\(bits)g\(groupSize) rows=\(rows) declinedByDesign")
                    continue
                }
                var equal = true
                for row in 0 ..< rows {
                    let one = quantizedMatmul(
                        x[row ..< (row + 1), 0...], linear.weight, scales: linear.scales,
                        biases: linear.biases, transpose: true, groupSize: groupSize, bits: bits)
                    eval(out, one)
                    if !MLX.arrayEqual(out[row, 0...].reshaped([n]), one.reshaped([n]))
                        .item(Bool.self)
                    {
                        equal = false
                    }
                }
                print("Q4-ROW-EXACT b\(bits)g\(groupSize) rows=\(rows) equal=\(equal)")
                #expect(equal)
            }
        }
    }
}

/// A group of same-input projections in one launch (oMLX
/// `quantized_linears_tiled`).
@Test(.serialized)
func testRowExactQMVTiledGroupMatchesSeparateCalls() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let hidden = 512
    let sizes = [1024, 512, 256, 256]
    let linears = sizes.map { size -> QuantizedLinear in
        let q = quantized(MLXRandom.normal([size, hidden]).asType(.bfloat16), groupSize: 64, bits: 4)
        return QuantizedLinear(
            weight: q.wq, scales: q.scales, biases: q.biases, groupSize: 64, bits: 4)
    }
    let x = (MLXRandom.normal([5, hidden]) * 0.5).asType(.bfloat16)
    guard let tiled = RowExactQMV.linearsTiled(linears, x, rowsPerGroup: 1, rps: 4) else {
        Issue.record("the group launch declined")
        return
    }
    for (index, linear) in linears.enumerated() {
        let n = sizes[index]
        let single = quantizedMatmul(
            x, linear.weight, scales: linear.scales, biases: linear.biases, transpose: true,
            groupSize: 64, bits: 4)
        eval(tiled[index], single)
        var equal = true
        for row in 0 ..< 5 {
            let one = quantizedMatmul(
                x[row ..< (row + 1), 0...], linear.weight, scales: linear.scales,
                biases: linear.biases, transpose: true, groupSize: 64, bits: 4)
            if !MLX.arrayEqual(tiled[index][row, 0...].reshaped([n]), one.reshaped([n]))
                .item(Bool.self)
            {
                equal = false
            }
        }
        print("Q4-ROW-EXACT-GROUP proj=\(index) n=\(n) vsBatched=\(MLX.arrayEqual(tiled[index], single).item(Bool.self)) rowsEqual=\(equal)")
        #expect(equal)
    }
}
