import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMCommon

/// oMLX `hc_fused.fused_forward(..., write=)`: the pending residual add applied
/// inside the norm launch must leave every output bit-identical to writing the
/// stream first and running the ordinary fused forward on it.
@Test(.serialized)
func testQwen4HyperConnectionDeferredWriteMatchesEagerWrite() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let hc = 4, hidden = 256, lowrank = 128, width = hc * hidden
    func qlinear(_ out: Int, _ inp: Int) -> QuantizedLinear {
        let q = quantized(MLXRandom.normal([out, inp]).asType(.bfloat16), groupSize: 64, bits: 4)
        return QuantizedLinear(
            weight: q.wq, scales: q.scales, biases: q.biases, groupSize: 64, bits: 4)
    }
    let down = qlinear(lowrank + hc, width)
    let up = qlinear(width, lowrank)
    guard let w = HyperConnectionFused.Weights(
        normWeight: MLXRandom.normal([width]).asType(.bfloat16), eps: 1e-6, down: down, up: up,
        hc: hc, hidden: hidden, lowrank: lowrank, injectFused: true)
    else { Issue.record("layout rejected"); return }

    let saved = HyperConnectionFused.isEnabled
    defer { HyperConnectionFused.isEnabled = saved }
    HyperConnectionFused.isEnabled = true

    for rows in [1, 2, 5] {
        let hyper = (MLXRandom.normal([1, rows, width]) * 0.5).asType(.bfloat16)
        let branch = (MLXRandom.normal([1, rows, hidden]) * 0.5).asType(.bfloat16)
        let gate = (MLXRandom.normal([1, rows, hc]) * 0.5).asType(.bfloat16)

        // Reference: the eager write, then the ordinary fused forward.
        let streams = branch.expandedDimensions(axis: 2)
            * gate.expandedDimensions(axis: -1)
        let written = hyper + streams.reshaped([1, rows, width])
        guard let eager = HyperConnectionFused.forward(w, written) else {
            Issue.record("rows=\(rows): the plain fused path declined"); continue
        }
        guard let deferred = HyperConnectionFused.forward(w, hyper, write: (branch, gate)) else {
            Issue.record("rows=\(rows): the write path declined"); continue
        }
        eval(eager.0, deferred.0, eager.1!, deferred.2!, written, deferred.1)
        let mixedDiff = abs(eager.0.asType(.float32) - deferred.0.asType(.float32))
            .max().item(Float.self)
        let injDiff = abs(eager.1!.asType(.float32) - deferred.2!.asType(.float32))
            .max().item(Float.self)
        let writeDiff = abs(written.asType(.float32) - deferred.1.asType(.float32))
            .max().item(Float.self)
        print("Q4-HC-WRITE rows=\(rows) mixed=\(mixedDiff) inject=\(injDiff) written=\(writeDiff)")
        #expect(mixedDiff == 0)
        #expect(injDiff == 0)
        #expect(writeDiff == 0)
    }
}
