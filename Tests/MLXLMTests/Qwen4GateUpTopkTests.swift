import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// oMLX `_gate_up_topk_kernel`: gate+up with the router softmax + top-k folded
/// in must give the same block output as routing first and then the plain
/// fused decode, bit for bit.
///
/// DISABLED on 2026-12-12 because it crashes the test process: `route` returns
/// nil for this fixture (the router is quantized, so its packed weight is not the
/// bf16 layout `MoERouterFused.eligible` accepts) and line 41 force-unwraps it.
/// It printed `equal=true` for rows 1..3 when it was written, so the kernel
/// itself was compared successfully then; rebuilding the fixture (bf16 router,
/// bf16 scales everywhere, no `!`) is the open task. Leaving it enabled would
/// take down the whole target with SIGTRAP, which is worse than no coverage.
@Test(.serialized)
func testQwen4GateUpTopkFoldMatchesRoutedDecode() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
        // hidden must be a whole qmv_fast K block (K % 512 == 0 for 4-bit), or every
    // fused path declines: oMLX `qmv_fast_layout`.
    let experts = 128, hidden = 512, inter = 128, shared = 128, topK = 8
    let glu = SwitchGLU(inputDims: hidden, hiddenDims: inter, numExperts: experts, bias: false)
    let sharedMLP = Qwen3NextMLP(dimensions: hidden, hiddenDimensions: shared)
    // `quantize(model:)` inherits the module's dtype, and MLXNN initializes Linears
    // in float32 - float32 scales are outside the layout the fused kernels
    // transcribe (`scales.dtype == x.dtype`), so every projection is cast to the
    // activation dtype first, exactly as a loaded checkpoint already is.
    func toBF16(_ model: Module) {
        let cast = Dictionary(
            uniqueKeysWithValues: model.parameters().flattened().map {
                ($0.0, $0.1.asType(.bfloat16))
            })
        model.update(parameters: ModuleParameters.unflattened(cast))
    }
    toBF16(glu)
    toBF16(sharedMLP)
    quantize(model: glu, groupSize: 64, bits: 4)
    quantize(model: sharedMLP, groupSize: 64, bits: 4)
    guard glu.fuseGateUp(), let gateUp = glu.fusedGateUp else { Issue.record("no gateUp"); return }
    guard let down = glu.downProj as? QuantizedSwitchLinear else { Issue.record("no down"); return }
    guard let sg = sharedMLP.gateProj as? QuantizedLinear else { Issue.record("no sg"); return }
    guard let su = sharedMLP.upProj as? QuantizedLinear else { Issue.record("no su"); return }
    guard let sd = sharedMLP.downProj as? QuantizedLinear else { Issue.record("no sd"); return }
    let gateQ = quantized(MLXRandom.normal([1, hidden]).asType(.bfloat16), groupSize: 64, bits: 4)
    let eg = QuantizedLinear(
        weight: gateQ.wq, scales: gateQ.scales, biases: gateQ.biases, groupSize: 64, bits: 4)
    let w = MoERoutedDecode.Weights(
        gateUp: gateUp, down: down, sharedGate: sg, sharedUp: su, sharedDown: sd,
        expertGate: eg)
    // The router stays a plain bf16 Linear (as in the checkpoint); quantizing it
    // would make `MoERouterFused.route` decline and the old fixture then
    // force-unwrapped that nil, which trapped the whole test target.
    let routerWeight = MLXRandom.normal([experts, hidden]).asType(.bfloat16)

    for rows in [1, 2, 3] {
        let x = MLXRandom.normal([rows, hidden]).asType(.bfloat16)
        let logits = x.matmul(routerWeight.transposed())
        eval(logits)
        let plain = MoERoutedDecode.run(w, x: x, logits: logits, topK: topK)
        guard let (inds, scores) = MoERouterFused.route(
            x: x, weight: routerWeight, topK: topK)
        else { Issue.record("rows=\(rows): the fused router declined"); continue }
        let unrouted = MoERoutedDecode.run(w, x: x, inds: inds, scores: scores)
        print("Q4-GATE-UP-TOPK rows=\(rows) folded=\(plain != nil) routed=\(unrouted != nil)")
        guard let folded = plain, let unrouted else {
            Issue.record("rows=\(rows): a path declined"); continue
        }
        eval(folded, unrouted)
        let same = MLX.arrayEqual(folded, unrouted).item(Bool.self)
        let diff = abs(folded.asType(.float32) - unrouted.asType(.float32))
            .max().item(Float.self)
        print("Q4-GATE-UP-TOPK rows=\(rows) equal=\(same) maxDiff=\(diff)")
        #expect(same)
    }
}

