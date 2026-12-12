import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// oMLX `attn_fused` + `row_exact_qmv` against the composed attention on random
/// weights of the checkpoint's geometry, and a launch count comparison.
@Test(.serialized)
func testQwen4FusedAttentionMatchesComposedPath() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    var cfg = Qwen4ExpTextConfiguration()
    cfg.hiddenSize = 512
    cfg.attentionHeads = 8
    cfg.kvHeads = 2
    cfg.headDim = 256
    cfg.partialRotaryFactor = 0.25
    cfg.indexerBudget = 512
    cfg.indexerCompressRatio = 4
    cfg.ropeTheta = 1_000_000
    let attn = Qwen4ExpAttention(cfg)
    // Quantize the projections so the row-exact group launch applies, as on the
    // real 4-bit checkpoint. A root `Linear` is not swapped in place, so build
    // the quantized layers from the arrays.
    func quantizedCopy(_ linear: Linear) -> QuantizedLinear {
        let q = quantized(linear.weight.asType(.bfloat16), groupSize: 64, bits: 4)
        return QuantizedLinear(
            weight: q.wq, scales: q.scales, biases: q.biases, groupSize: 64, bits: 4)
    }
    attn.qProj = quantizedCopy(attn.qProj)
    attn.kProj = quantizedCopy(attn.kProj)
    attn.vProj = quantizedCopy(attn.vProj)
    attn.oProj = quantizedCopy(attn.oProj)
    attn.indexer.indexQkProj = quantizedCopy(attn.indexer.indexQkProj)

    let savedFused = Qwen4AttnFused.isEnabled
    let savedRowExact = RowExactQMV.isEnabled
    defer {
        Qwen4AttnFused.isEnabled = savedFused
        RowExactQMV.isEnabled = savedRowExact
    }

    let cache = QSAKVCache()
    // A short prefill so the cache is non-empty, then the two paths run on the
    // same starting state.
    _ = attn(
        (MLXRandom.normal([1, 32, cfg.hiddenSize]) * 0.5).asType(.bfloat16),
        mask: .causal, cache: cache, positionIds: nil)

    for rows in [1, 2, 5, 8, 16] {
        let x = (MLXRandom.normal([1, rows, cfg.hiddenSize]) * 0.5).asType(.bfloat16)
        guard let denseCache = cache.copy() as? QSAKVCache,
            let fusedCache = cache.copy() as? QSAKVCache
        else { Issue.record("no cache copy"); return }
        Qwen4AttnFused.isEnabled = false
        RowExactQMV.isEnabled = false
        let composed = attn(x, mask: .causal, cache: denseCache, positionIds: nil)
        Qwen4AttnFused.isEnabled = true
        RowExactQMV.isEnabled = true
        let selection = attn.indexer(x, cache: fusedCache, positionIds: nil)
        let fused = attn.fusedCall(
            x, selection: selection, mask: .causal, cache: fusedCache, positionIds: nil)
        guard let fused else {
            // A decline means one of the gates (GPU class, quantized layout, row
            // plan) refused; the composed path is the reference either way.
            print("Q4-ATTN-FUSED rows=\(rows) declined reason=\(Qwen4ExpAttention.lastDecline)")
            continue
        }
        eval(composed, fused)
        let reshaped = fused.reshaped(composed.shape)
        let maxDiff = abs(composed.asType(.float32) - reshaped.asType(.float32))
            .max().item(Float.self)
        let magnitude = abs(composed.asType(.float32)).max().item(Float.self)
        print("Q4-ATTN-FUSED rows=\(rows) maxDiff=\(maxDiff) absMax=\(magnitude)"
            + " equal=\(MLX.arrayEqual(composed, reshaped).item(Bool.self))")
        // Not bit-identical off a "d" GPU (different SDPA reduction order), but
        // the same attention within bf16 rounding.
        #expect(maxDiff <= max(magnitude * 0.05, 0.05))
    }
}
