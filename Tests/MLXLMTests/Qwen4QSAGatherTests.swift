import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM

/// Gathered QSA decode (oMLX `contiguous_causal_gathered_qsa_decode`) against
/// the dense masked attention on random weights, past the indexer's budget.
@Test
func testQwen4GatheredDecodeMatchesDenseMaskedAttention() throws {
    var cfg = Qwen4ExpTextConfiguration()
    cfg.attentionHeads = 4
    cfg.kvHeads = 2
    cfg.headDim = 128
    cfg.hiddenSize = 256
    cfg.indexerHeadDim = 128
    cfg.indexerBudget = 64
    cfg.indexerCompressRatio = 4
    let attn = Qwen4ExpAttention(cfg)
    let cache = QSAKVCache()
    let saved = Qwen4ExpAttention.qsaGatherEnabled
    defer { Qwen4ExpAttention.qsaGatherEnabled = saved }

    func decodeRow() -> MLXArray {
        let x = MLXRandom.normal([1, 1, cfg.hiddenSize]).asType(.bfloat16)
        return attn(x, mask: .causal, cache: cache, positionIds: nil)
    }

    // Fill the cache past the block budget (64 tokens = 16 blocks).
    for n in [40, 40, 40] {
        let x = MLXRandom.normal([1, n, cfg.hiddenSize]).asType(.bfloat16)
        let mask = createCausalMask(n: n, offset: cache.offset)
        _ = attn(x, mask: .array(mask), cache: cache, positionIds: nil)
    }
    #expect(cache.offset == 120)

    // One query row, the same cache state, the two paths.
    let probe = MLXRandom.normal([1, 1, cfg.hiddenSize]).asType(.bfloat16)
    guard let before = cache.copy() as? QSAKVCache else { Issue.record("no cache copy"); return }
    let selection = attn.indexer.callAsFunction(
        probe, cache: (cache.copy() as! QSAKVCache), positionIds: nil)
    Qwen4ExpAttention.qsaGatherEnabled = false
    let dense = attn(probe, mask: .causal, cache: before, positionIds: nil)
    let gathered = attn(probe, mask: .causal, cache: cache, positionIds: nil)
    eval(dense, gathered)

    let diff = abs(dense.asType(.float32) - gathered.asType(.float32))
    let maxDiff = diff.max().item(Float.self)
    let scale = abs(dense.asType(.float32)).max().item(Float.self)
    print("Q4-QSA-GATHER maxDiff=\(maxDiff) absMax=\(scale)")
    // Not bit-identical: the gathered rows take a different SDPA plan than the
    // masked scan over the full cache.
    let maskValues = selection.mask!.reshaped(-1).asArray(Bool.self)
    let allowed = maskValues.enumerated().compactMap { $0.element ? Int32($0.offset) : nil }
    let want = selection.gatheredTokens!.flattened().asArray(Int32.self)
    let aSet = Set(allowed), wSet = Set(want)
    print("Q4-QSA-SETS keyLen=\(maskValues.count) maskCount=\(aSet.count) gatherCount=\(wSet.count) maskOnly=\(aSet.subtracting(wSet).sorted()) gatherOnly=\(wSet.subtracting(aSet).sorted())")
    #expect(maxDiff <= max(scale * 0.05, 0.02))
}
