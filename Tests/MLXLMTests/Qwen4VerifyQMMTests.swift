import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLMCommon

/// oMLX's `sg8` verify kernels against stock `quantizedMatmul`. oMLX documents
/// that the lane-strided fp32 accumulation differs from qmm at bf16 tail-ULP
/// level, so the assertion is a tolerance and the numbers are printed.
@Test(.serialized)
func testQwen4VerifyQMMsg8MatchesStockQuantizedMatmul() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    // The kernels are off by default on this GPU; the test drives them directly.
    let savedQMM = Qwen4VerifyQMM.isEnabled
    let savedRowExact = RowExactQMV.isEnabled
    Qwen4VerifyQMM.isEnabled = true
    RowExactQMV.isEnabled = true
    defer { Qwen4VerifyQMM.isEnabled = savedQMM; RowExactQMV.isEnabled = savedRowExact }
    let k = 1024
    let n = 4096  // >= _MIN_MMA_ROUTE_N
    for bits in [4, 6] {
        let gateW = MLXRandom.normal([n, k]).asType(.bfloat16)
        let upW = MLXRandom.normal([n, k]).asType(.bfloat16)
        let gq = quantized(gateW, groupSize: 64, bits: bits)
        let uq = quantized(upW, groupSize: 64, bits: bits)
        let gate = QuantizedLinear(
            weight: gq.wq, scales: gq.scales, biases: gq.biases, groupSize: 64, bits: bits)
        let up = QuantizedLinear(
            weight: uq.wq, scales: uq.scales, biases: uq.biases, groupSize: 64, bits: bits)
        for m in [3, 4, 6, 7, 8] {
            let x = (MLXRandom.normal([m, k]) * 0.5).asType(.bfloat16)
            let want = quantizedMatmul(
                x, gate.weight, scales: gate.scales, biases: gate.biases, transpose: true,
                groupSize: 64, bits: bits)
            guard let got = Qwen4VerifyQMM.qmm(
                x, weight: gate.weight, scales: gate.scales, biases: gate.biases,
                groupSize: 64, bits: bits)
            else {
                print("Q4-VK-SG8 b\(bits) m=\(m) declined eligible=\(Qwen4VerifyQMM.sg8Eligible(m: m, k: k, n: n, bits: bits, groupSize: 64, dtype: .bfloat16))")
                #expect(m == 3)
                continue
            }
            eval(got, want)
            let diff = abs(got.asType(.float32) - want.asType(.float32)).max().item(Float.self)
            let scale = abs(want.asType(.float32)).max().item(Float.self)
            print("Q4-VK-SG8 b\(bits) m=\(m) maxDiff=\(diff) absMax=\(scale)")
            #expect(diff <= scale * 0.02)

            let wantSilu = { (a: MLXArray) in a / (1 + exp(-a.asType(.float32))).asType(a.dtype) }
            let upOut = quantizedMatmul(
                x, up.weight, scales: up.scales, biases: up.biases, transpose: true,
                groupSize: 64, bits: bits)
            let wantH = wantSilu(got) * upOut
            guard let fused = Qwen4VerifyQMM.swiglu(gate: gate, up: up, x: x) else {
                Issue.record("b\(bits) m=\(m): the fused swiglu declined")
                continue
            }
            eval(fused, wantH)
            let fdiff = abs(fused.asType(.float32) - wantH.asType(.float32)).max().item(Float.self)
            let fscale = abs(wantH.asType(.float32)).max().item(Float.self)
            print("Q4-VK-SG8-SWIGLU b\(bits) m=\(m) maxDiff=\(fdiff) absMax=\(fscale)")
            #expect(fdiff <= fscale * 0.02)
        }
    }
}

/// oMLX `vk_qmm` (split-K / msg): the verify-shape matmul against stock
/// `quantizedMatmul`. fp32 lane-strided accumulation differs from qmm at bf16
/// tail-ULP level, so the test prints the difference and asserts a tolerance.
@Test(.serialized)
func testQwen4VerifyQMMSplitKMatchesStockQuantizedMatmul() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let savedQMM = Qwen4VerifyQMM.isEnabled
    Qwen4VerifyQMM.isEnabled = true
    defer { Qwen4VerifyQMM.isEnabled = savedQMM }
    let k = 2048
    let n = 20480
    for bits in [4, 8] {
        let w = MLXRandom.normal([n, k]).asType(.bfloat16)
        let q = quantized(w, groupSize: 64, bits: bits)
        for m in [2, 3, 4, 6] {
            let x = (MLXRandom.normal([m, k]) * 0.25).asType(.bfloat16)
            let want = quantizedMatmul(
                x, q.wq, scales: q.scales, biases: q.biases, transpose: true, groupSize: 64,
                bits: bits)
            guard let got = Qwen4VerifyQMM.qmm(
                x, weight: q.wq, scales: q.scales, biases: q.biases, bits: bits, groupSize: 64)
            else {
                print("Q4-VK-QMM b\(bits) m=\(m) declined")
                #expect(m == 2)
                continue
            }
            eval(got, want)
            let diff = abs(got.asType(.float32) - want.asType(.float32)).max().item(Float.self)
            let magnitude = abs(want.asType(.float32)).max().item(Float.self)
            print("Q4-VK-QMM b\(bits) m=\(m) maxDiff=\(diff) absMax=\(magnitude)")
            #expect(diff <= magnitude * 0.02)
        }
    }
}

/// oMLX `vk_qmm_mma`: the 7..24-row tile kernel against stock
/// `quantizedMatmul`. Each simdgroup dequantizes its K chunk of a 16-column tile
/// once, so a batch of rows is one pass over the weights.
@Test(.serialized)
func testQwen4VerifyQMMMmaMatchesStockQuantizedMatmul() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let saved = Qwen4VerifyQMM.isEnabled
    Qwen4VerifyQMM.isEnabled = true
    defer { Qwen4VerifyQMM.isEnabled = saved }
    let k = 1024  // % (BK * NSG) == % 256
    let n = 4096  // >= _MIN_MMA_ROUTE_N
    for bits in [4, 8] {
        let w = MLXRandom.normal([n, k]).asType(.bfloat16)
        let q = quantized(w, groupSize: 64, bits: bits)
        for m in [6, 7, 8, 16, 24] {
            let x = (MLXRandom.normal([m, k]) * 0.25).asType(.bfloat16)
            let want = quantizedMatmul(
                x, q.wq, scales: q.scales, biases: q.biases, transpose: true, groupSize: 64,
                bits: bits)
            guard let got = Qwen4VerifyQMM.mma(
                x, weight: q.wq, scales: q.scales, biases: q.biases, bits: bits, groupSize: 64)
            else {
                print("Q4-VK-MMA b\(bits) m=\(m) declined")
                #expect(m == 6)
                continue
            }
            eval(got, want)
            let diff = abs(got.asType(.float32) - want.asType(.float32)).max().item(Float.self)
            let magnitude = abs(want.asType(.float32)).max().item(Float.self)
            print("Q4-VK-MMA b\(bits) m=\(m) maxDiff=\(diff) absMax=\(magnitude)")
            #expect(diff <= magnitude * 0.02)
        }
    }
}

/// oMLX `vk_group_sg8`: several projections of one input in a single launch must
/// equal each projection called on its own.
@Test(.serialized)
func testQwen4VerifyQMMGroupMatchesSeparateProjections() throws {
    Qwen4KernelTestGate.enter()
    defer { Qwen4KernelTestGate.leave() }
    let saved = Qwen4VerifyQMM.isEnabled
    Qwen4VerifyQMM.isEnabled = true
    defer { Qwen4VerifyQMM.isEnabled = saved }
    // The Qwen4-35B-A3B attention prologue geometry (hidden 2048; q 16*256*2, k/v
    // 2*256, index (4+1)*128), which is the tuple NovaMLX actually launches.
    let k = 2048  // K % (NSG * 64) == 0
    let sizes = [8192, 512, 512, 640]
    let linears = sizes.map { size -> QuantizedLinear in
        let q = quantized(MLXRandom.normal([size, k]).asType(.bfloat16), groupSize: 64, bits: 4)
        return QuantizedLinear(
            weight: q.wq, scales: q.scales, biases: q.biases, groupSize: 64, bits: 4)
    }
    for rows in [4, 6, 8] {
        let x = (MLXRandom.normal([rows, k]) * 0.25).asType(.bfloat16)
        guard let grouped = Qwen4VerifyQMM.sg8Group(linears, x) else {
            Issue.record("rows=\(rows): the group launch declined")
            continue
        }
        var allEqual = true
        for (index, linear) in linears.enumerated() {
            let want = quantizedMatmul(
                x, linear.weight, scales: linear.scales, biases: linear.biases, transpose: true,
                groupSize: 64, bits: 4)
            eval(grouped[index], want)
            let diff = abs(grouped[index].asType(.float32) - want.asType(.float32))
                .max().item(Float.self)
            let magnitude = abs(want.asType(.float32)).max().item(Float.self)
            print("Q4-VK-GROUP rows=\(rows) proj=\(index) maxDiff=\(diff) absMax=\(magnitude)")
            if diff > magnitude * 0.02 { allEqual = false }
        }
        #expect(allEqual)
    }
}
