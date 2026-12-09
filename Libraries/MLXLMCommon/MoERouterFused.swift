// Fused MoE router for short Qwen MoE calls (decode and verify windows).
//
// Ported from oMLX `omlx/patches/qwen35_moe_router.py` (Apache-2.0,
// https://github.com/jundot/omlx). The Metal sources `_GEMV_ROWS_HEADER`,
// `_GEMV_SOURCE`, `_SOFTMAX_ROW_HEADER`, `_TOPK_SELECT_HEADER`,
// `_TOPK_STORE_HEADER`, `_SOFTMAX_TOPK_SOURCE` and `_SOFTMAX_TOPK_ROWS_SOURCE`
// are copied verbatim. They transcribe MLX 0.32 `gemv` (one row: BN 1, SM 1,
// SN 32, TN 4) and the precise block `softmax` (MIT, Copyright © 2023 Apple Inc.).
//
// Two launches replace the gate linear, softmax, argPartition, takeAlong and
// the top-k renormalize:
// 1. `router_gemv`: x @ W.T with one simdgroup per (expert, row), each row in
//    MLX's one-row gemv arithmetic (so a verify row equals its decode step).
// 2. `softmax_topk_rows`: per row, MLX's one-row precise softmax, top-k
//    (equal probabilities resolve to the highest index) and an fp32
//    renormalize with one final rounding. The selected set equals the composed
//    chain on the same logits. Scores can differ by about one bf16 ulp from the
//    composed `scores / scores.sum`, whose bf16 sum follows argPartition's order.

import Foundation
import MLX
import MLXNN

enum MoERouterFusedKernels {
    /// oMLX `_GEMV_ROWS_HEADER`.
    static let gemvRowsHeader = #"""
template <typename T, int K, int R>
METAL_FUNC void omlx_router_gemv_rows(
    const device T* mat, const device T* x, uint lane, thread float* result) {
  for (int r = 0; r < R; r++) {
    result[r] = 0;
  }
  for (int i = 0; i < K / 128; i++) {
    const int bn = int(lane) * 4 + i * 128;
    float v_coeff[4];
    for (int tn = 0; tn < 4; tn++) {
      v_coeff[tn] = static_cast<float>(x[bn + tn]);
    }
    for (int r = 0; r < R; r++) {
      T inter[4];
      for (int tn = 0; tn < 4; tn++) {
        inter[tn] = mat[r * K + bn + tn];
      }
      for (int tn = 0; tn < 4; tn++) {
        result[r] += inter[tn] * v_coeff[tn];
      }
    }
  }
  for (int r = 0; r < R; r++) {
    for (ushort sn = 16; sn >= 1; sn >>= 1) {
      result[r] += simd_shuffle_down(result[r], sn);
    }
  }
}
"""#

    /// oMLX `_GEMV_SOURCE`: one simdgroup per (expert, row).
    static let gemvSource = #"""
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG +
                  int(simdgroup_index_in_threadgroup);
    const int expert = s / M;
    const int m = s % M;
    float result[1];
    omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + m * K, lane, result);
    if (lane == 0) {
      y[m * N + expert] = static_cast<T>(result[0]);
    }
"""#

    /// oMLX `TOPK_HEADER` (`_TOPK_STORE_HEADER` + `_SOFTMAX_ROW_HEADER` + `_TOPK_SELECT_HEADER`).
    static let topkHeader = #"""
template <typename T, int K>
METAL_FUNC void omlx_router_topk_store(
    thread const float* sel_p, thread const uint* sel_i, uint lane,
    device uint32_t* indices, device T* scores) {
  if (lane == 0) {
    float total = 0.0f;
    for (uint j = 0; j < K; ++j) {
      total += sel_p[j];
    }
    float inv = 1.0f / total;
    for (uint j = 0; j < K; ++j) {
      indices[j] = sel_i[j];
      scores[j] = T(sel_p[j] * inv);
    }
  }
}

template <typename T, int NE>
METAL_FUNC void omlx_router_softmax_row(
    const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
    }
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; s++) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; i++) {
      m = (m < ld[s][i]) ? ld[s][i] : m;
    }
    m = simd_max(m);
    lane_max = int(lane) == s ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0;
  for (int s = 0; s < S; s++) {
    float n = 0;
    for (int i = 0; i < 4; i++) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = int(lane) == s ? n : lane_sum;
  }
  const float normalizer = 1 / simd_sum(lane_sum);
  for (int s = 0; s < S; s++) {
    for (int i = 0; i < 4; i++) {
      vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * normalizer));
    }
  }
}

template <typename T, int NE>
struct omlx_router_topk {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void select(
      thread const float* vals, thread bool* taken, uint lane, thread float& p, thread uint& i) {
    float best = -INFINITY;
    uint best_i = uint(NE);
    uint best_k = 0;
    for (uint k = 0; k < PER; ++k) {
      if (!taken[k] && vals[k] >= best) {
        best = vals[k];
        best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
        best_k = k;
      }
    }
    float gbest = simd_max(best);
    uint cand = (best == gbest) ? best_i : 0u;
    uint gbest_i = simd_max(cand);
    if (best == gbest && best_i == gbest_i) {
      taken[best_k] = true;
    }
    p = gbest;
    i = gbest_i;
  }

  static METAL_FUNC uint nth(const device T* logits, uint lane, int n) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float p;
    uint i = uint(NE);
    for (int j = 0; j <= n; ++j) {
      select(vals, taken, lane, p, i);
    }
    return i;
  }

  template <int K>
  static METAL_FUNC void write(
      const device T* logits, uint lane, device uint32_t* indices, device T* scores) {
    float vals[PER];
    omlx_router_softmax_row<T, NE>(logits, lane, vals);
    bool taken[PER];
    for (uint k = 0; k < PER; ++k) {
      taken[k] = false;
    }
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      select(vals, taken, lane, sel_p[j], sel_i[j]);
    }
    omlx_router_topk_store<T, K>(sel_p, sel_i, lane, indices, scores);
  }
};

template <int NE>
struct omlx_router_topk<bfloat16_t, NE> {
  enum : uint { PER = uint(NE) / 32 };

  static METAL_FUNC void keys(const device bfloat16_t* logits, uint lane, thread uint* key) {
    float vals[PER];
    omlx_router_softmax_row<bfloat16_t, NE>(logits, lane, vals);
    for (uint k = 0; k < PER; ++k) {
      const uint expert = ((k / 4) * 32 + lane) * 4 + (k % 4);
      key[k] = metal::isnan(vals[k])
          ? 0u
          : ((((as_type<uint>(vals[k]) >> 16) + 1u) << 16) | expert);
    }
  }

  // The lane's three largest keys below ``below`` in descending order (0:
  // none left).
  static METAL_FUNC void top3(thread const uint* key, uint below, thread uint* head) {
    uint a = 0u, b = 0u, c = 0u;
    for (uint k = 0; k < PER; ++k) {
      const uint v = key[k] < below ? key[k] : 0u;
      const bool ga = v > a, gb = v > b, gc = v > c;
      c = gb ? b : (gc ? v : c);
      b = ga ? a : (gb ? v : b);
      a = ga ? v : a;
    }
    head[0] = a;
    head[1] = b;
    head[2] = c;
  }

  // The next selection's key: the largest lane head. Its lane moves to its
  // next key, refilling its heads below the selection once all three are
  // taken.
  static METAL_FUNC uint step(thread const uint* key, thread uint* head, thread int& left) {
    const uint sel = simd_max(head[0]);
    if (sel != 0u && head[0] == sel) {
      head[0] = head[1];
      head[1] = head[2];
      head[2] = 0u;
      if (--left == 0) {
        top3(key, sel, head);
        left = 3;
      }
    }
    return sel;
  }

  static METAL_FUNC uint nth(const device bfloat16_t* logits, uint lane, int n) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    uint sel = 0u;
    for (int j = 0; j <= n; ++j) {
      sel = step(key, head, left);
    }
    return sel == 0u ? uint(NE) : (sel & 0xffffu);
  }

  template <int K>
  static METAL_FUNC void write(
      const device bfloat16_t* logits, uint lane, device uint32_t* indices,
      device bfloat16_t* scores) {
    uint key[PER];
    keys(logits, lane, key);
    uint head[3];
    top3(key, 0xffffffffu, head);
    int left = 3;
    float sel_p[K];
    uint sel_i[K];
    for (int j = 0; j < K; ++j) {
      const uint sel = step(key, head, left);
      sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
      sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
    }
    omlx_router_topk_store<bfloat16_t, K>(sel_p, sel_i, lane, indices, scores);
  }
};
"""#

    /// oMLX `_SOFTMAX_TOPK_SOURCE` (`softmax_topk_row`).
    static let softmaxTopkSource = #"""
    const uint lane = thread_position_in_threadgroup.x;
    omlx_router_topk<T, NE>::template write<K>(logits, lane, indices, scores);
"""#

    /// oMLX `_SOFTMAX_TOPK_ROWS_SOURCE` (`softmax_topk_rows`).
    static let softmaxTopkRowsSource = #"""
    const uint window_row = threadgroup_position_in_grid.y;
    const auto logits_row = logits + window_row * uint(NE);
    const auto indices_row = indices + window_row * uint(K);
    const auto scores_row = scores + window_row * uint(K);
    {
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;

    const uint lane = thread_position_in_threadgroup.x;
    omlx_router_topk<T, NE>::template write<K>(logits, lane, indices, scores);

    }
"""#
}

/// Fused gate linear + softmax + top-k + renormalize for 1..``maxRows`` rows
/// (oMLX `router_gemv` then `softmax_topk_row` / `softmax_topk_rows`).
/// `NOVAMLX_QWEN4_FUSED_ROUTER=0` turns it off.
public enum MoERouterFused {
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_FUSED_ROUTER"] != "0"

    public static let maxRows = 16
    static let gemvSimdgroups = 4  // oMLX _GEMV_SIMDGROUPS

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func cached(
        _ name: String, inputs: [String], outputs: [String], source: String, header: String
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: outputs, source: source, header: header)
        kernels[name] = built
        return built
    }

    /// oMLX `router_gemv` layout plus `softmax_topk_eligible` / `router_eligible`:
    /// a bias-free bf16/fp16 weight [N, K] with 64 < K < 16·N, K % 128 == 0,
    /// N % 128 == 0, N ≤ 4096, and x [rows, K] of the same dtype.
    public static func eligible(weight: MLXArray, x: MLXArray, topK: Int) -> Bool {
        guard isEnabled, weight.ndim == 2, x.ndim == 2,
              weight.dtype == .bfloat16 || weight.dtype == .float16, x.dtype == weight.dtype
        else { return false }
        let n = weight.dim(0), k = weight.dim(1), rows = x.dim(0)
        return x.dim(1) == k && rows >= 1 && rows <= maxRows && 64 < k && k < 16 * n
            && k % 128 == 0 && n % gemvSimdgroups == 0 && n % 128 == 0 && n <= 4096
            && topK >= 1 && topK <= n
    }

    /// oMLX `router_gemv`: x [rows, K] @ weight.T → [rows, N].
    public static func gemv(x: MLXArray, weight: MLXArray) -> MLXArray {
        let n = weight.dim(0), k = weight.dim(1), rows = x.dim(0)
        let kernel = cached(
            "omlx_qwen35_moe_router_gemv", inputs: ["x", "w"], outputs: ["y"],
            source: MoERouterFusedKernels.gemvSource, header: MoERouterFusedKernels.gemvRowsHeader)
        return kernel(
            [x, weight],
            template: [("T", weight.dtype), ("K", k), ("N", n), ("M", rows), ("NSG", gemvSimdgroups)],
            grid: (32, n * rows, 1), threadGroup: (32, gemvSimdgroups, 1),
            outputShapes: [[rows, n]], outputDTypes: [weight.dtype])[0]
    }

    /// oMLX `softmax_topk_row` (one row) / `softmax_topk_rows`: logits [rows, NE]
    /// → (indices [rows, topK] uint32, scores [rows, topK] in the logits dtype).
    public static func softmaxTopK(logits: MLXArray, topK: Int) -> (MLXArray, MLXArray) {
        let rows = logits.dim(0), ne = logits.dim(1)
        let one = rows == 1
        let kernel = cached(
            one ? "omlx_qwen35_moe_router_softmax_topk_row" : "omlx_qwen35_moe_router_softmax_topk_rows",
            inputs: ["logits"], outputs: ["indices", "scores"],
            source: one ? MoERouterFusedKernels.softmaxTopkSource : MoERouterFusedKernels.softmaxTopkRowsSource,
            header: MoERouterFusedKernels.topkHeader)
        let out = kernel(
            [logits], template: [("T", logits.dtype), ("NE", ne), ("K", topK)],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, topK], [rows, topK]], outputDTypes: [.uint32, logits.dtype])
        return (out[0], out[1])
    }

    /// Both launches; nil outside ``eligible(weight:x:topK:)``. Scores are renormalized.
    public static func route(x: MLXArray, weight: MLXArray, topK: Int) -> (inds: MLXArray, scores: MLXArray)? {
        guard eligible(weight: weight, x: x, topK: topK) else { return nil }
        let (i, s) = softmaxTopK(logits: gemv(x: x, weight: weight), topK: topK)
        return (i, s)
    }
}
