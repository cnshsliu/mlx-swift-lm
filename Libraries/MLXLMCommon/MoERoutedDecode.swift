// Fused routed + shared experts for short Qwen MoE calls (decode and verify windows).
//
// Ported from oMLX `omlx/patches/qwen35_moe_routed_decode.py` (Apache-2.0,
// https://github.com/jundot/omlx). The Metal sources `rows`, `common`, the
// gate+up and down heads/bodies and the window heads are copied verbatim. They
// transcribe MLX 0.32.4 `qmv_fast` / `qmv`, `Sigmoid`, the compiled swiglu and
// `col_reduce_small` (MIT, Copyright © 2023 Apple Inc.), so each output equals
// the composed ops bit for bit.
//
// NovaMLX addition: `wideRows` transcribes MLX 0.32.4 `qmv_wide_impl` (affine,
// k_lanes 8) for one row at a time. MLX runs a 2..12-row `quantized_matmul`
// as `qmv_wide` on M3+ GPUs, so the shared expert of a verify window must use
// that arithmetic to match the composed path; oMLX's window kernels instead use
// one-token arithmetic for every row (its verifier is row-exact by design).
//
// Two launches after the router replace about fifteen:
// 1. gate+up with a SwiGLU epilogue for the selected experts and the shared
//    expert, plus the shared-expert gate row.
// 2. down with the combine: score-weighted sum of the experts plus
//    sigmoid(shared_gate) * shared.

import Foundation
import MLX
import MLXNN

enum MoERoutedDecodeKernels {
    /// oMLX `_ROWS`: rows of one mat-vec in MLX's qmv_fast (FAST) or qmv order.
    static let rows = #"""
template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  constexpr int in_vec_size_w = K * BYTES_PER_PACK / PACK_FACTOR;
  constexpr int in_vec_size_g = K / GS;
  const int lane_w = int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  const int lane_g = int(simd_lid) / SCALE_STEP_PER_THREAD;
  wa += row_a * in_vec_size_w + lane_w;
  sa += row_a * in_vec_size_g + lane_g;
  ba += row_a * in_vec_size_g + lane_g;
  wb += row_b * in_vec_size_w + lane_w;
  sb += row_b * in_vec_size_g + lane_g;
  bb += row_b * in_vec_size_g + lane_g;
  x += int(simd_lid) * VALUES_PER_THREAD;

  float x_thread[VALUES_PER_THREAD];
  for (int row = 0; row < NA + NB; row++) {
    result[row] = 0;
  }
  int k = 0;
  for (; k < (FAST ? K : K - BLOCK_SIZE); k += BLOCK_SIZE) {
    float sum = load_vector<T>(x, x_thread);
    for (int row = 0; row < NA + NB; row++) {
      const bool a = row < NA;
      const int r = a ? row : row - NA;
      const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
      float s = (a ? sa : sb)[r * in_vec_size_g];
      float b = (a ? ba : bb)[r * in_vec_size_g];
      result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
    }
    wa += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    wb += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sa += BLOCK_SIZE / GS;
    ba += BLOCK_SIZE / GS;
    sb += BLOCK_SIZE / GS;
    bb += BLOCK_SIZE / GS;
    x += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      float sum = load_vector_safe<T>(x, x_thread, remaining);
      for (int row = 0; row < NA + NB; row++) {
        const bool a = row < NA;
        const int r = a ? row : row - NA;
        const device uint8_t* wl = (a ? wa : wb) + r * in_vec_size_w;
        float s = (a ? sa : sb)[r * in_vec_size_g];
        float b = (a ? ba : bb)[r * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
      }
    }
  }
  for (int row = 0; row < NA + NB; row++) {
    result[row] = simd_sum(result[row]);
  }
}
"""#

    /// oMLX `_COMMON`: MLX Sigmoid and the compiled swiglu epilogue.
    static let common = #"""
using namespace metal;

// MLX 0.32.3 Sigmoid, evaluated in T as the compiled swiglu does.
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

// swiglu(gate, up) of the compiled mlx-vlm activation: both rounded to T,
// silu(gate) = gate * sigmoid(gate), then times up, each op in T.
template <typename T, int RPS>
METAL_FUNC void swiglu_store(thread const float* result, device T* yp, uint simd_lid) {
  if (simd_lid == 0) {
    for (int row = 0; row < RPS; row++) {
      T g = static_cast<T>(result[row]);
      T u = static_cast<T>(result[row + RPS]);
      T t = g * omlx_mlx_sigmoid<T>(g);
      yp[row] = t * u;
    }
  }
}
"""#

    /// oMLX `_GATE_UP_HEAD`: Gate+up launch head (one token).
    static let gateUpHead = #"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    int b = int(threadgroup_position_in_grid.y);
    float result[2 * RPS];
"""#

    /// oMLX `_GATE_UP_SHARED`: Shared-expert gate row and shared gate+up blocks.
    static let gateUpShared = #"""
    if (b == 0) {
      // shared_expert_gate: MLX's qmv for its one output row. First in the
      // grid, so its serial K walk overlaps the expert blocks.
      if (simd_gid == 0) {
        gt::qmv_rows<T, K, 1, 0>(
            (const device uint8_t*)g_w, g_s, g_b, 0,
            (const device uint8_t*)g_w, g_s, g_b, 0,
            x, simd_lid, result);
        if (simd_lid == 0) {
          y[TOPK * NI + NS] = static_cast<T>(result[0]);
        }
      }
      return;
    }
    if (b <= NS / ROWS) {
      const int out_row = (b - 1) * ROWS + int(simd_gid) * RPS;
      st::qmv_rows<T, K, RPS, RPS>(
          (const device uint8_t*)sg_w, sg_s, sg_b, out_row,
          (const device uint8_t*)su_w, su_s, su_b, out_row,
          x, simd_lid, result);
      swiglu_store<T, RPS>(result, y + TOPK * NI + out_row, simd_lid);
      return;
    }
    b -= 1 + NS / ROWS;
"""#

    /// oMLX `_GATE_UP_ROUTED`: Routed expert gate+up blocks.
    static let gateUpRouted = #"""
    const int slot = b / (NI / ROWS);
    const int out_row = (b % (NI / ROWS)) * ROWS + int(simd_gid) * RPS;
    const size_t expert = size_t(rhs[slot]);
    rt::qmv_rows<T, K, RPS, RPS>(
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + out_row,
        (const device uint8_t*)w, scales, biases, expert * (2 * NI) + NI + out_row,
        x, simd_lid, result);
    swiglu_store<T, RPS>(result, y + size_t(slot) * NI + out_row, simd_lid);
"""#

    /// oMLX `_DOWN_HEAD`: Down/combine launch head (one token).
    static let downHead = #"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = int(tid.y) * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
"""#

    /// oMLX `_DOWN_SHARED_ROWS`: Shared-expert down rows (simdgroup TOPK).
    static let downSharedRows = #"""
    if (slot == TOPK) {
      sd::qmv_rows<T, KS, RPS, 0>(
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          (const device uint8_t*)sd_w, sd_s, sd_b, out_row,
          x + TOPK * K, simd_lid, result);
    } else
"""#

    /// oMLX `_DOWN_TAIL`: Routed down rows, then the combine.
    static let downTail = #"""
    {
      const size_t expert = size_t(rhs[slot]);
      rd::qmv_rows<T, K, RPS, 0>(
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          (const device uint8_t*)w, scales, biases, expert * N + out_row,
          x + slot * K, simd_lid, result);
    }
    if (simd_lid == 0) {
      for (int row = 0; row < RPS; row++) {
        part[slot * RPS + row] = static_cast<T>(result[row]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && int(simd_lid) < RPS) {
      // fused_moe_combine's arithmetic: each product and each add rounds to
      // T; the k-sum is MLX's one-row col_reduce_small (lane j % 8 folds
      // rows j, j + 8 onto +0, then lanes 1..7 add onto lane 0 in order).
      const int h = out_row + int(simd_lid);
      T lane[8];
      for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
      }
      for (int j = 0; j < TOPK; ++j) {
        const T p = T(float(part[j * RPS + int(simd_lid)]) * float(scores[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
      }
      T acc = lane[0];
      for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
      }
      T sg;
      if constexpr (metal::is_same<T, half>::value) {
        sg = omlx_mlx_sigmoid<T>(GATE_VALUE);
      } else {
        const float g = float(GATE_VALUE);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T sy = T(metal::precise::divide(1.0f, float(e)));
        sg = g < 0.0f ? sy : T(1.0f - float(sy));
      }
      const T sh = T(float(sg) * float(SHARED_VALUE));
      y[h] = T(float(acc) + float(sh));
    }
"""#

    /// oMLX `_GATE_UP_WINDOW_HEAD`: Verify-window gate+up head: row window_row of M.
    static let gateUpWindowHead = #"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto rhs_row = rhs + window_row * TOPK;
    const auto y_row = y + window_row * (TOPK * NI + NS + 1);
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto y = y_row;
"""#

    /// oMLX `_GATE_UP_TOPK_HEAD`: gate+up with the router softmax + top-k
    /// folded in. Block 0's first simdgroup selects; the rest never read `rhs`,
    /// they read the logits through `omlx_router_topk::nth`.
    static let gateUpTopkHead = #"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int ROWS = NSG * RPS;
    const int window_row = int(threadgroup_position_in_grid.y) % M;
    int b = int(threadgroup_position_in_grid.y) / M;
    float result[2 * RPS];
    const auto x_row = x + window_row * K;
    const auto logits_row = logits + window_row * NE;
    const auto indices_row = indices + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * YW;
    {
    const auto x = x_row;
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;
    const auto y = y_row;
    if (b == 0 && simd_gid == 1) {
      omlx_router_topk<T, NE>::template write<TOPK>(logits, simd_lid, indices, scores);
      return;
    }
"""#

    /// oMLX `_GATE_UP_TOPK_UNSHARED`: without a folded shared expert the first
    /// block only selects.
    static let gateUpTopkUnshared = #"""
    if (b == 0) {
      return;
    }
    b -= 1;
"""#

    /// oMLX `_DOWN_WINDOW_HEAD`: Verify-window down/combine head.
    static let downWindowHead = #"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int window_row = int(tid.y) % M;
    const int out_row = int(tid.y) / M * RPS;
    const int slot = int(simd_gid);
    threadgroup T part[NPART * RPS];
    float result[RPS];
    const auto x_row = x + window_row * (TOPK * K + KS + 1);
    const auto rhs_row = rhs + window_row * TOPK;
    const auto scores_row = scores + window_row * TOPK;
    const auto y_row = y + window_row * N;
    {
    const auto x = x_row;
    const auto rhs = rhs_row;
    const auto scores = scores_row;
    const auto y = y_row;
"""#

    /// NovaMLX: MLX 0.32.4 `qmv_wide_impl` (affine, k_lanes 8, `dequantize` in
    /// 8-value sub-chunks) behind the `qmv_rows` signature. MLX runs a 2..12-row
    /// `quantized_matmul` this way on M3+ GPUs, so each row here equals that
    /// row of the composed shared expert. Lanes 8·j .. 8·j+7 reduce row base+j;
    /// the final `simd_shuffle` only moves each row's sum to lane 0.
    static let wideRows = #"""
inline void wide_dequantize(
    const device uint8_t* w, float scale, float bias, thread float* w_local) {
  const float s = float(scale);
  const float b = float(bias);
  if (BITS == 4) {
    float sc[2] = {s, s / 16.0f};
    for (int i = 0; i < 4; i++) {
      w_local[2 * i] = static_cast<float>(sc[0] * (w[i] & 0x0f) + b);
      w_local[2 * i + 1] = static_cast<float>(sc[1] * (w[i] & 0xf0) + b);
    }
  } else if (BITS == 8) {
    for (int i = 0; i < 8; i++) {
      w_local[i] = static_cast<float>(s * w[i] + b);
    }
  }
}

template <typename T, int K, int NA, int NB>
METAL_FUNC void qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint simd_lid,
    thread float* result) {
  static_assert(BITS == 4 || BITS == 8, "wide rows transcribe 4 and 8 bits");
  constexpr int K_LANES = 8;
  constexpr int ROWS_PER_SIMD = SIMD_SIZE / K_LANES;
  constexpr int SUB = 8;
  constexpr int in_vec_size_w = K * BITS / 8;
  constexpr int in_vec_size_g = K / GS;
  const int k_lane = int(simd_lid) % K_LANES;
  const int sg_row = int(simd_lid) / K_LANES;
  for (int base = 0; base < NA + NB; base += ROWS_PER_SIMD) {
    const int row = min(base + sg_row, NA + NB - 1);
    const bool a = row < NA;
    const size_t r = (a ? row_a : row_b) + size_t(a ? row : row - NA);
    const device uint8_t* wrow = (a ? wa : wb) + r * in_vec_size_w;
    const device T* srow = (a ? sa : sb) + r * in_vec_size_g;
    const device T* brow = (a ? ba : bb) + r * in_vec_size_g;
    float acc_row = 0;
    for (int g = k_lane; g < in_vec_size_g; g += K_LANES) {
      float scale = srow[g];
      float bias = brow[g];
      for (int sc = 0; sc < GS / SUB; sc++) {
        const int k0 = g * GS + sc * SUB;
        float w_dq[SUB];
        wide_dequantize(wrow + k0 * BITS / 8, scale, bias, w_dq);
        const device T* xc = x + k0;
        float acc = 0;
        for (int i = 0; i < SUB; i++) {
          acc += static_cast<float>(xc[i]) * w_dq[i];
        }
        acc_row += acc;
      }
    }
    acc_row += simd_shuffle_down(acc_row, 4);
    acc_row += simd_shuffle_down(acc_row, 2);
    acc_row += simd_shuffle_down(acc_row, 1);
    for (int j = 0; j < ROWS_PER_SIMD; j++) {
      const float v = simd_shuffle(acc_row, ushort(j * K_LANES));
      if (base + j < NA + NB) {
        result[base + j] = v;
      }
    }
  }
}
"""#
}

/// Two-launch routed + shared experts for 1..``maxRows`` rows (oMLX
/// `routed_decode`, `routed_window`). `NOVAMLX_QWEN4_FUSED_MOE=0` turns it off.
public enum MoERoutedDecode {
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_FUSED_MOE"] != "0"

    /// oMLX `WINDOW_MAX_ROWS`. Fewer rows run when MLX's composed shared expert
    /// would leave the vector kernels earlier (see ``sharedFormat(rows:k:n:bits:groupSize:)``).
    public static let maxRows = 16

    /// Top-k widths whose k-sum order in the combine matches MLX's `col_reduce_small`.
    static let topKs: Set<Int> = [8, 10]
    static let gateUpRows = 2  // oMLX _GATE_UP_ROWS
    static let gateUpSimdgroups = 2  // oMLX _GATE_UP_SIMDGROUPS

    /// One weight format: qmv_fast / qmv (one-token arithmetic) or qmv_wide.
    struct Format: Hashable {
        let bits: Int
        let groupSize: Int
        let fast: Bool
        var wide = false

        var name: String { "b\(bits)g\(groupSize)\(wide ? "w" : (fast ? "f" : "s"))" }

        func header(_ namespace: String) -> String {
            let qmv = MoEVerifyGatherKernels.header
                .replacingOccurrences(of: "__BITS__", with: String(bits))
                .replacingOccurrences(of: "__GS__", with: String(groupSize))
                .replacingOccurrences(of: "__FAST__", with: fast ? "1" : "0")
            let rows = wide ? MoERoutedDecodeKernels.wideRows : MoERoutedDecodeKernels.rows
            return "namespace \(namespace) {\n\(qmv)\n\(rows)\n}  // namespace \(namespace)\n"
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func cached(
        _ name: String, inputs: [String], source: String, header: () -> String,
        outputs: [String] = ["y"]
    ) -> MLXFast.MLXFastKernel {
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let built = MLXFast.metalKernel(
            name: name, inputNames: inputs, outputNames: outputs, source: source, header: header())
        kernels[name] = built
        return built
    }

    static let gateUpInputs = [
        "x", "w", "scales", "biases", "rhs",
        "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b",
    ]
    static let downInputs = ["x", "w", "scales", "biases", "sd_w", "sd_s", "sd_b", "rhs", "scores"]

    /// oMLX `_gate_up_kernel` (shared folded) and `_gate_up_window_kernel`.
    static func gateUpKernel(routed: Format, shared: Format, gate: Format, window: Bool)
        -> MLXFast.MLXFastKernel
    {
        let K = MoERoutedDecodeKernels.self
        let name = "nova_qwen_moe_gate_up_\(window ? "window" : "decode")_\(routed.name)"
            + "_shared_\(shared.name)_gate_\(gate.name)"
        let source = window
            ? K.gateUpWindowHead + K.gateUpShared + K.gateUpRouted + "    }\n"
            : K.gateUpHead + K.gateUpShared + K.gateUpRouted
        return cached(name, inputs: gateUpInputs, source: source) {
            K.common + routed.header("rt") + shared.header("st") + gate.header("gt")
        }
    }

    /// oMLX `_gate_up_topk_kernel`: gate+up (plus the shared expert and its
    /// gate) with the router softmax + top-k of `logits` folded in, so gate+up,
    /// indices and scores come out of one launch.
    static func gateUpTopkKernel(routed: Format, shared: Format, gate: Format)
        -> MLXFast.MLXFastKernel
    {
        let K = MoERoutedDecodeKernels.self
        let topkRouted = K.gateUpRouted.replacingOccurrences(
            of: "size_t(rhs[slot])",
            with: "size_t(omlx_router_topk<T, NE>::nth(logits, simd_lid, slot))")
        let source = K.gateUpTopkHead + K.gateUpShared + topkRouted + "    }\n"
        return cached(
            "nova_qwen_moe_gate_up_topk_\(routed.name)_shared_\(shared.name)_gate_\(gate.name)",
            // oMLX's `_gate_up_topk_kernel` has no `rhs`; the routing is read
            // out of `logits` inside the launch. The order here matches what
            // `run(_:x:logits:topK:)` passes.
            inputs: ["x", "w", "scales", "biases", "logits",
                     "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "g_w", "g_s", "g_b"],
            source: source,
            header: {
                K.common + "\n" + MoERouterFusedKernels.topkHeader + "\n" + routed.header("rt")
                    + shared.header("st") + gate.header("gt")
            },
            outputs: ["y", "indices", "scores"])
    }

    /// oMLX `_down_kernel` (shared folded) and `_down_window_kernel`.
    static func downKernel(routed: Format, shared: Format, window: Bool) -> MLXFast.MLXFastKernel {
        let K = MoERoutedDecodeKernels.self
        let name = "nova_qwen_moe_down_combine_\(window ? "window" : "decode")_\(routed.name)"
            + "_shared_\(shared.name)"
        let tail = K.downTail
            .replacingOccurrences(of: "SHARED_VALUE", with: "part[TOPK * RPS + int(simd_lid)]")
            .replacingOccurrences(of: "GATE_VALUE", with: "x[TOPK * K + KS]")
        let source = window
            ? K.downWindowHead + K.downSharedRows + tail + "    }\n"
            : K.downHead + K.downSharedRows + tail
        return cached(name, inputs: downInputs, source: source) {
            K.common + routed.header("rd") + shared.header("sd")
        }
    }

    // MARK: - MLX dispatch rules (0.32.4 `quantized.cpp`)

    /// MLX's device architecture generation and size letter (`Device::Device`).
    static let architecture: (gen: Int, size: Character) = {
        var arch = ProcessInfo.processInfo.environment["MLX_METAL_GPU_ARCH"] ?? ""
        if arch.isEmpty { arch = GPU.deviceInfo().architecture }
        let chars = Array(arch)
        guard chars.count >= 3 else { return (0, chars.last ?? " ") }
        let tens = chars[chars.count - 3].wholeNumberValue ?? 0
        let ones = chars[chars.count - 2].wholeNumberValue ?? 0
        return (tens * 10 + ones, chars[chars.count - 1])
    }()

    /// `is_nax_available`: macOS 26.2+ and gen 17 (18 on phones).
    static let isNax: Bool = {
        guard #available(macOS 26.2, iOS 26.2, *) else { return false }
        return architecture.gen >= (architecture.size == "p" ? 18 : 17)
    }()

    /// `get_qmv_batch_limit(D, O)`: from this many rows MLX leaves the vector kernels.
    static func qmvBatchLimit(d: Int, o: Int) -> Int {
        let (gen, size) = architecture
        let small = d <= 2048 && o <= 2048, mid = d <= 4096 && o <= 4096
        if gen >= 17 && size != "d" { return small ? 33 : (mid ? 25 : 13) }
        if gen >= 15 && size != "d" { return small ? 13 : (mid ? 15 : 13) }
        if gen >= 13 {
            if size == "d" { return small ? 32 : (mid ? 18 : 12) }
            return small ? 14 : (mid ? 10 : ((gen == 13 && size == "s") ? 7 : 6))
        }
        if size == "d" { return small ? 32 : (mid ? 18 : 12) }
        return small ? 18 : (mid ? 12 : 10)
    }

    /// Smallest row count `use_qmv_mma` takes for a non-batched [N, K] affine layer.
    static func qmvMmaMinRows(k: Int, n: Int, bits: Int) -> Int {
        let minRows = isNax ? 6 : (architecture.gen >= 15 ? 4 : 3)
        guard k % 128 == 0 else { return .max }
        let takes: Bool
        if isNax {
            takes = bits >= 3 && bits != 7 && n >= 512 && k >= 1024 && n % 32 == 0
        } else if architecture.size == "d" {
            takes = false
        } else {
            takes = (bits == 4 || bits == 8) && n >= 512 && k >= 512 && n * k >= (1 << 21) && n % 16 == 0
        }
        return takes ? minRows : .max
    }

    /// `use_qmv_wide` for affine weights.
    static var usesQmvWide: Bool { architecture.gen >= 15 }

    /// Rows up to which a composed `quantized_matmul` on an [N, K] layer stays on
    /// `qmv` / `qmv_wide` (no `qmv_quad`, `qmv_mma`, `qmm`).
    static func vectorMaxRows(k: Int, n: Int, bits: Int) -> Int {
        if k == 128 || k == 64 { return 0 }  // qmv_quad
        return min(qmvBatchLimit(d: k, o: n), qmvMmaMinRows(k: k, n: n, bits: bits)) - 1
    }
}

// MARK: - Plan and launches (oMLX `_build_plan`, `routed_decode`, `routed_window`)

extension MoERoutedDecode {
    /// Weights of one MoE block in the layout the kernels read.
    public struct Weights {
        public let gateUp: QuantizedSwitchLinear  // [E, 2·I, H], gate rows then up rows
        public let down: QuantizedSwitchLinear  // [E, H, I]
        public let sharedGate: QuantizedLinear  // [S, H]
        public let sharedUp: QuantizedLinear  // [S, H]
        public let sharedDown: QuantizedLinear  // [H, S]
        public let expertGate: QuantizedLinear  // shared_expert_gate [1, H]

        public init(
            gateUp: QuantizedSwitchLinear, down: QuantizedSwitchLinear,
            sharedGate: QuantizedLinear, sharedUp: QuantizedLinear, sharedDown: QuantizedLinear,
            expertGate: QuantizedLinear
        ) {
            self.gateUp = gateUp
            self.down = down
            self.sharedGate = sharedGate
            self.sharedUp = sharedUp
            self.sharedDown = sharedDown
            self.expertGate = expertGate
        }
    }

    static let supportedBits: Set<Int> = [4, 8]
    static let supportedGroups: Set<Int> = [32, 64, 128]

    private static func ok(_ bits: Int, _ group: Int, _ mode: QuantizationMode, _ s: MLXArray, _ b: MLXArray?, _ dtype: DType) -> Bool {
        mode == .affine && supportedBits.contains(bits) && supportedGroups.contains(group)
            && s.dtype == dtype && b?.dtype == dtype
    }

    /// Format of a [N, K] (or [E, N, K]) affine layer as MLX's one-row mat-vec runs it.
    private static func format(bits: Int, group: Int, k: Int, n: Int, gathered: Bool) -> Format {
        Format(bits: bits, groupSize: group,
               fast: MoEVerifyGather.qmvFastLayout(k: k, n: n, bits: bits, gathered: gathered))
    }
}

extension MoERoutedDecode {
    /// Combined MoE output `[rows, H]` for `x` `[rows, H]`, routing `inds`
    /// `[rows, topK]` (uint32) and `scores` `[rows, topK]` (activation dtype):
    /// `Σ_k scores·expert_k(x) + sigmoid(expert_gate(x))·shared(x)` in two
    /// launches. Each row uses one-token arithmetic (oMLX's row-exact verify),
    /// so a verify row equals the decode step of that token bit for bit.
    /// Returns nil when the weights fall outside the kernels' layout.
    /// The fused layout of one call: the formats, the operands and the geometry
    /// both launches need. Nil outside what the kernels transcribe.
    private struct Plan {
        let w: Weights
        let dtype: DType
        let rows: Int
        let topK: Int
        let hidden: Int
        let inter: Int
        let width: Int
        let gateUpFormats: (routed: Format, shared: Format, gate: Format)
        let downFormats: (routed: Format, shared: Format)
        let gateUpOperands: [MLXArray]
        let downOperands: [MLXArray]
        let gateUpTemplate: [(String, any KernelTemplateArg)]
        let downTemplate: [(String, any KernelTemplateArg)]
        let blocks: Int  // gate+up blocks per row
        let perRow: Int  // gate+up output width per row
        let window: Bool
        let rps: Int
    }

    private static func plan(_ w: Weights, x: MLXArray, topK: Int) -> Plan? {
        let dtype = x.dtype
        let rows = x.dim(0)
        guard isEnabled, dtype == .bfloat16 || dtype == .float16, x.ndim == 2,
              rows >= 1, rows <= maxRows, topKs.contains(topK),
              let gub = w.gateUp.biases, let db = w.down.biases,
              let sgb = w.sharedGate.biases, let sub = w.sharedUp.biases,
              let sdb = w.sharedDown.biases, let egb = w.expertGate.biases,
              ok(w.gateUp.bits, w.gateUp.groupSize, w.gateUp.mode, w.gateUp.scales, gub, dtype),
              ok(w.down.bits, w.down.groupSize, w.down.mode, w.down.scales, db, dtype),
              ok(w.sharedGate.bits, w.sharedGate.groupSize, w.sharedGate.mode, w.sharedGate.scales, sgb, dtype),
              ok(w.sharedUp.bits, w.sharedUp.groupSize, w.sharedUp.mode, w.sharedUp.scales, sub, dtype),
              ok(w.sharedDown.bits, w.sharedDown.groupSize, w.sharedDown.mode, w.sharedDown.scales, sdb, dtype),
              ok(w.expertGate.bits, w.expertGate.groupSize, w.expertGate.mode, w.expertGate.scales, egb, dtype)
        else { return nil }
        let hidden = x.dim(1)
        let inter = w.down.weight.dim(-1) * 32 / w.down.bits
        let width = w.sharedGate.weight.dim(0)
        let rowsPerBlock = gateUpRows * gateUpSimdgroups
        guard w.gateUp.weight.dim(-2) == 2 * inter, w.down.weight.dim(-2) == hidden,
              w.sharedUp.weight.dim(0) == width, w.sharedDown.weight.dim(0) == hidden,
              w.expertGate.weight.dim(0) == 1,
              w.sharedGate.bits == w.sharedUp.bits, w.sharedGate.groupSize == w.sharedUp.groupSize,
              width % rowsPerBlock == 0, inter % rowsPerBlock == 0
        else { return nil }
        let guFmt = format(bits: w.gateUp.bits, group: w.gateUp.groupSize, k: hidden, n: 2 * inter, gathered: true)
        let dFmt = format(bits: w.down.bits, group: w.down.groupSize, k: inter, n: hidden, gathered: true)
        let sguFmt = format(bits: w.sharedGate.bits, group: w.sharedGate.groupSize, k: hidden, n: width, gathered: false)
        let sdFmt = format(bits: w.sharedDown.bits, group: w.sharedDown.groupSize, k: width, n: hidden, gathered: false)
        let gFmt = format(bits: w.expertGate.bits, group: w.expertGate.groupSize, k: hidden, n: 1, gathered: false)
        guard guFmt.fast else { return nil }
        let window = rows > 1
        var guTemplate: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("K", hidden), ("NI", inter), ("RPS", gateUpRows),
            ("NSG", gateUpSimdgroups), ("TOPK", topK), ("NS", width),
        ]
        if window { guTemplate.append(("M", rows)) }
        var dTemplate: [(String, any KernelTemplateArg)] = [
            ("T", dtype), ("K", inter), ("N", hidden), ("TOPK", topK),
            ("KS", width), ("NPART", topK + 1), ("RPS", rows == 1 ? 2 : 4),
        ]
        if window { dTemplate.append(("M", rows)) }
        return Plan(
            w: w, dtype: dtype, rows: rows, topK: topK, hidden: hidden, inter: inter, width: width,
            gateUpFormats: (guFmt, sguFmt, gFmt), downFormats: (dFmt, sdFmt),
            gateUpOperands: [
                w.gateUp.weight, w.gateUp.scales, gub, w.sharedGate.weight, w.sharedGate.scales, sgb,
                w.sharedUp.weight, w.sharedUp.scales, sub, w.expertGate.weight, w.expertGate.scales, egb,
            ],
            downOperands: [w.down.weight, w.down.scales, db, w.sharedDown.weight, w.sharedDown.scales, sdb],
            gateUpTemplate: guTemplate, downTemplate: dTemplate,
            blocks: 1 + width / rowsPerBlock + topK * inter / rowsPerBlock,
            perRow: topK * inter + width + 1, window: window, rps: rows == 1 ? 2 : 4)
    }

    /// Gate+up and the down/combine of one call from `plan`, given the routing
    /// (`inds` [rows, top-k] and `scores` [rows, top-k]).
    private static func compose(_ p: Plan, x: MLXArray, inds: MLXArray, scores: MLXArray)
        -> MLXArray
    {
        let gateUp = gateUpKernel(
            routed: p.gateUpFormats.routed, shared: p.gateUpFormats.shared,
            gate: p.gateUpFormats.gate, window: p.window)
        let down = downKernel(
            routed: p.downFormats.routed, shared: p.downFormats.shared, window: p.window)
        let rhs = inds.asType(.uint32)
        let h = gateUp(
            [x, p.gateUpOperands[0], p.gateUpOperands[1], p.gateUpOperands[2], rhs,
             p.gateUpOperands[3], p.gateUpOperands[4], p.gateUpOperands[5],
             p.gateUpOperands[6], p.gateUpOperands[7], p.gateUpOperands[8],
             p.gateUpOperands[9], p.gateUpOperands[10], p.gateUpOperands[11]],
            template: p.gateUpTemplate,
            grid: (32, gateUpSimdgroups * p.blocks * p.rows, 1),
            threadGroup: (32, gateUpSimdgroups, 1),
            outputShapes: [p.window ? [p.rows, p.perRow] : [p.perRow]], outputDTypes: [p.dtype])[0]
        return down(
            [h, p.downOperands[0], p.downOperands[1], p.downOperands[2],
             p.downOperands[3], p.downOperands[4], p.downOperands[5], rhs,
             scores.asType(p.dtype)],
            template: p.downTemplate,
            grid: (32, (p.topK + 1) * (p.hidden / p.rps) * p.rows, 1),
            threadGroup: (32, p.topK + 1, 1),
            outputShapes: [[p.rows, p.hidden]], outputDTypes: [p.dtype])[0]
    }

    public static func run(
        _ w: Weights, x: MLXArray, inds: MLXArray, scores: MLXArray
    ) -> MLXArray? {
        guard let p = plan(w, x: x, topK: inds.dim(-1)) else { return nil }
        return compose(p, x: x, inds: inds, scores: scores)
    }

    /// oMLX `routed_window_logits` / `routed_decode_logits`: the routing of
    /// `logits` ([rows, experts], 1...`topkFoldMaxRows` rows) is selected
    /// inside the gate+up launch, so the block runs in two launches instead of
    /// router + gate+up + down. Nil outside ``softmaxTopkEligible(logits:)``.
    public static func run(_ w: Weights, x: MLXArray, logits: MLXArray, topK: Int) -> MLXArray? {
        let ne = logits.dim(-1)
        guard let p = plan(w, x: x, topK: topK), logits.dim(0) == p.rows,
            logits.dtype == p.dtype, ne % 128 == 0, ne <= 4096,
            p.rows <= topkFoldMaxRows
        else { return nil }
        let kernel = gateUpTopkKernel(
            routed: p.gateUpFormats.routed, shared: p.gateUpFormats.shared,
            gate: p.gateUpFormats.gate)
        var template = p.gateUpTemplate
        // `gateUpTemplate` already carries `M` for a window; oMLX's folded plan
        // adds it once.
        if !template.contains(where: { $0.0 == "M" }) { template.append(("M", p.rows)) }
        template.append(("NE", ne))
        template.append(("YW", p.perRow))
        let out = kernel(
            [x, p.gateUpOperands[0], p.gateUpOperands[1], p.gateUpOperands[2], logits,
             p.gateUpOperands[3], p.gateUpOperands[4], p.gateUpOperands[5],
             p.gateUpOperands[6], p.gateUpOperands[7], p.gateUpOperands[8],
             p.gateUpOperands[9], p.gateUpOperands[10], p.gateUpOperands[11]],
            template: template,
            grid: (32, gateUpSimdgroups * p.blocks * p.rows, 1),
            threadGroup: (32, gateUpSimdgroups, 1),
            outputShapes: [[p.rows, p.perRow], [p.rows, p.topK], [p.rows, p.topK]],
            outputDTypes: [p.dtype, .uint32, p.dtype])
        let down = downKernel(
            routed: p.downFormats.routed, shared: p.downFormats.shared, window: p.window)
        return down(
            [out[0], p.downOperands[0], p.downOperands[1], p.downOperands[2],
             p.downOperands[3], p.downOperands[4], p.downOperands[5], out[1], out[2]],
            template: p.downTemplate,
            grid: (32, (p.topK + 1) * (p.hidden / p.rps) * p.rows, 1),
            threadGroup: (32, p.topK + 1, 1),
            outputShapes: [[p.rows, p.hidden]], outputDTypes: [p.dtype])[0]
    }

    /// oMLX `_TOPK_FOLD_MAX_ROWS`.
    public static let topkFoldMaxRows = 3
}
