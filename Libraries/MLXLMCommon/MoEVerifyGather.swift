// Expert-grouped routed-expert projection for short verify blocks.
//
// Ported from oMLX `omlx/patches/moe_verify_gather.py` (Apache-2.0,
// https://github.com/jundot/omlx). The Metal header and kernel bodies below
// are copied verbatim; they transcribe MLX 0.32.4 `qmv_fast` / `qmv` (MIT,
// Copyright © 2023 Apple Inc.), so each output equals `gather_qmm` bit for bit.
//
// A verify block of R rows routes each row to top-k experts. `gather_qmm`
// runs one quantized mat-vec per (row, expert) pair in routing order, so an
// expert chosen by several rows is read from DRAM once per row. This kernel
// runs the same pairs in expert order, so pairs that share an expert read
// its tile back to back from cache.

import Foundation
import MLX

enum MoEVerifyGatherKernels {
    static let maxRows = 8

    static let header = #"""

using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR =
    (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}
"""#

    static let source = #"""

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int pair = int(order[threadgroup_position_in_grid.y]);
    // An expert stack can pass 2 GiB, so its offsets need 64 bits.
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (N_SIZE * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc = scales + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs = biases + expert * (N_SIZE * in_vec_size_g) +
        out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
    for (; k < full_limit; k += BLOCK_SIZE) {
      float sum = load_vector<T>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = sc[row * in_vec_size_g];
        float b = bs[row * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    if (!FAST) {
      const int remaining = clamp(
          int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
          0,
          VALUES_PER_THREAD);
      if (remaining > 0) {
        float sum = load_vector_safe<T>(xp, x_thread, remaining);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          const device uint8_t* wl = ws + row * in_vec_size_w;
          float s = sc[row * in_vec_size_g];
          float b = bs[row * in_vec_size_g];
          result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[pair * N_SIZE + out_row + row] = static_cast<T>(v);
      }
    }
"""#

    static let rankSource = #"""

    const uint p = thread_position_in_grid.x;
    if (p >= N_PAIRS) return;
    const uint e = rhs[p];
    uint rank = 0;
    for (uint q = 0; q < N_PAIRS; ++q) {
      const uint f = rhs[q];
      rank += (f < e || (f == e && q < p)) ? 1u : 0u;
    }
    order[rank] = p;
"""#
}

/// Launchers for ``MoEVerifyGatherKernels`` (oMLX `pair_order`, `gather_qmv`,
/// `supported`, `fused_switch`). `NOVAMLX_MOE_VERIFY_GATHER=0` turns them off.
public enum MoEVerifyGather {
    nonisolated(unsafe) public static var isEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_MOE_VERIFY_GATHER"] != "0"

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func kernel(bits: Int, groupSize: Int, fast: Bool) -> MLXFast.MLXFastKernel {
        let name = "nova_moe_verify_gather_b\(bits)_gs\(groupSize)_\(fast ? 1 : 0)"
        lock.lock()
        defer { lock.unlock() }
        if let hit = kernels[name] { return hit }
        let header = MoEVerifyGatherKernels.header
            .replacingOccurrences(of: "__BITS__", with: String(bits))
            .replacingOccurrences(of: "__GS__", with: String(groupSize))
            .replacingOccurrences(of: "__FAST__", with: fast ? "1" : "0")
        let built = MLXFast.metalKernel(
            name: name, inputNames: ["x", "w", "scales", "biases", "rhs", "order"],
            outputNames: ["y"], source: MoEVerifyGatherKernels.source, header: header)
        kernels[name] = built
        return built
    }

    private static let rankKernel = MLXFast.metalKernel(
        name: "nova_moe_verify_pair_rank", inputNames: ["rhs"], outputNames: ["order"],
        source: MoEVerifyGatherKernels.rankSource)

    /// MLX's one-row affine dispatch rule (`qmv_fast` needs K aligned to its block).
    static func qmvFastLayout(k: Int, n: Int, bits: Int, gathered: Bool) -> Bool {
        let pack = (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits)
        return (!gathered || n % 8 == 0) && k % (pack * (bits == 2 ? 1 : 2) * 32) == 0
    }

    /// Pair positions sorted by expert, then pair index.
    static func pairOrder(_ rhs: MLXArray) -> MLXArray {
        let pairs = rhs.dim(0)
        return rankKernel(
            [rhs], template: [("N_PAIRS", pairs)],
            grid: (((pairs + 31) / 32) * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[pairs]], outputDTypes: [.uint32])[0]
    }

    static func supported(_ linear: QuantizedSwitchLinear, dtype: DType) -> Bool {
        guard linear.mode == .affine, linear.bias == nil, let biases = linear.biases,
              [2, 3, 4, 5, 6, 8].contains(linear.bits), [32, 64, 128].contains(linear.groupSize),
              linear.weight.ndim == 3, dtype == .bfloat16 || dtype == .float16,
              linear.scales.dtype == dtype, biases.dtype == dtype
        else { return false }
        let n = linear.weight.dim(-2)
        let k = linear.scales.dim(-1) * linear.groupSize
        let pack = (linear.bits == 3 || linear.bits == 5) ? 8 : (linear.bits == 6 ? 4 : 32 / linear.bits)
        let vpt = pack * (qmvFastLayout(k: k, n: n, bits: linear.bits, gathered: true) ? 2 : 1)
        return n % 8 == 0 && k % 8 == 0 && linear.groupSize % vpt == 0
    }

    /// `gather_qmm` over P (row, expert) pairs grouped by expert. Pair p reads row
    /// p / pairsPerRow of `x` ([R, K]). Returns [P, N].
    static func gatherQMV(
        _ linear: QuantizedSwitchLinear, x: MLXArray, rhs: MLXArray, pairsPerRow: Int, order: MLXArray
    ) -> MLXArray {
        let k = x.dim(-1)
        let n = linear.weight.dim(-2)
        let pairs = rhs.dim(0)
        let fast = qmvFastLayout(k: k, n: n, bits: linear.bits, gathered: true)
        let kern = kernel(bits: linear.bits, groupSize: linear.groupSize, fast: fast)
        return kern(
            [x, linear.weight, linear.scales, linear.biases!, rhs, order],
            template: [("T", x.dtype), ("K_SIZE", k), ("N_SIZE", n), ("N_PAIRS", pairs), ("LHS_DIV", pairsPerRow)],
            grid: (32, 2 * pairs, n / 8), threadGroup: (32, 2, 1),
            outputShapes: [[pairs, n]], outputDTypes: [x.dtype])[0]
    }
}
