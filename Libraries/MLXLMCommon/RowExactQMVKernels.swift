// Row-exact quantized projections: the Metal sources of oMLX
// `omlx/patches/row_exact_qmv.py`, copied verbatim (Apache-2.0,
// https://github.com/jundot/omlx). They transcribe MLX 0.32.4 `qmv_fast` /
// `qmv` (MIT, Copyright © 2023 Apple Inc.), on the same header that
// `MoEVerifyGatherKernels` carries.

enum RowExactQMVKernels {
    /// oMLX `_DECODED_DOT`: qmv's `qdot` split in two, so one decoded
    /// weight tile serves every row of the threadgroup.
    static let decodedDot = #"""
constant constexpr int W_TERMS = (BITS == 3) ? 10 * VALUES_PER_THREAD / 8
    : ((BITS == 5) ? 12 * VALUES_PER_THREAD / 8
    : ((BITS == 6) ? 6 * VALUES_PER_THREAD / 4 : VALUES_PER_THREAD));

inline void decode_w(const device uint8_t* w, thread float* wq) {
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      wq[4 * i] = w[i] & 0x03;
      wq[4 * i + 1] = w[i] & 0x0c;
      wq[4 * i + 2] = w[i] & 0x30;
      wq[4 * i + 3] = w[i] & 0xc0;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 10 * i;
      wv[0] = wb[0] & 0x07;
      wv[1] = wb[0] & 0x38;
      wv[2] = wb[0] & 0xc0;
      wv[3] = wb[1] & 0x01;
      wv[4] = wb[1] & 0x0e;
      wv[5] = wb[1] & 0x70;
      wv[6] = wb[1] & 0x80;
      wv[7] = wb[2] & 0x03;
      wv[8] = wb[2] & 0x1c;
      wv[9] = wb[2] & 0xe0;
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      wq[4 * i] = ws[i] & 0x000f;
      wq[4 * i + 1] = ws[i] & 0x00f0;
      wq[4 * i + 2] = ws[i] & 0x0f00;
      wq[4 * i + 3] = ws[i] & 0xf000;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const device uint8_t* wb = w + 5 * i;
      thread float* wv = wq + 12 * i;
      wv[0] = wb[0] & 0x1f;
      wv[1] = wb[0] & 0xe0;
      wv[2] = wb[1] & 0x3;
      wv[3] = wb[1] & 0x7c;
      wv[4] = wb[1] & 0x80;
      wv[5] = wb[2] & 0xf;
      wv[6] = wb[2] & 0xf0;
      wv[7] = wb[3] & 0x1;
      wv[8] = wb[3] & 0x3e;
      wv[9] = wb[3] & 0xc0;
      wv[10] = wb[4] & 0x7;
      wv[11] = wb[4] & 0xf8;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 6 * i;
      wv[0] = wb[0] & 0x3f;
      wv[1] = wb[0] & 0xc0;
      wv[2] = wb[1] & 0x0f;
      wv[3] = wb[1] & 0xf0;
      wv[4] = wb[2] & 0x03;
      wv[5] = wb[2] & 0xfc;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      wq[i] = w[i];
    }
  }
}

inline float wdot(const thread float* wq, const thread float* x) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      accum +=
          (x[4 * i] * wq[4 * i] + x[4 * i + 1] * wq[4 * i + 1] +
           x[4 * i + 2] * wq[4 * i + 2] + x[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const thread float* xv = x + 8 * i;
      const thread float* wv = wq + 10 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * xv[2];
      accum += wv[3] * (xv[2] * 256.0f);
      accum += wv[4] * xv[3];
      accum += wv[5] * xv[4];
      accum += wv[6] * xv[5];
      accum += wv[7] * (xv[5] * 256.0f);
      accum += wv[8] * xv[6];
      accum += wv[9] * xv[7];
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      accum +=
          (x[4 * i] * wq[4 * i] + x[4 * i + 1] * wq[4 * i + 1] +
           x[4 * i + 2] * wq[4 * i + 2] + x[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const thread float* xv = x + 8 * i;
      const thread float* wv = wq + 12 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * (xv[1] * 256.0f);
      accum += wv[3] * xv[2];
      accum += wv[4] * xv[3];
      accum += wv[5] * (xv[3] * 256.0f);
      accum += wv[6] * xv[4];
      accum += wv[7] * (xv[4] * 256.0f);
      accum += wv[8] * xv[5];
      accum += wv[9] * xv[6];
      accum += wv[10] * (xv[6] * 256.0f);
      accum += wv[11] * xv[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      const thread float* xv = x + 4 * i;
      const thread float* wv = wq + 6 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * (xv[1] * 256.0f);
      accum += wv[3] * xv[2];
      accum += wv[4] * (xv[2] * 256.0f);
      accum += wv[5] * xv[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      accum += x[i] * wq[i];
    }
  }
  return accum;
}
"""#

    /// oMLX `_TILE`: the row-exact tile. One threadgroup applies `2 * RPS`
    /// output columns to `ROWS` rows, each row keeping qmv's own order.
    static let tile = #"""
// Tiny scale/bias arrays (N < 8) arrive in the constant address space, so
// their pointer type is a template parameter.
template <typename T, int K_SIZE, int N_OUT, int ROWS, int RPS, typename SP>
METAL_FUNC void row_exact_tile(
    const device T* x,
    const device uint32_t* w,
    SP scales,
    SP biases,
    device T* y,
    int tile,
    int row0,
    uint simd_gid,
    uint simd_lid) {
  constexpr bool PARTIAL = (N_OUT % (2 * RPS)) != 0;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int out_row = tile * (2 * RPS) + int(simd_gid) * RPS;
  if (PARTIAL && out_row >= N_OUT) {
    return;
  }
  const int valid = PARTIAL ? min(RPS, N_OUT - out_row) : RPS;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  SP sc = scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  SP bs = biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + row0 * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

  float result[ROWS][RPS];
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      result[i][r] = 0;
    }
  }

  int k = 0;
  const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
  for (; k < full_limit; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        float x_thread[VALUES_PER_THREAD];
        float sum = load_vector_safe<T>(xp + i * K_SIZE, x_thread, remaining);
        ROW_EXACT_UNROLL
        for (int r = 0; r < RPS; r++) {
          if (PARTIAL && r >= valid) {
            break;
          }
          const device uint8_t* wl = ws + r * in_vec_size_w;
          float s = sc[r * in_vec_size_g];
          float b = bs[r * in_vec_size_g];
          result[i][r] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }
  }

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float v = simd_sum(result[i][r]);
      if (simd_lid == 0) {
        y[(row0 + i) * N_OUT + out_row + r] = static_cast<T>(v);
      }
    }
  }
}
"""#

    /// oMLX `_SOURCE`: the single-projection kernel body.
    static let source = #"""
    row_exact_tile<T, K_SIZE, N_SIZE, ROWS, RPS>(
        x, w, scales, biases, y,
        int(threadgroup_position_in_grid.z),
        int(threadgroup_position_in_grid.y) * ROWS,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""#

}