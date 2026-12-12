// oMLX `row_exact_gemv.py` `_SOURCE`, copied verbatim (Apache-2.0,
// https://github.com/jundot/omlx). It transcribes MLX 0.32.4's one-row `gemv`
// (MIT, Copyright © 2023 Apple Inc.).

enum RowExactGemvKernels {
    /// oMLX `_SOURCE`: one-row `gemv` traversal (BN 1, SN 32, TM 4, TN 4) for up
    /// to 4 rows sharing a fetched weight tile.
    static let source = #"""
    const int n = w_shape[0];
    const int k = w_shape[1];
    const int rows = x_shape[0];
    const int lane = int(thread_index_in_simdgroup);
    const int r0 = int(thread_position_in_grid.z) * 4;
    int out_row = int(thread_position_in_grid.y) * 4;
    if (out_row >= n) {
        return;
    }
    out_row = out_row + 4 <= n ? out_row : n - 4;
    const device T* mat = w + size_t(out_row) * k;
    const device T* xr = x + size_t(r0) * k;

    float result[4][4];
    UNROLL for (int r = 0; r < 4; r++) {
        UNROLL for (int tm = 0; tm < 4; tm++) {
            result[r][tm] = 0;
        }
    }
    for (int bn = lane * 4; bn < k; bn += 128) {
        T inter[4][4];
        UNROLL for (int tm = 0; tm < 4; tm++) {
            UNROLL for (int tn = 0; tn < 4; tn++) {
                inter[tm][tn] = mat[tm * k + bn + tn];
            }
        }
        UNROLL for (int r = 0; r < 4; r++) {
            if (r0 + r < rows) {
                float v[4];
                UNROLL for (int tn = 0; tn < 4; tn++) {
                    v[tn] = static_cast<float>(xr[r * k + bn + tn]);
                }
                UNROLL for (int tm = 0; tm < 4; tm++) {
                    UNROLL for (int tn = 0; tn < 4; tn++) {
                        result[r][tm] += inter[tm][tn] * v[tn];
                    }
                }
            }
        }
    }
    UNROLL for (int r = 0; r < 4; r++) {
        if (r0 + r < rows) {
            UNROLL for (int tm = 0; tm < 4; tm++) {
                for (ushort sn = 16; sn >= 1; sn >>= 1) {
                    result[r][tm] += simd_shuffle_down(result[r][tm], sn);
                }
                if (lane == 0) {
                    y[(r0 + r) * n + out_row + tm] = static_cast<T>(result[r][tm]);
                }
            }
        }
    }
"""#
}
