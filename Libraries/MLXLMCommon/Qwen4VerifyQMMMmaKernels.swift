// oMLX `qwen35_verify_qmm.py`: the `mma` tile kernel (7..24 rows), captured by
// running oMLX's own `_build_mma_kernel` and embedded verbatim except for two
// mechanical changes:
//
// - `constexpr int K = <baked>` became the template parameter `K`, because oMLX
//   compiles one kernel per K and NovaMLX wants one per shape family. Every other
//   constant (`K_by_8`, `K_by_gs`, `K_chunk`) already derives from it.
// - the leading `using namespace metal;` moved to `header` (mlx-swift emits
//   `source` inside the function body, where that line is illegal).
//
// oMLX is Apache-2.0 (https://github.com/jundot/omlx); this kernel is adapted
// from dflash-mlx (Copyright 2026 bstnxbt, Apache-2.0).
//
// Do not edit the strings by hand: regenerate them from the reference module.

enum Qwen4VerifyQMMMmaKernels {
    struct Entry {
        let name: String
        let rowTiles: Int
        let bits: Int
        let groupSize: Int
        let header: String
        let source: String
    }

    static let all: [Entry] = [
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q2_gs32_bf16", rowTiles: 1, bits: 2, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q2_gs64_bf16", rowTiles: 1, bits: 2, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q2_gs128_bf16", rowTiles: 1, bits: 2, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q3_gs32_bf16", rowTiles: 1, bits: 3, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q3_gs64_bf16", rowTiles: 1, bits: 3, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q3_gs128_bf16", rowTiles: 1, bits: 3, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q4_gs32_bf16", rowTiles: 1, bits: 4, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q4_gs64_bf16", rowTiles: 1, bits: 4, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q4_gs128_bf16", rowTiles: 1, bits: 4, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q5_gs32_bf16", rowTiles: 1, bits: 5, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q5_gs64_bf16", rowTiles: 1, bits: 5, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q5_gs128_bf16", rowTiles: 1, bits: 5, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q6_gs32_bf16", rowTiles: 1, bits: 6, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q6_gs64_bf16", rowTiles: 1, bits: 6, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q6_gs128_bf16", rowTiles: 1, bits: 6, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q8_gs32_bf16", rowTiles: 1, bits: 8, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q8_gs64_bf16", rowTiles: 1, bits: 8, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt1_k2560_q8_gs128_bf16", rowTiles: 1, bits: 8, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 8;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q2_gs32_bf16", rowTiles: 2, bits: 2, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q2_gs64_bf16", rowTiles: 2, bits: 2, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q2_gs128_bf16", rowTiles: 2, bits: 2, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q3_gs32_bf16", rowTiles: 2, bits: 3, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q3_gs64_bf16", rowTiles: 2, bits: 3, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q3_gs128_bf16", rowTiles: 2, bits: 3, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q4_gs32_bf16", rowTiles: 2, bits: 4, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q4_gs64_bf16", rowTiles: 2, bits: 4, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q4_gs128_bf16", rowTiles: 2, bits: 4, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q5_gs32_bf16", rowTiles: 2, bits: 5, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q5_gs64_bf16", rowTiles: 2, bits: 5, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q5_gs128_bf16", rowTiles: 2, bits: 5, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q6_gs32_bf16", rowTiles: 2, bits: 6, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q6_gs64_bf16", rowTiles: 2, bits: 6, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q6_gs128_bf16", rowTiles: 2, bits: 6, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q8_gs32_bf16", rowTiles: 2, bits: 8, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q8_gs64_bf16", rowTiles: 2, bits: 8, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt2_k2560_q8_gs128_bf16", rowTiles: 2, bits: 8, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 16;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q2_gs32_bf16", rowTiles: 3, bits: 2, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q2_gs64_bf16", rowTiles: 3, bits: 2, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q2_gs128_bf16", rowTiles: 3, bits: 2, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 2;
                uint64_t packed = uint64_t(*(const device ushort*)wb);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 2)) & 3u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q3_gs32_bf16", rowTiles: 3, bits: 3, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q3_gs64_bf16", rowTiles: 3, bits: 3, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q3_gs128_bf16", rowTiles: 3, bits: 3, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 3;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 3; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 3)) & 7u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q4_gs32_bf16", rowTiles: 3, bits: 4, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q4_gs64_bf16", rowTiles: 3, bits: 4, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q4_gs128_bf16", rowTiles: 3, bits: 4, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q5_gs32_bf16", rowTiles: 3, bits: 5, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q5_gs64_bf16", rowTiles: 3, bits: 5, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q5_gs128_bf16", rowTiles: 3, bits: 5, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 5;
                uint64_t packed = 0;
                _Pragma("unroll")
                for (int i = 0; i < 5; ++i) packed |= uint64_t(wb[i]) << (8 * i);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 5)) & 31u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q6_gs32_bf16", rowTiles: 3, bits: 6, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q6_gs64_bf16", rowTiles: 3, bits: 6, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q6_gs128_bf16", rowTiles: 3, bits: 6, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 6;
                const device ushort* wh = (const device ushort*)wb;
                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16) | (uint64_t(wh[2]) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 6)) & 63u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q8_gs32_bf16", rowTiles: 3, bits: 8, groupSize: 32,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 32;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q8_gs64_bf16", rowTiles: 3, bits: 8, groupSize: 64,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 64;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_mma_rt3_k2560_q8_gs128_bf16", rowTiles: 3, bits: 8, groupSize: 128,
            header: "using namespace metal;\n",
            source: #"""

        constexpr int BM = 24;
        constexpr int BN = 16;
        constexpr int BK = 32;
        constexpr int BK_SUB = 8;
        constexpr int NSG = 8;
        constexpr int GS = 128;
        
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        simdgroup_matrix<T, 8, 8> a0; simdgroup_matrix<float, 8, 8> c0L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c0R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a1; simdgroup_matrix<float, 8, 8> c1L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c1R = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<T, 8, 8> a2; simdgroup_matrix<float, 8, 8> c2L = simdgroup_matrix<float, 8, 8>(0.0f); simdgroup_matrix<float, 8, 8> c2R = simdgroup_matrix<float, 8, 8>(0.0f);

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * 8;
                uint2 w2 = *(const device uint2*)wb;
                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = uint32_t((packed >> (ki * 8)) & 255u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {
                simdgroup_load(a0, x + 0 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a1, x + 1 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(a2, x + 2 * 8 * K + k0 + ks * BK_SUB, K);
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                simdgroup_multiply_accumulate(c0L, a0, b_L, c0L); simdgroup_multiply_accumulate(c0R, a0, b_R, c0R);
                simdgroup_multiply_accumulate(c1L, a1, b_L, c1L); simdgroup_multiply_accumulate(c1R, a1, b_R, c1R);
                simdgroup_multiply_accumulate(c2L, a2, b_L, c2L); simdgroup_multiply_accumulate(c2R, a2, b_R, c2R);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c0L, tg_partials[sg_id] + 0 * 8 * BN, BN); simdgroup_store(c0R, tg_partials[sg_id] + 0 * 8 * BN + 8, BN);
        simdgroup_store(c1L, tg_partials[sg_id] + 1 * 8 * BN, BN); simdgroup_store(c1R, tg_partials[sg_id] + 1 * 8 * BN + 8, BN);
        simdgroup_store(c2L, tg_partials[sg_id] + 2 * 8 * BN, BN); simdgroup_store(c2R, tg_partials[sg_id] + 2 * 8 * BN + 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {
                acc += tg_partials[g][off];
            }
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }
    
"""#,
        ),
    ]
}
