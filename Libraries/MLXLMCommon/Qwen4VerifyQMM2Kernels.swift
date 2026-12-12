// oMLX `qwen35_verify_qmm.py`: the `split-K` (`omlx_vk_ks_*`) and `msg`
// (`omlx_vk_m*`) kernel bodies, captured by running oMLX's own generators.
//
// The only change from what oMLX generates: the leading `using namespace metal;`
// moved into `header`, because mlx-swift emits `source` strictly inside the
// kernel function body where that declaration is illegal ("expected
// unqualified-id"), while Python's binding accepts it there. The shape constants
// stay in the body: at program scope Metal wants them in constant address space.
//
// oMLX is Apache-2.0 (https://github.com/jundot/omlx); these kernels are ported
// from MTPLX (Copyright 2026 Youssof Altoukhi, Apache-2.0,
// https://github.com/youssofal/mtplx).
//
// Do not edit the strings by hand: regenerate them from the reference module.

enum Qwen4VerifyQMM2Kernels {
    struct Entry {
        let name: String
        let inputs: [String]
        let outputs: [String]
        let header: String
        let source: String
    }

    static let all: [Entry] = [
        Entry(
            name: "omlx_vk_ks_m3_q4_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q4_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m3_q4_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 3;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 3 + 0] += float(v0[ki]) * w0;
                acc[0 * 3 + 1] += float(v1[ki]) * w0;
                acc[0 * 3 + 2] += float(v2[ki]) * w0;
                acc[1 * 3 + 0] += float(v0[ki]) * w1;
                acc[1 * 3 + 1] += float(v1[ki]) * w1;
                acc[1 * 3 + 2] += float(v2[ki]) * w1;
                acc[2 * 3 + 0] += float(v0[ki]) * w2;
                acc[2 * 3 + 1] += float(v1[ki]) * w2;
                acc[2 * 3 + 2] += float(v2[ki]) * w2;
                acc[3 * 3 + 0] += float(v0[ki]) * w3;
                acc[3 * 3 + 1] += float(v1[ki]) * w3;
                acc[3 * 3 + 2] += float(v2[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 12) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q4_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q4_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m3_q4_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 3;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 3 + 0] += float(v0[ki]) * w0;
                acc[0 * 3 + 1] += float(v1[ki]) * w0;
                acc[0 * 3 + 2] += float(v2[ki]) * w0;
                acc[1 * 3 + 0] += float(v0[ki]) * w1;
                acc[1 * 3 + 1] += float(v1[ki]) * w1;
                acc[1 * 3 + 2] += float(v2[ki]) * w1;
                acc[2 * 3 + 0] += float(v0[ki]) * w2;
                acc[2 * 3 + 1] += float(v1[ki]) * w2;
                acc[2 * 3 + 2] += float(v2[ki]) * w2;
                acc[3 * 3 + 0] += float(v0[ki]) * w3;
                acc[3 * 3 + 1] += float(v1[ki]) * w3;
                acc[3 * 3 + 2] += float(v2[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 12) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q8_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q8_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m3_q8_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 3;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 3 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 3 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 3 + 2] += float(v2[ki + koff]) * w0;
                acc[1 * 3 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 3 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 3 + 2] += float(v2[ki + koff]) * w1;
                acc[2 * 3 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 3 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 3 + 2] += float(v2[ki + koff]) * w2;
                acc[3 * 3 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 3 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 3 + 2] += float(v2[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 12) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q8_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m3_q8_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 3 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 3 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 3 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 3 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 3 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 3 + 2] += float(vA_2[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 12];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 12; ++i) {
                partials[int(part) * 12 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 12) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 12 + int(lane)];
            }
            int j = int(lane) / 3;
            int row = int(lane) - j * 3;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m3_q8_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 3;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[12];
        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 3 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 3 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 3 + 2] += float(v2[ki + koff]) * w0;
                acc[1 * 3 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 3 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 3 + 2] += float(v2[ki + koff]) * w1;
                acc[2 * 3 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 3 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 3 + 2] += float(v2[ki + koff]) * w2;
                acc[3 * 3 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 3 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 3 + 2] += float(v2[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 12; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 12) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q4_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q4_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m4_q4_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 4;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 4 + 0] += float(v0[ki]) * w0;
                acc[0 * 4 + 1] += float(v1[ki]) * w0;
                acc[0 * 4 + 2] += float(v2[ki]) * w0;
                acc[0 * 4 + 3] += float(v3[ki]) * w0;
                acc[1 * 4 + 0] += float(v0[ki]) * w1;
                acc[1 * 4 + 1] += float(v1[ki]) * w1;
                acc[1 * 4 + 2] += float(v2[ki]) * w1;
                acc[1 * 4 + 3] += float(v3[ki]) * w1;
                acc[2 * 4 + 0] += float(v0[ki]) * w2;
                acc[2 * 4 + 1] += float(v1[ki]) * w2;
                acc[2 * 4 + 2] += float(v2[ki]) * w2;
                acc[2 * 4 + 3] += float(v3[ki]) * w2;
                acc[3 * 4 + 0] += float(v0[ki]) * w3;
                acc[3 * 4 + 1] += float(v1[ki]) * w3;
                acc[3 * 4 + 2] += float(v2[ki]) * w3;
                acc[3 * 4 + 3] += float(v3[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 16) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q4_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q4_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m4_q4_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 4;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 4 + 0] += float(v0[ki]) * w0;
                acc[0 * 4 + 1] += float(v1[ki]) * w0;
                acc[0 * 4 + 2] += float(v2[ki]) * w0;
                acc[0 * 4 + 3] += float(v3[ki]) * w0;
                acc[1 * 4 + 0] += float(v0[ki]) * w1;
                acc[1 * 4 + 1] += float(v1[ki]) * w1;
                acc[1 * 4 + 2] += float(v2[ki]) * w1;
                acc[1 * 4 + 3] += float(v3[ki]) * w1;
                acc[2 * 4 + 0] += float(v0[ki]) * w2;
                acc[2 * 4 + 1] += float(v1[ki]) * w2;
                acc[2 * 4 + 2] += float(v2[ki]) * w2;
                acc[2 * 4 + 3] += float(v3[ki]) * w2;
                acc[3 * 4 + 0] += float(v0[ki]) * w3;
                acc[3 * 4 + 1] += float(v1[ki]) * w3;
                acc[3 * 4 + 2] += float(v2[ki]) * w3;
                acc[3 * 4 + 3] += float(v3[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 16) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q8_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q8_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m4_q8_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 4;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 4 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 4 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 4 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 4 + 3] += float(v3[ki + koff]) * w0;
                acc[1 * 4 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 4 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 4 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 4 + 3] += float(v3[ki + koff]) * w1;
                acc[2 * 4 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 4 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 4 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 4 + 3] += float(v3[ki + koff]) * w2;
                acc[3 * 4 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 4 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 4 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 4 + 3] += float(v3[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 16) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q8_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m4_q8_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 4 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 4 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 4 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 4 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 4 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 4 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 4 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 4 + 3] += float(vA_3[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 16];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 16; ++i) {
                partials[int(part) * 16 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 16) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 16 + int(lane)];
            }
            int j = int(lane) / 4;
            int row = int(lane) - j * 4;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m4_q8_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 4;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[16];
        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 4 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 4 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 4 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 4 + 3] += float(v3[ki + koff]) * w0;
                acc[1 * 4 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 4 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 4 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 4 + 3] += float(v3[ki + koff]) * w1;
                acc[2 * 4 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 4 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 4 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 4 + 3] += float(v3[ki + koff]) * w2;
                acc[3 * 4 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 4 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 4 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 4 + 3] += float(v3[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 16; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 16) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q4_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q4_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m5_q4_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 5;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 5 + 0] += float(v0[ki]) * w0;
                acc[0 * 5 + 1] += float(v1[ki]) * w0;
                acc[0 * 5 + 2] += float(v2[ki]) * w0;
                acc[0 * 5 + 3] += float(v3[ki]) * w0;
                acc[0 * 5 + 4] += float(v4[ki]) * w0;
                acc[1 * 5 + 0] += float(v0[ki]) * w1;
                acc[1 * 5 + 1] += float(v1[ki]) * w1;
                acc[1 * 5 + 2] += float(v2[ki]) * w1;
                acc[1 * 5 + 3] += float(v3[ki]) * w1;
                acc[1 * 5 + 4] += float(v4[ki]) * w1;
                acc[2 * 5 + 0] += float(v0[ki]) * w2;
                acc[2 * 5 + 1] += float(v1[ki]) * w2;
                acc[2 * 5 + 2] += float(v2[ki]) * w2;
                acc[2 * 5 + 3] += float(v3[ki]) * w2;
                acc[2 * 5 + 4] += float(v4[ki]) * w2;
                acc[3 * 5 + 0] += float(v0[ki]) * w3;
                acc[3 * 5 + 1] += float(v1[ki]) * w3;
                acc[3 * 5 + 2] += float(v2[ki]) * w3;
                acc[3 * 5 + 3] += float(v3[ki]) * w3;
                acc[3 * 5 + 4] += float(v4[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 20) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q4_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q4_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m5_q4_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 5;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 5 + 0] += float(v0[ki]) * w0;
                acc[0 * 5 + 1] += float(v1[ki]) * w0;
                acc[0 * 5 + 2] += float(v2[ki]) * w0;
                acc[0 * 5 + 3] += float(v3[ki]) * w0;
                acc[0 * 5 + 4] += float(v4[ki]) * w0;
                acc[1 * 5 + 0] += float(v0[ki]) * w1;
                acc[1 * 5 + 1] += float(v1[ki]) * w1;
                acc[1 * 5 + 2] += float(v2[ki]) * w1;
                acc[1 * 5 + 3] += float(v3[ki]) * w1;
                acc[1 * 5 + 4] += float(v4[ki]) * w1;
                acc[2 * 5 + 0] += float(v0[ki]) * w2;
                acc[2 * 5 + 1] += float(v1[ki]) * w2;
                acc[2 * 5 + 2] += float(v2[ki]) * w2;
                acc[2 * 5 + 3] += float(v3[ki]) * w2;
                acc[2 * 5 + 4] += float(v4[ki]) * w2;
                acc[3 * 5 + 0] += float(v0[ki]) * w3;
                acc[3 * 5 + 1] += float(v1[ki]) * w3;
                acc[3 * 5 + 2] += float(v2[ki]) * w3;
                acc[3 * 5 + 3] += float(v3[ki]) * w3;
                acc[3 * 5 + 4] += float(v4[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 20) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q8_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q8_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m5_q8_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 5;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 5 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 5 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 5 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 5 + 3] += float(v3[ki + koff]) * w0;
                acc[0 * 5 + 4] += float(v4[ki + koff]) * w0;
                acc[1 * 5 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 5 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 5 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 5 + 3] += float(v3[ki + koff]) * w1;
                acc[1 * 5 + 4] += float(v4[ki + koff]) * w1;
                acc[2 * 5 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 5 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 5 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 5 + 3] += float(v3[ki + koff]) * w2;
                acc[2 * 5 + 4] += float(v4[ki + koff]) * w2;
                acc[3 * 5 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 5 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 5 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 5 + 3] += float(v3[ki + koff]) * w3;
                acc[3 * 5 + 4] += float(v4[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 20) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q8_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m5_q8_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 5 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 5 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 5 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 5 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 5 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 5 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 5 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 5 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 5 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 5 + 4] += float(vA_4[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 20];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 20; ++i) {
                partials[int(part) * 20 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 20) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 20 + int(lane)];
            }
            int j = int(lane) / 5;
            int row = int(lane) - j * 5;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m5_q8_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 5;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[20];
        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 5 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 5 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 5 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 5 + 3] += float(v3[ki + koff]) * w0;
                acc[0 * 5 + 4] += float(v4[ki + koff]) * w0;
                acc[1 * 5 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 5 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 5 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 5 + 3] += float(v3[ki + koff]) * w1;
                acc[1 * 5 + 4] += float(v4[ki + koff]) * w1;
                acc[2 * 5 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 5 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 5 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 5 + 3] += float(v3[ki + koff]) * w2;
                acc[2 * 5 + 4] += float(v4[ki + koff]) * w2;
                acc[3 * 5 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 5 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 5 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 5 + 3] += float(v3[ki + koff]) * w3;
                acc[3 * 5 + 4] += float(v4[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 20; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 20) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q4_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q4_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m6_q4_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 6;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            Vec8 v5 = xv[(5 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 6 + 0] += float(v0[ki]) * w0;
                acc[0 * 6 + 1] += float(v1[ki]) * w0;
                acc[0 * 6 + 2] += float(v2[ki]) * w0;
                acc[0 * 6 + 3] += float(v3[ki]) * w0;
                acc[0 * 6 + 4] += float(v4[ki]) * w0;
                acc[0 * 6 + 5] += float(v5[ki]) * w0;
                acc[1 * 6 + 0] += float(v0[ki]) * w1;
                acc[1 * 6 + 1] += float(v1[ki]) * w1;
                acc[1 * 6 + 2] += float(v2[ki]) * w1;
                acc[1 * 6 + 3] += float(v3[ki]) * w1;
                acc[1 * 6 + 4] += float(v4[ki]) * w1;
                acc[1 * 6 + 5] += float(v5[ki]) * w1;
                acc[2 * 6 + 0] += float(v0[ki]) * w2;
                acc[2 * 6 + 1] += float(v1[ki]) * w2;
                acc[2 * 6 + 2] += float(v2[ki]) * w2;
                acc[2 * 6 + 3] += float(v3[ki]) * w2;
                acc[2 * 6 + 4] += float(v4[ki]) * w2;
                acc[2 * 6 + 5] += float(v5[ki]) * w2;
                acc[3 * 6 + 0] += float(v0[ki]) * w3;
                acc[3 * 6 + 1] += float(v1[ki]) * w3;
                acc[3 * 6 + 2] += float(v2[ki]) * w3;
                acc[3 * 6 + 3] += float(v3[ki]) * w3;
                acc[3 * 6 + 4] += float(v4[ki]) * w3;
                acc[3 * 6 + 5] += float(v5[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 24) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q4_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q4_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t pA_0 = w_q[(n0 + 0) * K_by_p + packA];
            uint32_t pA_1 = w_q[(n0 + 1) * K_by_p + packA];
            uint32_t pA_2 = w_q[(n0 + 2) * K_by_p + packA];
            uint32_t pA_3 = w_q[(n0 + 3) * K_by_p + packA];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t packed = pA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
            {
                uint32_t packed = pA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 8; ++ki) {
                    float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wv;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wv;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wv;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wv;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wv;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wv;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m6_q4_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 6;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pack = int(lane); pack < K_by_p; pack += 32) {
            
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            Vec8 v5 = xv[(5 * K + k_base) / 8];
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                float w0 = float((p0 >> (ki * 4)) & 0xFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 4)) & 0xFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 4)) & 0xFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 4)) & 0xFu) * s3 + b3;
                acc[0 * 6 + 0] += float(v0[ki]) * w0;
                acc[0 * 6 + 1] += float(v1[ki]) * w0;
                acc[0 * 6 + 2] += float(v2[ki]) * w0;
                acc[0 * 6 + 3] += float(v3[ki]) * w0;
                acc[0 * 6 + 4] += float(v4[ki]) * w0;
                acc[0 * 6 + 5] += float(v5[ki]) * w0;
                acc[1 * 6 + 0] += float(v0[ki]) * w1;
                acc[1 * 6 + 1] += float(v1[ki]) * w1;
                acc[1 * 6 + 2] += float(v2[ki]) * w1;
                acc[1 * 6 + 3] += float(v3[ki]) * w1;
                acc[1 * 6 + 4] += float(v4[ki]) * w1;
                acc[1 * 6 + 5] += float(v5[ki]) * w1;
                acc[2 * 6 + 0] += float(v0[ki]) * w2;
                acc[2 * 6 + 1] += float(v1[ki]) * w2;
                acc[2 * 6 + 2] += float(v2[ki]) * w2;
                acc[2 * 6 + 3] += float(v3[ki]) * w2;
                acc[2 * 6 + 4] += float(v4[ki]) * w2;
                acc[2 * 6 + 5] += float(v5[ki]) * w2;
                acc[3 * 6 + 0] += float(v0[ki]) * w3;
                acc[3 * 6 + 1] += float(v1[ki]) * w3;
                acc[3 * 6 + 2] += float(v2[ki]) * w3;
                acc[3 * 6 + 3] += float(v3[ki]) * w3;
                acc[3 * 6 + 4] += float(v4[ki]) * w3;
                acc[3 * 6 + 5] += float(v5[ki]) * w3;
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 24) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q8_kp2_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[0 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[1 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[2 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[3 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q8_kp4_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[0 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[1 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[2 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[3 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m6_q8_nsg8_gs64_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 64;
        constexpr int NSG = 8;
        constexpr int MROWS = 6;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            Vec8 v5 = xv[(5 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 6 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 6 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 6 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 6 + 3] += float(v3[ki + koff]) * w0;
                acc[0 * 6 + 4] += float(v4[ki + koff]) * w0;
                acc[0 * 6 + 5] += float(v5[ki + koff]) * w0;
                acc[1 * 6 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 6 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 6 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 6 + 3] += float(v3[ki + koff]) * w1;
                acc[1 * 6 + 4] += float(v4[ki + koff]) * w1;
                acc[1 * 6 + 5] += float(v5[ki + koff]) * w1;
                acc[2 * 6 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 6 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 6 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 6 + 3] += float(v3[ki + koff]) * w2;
                acc[2 * 6 + 4] += float(v4[ki + koff]) * w2;
                acc[2 * 6 + 5] += float(v5[ki + koff]) * w2;
                acc[3 * 6 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 6 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 6 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 6 + 3] += float(v3[ki + koff]) * w3;
                acc[3 * 6 + 4] += float(v4[ki + koff]) * w3;
                acc[3 * 6 + 5] += float(v5[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 24) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q8_kp2_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 2;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[0 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[1 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[2 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[3 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_ks_m6_q8_kp4_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int K_PARTS = 4;

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {
            int k_baseA = packA * 8;
            int giA = k_baseA / GS;
            Vec8 vA_0 = xv[(0 * K + k_baseA) / 8];
            Vec8 vA_1 = xv[(1 * K + k_baseA) / 8];
            Vec8 vA_2 = xv[(2 * K + k_baseA) / 8];
            Vec8 vA_3 = xv[(3 * K + k_baseA) / 8];
            Vec8 vA_4 = xv[(4 * K + k_baseA) / 8];
            Vec8 vA_5 = xv[(5 * K + k_baseA) / 8];
            uint32_t paA_0 = w_q[(n0 + 0) * K_by_w + packA * 2]; uint32_t pbA_0 = w_q[(n0 + 0) * K_by_w + packA * 2 + 1];
            uint32_t paA_1 = w_q[(n0 + 1) * K_by_w + packA * 2]; uint32_t pbA_1 = w_q[(n0 + 1) * K_by_w + packA * 2 + 1];
            uint32_t paA_2 = w_q[(n0 + 2) * K_by_w + packA * 2]; uint32_t pbA_2 = w_q[(n0 + 2) * K_by_w + packA * 2 + 1];
            uint32_t paA_3 = w_q[(n0 + 3) * K_by_w + packA * 2]; uint32_t pbA_3 = w_q[(n0 + 3) * K_by_w + packA * 2 + 1];
            float sA_0 = float(scales[(n0 + 0) * K_by_gs + giA]); float bA_0 = float(biases[(n0 + 0) * K_by_gs + giA]);
            float sA_1 = float(scales[(n0 + 1) * K_by_gs + giA]); float bA_1 = float(biases[(n0 + 1) * K_by_gs + giA]);
            float sA_2 = float(scales[(n0 + 2) * K_by_gs + giA]); float bA_2 = float(biases[(n0 + 2) * K_by_gs + giA]);
            float sA_3 = float(scales[(n0 + 3) * K_by_gs + giA]); float bA_3 = float(biases[(n0 + 3) * K_by_gs + giA]);
            {
                uint32_t pa = paA_0;
                uint32_t pb = pbA_0;
                float s = sA_0;
                float b = bA_0;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[0 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[0 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[0 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[0 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[0 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[0 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[0 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[0 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[0 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[0 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[0 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[0 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_1;
                uint32_t pb = pbA_1;
                float s = sA_1;
                float b = bA_1;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[1 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[1 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[1 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[1 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[1 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[1 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[1 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[1 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[1 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[1 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[1 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[1 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_2;
                uint32_t pb = pbA_2;
                float s = sA_2;
                float b = bA_2;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[2 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[2 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[2 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[2 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[2 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[2 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[2 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[2 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[2 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[2 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[2 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[2 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
            {
                uint32_t pa = paA_3;
                uint32_t pb = pbA_3;
                float s = sA_3;
                float b = bA_3;
                for (int ki = 0; ki < 4; ++ki) {
                    float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;
                    float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;
                    acc[3 * 6 + 0] += float(vA_0[ki]) * wa;
                    acc[3 * 6 + 0] += float(vA_0[ki + 4]) * wb;
                    acc[3 * 6 + 1] += float(vA_1[ki]) * wa;
                    acc[3 * 6 + 1] += float(vA_1[ki + 4]) * wb;
                    acc[3 * 6 + 2] += float(vA_2[ki]) * wa;
                    acc[3 * 6 + 2] += float(vA_2[ki + 4]) * wb;
                    acc[3 * 6 + 3] += float(vA_3[ki]) * wa;
                    acc[3 * 6 + 3] += float(vA_3[ki + 4]) * wb;
                    acc[3 * 6 + 4] += float(vA_4[ki]) * wa;
                    acc[3 * 6 + 4] += float(vA_4[ki + 4]) * wb;
                    acc[3 * 6 + 5] += float(vA_5[ki]) * wa;
                    acc[3 * 6 + 5] += float(vA_5[ki + 4]) * wb;
                }
            }
        }
    

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        threadgroup float partials[K_PARTS * 24];
        if (lane == 0) {
            _Pragma("unroll")
            for (int i = 0; i < 24; ++i) {
                partials[int(part) * 24 + i] = acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < 24) {
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {
                total += partials[p * 24 + int(lane)];
            }
            int j = int(lane) / 6;
            int row = int(lane) - j * 6;
            y[row * N + n0 + j] = T(total);
        }
    
"""#,
        ),
        Entry(
            name: "omlx_vk_m6_q8_nsg8_gs128_bf16",
            inputs: ["x", "w_q", "scales", "biases", "K_size", "N_size"],
            outputs: ["y"],
            header: #"""
using namespace metal;
"""#,
            source: #"""
        constexpr int GS = 128;
        constexpr int NSG = 8;
        constexpr int MROWS = 6;

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = K / 8;
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) { return; }

        float acc[24];
        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = 0.0f;
        }

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        
        for (int pair = int(lane); pair < K_by_p; pair += 32) {
            int k_base = pair * 8;
            int gi = k_base / GS;
            Vec8 v0 = xv[(0 * K + k_base) / 8];
            Vec8 v1 = xv[(1 * K + k_base) / 8];
            Vec8 v2 = xv[(2 * K + k_base) / 8];
            Vec8 v3 = xv[(3 * K + k_base) / 8];
            Vec8 v4 = xv[(4 * K + k_base) / 8];
            Vec8 v5 = xv[(5 * K + k_base) / 8];
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                for (int ki = 0; ki < 4; ++ki) {
                float w0 = float((p0 >> (ki * 8)) & 0xFFu) * s0 + b0;
                float w1 = float((p1 >> (ki * 8)) & 0xFFu) * s1 + b1;
                float w2 = float((p2 >> (ki * 8)) & 0xFFu) * s2 + b2;
                float w3 = float((p3 >> (ki * 8)) & 0xFFu) * s3 + b3;
                acc[0 * 6 + 0] += float(v0[ki + koff]) * w0;
                acc[0 * 6 + 1] += float(v1[ki + koff]) * w0;
                acc[0 * 6 + 2] += float(v2[ki + koff]) * w0;
                acc[0 * 6 + 3] += float(v3[ki + koff]) * w0;
                acc[0 * 6 + 4] += float(v4[ki + koff]) * w0;
                acc[0 * 6 + 5] += float(v5[ki + koff]) * w0;
                acc[1 * 6 + 0] += float(v0[ki + koff]) * w1;
                acc[1 * 6 + 1] += float(v1[ki + koff]) * w1;
                acc[1 * 6 + 2] += float(v2[ki + koff]) * w1;
                acc[1 * 6 + 3] += float(v3[ki + koff]) * w1;
                acc[1 * 6 + 4] += float(v4[ki + koff]) * w1;
                acc[1 * 6 + 5] += float(v5[ki + koff]) * w1;
                acc[2 * 6 + 0] += float(v0[ki + koff]) * w2;
                acc[2 * 6 + 1] += float(v1[ki + koff]) * w2;
                acc[2 * 6 + 2] += float(v2[ki + koff]) * w2;
                acc[2 * 6 + 3] += float(v3[ki + koff]) * w2;
                acc[2 * 6 + 4] += float(v4[ki + koff]) * w2;
                acc[2 * 6 + 5] += float(v5[ki + koff]) * w2;
                acc[3 * 6 + 0] += float(v0[ki + koff]) * w3;
                acc[3 * 6 + 1] += float(v1[ki + koff]) * w3;
                acc[3 * 6 + 2] += float(v2[ki + koff]) * w3;
                acc[3 * 6 + 3] += float(v3[ki + koff]) * w3;
                acc[3 * 6 + 4] += float(v4[ki + koff]) * w3;
                acc[3 * 6 + 5] += float(v5[ki + koff]) * w3;
            }
            }
        }
        

        _Pragma("unroll")
        for (int i = 0; i < 24; ++i) {
            acc[i] = simd_sum(acc[i]);
        }

        if (lane < 24) {
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }
    
"""#,
        ),
    ]
}
