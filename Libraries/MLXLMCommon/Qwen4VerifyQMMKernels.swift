// oMLX `qwen35_verify_qmm.py`, the `sg8` kernel family.
//
// The eight Metal bodies below are the output of oMLX's own generator
// (`_sg8_source` + `_with_group_sums`), captured by running it and embedded
// verbatim, because the generator's indentation is part of the source it
// emits. oMLX is Apache-2.0 (https://github.com/jundot/omlx); its sg8 kernels
// are adapted from MTPLX (Copyright 2026 Youssof Altoukhi, Apache-2.0,
// https://github.com/youssofal/mtplx) and Splash (Apache-2.0,
// https://github.com/incoai/splash).
//
// Do not edit the strings by hand: regenerate them from the reference module.

enum Qwen4VerifyQMMKernels {
    /// Keyed by (matrices in the launch, precomputed group sums, fp16 operands).
    static let sg8: [(mats: Int, sums: Bool, half: Bool, source: String)] = [
        (1, false, false, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((wds[0] >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        return ((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16) | 0x43004300u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
                xsum += float2(float(xa[j]), float(xb[j]));
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[1 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 t = sum_parts(part, 0, c, lane);
            float2 v = t;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (1, false, true, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((((wds[0] >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u;
        return ((((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16)) << 3) | 0x58005800u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
                xsum += float2(float(xa[j]), float(xb[j]));
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[1 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 t = sum_parts(part, 0, c, lane);
            float2 v = t;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (1, true, false, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((wds[0] >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        return ((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16) | 0x43004300u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(xs[min(int(fn), M - 1) * GROUPS + g],
                             xs[min(int(fn) + 1, M - 1) * GROUPS + g]);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[1 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 t = sum_parts(part, 0, c, lane);
            float2 v = t;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (1, true, true, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((((wds[0] >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u;
        return ((((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16)) << 3) | 0x58005800u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(xs[min(int(fn), M - 1) * GROUPS + g],
                             xs[min(int(fn) + 1, M - 1) * GROUPS + g]);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[1 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 t = sum_parts(part, 0, c, lane);
            float2 v = t;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (2, false, false, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((wds[0] >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        return ((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16) | 0x43004300u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    float2 out1[CT];
    for (int c = 0; c < CT; ++c) out1[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1[CT];
        for (int c = 0; c < CT; ++c) acc1[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
                xsum += float2(float(xa[j]), float(xb[j]));
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
                {
                    const device uchar* wg =
                        (const device uchar*)w_q2 + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc1[c], a, b, acc1[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
            {
                float s = float(scales2[n * GROUPS + g]);
                float bias = float(biases2[n * GROUPS + g]);
                float2 a2 = float2(acc1[c].thread_elements()[0], acc1[c].thread_elements()[1]);
                out1[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[2 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    for (int c = 0; c < CT; ++c) part[((1 * CT + c) * NSG + sg) * 32 + lane] = out1[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 g2 = float2(T(sum_parts(part, 0, c, lane).x), T(sum_parts(part, 0, c, lane).y));
            float2 u2 = float2(T(sum_parts(part, 1, c, lane).x), T(sum_parts(part, 1, c, lane).y));
            float2 v = g2 / (1.0f + exp(-g2)) * u2;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (2, false, true, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((((wds[0] >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u;
        return ((((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16)) << 3) | 0x58005800u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    float2 out1[CT];
    for (int c = 0; c < CT; ++c) out1[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1[CT];
        for (int c = 0; c < CT; ++c) acc1[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
                xsum += float2(float(xa[j]), float(xb[j]));
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
                {
                    const device uchar* wg =
                        (const device uchar*)w_q2 + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc1[c], a, b, acc1[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
            {
                float s = float(scales2[n * GROUPS + g]);
                float bias = float(biases2[n * GROUPS + g]);
                float2 a2 = float2(acc1[c].thread_elements()[0], acc1[c].thread_elements()[1]);
                out1[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[2 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    for (int c = 0; c < CT; ++c) part[((1 * CT + c) * NSG + sg) * 32 + lane] = out1[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 g2 = float2(T(sum_parts(part, 0, c, lane).x), T(sum_parts(part, 0, c, lane).y));
            float2 u2 = float2(T(sum_parts(part, 1, c, lane).x), T(sum_parts(part, 1, c, lane).y));
            float2 v = g2 / (1.0f + exp(-g2)) * u2;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (2, true, false, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((wds[0] >> (4 * j)) & 0x000F000Fu) | 0x43004300u;
        return ((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16) | 0x43004300u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    float2 out1[CT];
    for (int c = 0; c < CT; ++c) out1[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1[CT];
        for (int c = 0; c < CT; ++c) acc1[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(xs[min(int(fn), M - 1) * GROUPS + g],
                             xs[min(int(fn) + 1, M - 1) * GROUPS + g]);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
                {
                    const device uchar* wg =
                        (const device uchar*)w_q2 + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc1[c], a, b, acc1[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
            {
                float s = float(scales2[n * GROUPS + g]);
                float bias = float(biases2[n * GROUPS + g]);
                float2 a2 = float2(acc1[c].thread_elements()[0], acc1[c].thread_elements()[1]);
                out1[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[2 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    for (int c = 0; c < CT; ++c) part[((1 * CT + c) * NSG + sg) * 32 + lane] = out1[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 g2 = float2(T(sum_parts(part, 0, c, lane).x), T(sum_parts(part, 0, c, lane).y));
            float2 u2 = float2(T(sum_parts(part, 1, c, lane).x), T(sum_parts(part, 1, c, lane).y));
            float2 v = g2 / (1.0f + exp(-g2)) * u2;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
        (2, true, true, #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {
        if (BITS == 4) {
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        } else {
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }
    };
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {
        if (BITS == 4)
            return ((((wds[0] >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u;
        return ((((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16)) << 3) | 0x58005800u;
    };
    float2 out0[CT];
    for (int c = 0; c < CT; ++c) out0[c] = float2(0.0f);
    float2 out1[CT];
    for (int c = 0; c < CT; ++c) out1[c] = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc0[CT];
        for (int c = 0; c < CT; ++c) acc0[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1[CT];
        for (int c = 0; c < CT; ++c) acc1[c] = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(xs[min(int(fn), M - 1) * GROUPS + g],
                             xs[min(int(fn) + 1, M - 1) * GROUPS + g]);
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                xa[j] = va[j];
                xb[j] = vb[j];
            }
            for (int c = 0; c < CT; ++c) {
                int n = nbase + c * 8 + int(fm);
                {
                    const device uchar* wg =
                        (const device uchar*)w_q + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc0[c], a, b, acc0[c]);
                    }
                }
                {
                    const device uchar* wg =
                        (const device uchar*)w_q2 + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc1[c], a, b, acc1[c]);
                    }
                }
            }
        }
        // Lanes sharing fn differ only in the fm bits of the lane id.
        for (int c = 0; c < CT; ++c) {
            long n = nbase + c * 8 + int(fm);
            {
                float s = float(scales[n * GROUPS + g]);
                float bias = float(biases[n * GROUPS + g]);
                float2 a2 = float2(acc0[c].thread_elements()[0], acc0[c].thread_elements()[1]);
                out0[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
            {
                float s = float(scales2[n * GROUPS + g]);
                float bias = float(biases2[n * GROUPS + g]);
                float2 a2 = float2(acc1[c].thread_elements()[0], acc1[c].thread_elements()[1]);
                out1[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }
        }
    }
    threadgroup float2 part[2 * NSG * CT * 32];
    for (int c = 0; c < CT; ++c) part[((0 * CT + c) * NSG + sg) * 32 + lane] = out0[c];
    for (int c = 0; c < CT; ++c) part[((1 * CT + c) * NSG + sg) * 32 + lane] = out1[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    };
    if (sg == 0) {
        for (int c = 0; c < CT; ++c) {
            int n = nbase + c * 8 + int(fm);
            float2 g2 = float2(T(sum_parts(part, 0, c, lane).x), T(sum_parts(part, 0, c, lane).y));
            float2 u2 = float2(T(sum_parts(part, 1, c, lane).x), T(sum_parts(part, 1, c, lane).y));
            float2 v = g2 / (1.0f + exp(-g2)) * u2;
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }
    }
"""#),
    ]
}
