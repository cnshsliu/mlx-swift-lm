// oMLX `qwen35_verify_qmm.py` `_sg8_group_source`: one sg8 launch for every
// projection that shares an input. The body is generated per (output sizes,
// bits) tuple, so the tuples NovaMLX actually uses are captured from oMLX's own
// generator and keyed here; an unlisted tuple simply declines the group launch
// and the caller falls back to per-projection sg8 / `RowExactQMV`.
//
// oMLX is Apache-2.0 (https://github.com/jundot/omlx); sg8 derives from MTPLX
// (Copyright 2026 Youssof Altoukhi, Apache-2.0) and Splash (Apache-2.0,
// https://github.com/incoai/splash).
//
// Do not edit by hand: regenerate from the reference module.

enum Qwen4VerifyQMMGroupKernels {
    struct Entry {
        let ns: [Int]
        let bits: [Int]
        let half: Bool
        let source: String
    }

    static let all: [Entry] = [
        Entry(
            ns: [8192, 512, 512, 640], bits: [4, 4, 4, 4], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1088) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1152) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 512;
        wbits = 4;
        n = (tile - 1088) * 8 + int(fm);
    } else if (tile < 1232) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 640;
        wbits = 4;
        n = (tile - 1152) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 512, 512, 640], bits: [4, 4, 4, 4], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1088) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1152) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 512;
        wbits = 4;
        n = (tile - 1088) * 8 + int(fm);
    } else if (tile < 1232) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 640;
        wbits = 4;
        n = (tile - 1152) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 4096, 32, 32], bits: [4, 4, 4, 4], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1536) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1540) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 32;
        wbits = 4;
        n = (tile - 1536) * 8 + int(fm);
    } else if (tile < 1544) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 32;
        wbits = 4;
        n = (tile - 1540) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 4096, 32, 32], bits: [4, 4, 4, 4], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1536) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1540) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 32;
        wbits = 4;
        n = (tile - 1536) * 8 + int(fm);
    } else if (tile < 1544) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 32;
        wbits = 4;
        n = (tile - 1540) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 4096], bits: [4, 4], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1536) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 4096], bits: [4, 4], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1536) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 1024) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [4096, 4096], bits: [4, 4], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 512) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 4096;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1024) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 512) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [4096, 4096], bits: [4, 4], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 512) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 4096;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1024) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 4096;
        wbits = 4;
        n = (tile - 512) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [1024, 1024, 1024], bits: [4, 4, 4], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 128) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 1024;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 256) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 1024;
        wbits = 4;
        n = (tile - 128) * 8 + int(fm);
    } else if (tile < 384) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 1024;
        wbits = 4;
        n = (tile - 256) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [1024, 1024, 1024], bits: [4, 4, 4], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 128) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 1024;
        wbits = 4;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 256) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 1024;
        wbits = 4;
        n = (tile - 128) * 8 + int(fm);
    } else if (tile < 384) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 1024;
        wbits = 4;
        n = (tile - 256) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 512, 512, 640], bits: [5, 5, 5, 5], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 5;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1088) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 5;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1152) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 512;
        wbits = 5;
        n = (tile - 1088) * 8 + int(fm);
    } else if (tile < 1232) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 640;
        wbits = 5;
        n = (tile - 1152) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [8192, 512, 512, 640], bits: [5, 5, 5, 5], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 1024) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 8192;
        wbits = 5;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 1088) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 5;
        n = (tile - 1024) * 8 + int(fm);
    } else if (tile < 1152) {
        wbase = (const device uchar*)w2;
        sp = s2;
        bp = b2;
        yp = y2;
        n_out = 512;
        wbits = 5;
        n = (tile - 1088) * 8 + int(fm);
    } else if (tile < 1232) {
        wbase = (const device uchar*)w3;
        sp = s3;
        bp = b3;
        yp = y3;
        n_out = 640;
        wbits = 5;
        n = (tile - 1152) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [4096, 512], bits: [8, 8], half: false,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 512) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 4096;
        wbits = 8;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 576) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 8;
        n = (tile - 512) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((w0 >> (4 * j)) & 0x000F000Fu) | 0x43004300u
                    : ((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16) | 0x43004300u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
        Entry(
            ns: [4096, 512], bits: [8, 8], half: true,
            source: #"""

    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
    if (tile < 512) {
        wbase = (const device uchar*)w0;
        sp = s0;
        bp = b0;
        yp = y0;
        n_out = 4096;
        wbits = 8;
        n = (tile - 0) * 8 + int(fm);
    } else if (tile < 576) {
        wbase = (const device uchar*)w1;
        sp = s1;
        bp = b1;
        yp = y1;
        n_out = 512;
        wbits = 8;
        n = (tile - 512) * 8 + int(fm);
    }
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            } else {
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? ((((w0 >> (4 * j)) & 0x000F000Fu)) << 3) | 0x58005800u
                    : ((((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)) << 3) | 0x58005800u;
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
        }
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }

"""#,
        ),
    ]
}
