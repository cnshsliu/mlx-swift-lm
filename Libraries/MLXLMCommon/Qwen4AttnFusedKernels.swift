// Fused Qwen4 dense-arm attention: the Metal sources of oMLX
// `patches/mlx_vlm_qwen4_exp_compat/.../qwen4_exp/attn_fused.py`, copied verbatim
// (generated, do not edit by hand). oMLX is Apache-2.0
// (https://github.com/jundot/omlx); they transcribe MLX 0.32.2 vector SDPA and
// rms_norm (MIT, Copyright © 2023 Apple Inc.).

enum Qwen4AttnFusedKernels {
    /// oMLX `_PREP_SOURCE`: q/k RMS norms (MLX's rms_single_row layout) and the partial MRoPE of every head and row in one launch.
    static let prep_source = #"""
    constexpr int SIMD_SIZE = 32;
    constexpr int N_READS = 4;
    const uint axis_size = D;
    const uint lid = thread_position_in_threadgroup.x;
    const uint simd_lane_id = thread_index_in_simdgroup;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int h = threadgroup_position_in_grid.x;
    const int t = threadgroup_position_in_grid.y;
    const int q_len = threadgroups_per_grid.y;
    const bool is_q = h < QH;

    threadgroup float local_inv_mean[1];
    threadgroup float local_sums[SIMD_SIZE];
    threadgroup T normed[D];

    const device T* x = is_q
        ? q_proj + (size_t)t * (QH * 2 * D) + h * 2 * D
        : k_proj + (size_t)t * (KH * D) + (h - QH) * D;
    const device float* w = is_q ? q_scale : k_scale;

    // mx.fast.rms_norm on the FP32 cast of the projection.
    float acc = 0;
    float thread_x[N_READS];
    x += lid * N_READS;
    w += lid * N_READS;
    for (int i = 0; i < N_READS; i++) {
        thread_x[i] = static_cast<float>(x[i]);
        acc += thread_x[i] * thread_x[i];
    }
    acc = simd_sum(acc);
    if (simd_group_id == 0) {
        local_sums[simd_lane_id] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane_id == 0) {
        local_sums[simd_group_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group_id == 0) {
        acc = simd_sum(local_sums[simd_lane_id]);
        if (simd_lane_id == 0) {
            local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < N_READS; i++) {
        // The FP32 norm output, then its cast back to the activation dtype.
        const float y = w[i] * static_cast<float>(thread_x[i] * local_inv_mean[0]);
        normed[lid * N_READS + i] = static_cast<T>(y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mlx-vlm's MRoPE kernel over [1, heads, q_len, D].
    const int half_dim = ROT / 2;
    device T* x_out = is_q
        ? queries + ((size_t)h * q_len + t) * D
        : keys + ((size_t)(h - QH) * q_len + t) * D;
    for (int slot = int(lid); slot < half_dim + D - ROT; slot += 64) {
        if (slot >= half_dim) {
            const int pass_d = ROT + slot - half_dim;
            x_out[pass_d] = normed[pass_d];
            continue;
        }
        int freq_idx = slot;
        int d = freq_idx;
        int pair_d = d + half_dim;
        // POS_NDIM is a template argument, not a macro, so #if cannot test it.
        const int axis = POS_NDIM == 3 ? int(position_selector[freq_idx]) : 0;
        float pos = static_cast<float>(position_ids[axis * q_len + t]);
        float angle = pos * static_cast<float>(inv_freq[freq_idx]);
        if (rope_scale[0] != 1.0f) {
            // YaRN runs mlx-vlm's eager MRoPE instead: precise cos/sin times
            // the attention scaling, rounded to T, then T arithmetic with
            // each product rounded (MLX does not contract it into an fma).
#pragma clang fp contract(off)
            const T c = static_cast<T>(metal::precise::cos(angle) * rope_scale[0]);
            const T s = static_cast<T>(metal::precise::sin(angle) * rope_scale[0]);
            const T xv = normed[d];
            const T xp = normed[pair_d];
            x_out[d] = xv * c + (-xp) * s;
            x_out[pair_d] = xp * c + xv * s;
            continue;
        }
        float c = metal::cos(angle);
        float s = metal::sin(angle);
        float xv = static_cast<float>(normed[d]);
        float xp = static_cast<float>(normed[pair_d]);
        x_out[d] = static_cast<T>(xv * c - xp * s);
        x_out[pair_d] = static_cast<T>(xp * c + xv * s);
    }
"""#

    /// oMLX `_CHAIN_MACROS`: the four-keys-ahead load/score/update chain of MLX's vector SDPA.
    static let chain_macros = #"""
#define LOAD_K(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* kq = kp + ((idx) - first) / STRIDE * k_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            ks##slot[e] = kq[e];                                            \
        }                                                                   \
    }
#define LOAD_V(slot, idx)                                                   \
    if ((idx) < N) {                                                        \
        const device T* vq = vp + ((idx) - first) / STRIDE * v_inner;        \
        for (int e = 0; e < PT; e++) {                                      \
            vs##slot[e] = vq[e];                                            \
        }                                                                   \
    }
#define SCORE(slot)                                                         \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = 0;                                                        \
        for (int e = 0; e < PT; e++) {                                      \
            score += q[j][e] * static_cast<U>(ks##slot[e]);                 \
        }                                                                   \
        scores[j][slot] = simd_sum(score);                                  \
    }
#define UPDATE(slot)                                                        \
    for (int j = 0; j < HPT; j++) {                                         \
        U score = scores[j][slot];                                          \
        U new_max = max(max_score[j], score);                               \
        U factor = fast::exp(max_score[j] - new_max);                       \
        U exp_score = fast::exp(score - new_max);                           \
        max_score[j] = new_max;                                             \
        sum_exp_score[j] = sum_exp_score[j] * factor + exp_score;           \
        for (int e = 0; e < PT; e++) {                                      \
            o[j][e] = o[j][e] * factor + exp_score * static_cast<U>(vs##slot[e]); \
        }                                                                   \
    }
#define CHAIN(first_key)                                                    \
    T ks0[PT], vs0[PT], ks1[PT], vs1[PT], ks2[PT], vs2[PT], ks3[PT], vs3[PT]; \
    LOAD_K(0, first_key) LOAD_V(0, first_key)                               \
    LOAD_K(1, first_key + STRIDE) LOAD_V(1, first_key + STRIDE)             \
    LOAD_K(2, first_key + 2 * STRIDE) LOAD_V(2, first_key + 2 * STRIDE)     \
    LOAD_K(3, first_key + 3 * STRIDE) LOAD_V(3, first_key + 3 * STRIDE)     \
    for (int i = first_key; i < N; i += 4 * STRIDE) {                       \
        U scores[HPT][4];                                                   \
        SCORE(0)                                                            \
        if (i + STRIDE < N) { SCORE(1) }                                    \
        if (i + 2 * STRIDE < N) { SCORE(2) }                                \
        if (i + 3 * STRIDE < N) { SCORE(3) }                                \
        LOAD_K(0, i + 4 * STRIDE)                                           \
        LOAD_K(1, i + 5 * STRIDE)                                           \
        LOAD_K(2, i + 6 * STRIDE)                                           \
        LOAD_K(3, i + 7 * STRIDE)                                           \
        UPDATE(0)                                                           \
        LOAD_V(0, i + 4 * STRIDE)                                           \
        if (i + STRIDE >= N) break;                                         \
        UPDATE(1)                                                           \
        LOAD_V(1, i + 5 * STRIDE)                                           \
        if (i + 2 * STRIDE >= N) break;                                     \
        UPDATE(2)                                                           \
        LOAD_V(2, i + 6 * STRIDE)                                           \
        if (i + 3 * STRIDE >= N) break;                                     \
        UPDATE(3)                                                           \
        LOAD_V(3, i + 7 * STRIDE)                                           \
    }
"""#

    /// oMLX `_ONE_PASS_CHAINS`: sdpa_vector (one pass) as chains, one simdgroup per (head group, chain).
    static let one_pass_chains = #"""
    constexpr int BN = 32;
    constexpr int PT = D / 32;
    constexpr int STRIDE = BN;
    typedef float U;
    const uint lane = thread_index_in_simdgroup;
    const uint f = threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup;
    const int s = int(f % BN);
    const int hg = int(f / BN);
    const int kv = threadgroup_position_in_grid.y;
    const int row = threadgroup_position_in_grid.z;
    const int rows = threadgroups_per_grid.z;
    const int H = GQA * int(threadgroups_per_grid.y);
    const int N = int(n_keys[0]) - rows + row + 1;
    const float sc = scale[0];

    U q[HPT][PT];
    U o[HPT][PT];
    U max_score[HPT];
    U sum_exp_score[HPT];
    for (int j = 0; j < HPT; j++) {
        const int head = kv * GQA + hg * HPT + j;
        const device T* qp = queries + ((size_t)head * rows + row) * D + lane * PT;
        for (int e = 0; e < PT; e++) {
            q[j][e] = static_cast<U>(sc) * qp[e];
            o[j][e] = 0;
        }
        max_score[j] = Limits<U>::finite_min;
        sum_exp_score[j] = 0;
    }
    const int first = s;
    const int k_inner = STRIDE * int(keys_strides[2]);
    const int v_inner = STRIDE * int(values_strides[2]);
    const device T* kp = keys + kv * keys_strides[1] + first * keys_strides[2] + lane * PT;
    const device T* vp = values + kv * values_strides[1] + first * values_strides[2] + lane * PT;
    CHAIN(first)

    for (int j = 0; j < HPT; j++) {
        const int head = kv * GQA + hg * HPT + j;
        const size_t c = (size_t)(row * H + head) * BN + s;
        if (lane == 0) {
            maxs[c] = max_score[j];
            sums[c] = sum_exp_score[j];
        }
        // [row, head, dim, chain]: the combine reads a dim's 32 chains at once.
        for (int e = 0; e < PT; e++) {
            outs[((size_t)(row * H + head) * D + lane * PT + e) * BN + s] = o[j][e];
        }
    }
"""#

    /// oMLX `_ONE_PASS_COMBINE`: sdpa_vector's closing reduction for one (head, row), then the gate.
    static let one_pass_combine = #"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int PT = D / BD;
    typedef float U;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int head = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int H = threadgroups_per_grid.x;
    const size_t c0 = (size_t)(row * H + head) * BN;

    U max_score = maxs[c0 + simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U sum_exp_score = simd_sum(sums[c0 + simd_lid] * factor);
    U o[PT];
    for (int i = 0; i < PT; i++) {
        // MLX's outputs[simd_gid * BD + simd_lid]: dim simd_gid * PT + i of
        // chain simd_lid.
        o[i] = simd_sum(
            outs[((size_t)(row * H + head) * D + simd_gid * PT + i) * BN + simd_lid] * factor);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    }
    if (simd_lid == 0) {
        // MLX's multiply by the gate's sigmoid, both in the activation dtype.
        const size_t base = (size_t)row * (H * D) + head * D + simd_gid * PT;
        for (int i = 0; i < PT; i++) {
            out[base + i] = static_cast<T>(o[i]) * gate[base + i];
        }
    }
"""#

    /// oMLX `_TWO_PASS_CHAINS`: sdpa_vector_2pass_1.
    static let two_pass_chains = #"""
    constexpr int PT = D / 32;
    constexpr int HPT = 1;
    constexpr int STRIDE = BLOCKS;
    typedef float U;
    const uint lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.x;
    const int block = int(threadgroup_position_in_grid.z) % BLOCKS;
    const int row = int(threadgroup_position_in_grid.z) / BLOCKS;
    const int rows = int(threadgroups_per_grid.z) / BLOCKS;
    const int H = GQA * int(threadgroups_per_grid.x);
    const int head = GQA * kv + int(thread_position_in_threadgroup.y);
    const int N = int(n_keys[0]) - rows + row + 1;
    const float sc = scale[0];

    U q[HPT][PT];
    U o[HPT][PT];
    U max_score[HPT];
    U sum_exp_score[HPT];
    const device T* qp = queries + ((size_t)head * rows + row) * D + lane * PT;
    for (int e = 0; e < PT; e++) {
        q[0][e] = static_cast<U>(sc) * qp[e];
        o[0][e] = 0;
    }
    max_score[0] = Limits<U>::finite_min;
    sum_exp_score[0] = 0;
    const int first = block;
    const int k_inner = STRIDE * int(keys_strides[2]);
    const int v_inner = STRIDE * int(values_strides[2]);
    const device T* kp = keys + kv * keys_strides[1] + first * keys_strides[2] + lane * PT;
    const device T* vp = values + kv * values_strides[1] + first * values_strides[2] + lane * PT;
    CHAIN(first)

    const size_t c = (size_t)(row * H + head) * BLOCKS + block;
    if (lane == 0) {
        sums[c] = sum_exp_score[0];
        maxs[c] = max_score[0];
    }
    for (int e = 0; e < PT; e++) {
        partials[c * D + lane * PT + e] = static_cast<T>(o[0][e]);
    }
"""#

    /// oMLX `_TWO_PASS_COMBINE`: sdpa_vector_2pass_2, then the gate.
    static let two_pass_combine = #"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int head = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int H = threadgroups_per_grid.x;
    const size_t q_offset = (size_t)row * H + head;
    const device T* pp = partials + q_offset * BLOCKS * D + simd_gid * D
        + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * BLOCKS;
    const device float* mp = maxs + q_offset * BLOCKS;

    U sum_exp_score = 0.0;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < BLOCKS / BN; ++b) {
        U factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(pp[i]);
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        // MLX's multiply by the gate's sigmoid, both in the activation dtype.
        const size_t base = (size_t)row * (H * D) + head * D + simd_gid * elem_per_thread;
        for (int i = 0; i < elem_per_thread; i++) {
            out[base + i] = static_cast<T>(o[i]) * gate[base + i];
        }
    }
"""#

}