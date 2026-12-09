// Metal sources for the fused Qwen4 GatedDeltaNet decode/verify step.
//
// Copied from oMLX (Apache-2.0, https://github.com/jundot/omlx)
// omlx/patches/qwen35_gdn_prework.py: `_L2_SUM_HEADER`, `_QWEN4_DECODE_HEADER`
// (verbatim) and `_QWEN4_VERIFY_STEP_SOURCE` with the `__STATES__` hook empty.
// oMLX adapted the prework from mlx-serve (src/transformer.zig,
// GDN_PREWORK_SOURCE); the recurrence follows mlx-lm's
// `gated_delta_step_packed_btree` (MIT). The only edit: the stacked `proj`
// row reads become reads of the separate `qkv`, `z`, `b_in`, `a_in` inputs.
// See Qwen4GDNStepFused.swift for the launch logic.

enum Qwen4GDNStepFusedKernels {
    /// `_QWEN4_DECODE_HEADER` + `_L2_SUM_HEADER`.
    static let decodeHeader = #"""

    inline float omlx_log1p(float x) {
        float xp1 = 1.0f + x;
        if (xp1 == metal::numeric_limits<float>::max()) {
            return metal::numeric_limits<float>::max();
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * (metal::log(xp1) / (xp1 - 1.0f));
    }

    // nn.softplus(x) = logaddexp(x, 0) as MLX's LogAddExp runs it in T:
    // BF16 rounds exp and log1p to T, while FP16 takes the native half exp
    // and adds MLX's float log1p unrounded.
    template <typename T>
    inline T omlx_softplus(T x) {
        const T neg_abs = -metal::abs(x);
        const T positive = metal::max(x, T(0));
        if constexpr (metal::is_same_v<T, half>) {
            return T(float(positive) + omlx_log1p(float(metal::exp(neg_abs))));
        } else {
            const T exp_term = T(metal::precise::exp(float(neg_abs)));
            const T log_term = T(omlx_log1p(float(exp_term)));
            return T(float(positive) + float(log_term));
        }
    }

    template <typename T>
    inline float omlx_l2_row_sum(T partial) {
        if constexpr (metal::is_same_v<T, half>) {
            return float(simd_sum(partial));
        } else {
            float tv = float(partial);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            return tv;
        }
    }
"""#

    /// `_QWEN4_VERIFY_STEP_SOURCE` (no per-step states), separate projection inputs.
    static let verifyStep = #"""

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / uint(HV / HK);
    constexpr uint simdgroups = uint(DV) / 8;
    threadgroup T tq[S * DK];
    threadgroup T tk[S * DK];
    threadgroup T tv[S * DV];
    threadgroup T ty[S * DV];
    threadgroup float tg_g[S];
    threadgroup T tg_beta[S];

    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = DK / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    const int lane_in_row = int(lane) & (lanes_per_row - 1);
    const int dv_idx = int(sg) * rows_per_simdgroup + int(lane) / lanes_per_row;
    const int state_offset =
        (int(hv) * DV + dv_idx) * DK + lane_in_row * values_per_lane;

    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) {
      state[i] = static_cast<float>(state_in[state_offset + i]);
    }

    for (uint task = sg; task < 3 * uint(S); task += simdgroups) {
        const uint t = task / 3;
        const bool is_q = task % 3 == 0;
        const bool is_k = task % 3 == 1;
        const uint head = (is_q || is_k) ? hk : hv;
        const uint channel_base = is_q ? head * uint(DK)
                           : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                                   : 2 * uint(HK) * uint(DK) + head * uint(DV));
        const bool write_conv = !(is_q || is_k) || (hv % uint(HV / HK)) == 0;

        T activated[4];
        T l2acc = T(0);
        for (uint i = 0; i < 4; ++i) {
            uint channel = channel_base + lane * 4 + i;
            float acc = 0.0f;
            for (uint tap = 0; tap < 3; ++tap) {
                const uint src = t + tap;
                const T xv = src < 3 ? conv_state[src * uint(C) + channel]
                                     : qkv[(src - 3) * uint(C) + channel];
                acc += float(xv) * float(conv_w[channel * 4 + tap]);
            }
            const T x_t = qkv[t * uint(C) + channel];
            acc += float(x_t) * float(conv_w[channel * 4 + 3]);
            const T conv = T(acc);
            const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
            const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
            activated[i] = act;
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
            if (write_conv) {
                window[(3 + t) * uint(C) + channel] = x_t;
                if (t == 0) {
                    for (uint row = 0; row < 3; ++row) {
                        window[row * uint(C) + channel] = conv_state[row * uint(C) + channel];
                        const uint src = uint(S) + row;
                        conv_out[row * uint(C) + channel] = src < 3
                            ? conv_state[src * uint(C) + channel]
                            : qkv[(src - 3) * uint(C) + channel];
                    }
                }
            }
        }

        if (is_q || is_k) {
            float tv_sum = omlx_l2_row_sum(l2acc);
            const T eps_l2 = T(float(T(tv_sum)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps_l2)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                if (is_q) {
                    tq[t * DK + lane * 4 + i] = T(float(l2) * float(q_scale));
                } else {
                    tk[t * DK + lane * 4 + i] = l2;
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                tv[t * DV + lane * 4 + i] = activated[i];
            }
        }
    }
    if (sg == simdgroups - 1 && lane < uint(S)) {
        const uint t = lane;
        const uint head = hv;
        const T bv = b_in[t * uint(HV) + head];
        // MLX's Sigmoid functor, rounded to T once.
        const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
        tg_beta[t] = T((bv < T(0)) ? by : 1 - by);

        const T apd = T(float(a_in[t * uint(HV) + head]) + float(dt_bias[head]));
        const T sp = omlx_softplus(apd);
        float ea = metal::precise::exp(float(A_log[head]));
        tg_g[t] = metal::precise::exp(-(ea * float(sp)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < uint(S); ++t) {
        float gt = static_cast<float>(tg_g[t]);
        const threadgroup T* q_ = tq + t * DK + lane_in_row * values_per_lane;
        const threadgroup T* k_ = tk + t * DK + lane_in_row * values_per_lane;

        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] * gt;
            acc += state[e] * static_cast<float>(k_[e]);
          }
          part[pb] = acc;
        }
        float kv_mem =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);

        auto delta =
            (static_cast<float>(tv[t * DV + dv_idx]) - kv_mem) *
            static_cast<float>(tg_beta[t]);

        for (int pb = 0; pb < partials_per_lane; ++pb) {
          float acc = 0.0f;
          for (int i = 0; i < 4; ++i) {
            int e = pb * 4 + i;
            state[e] = state[e] + static_cast<float>(k_[e]) * delta;
            acc += state[e] * static_cast<float>(q_[e]);
          }
          part[pb] = acc;
        }
        float row_out =
            ((part[0] + part[1]) + (part[2] + part[3])) +
            ((part[4] + part[5]) + (part[6] + part[7]));
        row_out += simd_shuffle_xor(row_out, 1);
        row_out += simd_shuffle_xor(row_out, 2);
        if (lane_in_row == 0) {
          ty[t * DV + dv_idx] = static_cast<T>(row_out);
        }
    }
    for (int i = 0; i < values_per_lane; ++i) {
      state_out[state_offset + i] = static_cast<float>(state[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < uint(S)) {
        const uint t = sg;
        uint base = (t * uint(HV) + hv) * uint(DV) + lane * 4;
        uint z_base = (t * uint(HV) + hv) * uint(DV) + lane * 4;
        float xs[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            xs[i] = float(ty[t * DV + lane * 4 + i]);
            sumsq += xs[i] * xs[i];
        }
        sumsq = simd_sum(sumsq);
        float inv = metal::precise::rsqrt(sumsq / float(DV) + float(eps));
        for (uint i = 0; i < 4; ++i) {
            const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
            float zv = float(z[z_base + i]);
            float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
            float sig = zv < 0.0f ? sy : 1.0f - sy;
            out[base + i] = T(float(normed) * sig);
        }
    }
"""#
}
