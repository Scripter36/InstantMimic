#if defined(__CUDA_ARCH__)
// Single-CTA-per-env fused LBS fixed-1 forward (cached-force & full-force),
// backward (adjoint-tree + direct muscle activation grad), and force-cache
// precompute CUDA kernels.
//
// Key optimizations on sm_120 (RTX 5090):
//   - Compile-bucketed SMEM (<= 7.14 KB on 25-body / 388-seg / 144-muscle
//     models) keeping rcom in Warp-0 registers so 14-15 CTAs/SM fit (1 full
//     wave at B=2048, 2 waves at B=4096).
//   - Pre-packed coalesced segment table (apply_seg_meta + apply_seg_lw0/lw1)
//     replacing 7 indirect/scattered global loads with 2-3 coalesced loads.
//   - Full-force & force-cache fold rigid same-body segments offline,
//     evaluating only cross-body apply segments (~2.4x less compute).
//   - Stage 3 assigns each thread a body-homogeneous chunk of endpoint events:
//     s_R[body] is loaded once into registers, all chunk events accumulate in
//     registers, and a single warp-segmented __shfl_up_sync scan reduces each
//     body into s_wrench.
//   - Zero-atomic Warp-0 tree fold (body_count <= 32) using __syncwarp()
//     instead of per-level __syncthreads() + SMEM atomicAdd (Mode 2 collapses
//     9 barriers to 1 __syncthreads()).
//   - xipos cancels algebraically: M_root = (bp - subtree_com) x F + sum(r x f).

constexpr int kMaxBodies = __INSTANTMIMIC_MAX_BODIES__;
constexpr int kMaxApplySegs = __INSTANTMIMIC_MAX_APPLY_SEGS__;
constexpr int kMaxMuscles = __INSTANTMIMIC_MAX_MUSCLES__;
constexpr int kWarpSize = 32;

#define FUSED_ENV_ROW_PTR(arr, row) \
    (reinterpret_cast<char*>((arr).data) + static_cast<int64_t>(row) * (arr).strides[0])
#define FUSED_ARR2_AT(base, arr, type, j) \
    (*reinterpret_cast<type*>((base) + static_cast<int64_t>(j) * (arr).strides[1]))
#define FUSED_CDOF_LOAD6(cdof_env, cdof, dof, c0, c1, c2, c3, c4, c5) \
    do { \
        const char* _cd_row = (cdof_env) + static_cast<int64_t>(dof) * (cdof).strides[1]; \
        if ((cdof).strides[2] == static_cast<int>(sizeof(float))) { \
            const float* _cd = reinterpret_cast<const float*>(_cd_row); \
            (c0) = _cd[0]; (c1) = _cd[1]; (c2) = _cd[2]; \
            (c3) = _cd[3]; (c4) = _cd[4]; (c5) = _cd[5]; \
        } else { \
            const int64_t _s2 = (cdof).strides[2]; \
            (c0) = *reinterpret_cast<const float*>(_cd_row + 0 * _s2); \
            (c1) = *reinterpret_cast<const float*>(_cd_row + 1 * _s2); \
            (c2) = *reinterpret_cast<const float*>(_cd_row + 2 * _s2); \
            (c3) = *reinterpret_cast<const float*>(_cd_row + 3 * _s2); \
            (c4) = *reinterpret_cast<const float*>(_cd_row + 4 * _s2); \
            (c5) = *reinterpret_cast<const float*>(_cd_row + 5 * _s2); \
        } \
    } while (0)

#define FUSED_QUAT_TO_MAT(q0, q1, q2, q3, m) \
    do { \
        const float _w = (q0), _x = (q1), _y = (q2), _z = (q3); \
        const float _xx = _x * _x, _yy = _y * _y, _zz = _z * _z; \
        const float _xy = _x * _y, _xz = _x * _z, _yz = _y * _z; \
        const float _wx = _w * _x, _wy = _w * _y, _wz = _w * _z; \
        (m)[0] = 1.0f - 2.0f * (_yy + _zz); \
        (m)[1] = 2.0f * (_xy - _wz); \
        (m)[2] = 2.0f * (_xz + _wy); \
        (m)[3] = 2.0f * (_xy + _wz); \
        (m)[4] = 1.0f - 2.0f * (_xx + _zz); \
        (m)[5] = 2.0f * (_yz - _wx); \
        (m)[6] = 2.0f * (_xz - _wy); \
        (m)[7] = 2.0f * (_yz + _wx); \
        (m)[8] = 1.0f - 2.0f * (_xx + _yy); \
    } while (0)

#define FUSED_MAT_MUL_VEC(m, vx, vy, vz, ox, oy, oz) \
    do { \
        (ox) = (m)[0] * (vx) + (m)[1] * (vy) + (m)[2] * (vz); \
        (oy) = (m)[3] * (vx) + (m)[4] * (vy) + (m)[5] * (vz); \
        (oz) = (m)[6] * (vx) + (m)[7] * (vy) + (m)[8] * (vz); \
    } while (0)

#define FUSED_QUAT_ROT_VEC(q, vx, vy, vz, ox, oy, oz) \
    do { \
        const float _qw = (q)[0], _qx = (q)[1], _qy = (q)[2], _qz = (q)[3]; \
        const float _tx = 2.0f * (_qy * (vz) - _qz * (vy)); \
        const float _ty = 2.0f * (_qz * (vx) - _qx * (vz)); \
        const float _tz = 2.0f * (_qx * (vy) - _qy * (vx)); \
        (ox) = (vx) + _qw * _tx + (_qy * _tz - _qz * _ty); \
        (oy) = (vy) + _qw * _ty + (_qz * _tx - _qx * _tz); \
        (oz) = (vz) + _qw * _tz + (_qx * _ty - _qy * _tx); \
    } while (0)

#if __INSTANTMIMIC_FUSED_MODE__ == 0
// ============================================================================
// MODE 0: CACHED-FORCE FORWARD (s_q + union(seg_fvec, wrench) = 5.4 KB ->
// 13 CTAs/SM [1 wave@2k, 2@4k], 100% coalesced Stage 2, reg-Rb[9] Stage 3)
// ============================================================================
{
    __shared__ float s_q[kMaxBodies][4];
    __shared__ union {
        float seg_fvec[kMaxApplySegs][3];
        float wrench[kMaxBodies][6];
    } s_work;

    float rcom_x = 0.0f, rcom_y = 0.0f, rcom_z = 0.0f;
    if (lane_idx < body_count) {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* bq_env = FUSED_ENV_ROW_PTR(body_quat, env_idx);
        const char* sub_env = FUSED_ENV_ROW_PTR(subtree_com, env_idx);
        const wp::vec3 bp = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, lane_idx);
        const wp::quat q = FUSED_ARR2_AT(bq_env, body_quat, const wp::quat, lane_idx);
        const int rid = body_rootid.data[lane_idx];
        const wp::vec3 sc = FUSED_ARR2_AT(sub_env, subtree_com, const wp::vec3, rid);

        const float inv_n = rsqrtf(
            q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-8f);
        s_q[lane_idx][0] = q[0] * inv_n;
        s_q[lane_idx][1] = q[1] * inv_n;
        s_q[lane_idx][2] = q[2] * inv_n;
        s_q[lane_idx][3] = q[3] * inv_n;
        rcom_x = bp[0] - sc[0];
        rcom_y = bp[1] - sc[1];
        rcom_z = bp[2] - sc[2];
    }
    __syncthreads();

    {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* uf_env = FUSED_ENV_ROW_PTR(unit_force_magnitude, env_idx);
#if __INSTANTMIMIC_DIRECT_FORCE__ == 0
        const char* act_env = FUSED_ENV_ROW_PTR(activation, env_idx);
#if __INSTANTMIMIC_INCLUDE_PASSIVE__ != 0
        const char* pf_env = FUSED_ENV_ROW_PTR(passive_force_magnitude, env_idx);
#endif
#endif
        for (int seg = lane_idx; seg < apply_segment_count; seg += blockDim.x) {
            const unsigned int meta = static_cast<unsigned int>(apply_seg_meta.data[seg]);
            const int m = static_cast<int>(meta >> 16);
            float fmag = FUSED_ARR2_AT(uf_env, unit_force_magnitude, const float, m);
#if __INSTANTMIMIC_DIRECT_FORCE__ == 0
            fmag *= FUSED_ARR2_AT(act_env, activation, const float, m);
#if __INSTANTMIMIC_INCLUDE_PASSIVE__ != 0
            fmag += FUSED_ARR2_AT(pf_env, passive_force_magnitude, const float, m);
#endif
#endif
            if (fmag == 0.0f) {
                s_work.seg_fvec[seg][0] = 0.0f;
                s_work.seg_fvec[seg][1] = 0.0f;
                s_work.seg_fvec[seg][2] = 0.0f;
                continue;
            }
            const int b0 = static_cast<int>(meta & 0x7fu);
            const int b1 = static_cast<int>((meta >> 8) & 0xffu);
            const wp::vec4 lw0 = apply_seg_lw0.data[seg];
            const wp::vec4 lw1 = apply_seg_lw1.data[seg];

            float r0x, r0y, r0z, r1x, r1y, r1z;
            FUSED_QUAT_ROT_VEC(s_q[b0], lw0[0], lw0[1], lw0[2], r0x, r0y, r0z);
            FUSED_QUAT_ROT_VEC(s_q[b1], lw1[0], lw1[1], lw1[2], r1x, r1y, r1z);

            const wp::vec3 bp0 = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, b0);
            const wp::vec3 bp1 = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, b1);
            const float w0 = lw0[3];
            const float w1 = lw1[3];
            const float sx = w1 * (bp1[0] + r1x) - w0 * (bp0[0] + r0x);
            const float sy = w1 * (bp1[1] + r1y) - w0 * (bp0[1] + r0y);
            const float sz = w1 * (bp1[2] + r1z) - w0 * (bp0[2] + r0z);
            const float inv_len = rsqrtf(fmaxf(sx * sx + sy * sy + sz * sz, 1.0e-16f));
            const float scale = fmag * inv_len;
            s_work.seg_fvec[seg][0] = scale * sx;
            s_work.seg_fvec[seg][1] = scale * sy;
            s_work.seg_fvec[seg][2] = scale * sz;
        }
    }
    __syncthreads();

    // Chunked body-homogeneous register reduction + single warp segmented scan.
    const int warp_lane = lane_idx & (kWarpSize - 1);
    int body = -1;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    if (lane_idx < chunk_count) {
        const wp::vec3i ch = event_chunks.data[lane_idx];
        body = ch[0];
        const int e_begin = ch[1];
        const int e_end = ch[2];
        float Rb[9];
        FUSED_QUAT_TO_MAT(s_q[body][0], s_q[body][1], s_q[body][2], s_q[body][3], Rb);
        for (int e = e_begin; e < e_end; ++e) {
            const int seg = static_cast<int>(
                static_cast<unsigned int>(event_seg_muscle.data[e]) & 0xffffu);
            const wp::vec4 ls = event_local_signed_w.data[e];
            const float sw = ls[3];
            const float efx = sw * s_work.seg_fvec[seg][0];
            const float efy = sw * s_work.seg_fvec[seg][1];
            const float efz = sw * s_work.seg_fvec[seg][2];
            const float rx = Rb[0] * ls[0] + Rb[1] * ls[1] + Rb[2] * ls[2];
            const float ry = Rb[3] * ls[0] + Rb[4] * ls[1] + Rb[5] * ls[2];
            const float rz = Rb[6] * ls[0] + Rb[7] * ls[1] + Rb[8] * ls[2];
            fx += efx; fy += efy; fz += efz;
            tx += ry * efz - rz * efy;
            ty += rz * efx - rx * efz;
            tz += rx * efy - ry * efx;
        }
    }
    #pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        const int ob = __shfl_up_sync(0xffffffffu, body, offset);
        const float ofx = __shfl_up_sync(0xffffffffu, fx, offset);
        const float ofy = __shfl_up_sync(0xffffffffu, fy, offset);
        const float ofz = __shfl_up_sync(0xffffffffu, fz, offset);
        const float otx = __shfl_up_sync(0xffffffffu, tx, offset);
        const float oty = __shfl_up_sync(0xffffffffu, ty, offset);
        const float otz = __shfl_up_sync(0xffffffffu, tz, offset);
        if (warp_lane >= offset && ob == body) {
            fx += ofx; fy += ofy; fz += ofz;
            tx += otx; ty += oty; tz += otz;
        }
    }
    const int next_body = __shfl_down_sync(0xffffffffu, body, 1);
    __syncthreads();

    float* wptr = &s_work.wrench[0][0];
    for (int i = lane_idx; i < body_count * 6; i += blockDim.x) {
        wptr[i] = 0.0f;
    }
    __syncthreads();

    if (body >= 0 && (warp_lane == kWarpSize - 1 || next_body != body)) {
        atomicAdd(&s_work.wrench[body][0], fx);
        atomicAdd(&s_work.wrench[body][1], fy);
        atomicAdd(&s_work.wrench[body][2], fz);
        atomicAdd(&s_work.wrench[body][3], tx);
        atomicAdd(&s_work.wrench[body][4], ty);
        atomicAdd(&s_work.wrench[body][5], tz);
    }
    __syncthreads();

    // Zero-atomic Warp-0 subtree_com shift + bottom-up tree fold (body_count <= 32).
    if (lane_idx < kWarpSize) {
        if (lane_idx < body_count) {
            const float wfx = s_work.wrench[lane_idx][0];
            const float wfy = s_work.wrench[lane_idx][1];
            const float wfz = s_work.wrench[lane_idx][2];
            s_work.wrench[lane_idx][3] += rcom_y * wfz - rcom_z * wfy;
            s_work.wrench[lane_idx][4] += rcom_z * wfx - rcom_x * wfz;
            s_work.wrench[lane_idx][5] += rcom_x * wfy - rcom_y * wfx;
        }
        __syncwarp();
        const int my_level = (lane_idx < body_count) ? body_level.data[lane_idx] : -1;
        const int c_begin =
            (lane_idx < body_count) ? body_child_offsets.data[lane_idx] : 0;
        const int c_end =
            (lane_idx < body_count) ? body_child_offsets.data[lane_idx + 1] : 0;
        for (int lvl = levels - 2; lvl >= 0; --lvl) {
            if (my_level == lvl && c_begin < c_end) {
                float w0 = s_work.wrench[lane_idx][0];
                float w1 = s_work.wrench[lane_idx][1];
                float w2 = s_work.wrench[lane_idx][2];
                float w3 = s_work.wrench[lane_idx][3];
                float w4 = s_work.wrench[lane_idx][4];
                float w5 = s_work.wrench[lane_idx][5];
                for (int ci = c_begin; ci < c_end; ++ci) {
                    const int ch = body_child_ids.data[ci];
                    w0 += s_work.wrench[ch][0];
                    w1 += s_work.wrench[ch][1];
                    w2 += s_work.wrench[ch][2];
                    w3 += s_work.wrench[ch][3];
                    w4 += s_work.wrench[ch][4];
                    w5 += s_work.wrench[ch][5];
                }
                s_work.wrench[lane_idx][0] = w0;
                s_work.wrench[lane_idx][1] = w1;
                s_work.wrench[lane_idx][2] = w2;
                s_work.wrench[lane_idx][3] = w3;
                s_work.wrench[lane_idx][4] = w4;
                s_work.wrench[lane_idx][5] = w5;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    {
        const char* cdof_env = FUSED_ENV_ROW_PTR(cdof, env_idx);
        char* out_env = FUSED_ENV_ROW_PTR(mean_out, env_idx);
        for (int torque_idx = lane_idx; torque_idx < torque_dim; torque_idx += blockDim.x) {
            const int dof = torque_idx + root_dof_count;
            const int b = dof_bodyid.data[dof];
            float c0, c1, c2, c3, c4, c5;
            FUSED_CDOF_LOAD6(cdof_env, cdof, dof, c0, c1, c2, c3, c4, c5);
            const float t =
                c3 * s_work.wrench[b][0] +
                c4 * s_work.wrench[b][1] +
                c5 * s_work.wrench[b][2] +
                c0 * s_work.wrench[b][3] +
                c1 * s_work.wrench[b][4] +
                c2 * s_work.wrench[b][5];
            FUSED_ARR2_AT(out_env, mean_out, float, torque_idx) = t;
        }
    }
}

#elif __INSTANTMIMIC_FUSED_MODE__ == 1
// ============================================================================
// MODE 1: FULL-FORCE FORWARD (rigid-segment folding + chunked Stage 3)
// ============================================================================
{
    constexpr int kActiveModel = __INSTANTMIMIC_ACTIVE_MODEL__;
    constexpr float kActiveParam0 = __INSTANTMIMIC_ACTIVE_PARAM0__;
    constexpr float kActiveParam1 = __INSTANTMIMIC_ACTIVE_PARAM1__;
    constexpr int kPassiveModel = __INSTANTMIMIC_PASSIVE_MODEL__;
    constexpr float kPassiveParam0 = __INSTANTMIMIC_PASSIVE_PARAM0__;
    constexpr float kPassiveParam1 = __INSTANTMIMIC_PASSIVE_PARAM1__;

    __shared__ float s_q[kMaxBodies][4];
    __shared__ union {
        float seg_fvec[kMaxApplySegs][3];
        float wrench[kMaxBodies][6];
    } s_work;

    float rcom_x = 0.0f, rcom_y = 0.0f, rcom_z = 0.0f;
    if (lane_idx < body_count) {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* bq_env = FUSED_ENV_ROW_PTR(body_quat, env_idx);
        const char* sub_env = FUSED_ENV_ROW_PTR(subtree_com, env_idx);
        const wp::vec3 bp = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, lane_idx);
        const wp::quat q = FUSED_ARR2_AT(bq_env, body_quat, const wp::quat, lane_idx);
        const int rid = body_rootid.data[lane_idx];
        const wp::vec3 sc = FUSED_ARR2_AT(sub_env, subtree_com, const wp::vec3, rid);

        const float inv_n = rsqrtf(
            q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-8f);
        s_q[lane_idx][0] = q[0] * inv_n;
        s_q[lane_idx][1] = q[1] * inv_n;
        s_q[lane_idx][2] = q[2] * inv_n;
        s_q[lane_idx][3] = q[3] * inv_n;
        rcom_x = bp[0] - sc[0];
        rcom_y = bp[1] - sc[1];
        rcom_z = bp[2] - sc[2];
    }
    __syncthreads();

    // Walk ONLY cross-body apply segments using pre-packed coalesced segment table.
    // s_q + union(seg_fvec, wrench) keeps SMEM compact (13 CTAs/SM) with low SMEM traffic.
    {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* act_env = FUSED_ENV_ROW_PTR(activation, env_idx);
        for (int mi = lane_idx; mi < muscle_count; mi += blockDim.x) {
            const int m = muscle_order.data[mi];
            const int seg_begin = apply_muscle_segment_offsets.data[m];
            const int seg_end = apply_muscle_segment_offsets.data[m + 1];
            float muscle_length = rigid_const_length.data[m];
            float spx = 0.0f, spy = 0.0f, spz = 0.0f;
            const bool single_seg = (seg_end - seg_begin) == 1;
            float last_ux = 0.0f, last_uy = 0.0f, last_uz = 0.0f;
            for (int seg = seg_begin; seg < seg_end; ++seg) {
                const unsigned int meta =
                    static_cast<unsigned int>(apply_seg_meta.data[seg]);
                if ((meta & 0x80u) == 0u) {
                    const int b0 = static_cast<int>(meta & 0x7fu);
                    const wp::vec4 lw0 = apply_seg_lw0.data[seg];
                    float rx, ry, rz;
                    FUSED_QUAT_ROT_VEC(s_q[b0], lw0[0], lw0[1], lw0[2], rx, ry, rz);
                    const wp::vec3 bp0 = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, b0);
                    spx = lw0[3] * (bp0[0] + rx);
                    spy = lw0[3] * (bp0[1] + ry);
                    spz = lw0[3] * (bp0[2] + rz);
                }
                const int b1 = static_cast<int>((meta >> 8) & 0xffu);
                const wp::vec4 lw1 = apply_seg_lw1.data[seg];
                float rx, ry, rz;
                FUSED_QUAT_ROT_VEC(s_q[b1], lw1[0], lw1[1], lw1[2], rx, ry, rz);
                const wp::vec3 bp1 = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, b1);
                const float epx = lw1[3] * (bp1[0] + rx);
                const float epy = lw1[3] * (bp1[1] + ry);
                const float epz = lw1[3] * (bp1[2] + rz);

                const float dx = epx - spx;
                const float dy = epy - spy;
                const float dz = epz - spz;
                const float len_sq = dx * dx + dy * dy + dz * dz;
                const float inv_len = rsqrtf(fmaxf(len_sq, 1.0e-16f));
                muscle_length += len_sq * inv_len;
                const float ux = dx * inv_len;
                const float uy = dy * inv_len;
                const float uz = dz * inv_len;
                if (single_seg) {
                    last_ux = ux;
                    last_uy = uy;
                    last_uz = uz;
                } else {
                    s_work.seg_fvec[seg][0] = ux;
                    s_work.seg_fvec[seg][1] = uy;
                    s_work.seg_fvec[seg][2] = uz;
                }

                spx = epx;
                spy = epy;
                spz = epz;
            }

            const wp::vec4 coeff = muscle_force_length_coeff.data[m];
            float l_norm = muscle_length * coeff[0] + coeff[1];
            l_norm = fminf(fmaxf(l_norm, muscle_length_norm_min), muscle_length_norm_max);
            const float l_delta = l_norm - 1.0f;
#if __INSTANTMIMIC_ACTIVE_MODEL__ == 0
            const float active = expf(-(l_delta * l_delta) * kActiveParam0);
#elif __INSTANTMIMIC_ACTIVE_MODEL__ == 2
            const float active = 1.0f;
#else
            float active = 0.0f;
            if (l_norm >= kActiveParam0 && l_norm <= kActiveParam1) {
                const float lower_mid = 0.5f * (kActiveParam0 + 1.0f);
                const float upper_mid = 0.5f * (1.0f + kActiveParam1);
                if (l_norm <= lower_mid) {
                    const float x =
                        (l_norm - kActiveParam0) / fmaxf(lower_mid - kActiveParam0, 1.0e-8f);
                    active = 0.5f * x * x;
                } else if (l_norm <= 1.0f) {
                    const float x = (1.0f - l_norm) / fmaxf(1.0f - lower_mid, 1.0e-8f);
                    active = 1.0f - 0.5f * x * x;
                } else if (l_norm <= upper_mid) {
                    const float x = (l_norm - 1.0f) / fmaxf(upper_mid - 1.0f, 1.0e-8f);
                    active = 1.0f - 0.5f * x * x;
                } else {
                    const float x =
                        (kActiveParam1 - l_norm) / fmaxf(kActiveParam1 - upper_mid, 1.0e-8f);
                    active = 0.5f * x * x;
                }
            }
#endif
            float muscle_activation = FUSED_ARR2_AT(act_env, activation, const float, m);
            if (clamp_activation != 0) {
                muscle_activation = isnan(muscle_activation)
                    ? muscle_activation
                    : fminf(fmaxf(muscle_activation, 0.0f), 1.0f);
            }
            float force_scale = active * muscle_activation;
#if __INSTANTMIMIC_PASSIVE_MODEL__ == 1
            if (l_delta >= 0.0f) {
                float x = kPassiveParam0 * l_delta;
                x = fminf(x, 80.0f);
                force_scale += (expf(x) - 1.0f) * kPassiveParam1;
            }
#elif __INSTANTMIMIC_PASSIVE_MODEL__ == 2
            if (l_delta > 0.0f) {
                const float stretch = l_delta * kPassiveParam0;
                if (stretch <= 1.0f) {
                    force_scale += 0.5f * kPassiveParam1 * stretch * stretch;
                } else {
                    force_scale += kPassiveParam1 * (stretch - 0.5f);
                }
            }
#endif
            const float fmag = coeff[2] * force_scale;
            if (single_seg) {
                s_work.seg_fvec[seg_begin][0] = fmag * last_ux;
                s_work.seg_fvec[seg_begin][1] = fmag * last_uy;
                s_work.seg_fvec[seg_begin][2] = fmag * last_uz;
            } else {
                for (int seg = seg_begin; seg < seg_end; ++seg) {
                    s_work.seg_fvec[seg][0] *= fmag;
                    s_work.seg_fvec[seg][1] *= fmag;
                    s_work.seg_fvec[seg][2] *= fmag;
                }
            }
        }
    }
    __syncthreads();

    // Chunked body-homogeneous register reduction + single warp segmented scan.
    const int warp_lane = lane_idx & (kWarpSize - 1);
    int body = -1;
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    if (lane_idx < chunk_count) {
        const wp::vec3i ch = event_chunks.data[lane_idx];
        body = ch[0];
        const int e_begin = ch[1];
        const int e_end = ch[2];
        float Rb[9];
        FUSED_QUAT_TO_MAT(s_q[body][0], s_q[body][1], s_q[body][2], s_q[body][3], Rb);
        for (int e = e_begin; e < e_end; ++e) {
            const int seg = static_cast<int>(
                static_cast<unsigned int>(event_seg_muscle.data[e]) & 0xffffu);
            const wp::vec4 ls = event_local_signed_w.data[e];
            const float sw = ls[3];
            const float efx = sw * s_work.seg_fvec[seg][0];
            const float efy = sw * s_work.seg_fvec[seg][1];
            const float efz = sw * s_work.seg_fvec[seg][2];
            const float rx = Rb[0] * ls[0] + Rb[1] * ls[1] + Rb[2] * ls[2];
            const float ry = Rb[3] * ls[0] + Rb[4] * ls[1] + Rb[5] * ls[2];
            const float rz = Rb[6] * ls[0] + Rb[7] * ls[1] + Rb[8] * ls[2];
            fx += efx; fy += efy; fz += efz;
            tx += ry * efz - rz * efy;
            ty += rz * efx - rx * efz;
            tz += rx * efy - ry * efx;
        }
    }
    #pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
        const int ob = __shfl_up_sync(0xffffffffu, body, offset);
        const float ofx = __shfl_up_sync(0xffffffffu, fx, offset);
        const float ofy = __shfl_up_sync(0xffffffffu, fy, offset);
        const float ofz = __shfl_up_sync(0xffffffffu, fz, offset);
        const float otx = __shfl_up_sync(0xffffffffu, tx, offset);
        const float oty = __shfl_up_sync(0xffffffffu, ty, offset);
        const float otz = __shfl_up_sync(0xffffffffu, tz, offset);
        if (warp_lane >= offset && ob == body) {
            fx += ofx; fy += ofy; fz += ofz;
            tx += otx; ty += oty; tz += otz;
        }
    }
    const int next_body = __shfl_down_sync(0xffffffffu, body, 1);
    __syncthreads();

    float* wptr = &s_work.wrench[0][0];
    for (int i = lane_idx; i < body_count * 6; i += blockDim.x) {
        wptr[i] = 0.0f;
    }
    __syncthreads();

    if (body >= 0 && (warp_lane == kWarpSize - 1 || next_body != body)) {
        atomicAdd(&s_work.wrench[body][0], fx);
        atomicAdd(&s_work.wrench[body][1], fy);
        atomicAdd(&s_work.wrench[body][2], fz);
        atomicAdd(&s_work.wrench[body][3], tx);
        atomicAdd(&s_work.wrench[body][4], ty);
        atomicAdd(&s_work.wrench[body][5], tz);
    }
    __syncthreads();

    // Zero-atomic Warp-0 subtree_com shift + bottom-up tree fold (body_count <= 32).
    if (lane_idx < kWarpSize) {
        if (lane_idx < body_count) {
            const float fx = s_work.wrench[lane_idx][0];
            const float fy = s_work.wrench[lane_idx][1];
            const float fz = s_work.wrench[lane_idx][2];
            s_work.wrench[lane_idx][3] += rcom_y * fz - rcom_z * fy;
            s_work.wrench[lane_idx][4] += rcom_z * fx - rcom_x * fz;
            s_work.wrench[lane_idx][5] += rcom_x * fy - rcom_y * fx;
        }
        __syncwarp();
        const int my_level = (lane_idx < body_count) ? body_level.data[lane_idx] : -1;
        const int c_begin =
            (lane_idx < body_count) ? body_child_offsets.data[lane_idx] : 0;
        const int c_end =
            (lane_idx < body_count) ? body_child_offsets.data[lane_idx + 1] : 0;
        for (int lvl = levels - 2; lvl >= 0; --lvl) {
            if (my_level == lvl && c_begin < c_end) {
                float w0 = s_work.wrench[lane_idx][0];
                float w1 = s_work.wrench[lane_idx][1];
                float w2 = s_work.wrench[lane_idx][2];
                float w3 = s_work.wrench[lane_idx][3];
                float w4 = s_work.wrench[lane_idx][4];
                float w5 = s_work.wrench[lane_idx][5];
                for (int ci = c_begin; ci < c_end; ++ci) {
                    const int ch = body_child_ids.data[ci];
                    w0 += s_work.wrench[ch][0];
                    w1 += s_work.wrench[ch][1];
                    w2 += s_work.wrench[ch][2];
                    w3 += s_work.wrench[ch][3];
                    w4 += s_work.wrench[ch][4];
                    w5 += s_work.wrench[ch][5];
                }
                s_work.wrench[lane_idx][0] = w0;
                s_work.wrench[lane_idx][1] = w1;
                s_work.wrench[lane_idx][2] = w2;
                s_work.wrench[lane_idx][3] = w3;
                s_work.wrench[lane_idx][4] = w4;
                s_work.wrench[lane_idx][5] = w5;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    {
        const char* cdof_env = FUSED_ENV_ROW_PTR(cdof, env_idx);
        const char* add_env = FUSED_ENV_ROW_PTR(add_action, env_idx);
        char* out_env = FUSED_ENV_ROW_PTR(output, env_idx);
        if (zero_prefix != 0) {
            for (int root_dof = lane_idx; root_dof < output_dof_offset; root_dof += blockDim.x) {
                FUSED_ARR2_AT(out_env, output, float, root_dof) = 0.0f;
            }
        }
        for (int torque_idx = lane_idx; torque_idx < torque_dim; torque_idx += blockDim.x) {
            const int dof = torque_idx + root_dof_count;
            const int b = dof_bodyid.data[dof];
            float c0, c1, c2, c3, c4, c5;
            FUSED_CDOF_LOAD6(cdof_env, cdof, dof, c0, c1, c2, c3, c4, c5);
            float t =
                c3 * s_work.wrench[b][0] +
                c4 * s_work.wrench[b][1] +
                c5 * s_work.wrench[b][2] +
                c0 * s_work.wrench[b][3] +
                c1 * s_work.wrench[b][4] +
                c2 * s_work.wrench[b][5];
            if (has_add_action != 0) {
                t += FUSED_ARR2_AT(add_env, add_action, const float, torque_idx) *
                     add_action_scale.data[torque_idx];
            }
            FUSED_ARR2_AT(out_env, output, float, torque_idx + output_dof_offset) = t;
        }
    }
}

#elif __INSTANTMIMIC_FUSED_MODE__ == 2
// ============================================================================
// MODE 2: BACKWARD (all-warp Stage 1 cdof staging + sorted muscle grad)
// ============================================================================
{
    constexpr int kMaxStagedDofs = 64;
    __shared__ float s_R[kMaxBodies][9];
    __shared__ float s_bp[kMaxBodies][3];
    __shared__ float s_adj[kMaxBodies][6];
    __shared__ float s_dof_adj[kMaxStagedDofs][6];

    float rcom_x = 0.0f, rcom_y = 0.0f, rcom_z = 0.0f;
    const bool use_staged_dofs = (torque_dim <= kMaxStagedDofs) && (blockDim.x > kWarpSize);
    if (lane_idx < body_count) {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* bq_env = FUSED_ENV_ROW_PTR(body_quat, env_idx);
        const char* sub_env = FUSED_ENV_ROW_PTR(subtree_com, env_idx);
        const wp::vec3 bp =
            FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, lane_idx);
        const wp::quat q =
            FUSED_ARR2_AT(bq_env, body_quat, const wp::quat, lane_idx);
        const int rid = body_rootid.data[lane_idx];
        const wp::vec3 sc =
            FUSED_ARR2_AT(sub_env, subtree_com, const wp::vec3, rid);

        const float inv_n = rsqrtf(
            q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-8f);
        FUSED_QUAT_TO_MAT(
            q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n, s_R[lane_idx]);
        s_bp[lane_idx][0] = bp[0];
        s_bp[lane_idx][1] = bp[1];
        s_bp[lane_idx][2] = bp[2];
        rcom_x = bp[0] - sc[0];
        rcom_y = bp[1] - sc[1];
        rcom_z = bp[2] - sc[2];
    } else if (use_staged_dofs && lane_idx >= kWarpSize) {
        const char* cdof_env = FUSED_ENV_ROW_PTR(cdof, env_idx);
        const char* grad_env = FUSED_ENV_ROW_PTR(grad_output, env_idx);
        const int stride = blockDim.x - kWarpSize;
        for (int tidx = lane_idx - kWarpSize; tidx < torque_dim; tidx += stride) {
            const int dof = tidx + root_dof_count;
            const float g =
                FUSED_ARR2_AT(grad_env, grad_output, const float, tidx);
            float c0, c1, c2, c3, c4, c5;
            FUSED_CDOF_LOAD6(cdof_env, cdof, dof, c0, c1, c2, c3, c4, c5);
            s_dof_adj[tidx][0] = g * c3;
            s_dof_adj[tidx][1] = g * c4;
            s_dof_adj[tidx][2] = g * c5;
            s_dof_adj[tidx][3] = g * c0;
            s_dof_adj[tidx][4] = g * c1;
            s_dof_adj[tidx][5] = g * c2;
        }
    }
    if (use_staged_dofs) {
        __syncthreads();
    }

    if (lane_idx < kWarpSize) {
        if (lane_idx < body_count) {
            float lx = 0.0f, ly = 0.0f, lz = 0.0f;
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            const int d_begin = body_dof_offsets.data[lane_idx];
            const int d_end = body_dof_offsets.data[lane_idx + 1];
            if (use_staged_dofs) {
                for (int k = d_begin; k < d_end; ++k) {
                    const int tidx = body_dof_torque_idx.data[k];
                    lx += s_dof_adj[tidx][0];
                    ly += s_dof_adj[tidx][1];
                    lz += s_dof_adj[tidx][2];
                    ax += s_dof_adj[tidx][3];
                    ay += s_dof_adj[tidx][4];
                    az += s_dof_adj[tidx][5];
                }
            } else {
                const char* cdof_env = FUSED_ENV_ROW_PTR(cdof, env_idx);
                const char* grad_env = FUSED_ENV_ROW_PTR(grad_output, env_idx);
                for (int k = d_begin; k < d_end; ++k) {
                    const int tidx = body_dof_torque_idx.data[k];
                    const int dof = tidx + root_dof_count;
                    const float g =
                        FUSED_ARR2_AT(grad_env, grad_output, const float, tidx);
                    float c0, c1, c2, c3, c4, c5;
                    FUSED_CDOF_LOAD6(cdof_env, cdof, dof, c0, c1, c2, c3, c4, c5);
                    lx += g * c3; ly += g * c4; lz += g * c5;
                    ax += g * c0; ay += g * c1; az += g * c2;
                }
            }
            s_adj[lane_idx][0] = lx;
            s_adj[lane_idx][1] = ly;
            s_adj[lane_idx][2] = lz;
            s_adj[lane_idx][3] = ax;
            s_adj[lane_idx][4] = ay;
            s_adj[lane_idx][5] = az;
        }
        __syncwarp();

        const int my_level = (lane_idx < body_count) ? body_level.data[lane_idx] : -1;
        const int my_parent =
            (lane_idx < body_count) ? body_parentid.data[lane_idx] : -1;
        for (int lvl = 1; lvl < levels; ++lvl) {
            if (my_level == lvl) {
                s_adj[lane_idx][0] += s_adj[my_parent][0];
                s_adj[lane_idx][1] += s_adj[my_parent][1];
                s_adj[lane_idx][2] += s_adj[my_parent][2];
                s_adj[lane_idx][3] += s_adj[my_parent][3];
                s_adj[lane_idx][4] += s_adj[my_parent][4];
                s_adj[lane_idx][5] += s_adj[my_parent][5];
            }
            __syncwarp();
        }

        if (lane_idx < body_count) {
            const float ax = s_adj[lane_idx][3];
            const float ay = s_adj[lane_idx][4];
            const float az = s_adj[lane_idx][5];
            s_adj[lane_idx][0] += ay * rcom_z - az * rcom_y;
            s_adj[lane_idx][1] += az * rcom_x - ax * rcom_z;
            s_adj[lane_idx][2] += ax * rcom_y - ay * rcom_x;
        }
    }
    __syncthreads();

    {
        const char* uf_env = FUSED_ENV_ROW_PTR(unit_force_magnitude, env_idx);
        char* gact_env = FUSED_ENV_ROW_PTR(grad_activation, env_idx);
        for (int mi = lane_idx; mi < muscle_count; mi += blockDim.x) {
            const int m = muscle_order.data[mi];
            const int seg_begin = apply_muscle_segment_offsets.data[m];
            const int seg_end = apply_muscle_segment_offsets.data[m + 1];
            const float uf = FUSED_ARR2_AT(uf_env, unit_force_magnitude, const float, m);
            if (seg_begin >= seg_end || uf == 0.0f) {
                FUSED_ARR2_AT(gact_env, grad_activation, float, m) = 0.0f;
                continue;
            }
            float total = 0.0f;
            float spx = 0.0f, spy = 0.0f, spz = 0.0f;
            float sax = 0.0f, say = 0.0f, saz = 0.0f;
            for (int seg = seg_begin; seg < seg_end; ++seg) {
                const unsigned int meta =
                    static_cast<unsigned int>(apply_seg_meta.data[seg]);
                if ((meta & 0x80u) == 0u) {
                    const int b0 = static_cast<int>(meta & 0x7fu);
                    const wp::vec4 lw0 = apply_seg_lw0.data[seg];
                    float r0x, r0y, r0z;
                    FUSED_MAT_MUL_VEC(s_R[b0], lw0[0], lw0[1], lw0[2], r0x, r0y, r0z);
                    const float w0 = lw0[3];
                    spx = w0 * (s_bp[b0][0] + r0x);
                    spy = w0 * (s_bp[b0][1] + r0y);
                    spz = w0 * (s_bp[b0][2] + r0z);
                    sax = w0 * (s_adj[b0][0] + (s_adj[b0][4] * r0z - s_adj[b0][5] * r0y));
                    say = w0 * (s_adj[b0][1] + (s_adj[b0][5] * r0x - s_adj[b0][3] * r0z));
                    saz = w0 * (s_adj[b0][2] + (s_adj[b0][3] * r0y - s_adj[b0][4] * r0x));
                }
                const int b1 = static_cast<int>((meta >> 8) & 0xffu);
                const wp::vec4 lw1 = apply_seg_lw1.data[seg];
                float r1x, r1y, r1z;
                FUSED_MAT_MUL_VEC(s_R[b1], lw1[0], lw1[1], lw1[2], r1x, r1y, r1z);
                const float w1 = lw1[3];
                const float epx = w1 * (s_bp[b1][0] + r1x);
                const float epy = w1 * (s_bp[b1][1] + r1y);
                const float epz = w1 * (s_bp[b1][2] + r1z);
                const float eax = w1 * (s_adj[b1][0] + (s_adj[b1][4] * r1z - s_adj[b1][5] * r1y));
                const float eay = w1 * (s_adj[b1][1] + (s_adj[b1][5] * r1x - s_adj[b1][3] * r1z));
                const float eaz = w1 * (s_adj[b1][2] + (s_adj[b1][3] * r1y - s_adj[b1][4] * r1x));

                const float sx = epx - spx;
                const float sy = epy - spy;
                const float sz = epz - spz;
                const float num = (sax - eax) * sx + (say - eay) * sy + (saz - eaz) * sz;
                spx = epx;
                spy = epy;
                spz = epz;
                sax = eax;
                say = eay;
                saz = eaz;
                total += num * rsqrtf(fmaxf(sx * sx + sy * sy + sz * sz, 1.0e-16f));
            }
            FUSED_ARR2_AT(gact_env, grad_activation, float, m) = uf * total;
        }
    }
}

#elif __INSTANTMIMIC_FUSED_MODE__ == 3
// ============================================================================
// MODE 3: PRECOMPUTE FORCE CACHE (normalize + rigid-folded cross-body length)
// ============================================================================
{
    constexpr int kActiveModel = __INSTANTMIMIC_ACTIVE_MODEL__;
    constexpr float kActiveParam0 = __INSTANTMIMIC_ACTIVE_PARAM0__;
    constexpr float kActiveParam1 = __INSTANTMIMIC_ACTIVE_PARAM1__;
    constexpr int kPassiveModel = __INSTANTMIMIC_PASSIVE_MODEL__;
    constexpr float kPassiveParam0 = __INSTANTMIMIC_PASSIVE_PARAM0__;
    constexpr float kPassiveParam1 = __INSTANTMIMIC_PASSIVE_PARAM1__;

    __shared__ float s_R[kMaxBodies][9];
    __shared__ float s_bp[kMaxBodies][3];

    if (lane_idx < body_count) {
        const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
        const char* bq_env = FUSED_ENV_ROW_PTR(body_quat, env_idx);
        const wp::vec3 bp = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, lane_idx);
        const wp::quat q = FUSED_ARR2_AT(bq_env, body_quat, const wp::quat, lane_idx);
        const float inv_n = rsqrtf(
            q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-8f);
        FUSED_QUAT_TO_MAT(
            q[0] * inv_n, q[1] * inv_n, q[2] * inv_n, q[3] * inv_n, s_R[lane_idx]);
        s_bp[lane_idx][0] = bp[0];
        s_bp[lane_idx][1] = bp[1];
        s_bp[lane_idx][2] = bp[2];
    }
    __syncthreads();

    const char* uf_env_unused = nullptr;
    (void)uf_env_unused;
    char* uf_env = FUSED_ENV_ROW_PTR(unit_force_magnitude, env_idx);
    char* pf_env = FUSED_ENV_ROW_PTR(passive_force_magnitude, env_idx);

    for (int mi = lane_idx; mi < muscle_count; mi += blockDim.x) {
        const int m = muscle_order.data[mi];
        const int seg_begin = apply_muscle_segment_offsets.data[m];
        const int seg_end = apply_muscle_segment_offsets.data[m + 1];
        float muscle_length = rigid_const_length.data[m];
        float spx = 0.0f, spy = 0.0f, spz = 0.0f;
        for (int seg = seg_begin; seg < seg_end; ++seg) {
            const unsigned int meta =
                static_cast<unsigned int>(apply_seg_meta.data[seg]);
            if ((meta & 0x80u) == 0u) {
                const int b0 = static_cast<int>(meta & 0x7fu);
                const wp::vec4 lw0 = apply_seg_lw0.data[seg];
                float rx, ry, rz;
                FUSED_MAT_MUL_VEC(s_R[b0], lw0[0], lw0[1], lw0[2], rx, ry, rz);
                spx = lw0[3] * (s_bp[b0][0] + rx);
                spy = lw0[3] * (s_bp[b0][1] + ry);
                spz = lw0[3] * (s_bp[b0][2] + rz);
            }
            const int b1 = static_cast<int>((meta >> 8) & 0xffu);
            const wp::vec4 lw1 = apply_seg_lw1.data[seg];
            float rx, ry, rz;
            FUSED_MAT_MUL_VEC(s_R[b1], lw1[0], lw1[1], lw1[2], rx, ry, rz);
            const float epx = lw1[3] * (s_bp[b1][0] + rx);
            const float epy = lw1[3] * (s_bp[b1][1] + ry);
            const float epz = lw1[3] * (s_bp[b1][2] + rz);

            const float dx = epx - spx;
            const float dy = epy - spy;
            const float dz = epz - spz;
            const float len_sq = dx * dx + dy * dy + dz * dz;
            muscle_length += len_sq * rsqrtf(fmaxf(len_sq, 1.0e-16f));

            spx = epx;
            spy = epy;
            spz = epz;
        }

        const wp::vec4 coeff = muscle_force_length_coeff.data[m];
        float l_norm = muscle_length * coeff[0] + coeff[1];
        l_norm = fminf(fmaxf(l_norm, muscle_length_norm_min), muscle_length_norm_max);
        const float l_delta = l_norm - 1.0f;
#if __INSTANTMIMIC_ACTIVE_MODEL__ == 0
        const float active = expf(-(l_delta * l_delta) * kActiveParam0);
#elif __INSTANTMIMIC_ACTIVE_MODEL__ == 2
        const float active = 1.0f;
#else
        float active = 0.0f;
        if (l_norm >= kActiveParam0 && l_norm <= kActiveParam1) {
            const float lower_mid = 0.5f * (kActiveParam0 + 1.0f);
            const float upper_mid = 0.5f * (1.0f + kActiveParam1);
            if (l_norm <= lower_mid) {
                const float x =
                    (l_norm - kActiveParam0) / fmaxf(lower_mid - kActiveParam0, 1.0e-8f);
                active = 0.5f * x * x;
            } else if (l_norm <= 1.0f) {
                const float x = (1.0f - l_norm) / fmaxf(1.0f - lower_mid, 1.0e-8f);
                active = 1.0f - 0.5f * x * x;
            } else if (l_norm <= upper_mid) {
                const float x = (l_norm - 1.0f) / fmaxf(upper_mid - 1.0f, 1.0e-8f);
                active = 1.0f - 0.5f * x * x;
            } else {
                const float x =
                    (kActiveParam1 - l_norm) / fmaxf(kActiveParam1 - upper_mid, 1.0e-8f);
                active = 0.5f * x * x;
            }
        }
#endif
        FUSED_ARR2_AT(uf_env, unit_force_magnitude, float, m) = coeff[2] * active;
        float passive_scale = 0.0f;
#if __INSTANTMIMIC_PASSIVE_MODEL__ == 1
        if (l_delta >= 0.0f) {
            float x = kPassiveParam0 * l_delta;
            x = fminf(x, 80.0f);
            passive_scale = (expf(x) - 1.0f) * kPassiveParam1;
        }
#elif __INSTANTMIMIC_PASSIVE_MODEL__ == 2
        if (l_delta > 0.0f) {
            const float stretch = l_delta * kPassiveParam0;
            if (stretch <= 1.0f) {
                passive_scale = 0.5f * kPassiveParam1 * stretch * stretch;
            } else {
                passive_scale = kPassiveParam1 * (stretch - 0.5f);
            }
        }
#endif
        FUSED_ARR2_AT(pf_env, passive_force_magnitude, float, m) =
            coeff[2] * passive_scale;
    }
}

#elif __INSTANTMIMIC_FUSED_MODE__ == 4
// ============================================================================
// MODE 4: SINGLE-CTA FUSED ACTIVE TORQUE BOUNDS (lower, upper) FOR FIXED-1
// ============================================================================
{
    constexpr int kActiveModel = __INSTANTMIMIC_ACTIVE_MODEL__;
    constexpr float kActiveParam0 = __INSTANTMIMIC_ACTIVE_PARAM0__;
    constexpr float kActiveParam1 = __INSTANTMIMIC_ACTIVE_PARAM1__;
    (void)kActiveModel;
    (void)kActiveParam0;
    (void)kActiveParam1;

    __shared__ float s_q[kMaxBodies][4];
    __shared__ float s_bp[kMaxBodies][3];
    // Plucker line coordinates per segment scaled by unit active force uf[m]:
    //   [0..2] = uf * u,  [3..5] = uf * (r0 x u).
    // Since (l + a x (r0 + s*u)) . u = l . u + a . (r0 x u) identically
    // ((a x u) . u == 0), this eliminates slen, s_uf, and the inner cross
    // product, reducing SMEM from 13.8 KB to 10.2 KB (1 wave at B=1024).
    __shared__ float s_seg_um[kMaxApplySegs][6];

    auto rot_vec_q = [](const float q[4], float vx, float vy, float vz,
                        float& ox, float& oy, float& oz) {
        const float s = q[0], ux = q[1], uy = q[2], uz = q[3];
        const float dot_uv = ux * vx + uy * vy + uz * vz;
        const float s2_u2 = s * s - (ux * ux + uy * uy + uz * uz);
        const float cx = uy * vz - uz * vy;
        const float cy = uz * vx - ux * vz;
        const float cz = ux * vy - uy * vx;
        ox = 2.0f * (dot_uv * ux) + s2_u2 * vx + 2.0f * s * cx;
        oy = 2.0f * (dot_uv * uy) + s2_u2 * vy + 2.0f * s * cy;
        oz = 2.0f * (dot_uv * uz) + s2_u2 * vz + 2.0f * s * cz;
    };

    const char* bp_env = FUSED_ENV_ROW_PTR(body_pos, env_idx);
    const char* bq_env = FUSED_ENV_ROW_PTR(body_quat, env_idx);
    const char* sub_env = FUSED_ENV_ROW_PTR(subtree_com, env_idx);
    const char* cdof_env = FUSED_ENV_ROW_PTR(cdof, env_idx);
    char* low_env = FUSED_ENV_ROW_PTR(lower_out, env_idx);
    char* up_env = FUSED_ENV_ROW_PTR(upper_out, env_idx);

    if (lane_idx < body_count) {
        const wp::vec3 bp = FUSED_ARR2_AT(bp_env, body_pos, const wp::vec3, lane_idx);
        const wp::quat q = FUSED_ARR2_AT(bq_env, body_quat, const wp::quat, lane_idx);
        // Exact match to normalize_smoothed_mjw_quat in _transform_waypoints_from_torch_kernel.
        const float inv_n = 1.0f / sqrtf(
            q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-8f);
        s_q[lane_idx][0] = q[0] * inv_n;
        s_q[lane_idx][1] = q[1] * inv_n;
        s_q[lane_idx][2] = q[2] * inv_n;
        s_q[lane_idx][3] = q[3] * inv_n;
        s_bp[lane_idx][0] = bp[0];
        s_bp[lane_idx][1] = bp[1];
        s_bp[lane_idx][2] = bp[2];
    }
    __syncthreads();

    for (int m = lane_idx; m < muscle_count; m += blockDim.x) {
        const int seg_begin = apply_muscle_segment_offsets.data[m];
        const int seg_end = apply_muscle_segment_offsets.data[m + 1];
        const bool single_seg = (seg_end - seg_begin) == 1;
        float muscle_length = rigid_const_length.data[m];
        float spx = 0.0f, spy = 0.0f, spz = 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
        for (int seg = seg_begin; seg < seg_end; ++seg) {
            const unsigned int meta =
                static_cast<unsigned int>(apply_seg_meta.data[seg]);
            const int b0 = static_cast<int>(meta & 0x7fu);
            if ((meta & 0x80u) == 0u) {
                const wp::vec4 lw0 = apply_seg_lw0.data[seg];
                float rx, ry, rz;
                rot_vec_q(s_q[b0], lw0[0], lw0[1], lw0[2], rx, ry, rz);
                spx = lw0[3] * (s_bp[b0][0] + rx);
                spy = lw0[3] * (s_bp[b0][1] + ry);
                spz = lw0[3] * (s_bp[b0][2] + rz);
            }
            const int b1 = static_cast<int>((meta >> 8) & 0xffu);
            const wp::vec4 lw1 = apply_seg_lw1.data[seg];
            float rx, ry, rz;
            rot_vec_q(s_q[b1], lw1[0], lw1[1], lw1[2], rx, ry, rz);
            const float epx = lw1[3] * (s_bp[b1][0] + rx);
            const float epy = lw1[3] * (s_bp[b1][1] + ry);
            const float epz = lw1[3] * (s_bp[b1][2] + rz);

            const float dx = epx - spx;
            const float dy = epy - spy;
            const float dz = epz - spz;
            const float len_sq = dx * dx + dy * dy + dz * dz;
            const float seg_len = sqrtf(len_sq);
            muscle_length += seg_len;
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            float mx = 0.0f, my = 0.0f, mz = 0.0f;
            if (isnan(seg_len)) {
                ux = seg_len; uy = seg_len; uz = seg_len;
                mx = seg_len; my = seg_len; mz = seg_len;
            } else if (seg_len >= 1.0e-8f) {
                const int rid = body_rootid.data[b0];
                const wp::vec3 sc = FUSED_ARR2_AT(sub_env, subtree_com, const wp::vec3, rid);
                ux = dx / seg_len;
                uy = dy / seg_len;
                uz = dz / seg_len;
                const float r0x = spx - sc[0];
                const float r0y = spy - sc[1];
                const float r0z = spz - sc[2];
                mx = r0y * uz - r0z * uy;
                my = r0z * ux - r0x * uz;
                mz = r0x * uy - r0y * ux;
            }
            if (single_seg) {
                s0 = ux; s1 = uy; s2 = uz;
                s3 = mx; s4 = my; s5 = mz;
            } else {
                s_seg_um[seg][0] = ux; s_seg_um[seg][1] = uy; s_seg_um[seg][2] = uz;
                s_seg_um[seg][3] = mx; s_seg_um[seg][4] = my; s_seg_um[seg][5] = mz;
            }

            spx = epx;
            spy = epy;
            spz = epz;
        }

        const wp::vec4 coeff = muscle_force_length_coeff.data[m];
        float l_norm = muscle_length * coeff[0] + coeff[1];
        if (!isnan(l_norm)) {
            l_norm = fminf(fmaxf(l_norm, muscle_length_norm_min), muscle_length_norm_max);
        }
        const float l_delta = l_norm - 1.0f;
#if __INSTANTMIMIC_ACTIVE_MODEL__ == 0
        const float active = expf(-(l_delta * l_delta) * kActiveParam0);
#elif __INSTANTMIMIC_ACTIVE_MODEL__ == 2
        const float active = isnan(l_norm) ? l_norm : 1.0f;
#else
        float active = isnan(l_norm) ? l_norm : 0.0f;
        if (l_norm >= kActiveParam0 && l_norm <= kActiveParam1) {
            const float lower_mid = 0.5f * (kActiveParam0 + 1.0f);
            const float upper_mid = 0.5f * (1.0f + kActiveParam1);
            if (l_norm <= lower_mid) {
                const float x =
                    (l_norm - kActiveParam0) / fmaxf(lower_mid - kActiveParam0, 1.0e-8f);
                active = 0.5f * x * x;
            } else if (l_norm <= 1.0f) {
                const float x = (1.0f - l_norm) / fmaxf(1.0f - lower_mid, 1.0e-8f);
                active = 1.0f - 0.5f * x * x;
            } else if (l_norm <= upper_mid) {
                const float x = (l_norm - 1.0f) / fmaxf(upper_mid - 1.0f, 1.0e-8f);
                active = 1.0f - 0.5f * x * x;
            } else {
                const float x =
                    (kActiveParam1 - l_norm) / fmaxf(kActiveParam1 - upper_mid, 1.0e-8f);
                active = 0.5f * x * x;
            }
        }
#endif
        const float uf = coeff[2] * active;
        if (single_seg) {
            s_seg_um[seg_begin][0] = uf * s0;
            s_seg_um[seg_begin][1] = uf * s1;
            s_seg_um[seg_begin][2] = uf * s2;
            s_seg_um[seg_begin][3] = uf * s3;
            s_seg_um[seg_begin][4] = uf * s4;
            s_seg_um[seg_begin][5] = uf * s5;
        } else {
            for (int seg = seg_begin; seg < seg_end; ++seg) {
                s_seg_um[seg][0] *= uf;
                s_seg_um[seg][1] *= uf;
                s_seg_um[seg][2] *= uf;
                s_seg_um[seg][3] *= uf;
                s_seg_um[seg][4] *= uf;
                s_seg_um[seg][5] *= uf;
            }
        }
    }
    __syncthreads();

    for (int torque_idx = lane_idx; torque_idx < torque_dim; torque_idx += blockDim.x) {
        const int entry_begin = bounds_entry_offsets.data[torque_idx];
        const int entry_end = bounds_entry_offsets.data[torque_idx + 1];
        const int dof = torque_idx + root_dof_count;
        float a0, a1, a2, l0, l1, l2;
        FUSED_CDOF_LOAD6(cdof_env, cdof, dof, a0, a1, a2, l0, l1, l2);

        int current_muscle = -1;
        float current_total = 0.0f;
        float lower_total = 0.0f;
        float upper_total = 0.0f;

        for (int entry_idx = entry_begin; entry_idx < entry_end; ++entry_idx) {
            const unsigned int packed =
                static_cast<unsigned int>(bounds_entry_packed.data[entry_idx]);
            const int seg = static_cast<int>(packed & 0xfffu);
            const int m = static_cast<int>((packed >> 12) & 0x7ffffu);
            const bool is_end = (packed >> 31) != 0u;
            if (current_muscle >= 0 && m != current_muscle) {
                if (isnan(current_total)) {
                    lower_total += current_total;
                    upper_total += current_total;
                } else if (current_total < 0.0f) {
                    lower_total += current_total;
                } else {
                    upper_total += current_total;
                }
                current_total = 0.0f;
            }
            current_muscle = m;
            const float d =
                l0 * s_seg_um[seg][0] +
                l1 * s_seg_um[seg][1] +
                l2 * s_seg_um[seg][2] +
                a0 * s_seg_um[seg][3] +
                a1 * s_seg_um[seg][4] +
                a2 * s_seg_um[seg][5];
            current_total += is_end ? -d : d;
        }
        if (current_muscle >= 0) {
            if (isnan(current_total)) {
                lower_total += current_total;
                upper_total += current_total;
            } else if (current_total < 0.0f) {
                lower_total += current_total;
            } else {
                upper_total += current_total;
            }
        }
        FUSED_ARR2_AT(low_env, lower_out, float, torque_idx) = lower_total;
        FUSED_ARR2_AT(up_env, upper_out, float, torque_idx) = upper_total;
    }
}
#endif

#undef FUSED_QUAT_ROT_VEC
#undef FUSED_MAT_MUL_VEC
#undef FUSED_QUAT_TO_MAT
#undef FUSED_CDOF_LOAD6
#undef FUSED_ARR2_AT
#undef FUSED_ENV_ROW_PTR
#else
#endif
