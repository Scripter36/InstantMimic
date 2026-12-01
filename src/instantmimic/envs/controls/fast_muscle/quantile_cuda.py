"""Single-launch SMEM bitonic-sort column nanquantile CUDA kernel.

Replaces multi-launch ATen ``torch.nanquantile(x, q, dim=0)`` inside the
captured adaptive torque-scale graph for ``num_samples <= 2048``.
Each CTA sorts one column entirely in shared memory with IEEE-exact linear
interpolation matching PyTorch's ``nanquantile(..., interpolation="linear")``.
"""

from __future__ import annotations

from functools import cache

import torch
import warp as wp

from instantmimic.utils.torch_warp_capture import warp_stream_from_torch
from instantmimic.utils.warp_kernels import expose_kernel_name

_MAX_BITONIC_SAMPLES = 2048
_SAMPLE_BUCKETS = (256, 512, 1024, 2048)

_NANQUANTILE_BITONIC_SRC = r"""
#if defined(__CUDA_ARCH__)
{
    constexpr int kCap = __CAP__;
    constexpr int kBlockDim = __BLOCK_DIM__;
    constexpr int kNumWarps = kBlockDim / 32;

    __shared__ float s_val[kCap];
    __shared__ int s_wsum[kNumWarps];
    __shared__ int s_valid_count;

    const int i0 = lane_idx;
    const int i1 = lane_idx + kBlockDim;

    float v0 = nanf("");
    float v1 = nanf("");
    int c0 = 0;
    int c1 = 0;
    if (i0 < num_rows) {
        const float x = *reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(values.data)
            + static_cast<int64_t>(i0) * values.strides[0]
            + static_cast<int64_t>(col_idx) * values.strides[1]);
        if (!isnan(x)) {
            v0 = x;
            c0 = 1;
        }
    }
    if (i1 < num_rows) {
        const float x = *reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(values.data)
            + static_cast<int64_t>(i1) * values.strides[0]
            + static_cast<int64_t>(col_idx) * values.strides[1]);
        if (!isnan(x)) {
            v1 = x;
            c1 = 1;
        }
    }
    s_val[i0] = v0;
    s_val[i1] = v1;

    int wcnt = c0 + c1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wcnt += __shfl_down_sync(0xffffffffu, wcnt, off);
    }
    const int warp_id = lane_idx >> 5;
    const int warp_lane = lane_idx & 31;
    if (warp_lane == 0) {
        s_wsum[warp_id] = wcnt;
    }
    __syncthreads();

    if (warp_id == 0) {
        int bcnt = (warp_lane < kNumWarps) ? s_wsum[warp_lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bcnt += __shfl_down_sync(0xffffffffu, bcnt, off);
        }
        if (warp_lane == 0) {
            s_valid_count = bcnt;
        }
    }
    __syncthreads();

    // Sort ascending with all NaNs strictly placed at the tail [valid_count, kCap).
    auto gt_nan_last = [](float a, float b) -> bool {
        if (isnan(b)) {
            return false;
        }
        if (isnan(a)) {
            return true;
        }
        return a > b;
    };

    for (int k = 2; k <= kCap; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int in_blk = lane_idx & (j - 1);
            const int blk = lane_idx - in_blk;
            const int a_idx = (blk << 1) + in_blk;
            const int b_idx = a_idx + j;
            const bool asc = (a_idx & k) == 0;
            const float va = s_val[a_idx];
            const float vb = s_val[b_idx];
            const bool swap = asc ? gt_nan_last(va, vb) : gt_nan_last(vb, va);
            if (swap) {
                s_val[a_idx] = vb;
                s_val[b_idx] = va;
            }
            __syncthreads();
        }
    }

    if (lane_idx == 0) {
        const int vc = s_valid_count;
        float res;
        if (vc <= 0) {
            res = nanf("");
        } else {
            const double pos = static_cast<double>(q) * static_cast<double>(vc - 1);
            const int lo = static_cast<int>(floor(pos));
            const int hi = (lo + 1 < vc) ? (lo + 1) : (vc - 1);
            const float vlo = s_val[lo];
            if (lo == hi) {
                res = vlo;
            } else {
                const float vhi = s_val[hi];
                const double frac = pos - static_cast<double>(lo);
                res = static_cast<float>(
                    static_cast<double>(vlo)
                    + frac * (static_cast<double>(vhi) - static_cast<double>(vlo))
                );
            }
        }
        out.data[col_idx] = res;
    }
}
#endif
"""


def select_bitonic_cap(num_rows: int) -> int | None:
    if num_rows <= 0 or num_rows > _MAX_BITONIC_SAMPLES:
        return None
    for cap in _SAMPLE_BUCKETS:
        if num_rows <= cap:
            return cap
    return None


@cache
def _make_nanquantile_bitonic_kernel(cap: int):
    block_dim = cap // 2
    native_src = _NANQUANTILE_BITONIC_SRC.replace("__CAP__", str(cap)).replace(
        "__BLOCK_DIM__", str(block_dim)
    )

    def _native_impl(
        col_idx: int,
        lane_idx: int,
        values: wp.array2d(dtype=wp.float32),
        num_rows: int,
        q: float,
        out: wp.array(dtype=wp.float32),
    ): ...

    native_name = f"native_nanquantile_dim0_bitonic_c{cap}"
    _native_impl.__name__ = native_name
    _native_impl.__qualname__ = native_name
    native_fn = wp.func_native(native_src)(_native_impl)

    def _kernel(
        values: wp.array2d(dtype=wp.float32),
        num_rows: int,
        q: float,
        out: wp.array(dtype=wp.float32),
    ):
        col_idx, lane_idx = wp.tid()
        native_fn(col_idx, lane_idx, values, num_rows, q, out)

    kernel_name = f"nanquantile_dim0_bitonic_c{cap}_kernel"
    _kernel.__name__ = kernel_name
    _kernel.__qualname__ = kernel_name
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


def nanquantile_dim0_cuda(values: torch.Tensor, q: float) -> torch.Tensor:
    """Compute ``torch.nanquantile(values, q, dim=0)`` via SMEM bitonic sort on CUDA."""
    q_val = float(q)
    if (
        not values.is_cuda
        or values.dtype is not torch.float32
        or values.ndim != 2
        or values.shape[1] == 0
        or not (0.0 <= q_val <= 1.0)
    ):
        return torch.nanquantile(values, q, dim=0).contiguous()
    num_rows = int(values.shape[0])
    num_cols = int(values.shape[1])
    cap = select_bitonic_cap(num_rows)
    if cap is None:
        return torch.nanquantile(values, q, dim=0).contiguous()
    out = torch.empty((num_cols,), device=values.device, dtype=torch.float32)
    kernel = _make_nanquantile_bitonic_kernel(cap)
    wp.launch_tiled(
        kernel,
        dim=num_cols,
        block_dim=cap // 2,
        inputs=[
            wp.from_torch(values, dtype=wp.float32),
            num_rows,
            float(q),
        ],
        outputs=[wp.from_torch(out, dtype=wp.float32)],
        device=str(values.device),
        stream=warp_stream_from_torch(torch.cuda.current_stream(values.device)),
    )
    return out


_PREPARE_BOUNDS_SRC = r"""
#if defined(__CUDA_ARCH__)
{
    constexpr int kBlockDim = 64;
    const int ep_ok = (has_endpoint_valid == 0 || endpoint_valid.data[row_idx] != 0) ? 1 : 0;
    const char* low_row = reinterpret_cast<const char*>(lower.data)
        + static_cast<int64_t>(row_idx) * lower.strides[0];
    const char* up_row = reinterpret_cast<const char*>(upper.data)
        + static_cast<int64_t>(row_idx) * upper.strides[0];
    char* bm_row = reinterpret_cast<char*>(bound_mag.data)
        + static_cast<int64_t>(row_idx) * bound_mag.strides[0];

    int local_ok = ep_ok;
    if (local_ok != 0) {
        for (int d = lane_idx; d < num_dofs; d += kBlockDim) {
            const float lo = *reinterpret_cast<const float*>(
                low_row + static_cast<int64_t>(d) * lower.strides[1]);
            const float hi = *reinterpret_cast<const float*>(
                up_row + static_cast<int64_t>(d) * upper.strides[1]);
            const float hr = 0.5f * (hi - lo);
            if (!isfinite(hr)) {
                local_ok = 0;
            }
            *reinterpret_cast<float*>(
                bm_row + static_cast<int64_t>(d) * bound_mag.strides[1]) = hr;
        }
    }
    const int all_ok = __syncthreads_and(local_ok);
    if (all_ok == 0) {
        const float nan_v = nanf("");
        for (int d = lane_idx; d < num_dofs; d += kBlockDim) {
            *reinterpret_cast<float*>(
                bm_row + static_cast<int64_t>(d) * bound_mag.strides[1]) = nan_v;
        }
    }
    if (lane_idx == 0) {
        row_valid.data[row_idx] = (all_ok != 0) ? 1 : 0;
    }
}
#endif
"""


_FINALIZE_SCALE_SRC = r"""
#if defined(__CUDA_ARCH__)
{
    constexpr int kBlockDim = 128;
    constexpr int kNumWarps = kBlockDim / 32;
    const int warp_id = lane_idx >> 5;
    const int warp_lane = lane_idx & 31;

    __shared__ int s_wint[kNumWarps];
    __shared__ float s_wfloat[kNumWarps];
    __shared__ int s_valid_count;

    auto block_reduce_sum = [&](float val) -> float {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (warp_lane == 0) {
            s_wfloat[warp_id] = val;
        }
        __syncthreads();
        float out_v = 0.0f;
        if (warp_id == 0) {
            out_v = (warp_lane < kNumWarps) ? s_wfloat[warp_lane] : 0.0f;
            #pragma unroll
            for (int off = kNumWarps >> 1; off > 0; off >>= 1) {
                out_v += __shfl_down_sync(0xffffffffu, out_v, off);
            }
        }
        __syncthreads();
        return out_v;
    };

    auto block_reduce_max = [&](float val) -> float {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, val, off);
            if (o > val) val = o;
        }
        if (warp_lane == 0) {
            s_wfloat[warp_id] = val;
        }
        __syncthreads();
        float out_v = -3.4028235e38f;
        if (warp_id == 0) {
            out_v = (warp_lane < kNumWarps) ? s_wfloat[warp_lane] : -3.4028235e38f;
            #pragma unroll
            for (int off = kNumWarps >> 1; off > 0; off >>= 1) {
                const float o = __shfl_down_sync(0xffffffffu, out_v, off);
                if (o > out_v) out_v = o;
            }
        }
        __syncthreads();
        return out_v;
    };

    auto block_reduce_min = [&](float val) -> float {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_down_sync(0xffffffffu, val, off);
            if (o < val) val = o;
        }
        if (warp_lane == 0) {
            s_wfloat[warp_id] = val;
        }
        __syncthreads();
        float out_v = 3.4028235e38f;
        if (warp_id == 0) {
            out_v = (warp_lane < kNumWarps) ? s_wfloat[warp_lane] : 3.4028235e38f;
            #pragma unroll
            for (int off = kNumWarps >> 1; off > 0; off >>= 1) {
                const float o = __shfl_down_sync(0xffffffffu, out_v, off);
                if (o < out_v) out_v = o;
            }
        }
        __syncthreads();
        return out_v;
    };

    const int num_rows = row_valid.shape[0];
    int local_vc = 0;
    for (int r = lane_idx; r < num_rows; r += kBlockDim) {
        local_vc += row_valid.data[r];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_vc += __shfl_down_sync(0xffffffffu, local_vc, off);
    }
    if (warp_lane == 0) {
        s_wint[warp_id] = local_vc;
    }
    __syncthreads();
    if (warp_id == 0) {
        int tot = (warp_lane < kNumWarps) ? s_wint[warp_lane] : 0;
        #pragma unroll
        for (int off = kNumWarps >> 1; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffffu, tot, off);
        }
        if (warp_lane == 0) {
            s_valid_count = tot;
        }
    }
    __syncthreads();

    const int valid_count = s_valid_count;
    const bool has_valid = valid_count > 0;
    const float valid_frac = (num_rows > 0)
        ? (static_cast<float>(valid_count) / static_cast<float>(num_rows))
        : 0.0f;

    const int total_dofs = torque_scale.shape[0];
    if (has_valid) {
        for (int d = lane_idx; d < total_dofs; d += kBlockDim) {
            last_target.data[d] = torque_scale.data[d];
        }
    }
    __syncthreads();

    const int num_active = active_idx.shape[0];
    float percentile_sum = 0.0f;
    float target_ratio_sum = 0.0f;
    float target_ratio_max = -3.4028235e38f;
    float applied_ratio_sum = 0.0f;
    float applied_ratio_max = -3.4028235e38f;

    for (int i = lane_idx; i < num_active; i += kBlockDim) {
        const int idx = static_cast<int>(active_idx.data[i]);
        const float sel = selected.data[i];
        const bool sel_finite = isfinite(sel);
        const float sel_safe = sel_finite ? sel : 0.0f;
        percentile_sum += sel_safe;

        const float cur = torque_scale.data[idx];
        float target_cand = sel_safe * margin;
        if (target_cand < min_scale) {
            target_cand = min_scale;
        }
        float t_act = sel_finite ? target_cand : cur;
        if (!(isfinite(t_act) && t_act > 0.0f)) {
            t_act = cur;
        }

        const float prev_ema = ema_log.data[idx];
        const float t_clamped = (t_act > min_scale) ? t_act : min_scale;
        const float t_log = logf(t_clamped);
        const float new_ema = has_valid
            ? ((1.0f - ema_alpha) * prev_ema + ema_alpha * t_log)
            : prev_ema;
        const float ema_scale = expf(new_ema);

        const float cur_safe = (cur > min_scale) ? cur : min_scale;
        const float t_ratio = t_act / cur_safe;
        float a_ratio = 1.0f;
        if (has_valid) {
            a_ratio = ema_scale / cur_safe;
            if (a_ratio < ratio_min) {
                a_ratio = ratio_min;
            } else if (a_ratio > ratio_max) {
                a_ratio = ratio_max;
            }
        }

        float new_s = cur * a_ratio;
        if (!(isfinite(new_s) && new_s > 0.0f)) {
            new_s = cur;
        }

        torque_scale.data[idx] = new_s;
        ema_log.data[idx] = new_ema;
        if (has_valid) {
            last_target.data[idx] = t_act;
        }

        target_ratio_sum += t_ratio;
        if (t_ratio > target_ratio_max) {
            target_ratio_max = t_ratio;
        }
        applied_ratio_sum += a_ratio;
        if (a_ratio > applied_ratio_max) {
            applied_ratio_max = a_ratio;
        }
    }
    __syncthreads();

    for (int d = lane_idx; d < total_dofs; d += kBlockDim) {
        float s = torque_scale.data[d];
        if (s < 1.0e-6f) {
            s = 1.0e-6f;
        }
        torque_scale_inv.data[d] = 1.0f / s;
    }

    float after_sum = 0.0f;
    float after_min = 3.4028235e38f;
    float after_max = -3.4028235e38f;
    for (int i = lane_idx; i < num_active; i += kBlockDim) {
        const float val = torque_scale.data[static_cast<int>(active_idx.data[i])];
        after_sum += val;
        if (val < after_min) {
            after_min = val;
        }
        if (val > after_max) {
            after_max = val;
        }
    }

    const float tot_after_sum = block_reduce_sum(after_sum);
    const float tot_after_min = block_reduce_min(after_min);
    const float tot_after_max = block_reduce_max(after_max);
    const float tot_tr_sum = block_reduce_sum(target_ratio_sum);
    const float tot_tr_max = block_reduce_max(target_ratio_max);
    const float tot_ar_sum = block_reduce_sum(applied_ratio_sum);
    const float tot_ar_max = block_reduce_max(applied_ratio_max);
    const float tot_p_sum = block_reduce_sum(percentile_sum);

    if (lane_idx == 0) {
        const float inv_active = (num_active > 0)
            ? (1.0f / static_cast<float>(num_active))
            : 0.0f;
        metrics_out.data[0] = tot_after_sum * inv_active;
        metrics_out.data[1] = tot_after_min;
        metrics_out.data[2] = tot_after_max;
        metrics_out.data[3] = tot_tr_sum * inv_active;
        metrics_out.data[4] = tot_tr_max;
        metrics_out.data[5] = tot_ar_sum * inv_active;
        metrics_out.data[6] = tot_ar_max;
        metrics_out.data[7] = tot_p_sum * inv_active;
        metrics_out.data[8] = has_valid ? 1.0f : 0.0f;
        metrics_out.data[9] = valid_frac;
    }
}
#endif
"""


@cache
def _make_prepare_bounds_kernel():
    def _native_impl(
        row_idx: int,
        lane_idx: int,
        lower: wp.array2d(dtype=wp.float32),
        upper: wp.array2d(dtype=wp.float32),
        endpoint_valid: wp.array(dtype=wp.bool),
        has_endpoint_valid: int,
        num_dofs: int,
        bound_mag: wp.array2d(dtype=wp.float32),
        row_valid: wp.array(dtype=wp.int32),
    ): ...

    _native_impl.__name__ = "native_prepare_torque_bounds_coalesced"
    _native_impl.__qualname__ = "native_prepare_torque_bounds_coalesced"
    native_fn = wp.func_native(_PREPARE_BOUNDS_SRC)(_native_impl)

    def _kernel(
        lower: wp.array2d(dtype=wp.float32),
        upper: wp.array2d(dtype=wp.float32),
        endpoint_valid: wp.array(dtype=wp.bool),
        has_endpoint_valid: int,
        num_dofs: int,
        bound_mag: wp.array2d(dtype=wp.float32),
        row_valid: wp.array(dtype=wp.int32),
    ):
        row_idx, lane_idx = wp.tid()
        native_fn(
            row_idx,
            lane_idx,
            lower,
            upper,
            endpoint_valid,
            has_endpoint_valid,
            num_dofs,
            bound_mag,
            row_valid,
        )

    _kernel.__name__ = "prepare_torque_bounds_coalesced_kernel"
    _kernel.__qualname__ = "prepare_torque_bounds_coalesced_kernel"
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


@cache
def _make_finalize_scale_kernel():
    def _native_impl(
        lane_idx: int,
        selected: wp.array(dtype=wp.float32),
        row_valid: wp.array(dtype=wp.int32),
        active_idx: wp.array(dtype=wp.int64),
        margin: float,
        min_scale: float,
        ema_alpha: float,
        ratio_min: float,
        ratio_max: float,
        torque_scale: wp.array(dtype=wp.float32),
        torque_scale_inv: wp.array(dtype=wp.float32),
        ema_log: wp.array(dtype=wp.float32),
        last_target: wp.array(dtype=wp.float32),
        metrics_out: wp.array(dtype=wp.float32),
    ): ...

    _native_impl.__name__ = "native_finalize_adaptive_torque_scale"
    _native_impl.__qualname__ = "native_finalize_adaptive_torque_scale"
    native_fn = wp.func_native(_FINALIZE_SCALE_SRC)(_native_impl)

    def _kernel(
        selected: wp.array(dtype=wp.float32),
        row_valid: wp.array(dtype=wp.int32),
        active_idx: wp.array(dtype=wp.int64),
        margin: float,
        min_scale: float,
        ema_alpha: float,
        ratio_min: float,
        ratio_max: float,
        torque_scale: wp.array(dtype=wp.float32),
        torque_scale_inv: wp.array(dtype=wp.float32),
        ema_log: wp.array(dtype=wp.float32),
        last_target: wp.array(dtype=wp.float32),
        metrics_out: wp.array(dtype=wp.float32),
    ):
        _, lane_idx = wp.tid()
        native_fn(
            lane_idx,
            selected,
            row_valid,
            active_idx,
            margin,
            min_scale,
            ema_alpha,
            ratio_min,
            ratio_max,
            torque_scale,
            torque_scale_inv,
            ema_log,
            last_target,
            metrics_out,
        )

    _kernel.__name__ = "finalize_adaptive_torque_scale_parallel_kernel"
    _kernel.__qualname__ = "finalize_adaptive_torque_scale_parallel_kernel"
    return wp.kernel(enable_backward=False)(expose_kernel_name(_kernel))


def prepare_torque_bounds_cuda(
    *,
    lower: torch.Tensor,
    upper: torch.Tensor,
    endpoint_valid: torch.Tensor,
    has_endpoint_valid: bool,
    bound_mag: torch.Tensor,
    row_valid: torch.Tensor,
) -> None:
    """Coalesced 1-CTA-per-row half-range and finite-row validation on CUDA."""
    num_samples = int(lower.shape[0])
    num_dofs = int(lower.shape[1])
    if num_samples == 0:
        return
    wp.launch_tiled(
        _make_prepare_bounds_kernel(),
        dim=num_samples,
        block_dim=64,
        inputs=[
            wp.from_torch(lower, dtype=wp.float32),
            wp.from_torch(upper, dtype=wp.float32),
            wp.from_torch(endpoint_valid, dtype=wp.bool),
            1 if has_endpoint_valid else 0,
            num_dofs,
        ],
        outputs=[
            wp.from_torch(bound_mag, dtype=wp.float32),
            wp.from_torch(row_valid, dtype=wp.int32),
        ],
        device=str(lower.device),
        stream=warp_stream_from_torch(torch.cuda.current_stream(lower.device)),
    )


def finalize_adaptive_torque_scale_cuda(
    *,
    selected: torch.Tensor,
    row_valid: torch.Tensor,
    active_idx: torch.Tensor,
    margin: float,
    min_scale: float,
    ema_alpha: float,
    ratio_min: float,
    ratio_max: float,
    torque_scale: torch.Tensor,
    torque_scale_inv: torch.Tensor,
    ema_log: torch.Tensor,
    last_target: torch.Tensor,
    metrics_out: torch.Tensor,
) -> None:
    """1-CTA parallel adaptive torque-scale EMA update and metric reduction."""
    wp.launch_tiled(
        _make_finalize_scale_kernel(),
        dim=1,
        block_dim=128,
        inputs=[
            wp.from_torch(selected.contiguous(), dtype=wp.float32),
            wp.from_torch(row_valid.contiguous(), dtype=wp.int32),
            wp.from_torch(active_idx.contiguous(), dtype=wp.int64),
            float(margin),
            float(min_scale),
            float(ema_alpha),
            float(ratio_min),
            float(ratio_max),
        ],
        outputs=[
            wp.from_torch(torque_scale, dtype=wp.float32),
            wp.from_torch(torque_scale_inv, dtype=wp.float32),
            wp.from_torch(ema_log, dtype=wp.float32),
            wp.from_torch(last_target, dtype=wp.float32),
            wp.from_torch(metrics_out, dtype=wp.float32),
        ],
        device=str(torque_scale.device),
        stream=warp_stream_from_torch(torch.cuda.current_stream(torque_scale.device)),
    )


__all__ = (
    "finalize_adaptive_torque_scale_cuda",
    "nanquantile_dim0_cuda",
    "prepare_torque_bounds_cuda",
    "select_bitonic_cap",
)
