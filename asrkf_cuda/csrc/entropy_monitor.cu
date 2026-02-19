#include "asrkf_common.h"
#include <cfloat>

__global__ void compute_entropy_kernel(
    const float* __restrict__ logits,
    float*       __restrict__ entropy_out,
    int   vocab_size
) {
    extern __shared__ float smem[];

    float* smem_max = smem;
    float* smem_sum = smem + blockDim.x;

    int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        local_max = fmaxf(local_max, logits[i]);
    }
    smem_max[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_max[tid] = fmaxf(smem_max[tid], smem_max[tid + s]);
        }
        __syncthreads();
    }
    float global_max = smem_max[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        local_sum += expf(logits[i] - global_max);
    }
    smem_sum[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_sum[tid] += smem_sum[tid + s];
        }
        __syncthreads();
    }
    float global_sum = smem_sum[0];
    float log_sum = logf(global_sum + 1e-10f);
    __syncthreads();

    float local_entropy = 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float log_p = logits[i] - global_max - log_sum;
        float p = expf(log_p);
        local_entropy -= p * log_p;
    }
    smem_sum[tid] = local_entropy;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_sum[tid] += smem_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *entropy_out = smem_sum[0];
    }
}

__global__ void entropy_spike_detection_kernel(
    float  current_entropy,
    float* __restrict__ entropy_history,
    float* __restrict__ running_mean,
    int*   __restrict__ recovery_level,
    int    step,
    int    window_size,
    float  sr_threshold,
    float  wr_threshold,
    float  fr_threshold,
    float  rr_threshold
) {
    int ring_idx = step % window_size;
    entropy_history[ring_idx] = current_entropy;

    int n_samples = min(step + 1, window_size);
    float sum = 0.0f;
    for (int i = 0; i < n_samples; i++) {
        sum += entropy_history[i];
    }
    float mean = sum / (float)n_samples;

    float var_sum = 0.0f;
    for (int i = 0; i < n_samples; i++) {
        float diff = entropy_history[i] - mean;
        var_sum += diff * diff;
    }
    float stddev = sqrtf(var_sum / (float)n_samples + 1e-8f);

    *running_mean = mean;

    float spike = (current_entropy - mean) / (stddev + 1e-8f);

    int level = RECOVERY_NONE;
    if (spike >= rr_threshold) {
        level = RECOVERY_REGENERATION;
    } else if (spike >= fr_threshold) {
        level = RECOVERY_FULL;
    } else if (spike >= wr_threshold) {
        level = RECOVERY_WINDOW;
    } else if (spike >= sr_threshold) {
        level = RECOVERY_SELECTIVE;
    }

    *recovery_level = level;
}

__global__ void selective_recovery_kernel(
    int*        __restrict__ freeze_timer,
    bool*       __restrict__ is_frozen,
    const int*  __restrict__ frozen_indices,
    int         N_frozen
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_frozen) return;

    int global_idx = frozen_indices[idx];
    if (freeze_timer[global_idx] > 1) {
        freeze_timer[global_idx] = 0;
        is_frozen[global_idx] = false;
    }
}

__global__ void window_recovery_kernel(
    int*        __restrict__ freeze_timer,
    bool*       __restrict__ is_frozen,
    int*        __restrict__ freeze_counter,
    const int*  __restrict__ frozen_indices,
    int         N_frozen,
    int         current_pos,
    int         window_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_frozen) return;

    int global_idx = frozen_indices[idx];
    if ((current_pos - global_idx) < window_size) {
        freeze_timer[global_idx] = 0;
        freeze_counter[global_idx] = 0;
        is_frozen[global_idx] = false;
    }
}

void launch_compute_entropy(
    const float* logits,
    float*       entropy_out,
    int          vocab_size,
    cudaStream_t stream
) {
    int threads = 512;
    int smem = 2 * threads * sizeof(float);

    compute_entropy_kernel<<<1, threads, smem, stream>>>(
        logits, entropy_out, vocab_size
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_entropy_spike_detection(
    float        current_entropy,
    float*       entropy_history,
    float*       running_mean,
    int*         recovery_level,
    int          step,
    int          window_size,
    float        sr_threshold,
    float        wr_threshold,
    float        fr_threshold,
    float        rr_threshold,
    cudaStream_t stream
) {
    entropy_spike_detection_kernel<<<1, 1, 0, stream>>>(
        current_entropy, entropy_history, running_mean, recovery_level,
        step, window_size, sr_threshold, wr_threshold, fr_threshold, rr_threshold
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_selective_recovery(
    int*         freeze_timer,
    bool*        is_frozen,
    const int*   frozen_indices,
    int          N_frozen,
    cudaStream_t stream
) {
    if (N_frozen == 0) return;
    int threads = 256;
    int blocks = (N_frozen + threads - 1) / threads;

    selective_recovery_kernel<<<blocks, threads, 0, stream>>>(
        freeze_timer, is_frozen, frozen_indices, N_frozen
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_window_recovery(
    int*         freeze_timer,
    bool*        is_frozen,
    int*         freeze_counter,
    const int*   frozen_indices,
    int          N_frozen,
    int          current_pos,
    int          window_size,
    cudaStream_t stream
) {
    if (N_frozen == 0) return;
    int threads = 256;
    int blocks = (N_frozen + threads - 1) / threads;

    window_recovery_kernel<<<blocks, threads, 0, stream>>>(
        freeze_timer, is_frozen, freeze_counter,
        frozen_indices, N_frozen, current_pos, window_size
    );
    ASRKF_CHECK_LAST_CUDA();
}
