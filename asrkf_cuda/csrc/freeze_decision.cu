#include "asrkf_common.h"

__global__ void freeze_decision_kernel(
    const bool* __restrict__ freeze_mask,
    int*        __restrict__ freeze_counter,
    int*        __restrict__ freeze_timer,
    bool*       __restrict__ is_frozen,
    bool*       __restrict__ newly_frozen_mask,
    const int*  __restrict__ active_indices,
    int   N_active,
    float k_softness
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_active) return;

    int global_idx = active_indices[idx];

    if (freeze_mask[idx]) {
        int c = freeze_counter[global_idx] + 1;
        freeze_counter[global_idx] = c;

        int d = (int)floorf(sqrtf((float)c) / k_softness);

        if (d > 0) {
            freeze_timer[global_idx] = d;
            is_frozen[global_idx] = true;
            newly_frozen_mask[idx] = true;
        } else {
            newly_frozen_mask[idx] = false;
        }
    } else {
        freeze_counter[global_idx] = 0;
        newly_frozen_mask[idx] = false;
    }
}

__global__ void timer_tick_kernel(
    int*        __restrict__ freeze_timer,
    bool*       __restrict__ is_frozen,
    bool*       __restrict__ unfreeze_mask,
    const int*  __restrict__ frozen_indices,
    int   N_frozen
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_frozen) return;

    int global_idx = frozen_indices[idx];

    int timer = freeze_timer[global_idx];
    if (timer > 0) {
        timer -= 1;
        freeze_timer[global_idx] = timer;

        if (timer == 0) {
            is_frozen[global_idx] = false;
            unfreeze_mask[idx] = true;
        } else {
            unfreeze_mask[idx] = false;
        }
    } else {
        unfreeze_mask[idx] = false;
    }
}

__global__ void reset_freeze_state_kernel(
    int*        __restrict__ freeze_counter,
    int*        __restrict__ freeze_timer,
    bool*       __restrict__ is_frozen,
    const int*  __restrict__ indices_to_reset,
    int   N_reset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_reset) return;

    int global_idx = indices_to_reset[idx];
    freeze_counter[global_idx] = 0;
    freeze_timer[global_idx] = 0;
    is_frozen[global_idx] = false;
}

__global__ void full_reset_kernel(
    int*   __restrict__ freeze_counter,
    int*   __restrict__ freeze_timer,
    bool*  __restrict__ is_frozen,
    int    max_seq_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_seq_len) return;

    freeze_counter[idx] = 0;
    freeze_timer[idx] = 0;
    is_frozen[idx] = false;
}

void launch_freeze_decision(
    const bool*  freeze_mask,
    int*         freeze_counter,
    int*         freeze_timer,
    bool*        is_frozen,
    bool*        newly_frozen_mask,
    const int*   active_indices,
    int          N_active,
    float        k_softness,
    cudaStream_t stream
) {
    if (N_active == 0) return;

    int threads = 256;
    int blocks  = (N_active + threads - 1) / threads;

    freeze_decision_kernel<<<blocks, threads, 0, stream>>>(
        freeze_mask, freeze_counter, freeze_timer, is_frozen,
        newly_frozen_mask, active_indices, N_active, k_softness
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_timer_tick(
    int*         freeze_timer,
    bool*        is_frozen,
    bool*        unfreeze_mask,
    const int*   frozen_indices,
    int          N_frozen,
    cudaStream_t stream
) {
    if (N_frozen == 0) return;

    int threads = 256;
    int blocks  = (N_frozen + threads - 1) / threads;

    timer_tick_kernel<<<blocks, threads, 0, stream>>>(
        freeze_timer, is_frozen, unfreeze_mask, frozen_indices, N_frozen
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_reset_freeze_state(
    int*         freeze_counter,
    int*         freeze_timer,
    bool*        is_frozen,
    const int*   indices_to_reset,
    int          N_reset,
    cudaStream_t stream
) {
    if (N_reset == 0) return;

    int threads = 256;
    int blocks  = (N_reset + threads - 1) / threads;

    reset_freeze_state_kernel<<<blocks, threads, 0, stream>>>(
        freeze_counter, freeze_timer, is_frozen, indices_to_reset, N_reset
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_full_reset(
    int*         freeze_counter,
    int*         freeze_timer,
    bool*        is_frozen,
    int          max_seq_len,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks  = (max_seq_len + threads - 1) / threads;

    full_reset_kernel<<<blocks, threads, 0, stream>>>(
        freeze_counter, freeze_timer, is_frozen, max_seq_len
    );
    ASRKF_CHECK_LAST_CUDA();
}
