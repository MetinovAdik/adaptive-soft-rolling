#include "asrkf_common.h"
#include <cfloat>

__global__ void relevance_score_kernel(
    const half* __restrict__ Q_i,
    const half* __restrict__ K_active,
    const int*  __restrict__ active_indices,
    float*      __restrict__ scores,
    bool*       __restrict__ freeze_mask,
    int   N_active,
    int   n_heads,
    int   d_k,
    float tau,
    int   sliding_window,
    int   current_pos
) {
    int token_idx = blockIdx.x;
    if (token_idx >= N_active) return;

    extern __shared__ float smem[];
    int tid = threadIdx.x;

    int total_work = n_heads * d_k;
    float partial_score = 0.0f;

    for (int idx = tid; idx < total_work; idx += blockDim.x) {
        int h = idx / d_k;
        int d = idx % d_k;

        float q_val = __half2float(Q_i[h * d_k + d]);
        float k_val = __half2float(K_active[token_idx * n_heads * d_k + h * d_k + d]);

        partial_score += q_val * k_val;
    }

    smem[tid] = partial_score;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float inv_sqrt_dk = rsqrtf((float)d_k);
        float score = smem[0] * inv_sqrt_dk / (float)n_heads;
        score = fabsf(score);

        scores[token_idx] = score;

        int global_idx = active_indices[token_idx];
        bool in_window = (current_pos - global_idx) < sliding_window;

        freeze_mask[token_idx] = (score < tau) && !in_window;
    }
}

__global__ void relevance_score_multilayer_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K_active,
    const int*  __restrict__ active_indices,
    float*      __restrict__ layer_scores,
    int   N_active,
    int   n_layers,
    int   n_heads,
    int   d_k
) {
    int token_idx = blockIdx.x;
    int layer     = blockIdx.y;
    if (token_idx >= N_active || layer >= n_layers) return;

    extern __shared__ float smem[];
    int tid = threadIdx.x;

    int total_work = n_heads * d_k;
    float partial = 0.0f;

    int q_base = layer * n_heads * d_k;
    int k_base = token_idx * n_layers * n_heads * d_k + layer * n_heads * d_k;

    for (int idx = tid; idx < total_work; idx += blockDim.x) {
        float q_val = __half2float(Q[q_base + idx]);
        float k_val = __half2float(K_active[k_base + idx]);
        partial += q_val * k_val;
    }

    smem[tid] = partial;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float inv_sqrt_dk = rsqrtf((float)d_k);
        layer_scores[token_idx * n_layers + layer] = smem[0] * inv_sqrt_dk / (float)n_heads;
    }
}

__global__ void average_layer_scores_kernel(
    const float* __restrict__ layer_scores,
    const int*   __restrict__ active_indices,
    float*       __restrict__ final_scores,
    bool*        __restrict__ freeze_mask,
    int   N_active,
    int   n_layers,
    float tau,
    int   sliding_window,
    int   current_pos
) {
    int token_idx = blockIdx.x;
    if (token_idx >= N_active) return;

    extern __shared__ float smem[];
    int tid = threadIdx.x;

    float partial = 0.0f;
    for (int l = tid; l < n_layers; l += blockDim.x) {
        partial += fabsf(layer_scores[token_idx * n_layers + l]);
    }

    smem[tid] = partial;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float avg_score = smem[0] / (float)n_layers;
        final_scores[token_idx] = avg_score;

        int global_idx = active_indices[token_idx];
        bool in_window = (current_pos - global_idx) < sliding_window;
        freeze_mask[token_idx] = (avg_score < tau) && !in_window;
    }
}

void launch_relevance_score(
    const half*  Q_i,
    const half*  K_active,
    const int*   active_indices,
    float*       scores,
    bool*        freeze_mask,
    int          N_active,
    int          n_heads,
    int          d_k,
    float        tau,
    int          sliding_window,
    int          current_pos,
    cudaStream_t stream
) {
    if (N_active == 0) return;

    int threads = 256;
    int blocks  = N_active;
    int smem    = threads * sizeof(float);

    relevance_score_kernel<<<blocks, threads, smem, stream>>>(
        Q_i, K_active, active_indices, scores, freeze_mask,
        N_active, n_heads, d_k, tau, sliding_window, current_pos
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_relevance_score_multilayer(
    const half*  Q,
    const half*  K_active,
    const int*   active_indices,
    float*       layer_scores,
    float*       final_scores,
    bool*        freeze_mask,
    int          N_active,
    int          n_layers,
    int          n_heads,
    int          d_k,
    float        tau,
    int          sliding_window,
    int          current_pos,
    cudaStream_t stream
) {
    if (N_active == 0) return;

    int threads = 256;
    int smem    = threads * sizeof(float);

    dim3 grid1(N_active, n_layers);
    relevance_score_multilayer_kernel<<<grid1, threads, smem, stream>>>(
        Q, K_active, active_indices, layer_scores,
        N_active, n_layers, n_heads, d_k
    );
    ASRKF_CHECK_LAST_CUDA();

    int threads2 = min(256, n_layers);
    threads2 = 1;
    while (threads2 < n_layers && threads2 < 256) threads2 <<= 1;
    int smem2 = threads2 * sizeof(float);

    average_layer_scores_kernel<<<N_active, threads2, smem2, stream>>>(
        layer_scores, active_indices, final_scores, freeze_mask,
        N_active, n_layers, tau, sliding_window, current_pos
    );
    ASRKF_CHECK_LAST_CUDA();
}
