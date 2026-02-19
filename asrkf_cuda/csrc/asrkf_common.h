#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

#define ASRKF_CHECK_CUDA(call)                                                 \
    do {                                                                        \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            throw std::runtime_error(                                          \
                std::string("CUDA error at ") + __FILE__ + ":" +               \
                std::to_string(__LINE__) + ": " +                              \
                cudaGetErrorString(err));                                       \
        }                                                                      \
    } while (0)

#define ASRKF_CHECK_LAST_CUDA()                                                \
    do {                                                                        \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            throw std::runtime_error(                                          \
                std::string("CUDA kernel error at ") + __FILE__ + ":" +        \
                std::to_string(__LINE__) + ": " +                              \
                cudaGetErrorString(err));                                       \
        }                                                                      \
    } while (0)

constexpr int WARP_SIZE = 32;
constexpr int MAX_HEADS = 128;
constexpr int MAX_HEAD_DIM = 256;

enum RecoveryLevel : int {
    RECOVERY_NONE = 0,
    RECOVERY_SELECTIVE = 1,
    RECOVERY_WINDOW = 2,
    RECOVERY_FULL = 3,
    RECOVERY_REGENERATION = 4
};

#ifdef __CUDACC__

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    val = (threadIdx.x < num_warps) ? shared[threadIdx.x] : 0.0f;

    if (wid == 0) val = warp_reduce_sum(val);

    return val;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared) {
    int lane = threadIdx.x % WARP_SIZE;
    int wid  = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    val = (threadIdx.x < num_warps) ? shared[threadIdx.x] : -INFINITY;

    if (wid == 0) val = warp_reduce_max(val);

    return val;
}

#endif

struct TokenState {
    int*   freeze_counter;
    int*   freeze_timer;
    bool*  is_frozen;
    int*   active_indices;
    int*   frozen_indices;
    int*   d_n_active;
    int*   d_n_frozen;
    int    max_seq_len;
};

struct KVCachePointers {
    half*  K;
    half*  V;
    int    n_layers;
    int    n_heads;
    int    d_k;
    int    d_v;
    int    max_seq_len;
};

struct TransferBuffers {
    half*  gpu_staging;
    half*  cpu_pinned;
    int    max_transfer_tokens;
    size_t kv_pair_bytes;
};

struct EntropyState {
    float* entropy_history;
    float* d_running_mean;
    int*   d_recovery_level;
    int    window_size;
    int    current_step;
};

struct ASRKFConfig {
    int    max_seq_len;
    int    n_layers;
    int    n_heads;
    int    d_k;
    int    d_v;

    float  tau;
    float  k_softness;
    int    sliding_window;

    float  sr_threshold;
    float  wr_threshold;
    float  fr_threshold;
    float  rr_threshold;
    int    entropy_window;

    int    max_frozen_tokens;

    ASRKFConfig()
        : max_seq_len(8192), n_layers(32), n_heads(8), d_k(128), d_v(128),
          tau(0.50f), k_softness(2.0f), sliding_window(32),
          sr_threshold(1.5f), wr_threshold(2.0f),
          fr_threshold(3.0f), rr_threshold(4.0f), entropy_window(64),
          max_frozen_tokens(4096) {}
};
