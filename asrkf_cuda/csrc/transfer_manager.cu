#include "asrkf_common.h"

__global__ void gather_kv_kernel(
    const half* __restrict__ K_src,
    const half* __restrict__ V_src,
    half*       __restrict__ K_staging,
    half*       __restrict__ V_staging,
    const int*  __restrict__ transfer_indices,
    int   n_transfer,
    int   n_layers,
    int   n_heads,
    int   d_k,
    int   max_seq_len
) {
    int token_slot = blockIdx.x;
    int layer      = blockIdx.y;
    if (token_slot >= n_transfer || layer >= n_layers) return;

    int global_idx = transfer_indices[token_slot];
    int tid = threadIdx.x;

    int stride_per_layer = n_heads * d_k;

    size_t src_offset = (size_t)global_idx * n_layers * stride_per_layer
                      + (size_t)layer * stride_per_layer;
    size_t dst_offset = (size_t)token_slot * n_layers * stride_per_layer
                      + (size_t)layer * stride_per_layer;

    for (int i = tid; i < stride_per_layer; i += blockDim.x) {
        K_staging[dst_offset + i] = K_src[src_offset + i];
        V_staging[dst_offset + i] = V_src[src_offset + i];
    }
}

__global__ void scatter_kv_kernel(
    const half* __restrict__ K_staging,
    const half* __restrict__ V_staging,
    half*       __restrict__ K_dst,
    half*       __restrict__ V_dst,
    const int*  __restrict__ transfer_indices,
    int   n_transfer,
    int   n_layers,
    int   n_heads,
    int   d_k,
    int   max_seq_len
) {
    int token_slot = blockIdx.x;
    int layer      = blockIdx.y;
    if (token_slot >= n_transfer || layer >= n_layers) return;

    int global_idx = transfer_indices[token_slot];
    int tid = threadIdx.x;

    int stride_per_layer = n_heads * d_k;

    size_t staging_offset = (size_t)token_slot * n_layers * stride_per_layer
                          + (size_t)layer * stride_per_layer;
    size_t cache_offset   = (size_t)global_idx * n_layers * stride_per_layer
                          + (size_t)layer * stride_per_layer;

    for (int i = tid; i < stride_per_layer; i += blockDim.x) {
        K_dst[cache_offset + i] = K_staging[staging_offset + i];
        V_dst[cache_offset + i] = V_staging[staging_offset + i];
    }
}

__global__ void clear_kv_slots_kernel(
    half*       __restrict__ K,
    half*       __restrict__ V,
    const int*  __restrict__ indices,
    int   n_tokens,
    int   n_layers,
    int   n_heads,
    int   d_k
) {
    int token_slot = blockIdx.x;
    int layer      = blockIdx.y;
    if (token_slot >= n_tokens || layer >= n_layers) return;

    int global_idx = indices[token_slot];
    int tid = threadIdx.x;
    int stride_per_layer = n_heads * d_k;

    size_t offset = (size_t)global_idx * n_layers * stride_per_layer
                  + (size_t)layer * stride_per_layer;

    half zero = __float2half(0.0f);
    for (int i = tid; i < stride_per_layer; i += blockDim.x) {
        K[offset + i] = zero;
        V[offset + i] = zero;
    }
}

void launch_freeze_transfer(
    const half*  K_gpu,
    const half*  V_gpu,
    half*        K_staging_gpu,
    half*        V_staging_gpu,
    half*        K_cpu_pinned,
    half*        V_cpu_pinned,
    const int*   freeze_indices,
    int          n_freeze,
    int          n_layers,
    int          n_heads,
    int          d_k,
    int          max_seq_len,
    size_t       kv_pair_bytes,
    cudaStream_t freeze_stream,
    cudaEvent_t  freeze_done_event
) {
    if (n_freeze == 0) return;

    int stride_per_layer = n_heads * d_k;
    int threads = min(256, stride_per_layer);

    dim3 grid(n_freeze, n_layers);
    gather_kv_kernel<<<grid, threads, 0, freeze_stream>>>(
        K_gpu, V_gpu, K_staging_gpu, V_staging_gpu,
        freeze_indices, n_freeze, n_layers, n_heads, d_k, max_seq_len
    );

    size_t total_bytes = (size_t)n_freeze * kv_pair_bytes;
    cudaMemcpyAsync(K_cpu_pinned, K_staging_gpu, total_bytes,
                    cudaMemcpyDeviceToHost, freeze_stream);
    cudaMemcpyAsync(V_cpu_pinned, V_staging_gpu, total_bytes,
                    cudaMemcpyDeviceToHost, freeze_stream);

    cudaEventRecord(freeze_done_event, freeze_stream);
}

void launch_unfreeze_transfer(
    half*        K_gpu,
    half*        V_gpu,
    half*        K_staging_gpu,
    half*        V_staging_gpu,
    const half*  K_cpu_pinned,
    const half*  V_cpu_pinned,
    const int*   unfreeze_indices,
    int          n_unfreeze,
    int          n_layers,
    int          n_heads,
    int          d_k,
    int          max_seq_len,
    size_t       kv_pair_bytes,
    cudaStream_t unfreeze_stream,
    cudaEvent_t  unfreeze_done_event
) {
    if (n_unfreeze == 0) return;

    int stride_per_layer = n_heads * d_k;
    int threads = min(256, stride_per_layer);

    size_t total_bytes = (size_t)n_unfreeze * kv_pair_bytes;
    cudaMemcpyAsync(K_staging_gpu, K_cpu_pinned, total_bytes,
                    cudaMemcpyHostToDevice, unfreeze_stream);
    cudaMemcpyAsync(V_staging_gpu, V_cpu_pinned, total_bytes,
                    cudaMemcpyHostToDevice, unfreeze_stream);

    dim3 grid(n_unfreeze, n_layers);
    scatter_kv_kernel<<<grid, threads, 0, unfreeze_stream>>>(
        K_staging_gpu, V_staging_gpu, K_gpu, V_gpu,
        unfreeze_indices, n_unfreeze, n_layers, n_heads, d_k, max_seq_len
    );

    cudaEventRecord(unfreeze_done_event, unfreeze_stream);
}

void sync_transfers_before_compute(
    cudaStream_t compute_stream,
    cudaEvent_t  freeze_done_event,
    cudaEvent_t  unfreeze_done_event,
    bool         has_freeze,
    bool         has_unfreeze
) {
    if (has_freeze) {
        cudaStreamWaitEvent(compute_stream, freeze_done_event, 0);
    }
    if (has_unfreeze) {
        cudaStreamWaitEvent(compute_stream, unfreeze_done_event, 0);
    }
}

void launch_clear_kv_slots(
    half*        K,
    half*        V,
    const int*   indices,
    int          n_tokens,
    int          n_layers,
    int          n_heads,
    int          d_k,
    cudaStream_t stream
) {
    if (n_tokens == 0) return;

    int stride_per_layer = n_heads * d_k;
    int threads = min(256, stride_per_layer);
    dim3 grid(n_tokens, n_layers);

    clear_kv_slots_kernel<<<grid, threads, 0, stream>>>(
        K, V, indices, n_tokens, n_layers, n_heads, d_k
    );
    ASRKF_CHECK_LAST_CUDA();
}
