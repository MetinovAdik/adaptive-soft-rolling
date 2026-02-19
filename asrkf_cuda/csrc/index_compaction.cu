#include "asrkf_common.h"

__global__ void compact_indices_small_kernel(
    const bool* __restrict__ mask,
    const int*  __restrict__ src_indices,
    int*        __restrict__ dst_indices,
    int*        __restrict__ d_count,
    int         N
) {
    extern __shared__ int smem_compact[];

    int tid = threadIdx.x;

    for (int base = 0; base < N; base += blockDim.x) {
        int i = base + tid;
        if (i < N) {
            smem_compact[i] = mask[i] ? 1 : 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        for (int i = 0; i < N; i++) {
            int val = smem_compact[i];
            running += val;
            smem_compact[i] = running;
        }
        *d_count = running;
    }
    __syncthreads();

    for (int base = 0; base < N; base += blockDim.x) {
        int i = base + tid;
        if (i < N && mask[i]) {
            int pos = smem_compact[i] - 1;
            dst_indices[pos] = src_indices[i];
        }
    }
}

__global__ void count_and_offset_kernel(
    const bool* __restrict__ mask,
    int*        __restrict__ block_counts,
    int*        __restrict__ local_offsets,
    int         N
) {
    extern __shared__ int smem_scan[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    int val = (gid < N && mask[gid]) ? 1 : 0;
    smem_scan[tid] = val;
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        int temp = (tid >= stride) ? smem_scan[tid - stride] : 0;
        __syncthreads();
        smem_scan[tid] += temp;
        __syncthreads();
    }

    if (gid < N) {
        local_offsets[gid] = smem_scan[tid];
    }

    if (tid == blockDim.x - 1 || gid == N - 1) {
        block_counts[blockIdx.x] = smem_scan[tid];
    }
}

__global__ void prefix_sum_block_counts_kernel(
    int* __restrict__ block_counts,
    int* __restrict__ block_offsets,
    int* __restrict__ d_total_count,
    int  n_blocks
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int running = 0;
        for (int i = 0; i < n_blocks; i++) {
            block_offsets[i] = running;
            running += block_counts[i];
        }
        *d_total_count = running;
    }
}

__global__ void scatter_compact_kernel(
    const bool* __restrict__ mask,
    const int*  __restrict__ src_indices,
    const int*  __restrict__ local_offsets,
    const int*  __restrict__ block_offsets,
    int*        __restrict__ dst_indices,
    int         N
) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= N || !mask[gid]) return;

    int pos = block_offsets[blockIdx.x] + local_offsets[gid] - 1;
    dst_indices[pos] = src_indices[gid];
}

__global__ void build_index_lists_kernel(
    const bool* __restrict__ is_frozen,
    int*        __restrict__ active_indices,
    int*        __restrict__ frozen_indices,
    int*        __restrict__ d_n_active,
    int*        __restrict__ d_n_frozen,
    int         seq_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= seq_len) return;

    if (!is_frozen[idx]) {
        int pos = atomicAdd(d_n_active, 1);
        active_indices[pos] = idx;
    } else {
        int pos = atomicAdd(d_n_frozen, 1);
        frozen_indices[pos] = idx;
    }
}

__global__ void bitonic_sort_kernel(
    int* __restrict__ data,
    int  N
) {
    extern __shared__ int smem_sort[];

    int tid = threadIdx.x;

    for (int i = tid; i < N; i += blockDim.x) {
        smem_sort[i] = data[i];
    }
    __syncthreads();

    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < N; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool ascending = ((i & k) == 0);
                    if ((ascending && smem_sort[i] > smem_sort[ixj]) ||
                        (!ascending && smem_sort[i] < smem_sort[ixj])) {
                        int temp = smem_sort[i];
                        smem_sort[i] = smem_sort[ixj];
                        smem_sort[ixj] = temp;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < N; i += blockDim.x) {
        data[i] = smem_sort[i];
    }
}

void launch_build_index_lists(
    const bool*  is_frozen,
    int*         active_indices,
    int*         frozen_indices,
    int*         d_n_active,
    int*         d_n_frozen,
    int          seq_len,
    cudaStream_t stream
) {
    if (seq_len == 0) return;

    ASRKF_CHECK_CUDA(cudaMemsetAsync(d_n_active, 0, sizeof(int), stream));
    ASRKF_CHECK_CUDA(cudaMemsetAsync(d_n_frozen, 0, sizeof(int), stream));

    int threads = 256;
    int blocks  = (seq_len + threads - 1) / threads;

    build_index_lists_kernel<<<blocks, threads, 0, stream>>>(
        is_frozen, active_indices, frozen_indices,
        d_n_active, d_n_frozen, seq_len
    );
    ASRKF_CHECK_LAST_CUDA();
}

void launch_compact_indices(
    const bool*  mask,
    const int*   src_indices,
    int*         dst_indices,
    int*         d_count,
    int          N,
    cudaStream_t stream
) {
    if (N == 0) return;

    if (N <= 8192) {
        int smem = N * sizeof(int);
        int threads = min(1024, N);
        compact_indices_small_kernel<<<1, threads, smem, stream>>>(
            mask, src_indices, dst_indices, d_count, N
        );
    } else {
        int threads = 256;
        int n_blocks = (N + threads - 1) / threads;

        int* block_counts;
        int* block_offsets;
        int* local_offsets;
        ASRKF_CHECK_CUDA(cudaMallocAsync(&block_counts, n_blocks * sizeof(int), stream));
        ASRKF_CHECK_CUDA(cudaMallocAsync(&block_offsets, n_blocks * sizeof(int), stream));
        ASRKF_CHECK_CUDA(cudaMallocAsync(&local_offsets, N * sizeof(int), stream));

        count_and_offset_kernel<<<n_blocks, threads, threads * sizeof(int), stream>>>(
            mask, block_counts, local_offsets, N
        );

        prefix_sum_block_counts_kernel<<<1, 1, 0, stream>>>(
            block_counts, block_offsets, d_count, n_blocks
        );

        scatter_compact_kernel<<<n_blocks, threads, 0, stream>>>(
            mask, src_indices, local_offsets, block_offsets, dst_indices, N
        );

        ASRKF_CHECK_CUDA(cudaFreeAsync(block_counts, stream));
        ASRKF_CHECK_CUDA(cudaFreeAsync(block_offsets, stream));
        ASRKF_CHECK_CUDA(cudaFreeAsync(local_offsets, stream));
    }
    ASRKF_CHECK_LAST_CUDA();
}
