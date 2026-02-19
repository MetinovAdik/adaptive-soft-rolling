#include "asrkf_common.h"
#include <cstring>

extern void launch_build_index_lists(
    const bool* is_frozen, int* active_indices, int* frozen_indices,
    int* d_n_active, int* d_n_frozen, int seq_len, cudaStream_t stream);

extern void launch_full_reset(
    int* freeze_counter, int* freeze_timer, bool* is_frozen,
    int max_seq_len, cudaStream_t stream);

class ASRKFStateManager {
public:
    ASRKFConfig config;

    TokenState state;
    KVCachePointers kv_gpu;

    half* kv_cpu_pinned_K;
    half* kv_cpu_pinned_V;

    TransferBuffers transfer;
    EntropyState entropy;

    cudaStream_t compute_stream;
    cudaStream_t freeze_stream;
    cudaStream_t unfreeze_stream;

    cudaEvent_t freeze_done_event;
    cudaEvent_t unfreeze_done_event;
    cudaEvent_t compute_done_event;

    float* d_scores;
    bool*  d_freeze_mask;
    bool*  d_newly_frozen_mask;
    bool*  d_unfreeze_mask;
    float* d_layer_scores;
    int*   d_temp_indices;

    int h_n_active;
    int h_n_frozen;
    int current_seq_len;

    ASRKFStateManager() :
        kv_cpu_pinned_K(nullptr), kv_cpu_pinned_V(nullptr),
        d_scores(nullptr), d_freeze_mask(nullptr),
        d_newly_frozen_mask(nullptr), d_unfreeze_mask(nullptr),
        d_layer_scores(nullptr), d_temp_indices(nullptr),
        h_n_active(0), h_n_frozen(0), current_seq_len(0) {}

    ~ASRKFStateManager() {
        destroy();
    }

    void initialize(const ASRKFConfig& cfg) {
        config = cfg;
        current_seq_len = 0;
        h_n_active = 0;
        h_n_frozen = 0;

        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&freeze_stream, cudaStreamNonBlocking));
        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&unfreeze_stream, cudaStreamNonBlocking));

        ASRKF_CHECK_CUDA(cudaEventCreateWithFlags(&freeze_done_event, cudaEventDisableTiming));
        ASRKF_CHECK_CUDA(cudaEventCreateWithFlags(&unfreeze_done_event, cudaEventDisableTiming));
        ASRKF_CHECK_CUDA(cudaEventCreateWithFlags(&compute_done_event, cudaEventDisableTiming));

        int max_seq = config.max_seq_len;
        int kv_dim  = config.n_layers * config.n_heads * config.d_k;
        size_t kv_token_bytes = kv_dim * sizeof(half);

        ASRKF_CHECK_CUDA(cudaMalloc(&state.freeze_counter, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.freeze_timer, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.is_frozen, max_seq * sizeof(bool)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.active_indices, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.frozen_indices, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.d_n_active, sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMalloc(&state.d_n_frozen, sizeof(int)));
        state.max_seq_len = max_seq;

        ASRKF_CHECK_CUDA(cudaMemset(state.freeze_counter, 0, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMemset(state.freeze_timer, 0, max_seq * sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMemset(state.is_frozen, 0, max_seq * sizeof(bool)));
        ASRKF_CHECK_CUDA(cudaMemset(state.d_n_active, 0, sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMemset(state.d_n_frozen, 0, sizeof(int)));

        ASRKF_CHECK_CUDA(cudaMalloc(&kv_gpu.K, max_seq * kv_token_bytes));
        ASRKF_CHECK_CUDA(cudaMalloc(&kv_gpu.V, max_seq * kv_token_bytes));
        kv_gpu.n_layers = config.n_layers;
        kv_gpu.n_heads  = config.n_heads;
        kv_gpu.d_k      = config.d_k;
        kv_gpu.d_v      = config.d_v;
        kv_gpu.max_seq_len = max_seq;

        int max_frozen = config.max_frozen_tokens;
        ASRKF_CHECK_CUDA(cudaMallocHost(&kv_cpu_pinned_K, max_frozen * kv_token_bytes));
        ASRKF_CHECK_CUDA(cudaMallocHost(&kv_cpu_pinned_V, max_frozen * kv_token_bytes));

        transfer.kv_pair_bytes = kv_token_bytes;
        transfer.max_transfer_tokens = min(max_frozen, 1024);
        ASRKF_CHECK_CUDA(cudaMalloc(&transfer.gpu_staging,
            transfer.max_transfer_tokens * kv_token_bytes * 2));
        ASRKF_CHECK_CUDA(cudaMallocHost(&transfer.cpu_pinned,
            transfer.max_transfer_tokens * kv_token_bytes * 2));

        entropy.window_size = config.entropy_window;
        entropy.current_step = 0;
        ASRKF_CHECK_CUDA(cudaMalloc(&entropy.entropy_history,
            config.entropy_window * sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMalloc(&entropy.d_running_mean, sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMalloc(&entropy.d_recovery_level, sizeof(int)));
        ASRKF_CHECK_CUDA(cudaMemset(entropy.entropy_history, 0,
            config.entropy_window * sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMemset(entropy.d_running_mean, 0, sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMemset(entropy.d_recovery_level, 0, sizeof(int)));

        ASRKF_CHECK_CUDA(cudaMalloc(&d_scores, max_seq * sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMalloc(&d_freeze_mask, max_seq * sizeof(bool)));
        ASRKF_CHECK_CUDA(cudaMalloc(&d_newly_frozen_mask, max_seq * sizeof(bool)));
        ASRKF_CHECK_CUDA(cudaMalloc(&d_unfreeze_mask, max_seq * sizeof(bool)));
        ASRKF_CHECK_CUDA(cudaMalloc(&d_layer_scores,
            max_seq * config.n_layers * sizeof(float)));
        ASRKF_CHECK_CUDA(cudaMalloc(&d_temp_indices, max_seq * sizeof(int)));
    }

    void add_token(int token_pos) {
        bool false_val = false;
        int zero_val = 0;
        ASRKF_CHECK_CUDA(cudaMemcpyAsync(
            state.is_frozen + token_pos, &false_val, sizeof(bool),
            cudaMemcpyHostToDevice, compute_stream));
        ASRKF_CHECK_CUDA(cudaMemcpyAsync(
            state.freeze_counter + token_pos, &zero_val, sizeof(int),
            cudaMemcpyHostToDevice, compute_stream));
        ASRKF_CHECK_CUDA(cudaMemcpyAsync(
            state.freeze_timer + token_pos, &zero_val, sizeof(int),
            cudaMemcpyHostToDevice, compute_stream));
        current_seq_len = token_pos + 1;
    }

    void rebuild_indices() {
        launch_build_index_lists(
            state.is_frozen,
            state.active_indices,
            state.frozen_indices,
            state.d_n_active,
            state.d_n_frozen,
            current_seq_len,
            compute_stream
        );

        ASRKF_CHECK_CUDA(cudaMemcpyAsync(
            &h_n_active, state.d_n_active, sizeof(int),
            cudaMemcpyDeviceToHost, compute_stream));
        ASRKF_CHECK_CUDA(cudaMemcpyAsync(
            &h_n_frozen, state.d_n_frozen, sizeof(int),
            cudaMemcpyDeviceToHost, compute_stream));
        ASRKF_CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    }

    void synchronize_all() {
        ASRKF_CHECK_CUDA(cudaStreamSynchronize(compute_stream));
        ASRKF_CHECK_CUDA(cudaStreamSynchronize(freeze_stream));
        ASRKF_CHECK_CUDA(cudaStreamSynchronize(unfreeze_stream));
    }

    void full_reset() {
        launch_full_reset(
            state.freeze_counter, state.freeze_timer, state.is_frozen,
            config.max_seq_len, compute_stream
        );
        rebuild_indices();
    }

    float get_compression_ratio() const {
        if (current_seq_len == 0) return 0.0f;
        return 1.0f - (float)h_n_active / (float)current_seq_len;
    }

    int get_active_count() const { return h_n_active; }
    int get_frozen_count() const { return h_n_frozen; }
    int get_seq_len() const { return current_seq_len; }

    void destroy() {
        if (compute_stream)  { cudaStreamDestroy(compute_stream);  compute_stream = nullptr; }
        if (freeze_stream)   { cudaStreamDestroy(freeze_stream);   freeze_stream = nullptr; }
        if (unfreeze_stream) { cudaStreamDestroy(unfreeze_stream); unfreeze_stream = nullptr; }

        if (freeze_done_event)   { cudaEventDestroy(freeze_done_event);   freeze_done_event = nullptr; }
        if (unfreeze_done_event) { cudaEventDestroy(unfreeze_done_event); unfreeze_done_event = nullptr; }
        if (compute_done_event)  { cudaEventDestroy(compute_done_event);  compute_done_event = nullptr; }

        if (state.freeze_counter) { cudaFree(state.freeze_counter); state.freeze_counter = nullptr; }
        if (state.freeze_timer)   { cudaFree(state.freeze_timer);   state.freeze_timer = nullptr; }
        if (state.is_frozen)      { cudaFree(state.is_frozen);      state.is_frozen = nullptr; }
        if (state.active_indices) { cudaFree(state.active_indices); state.active_indices = nullptr; }
        if (state.frozen_indices) { cudaFree(state.frozen_indices); state.frozen_indices = nullptr; }
        if (state.d_n_active)     { cudaFree(state.d_n_active);     state.d_n_active = nullptr; }
        if (state.d_n_frozen)     { cudaFree(state.d_n_frozen);     state.d_n_frozen = nullptr; }

        if (kv_gpu.K) { cudaFree(kv_gpu.K); kv_gpu.K = nullptr; }
        if (kv_gpu.V) { cudaFree(kv_gpu.V); kv_gpu.V = nullptr; }

        if (kv_cpu_pinned_K) { cudaFreeHost(kv_cpu_pinned_K); kv_cpu_pinned_K = nullptr; }
        if (kv_cpu_pinned_V) { cudaFreeHost(kv_cpu_pinned_V); kv_cpu_pinned_V = nullptr; }

        if (transfer.gpu_staging) { cudaFree(transfer.gpu_staging); transfer.gpu_staging = nullptr; }
        if (transfer.cpu_pinned)  { cudaFreeHost(transfer.cpu_pinned); transfer.cpu_pinned = nullptr; }

        if (entropy.entropy_history) { cudaFree(entropy.entropy_history); entropy.entropy_history = nullptr; }
        if (entropy.d_running_mean)  { cudaFree(entropy.d_running_mean);  entropy.d_running_mean = nullptr; }
        if (entropy.d_recovery_level){ cudaFree(entropy.d_recovery_level);entropy.d_recovery_level = nullptr; }

        if (d_scores)            { cudaFree(d_scores);            d_scores = nullptr; }
        if (d_freeze_mask)       { cudaFree(d_freeze_mask);       d_freeze_mask = nullptr; }
        if (d_newly_frozen_mask) { cudaFree(d_newly_frozen_mask); d_newly_frozen_mask = nullptr; }
        if (d_unfreeze_mask)     { cudaFree(d_unfreeze_mask);     d_unfreeze_mask = nullptr; }
        if (d_layer_scores)      { cudaFree(d_layer_scores);      d_layer_scores = nullptr; }
        if (d_temp_indices)      { cudaFree(d_temp_indices);      d_temp_indices = nullptr; }
    }
};
