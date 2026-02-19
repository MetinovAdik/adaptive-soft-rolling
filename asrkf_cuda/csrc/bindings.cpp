#include <torch/extension.h>
#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <stdexcept>

#include "asrkf_common.h"

namespace py = pybind11;

extern void launch_relevance_score(
    const half* Q_i, const half* K_active, const int* active_indices,
    float* scores, bool* freeze_mask, int N_active, int n_heads, int d_k,
    float tau, int sliding_window, int current_pos, cudaStream_t stream);

extern void launch_relevance_score_multilayer(
    const half* Q, const half* K_active, const int* active_indices,
    float* layer_scores, float* final_scores, bool* freeze_mask,
    int N_active, int n_layers, int n_heads, int d_k,
    float tau, int sliding_window, int current_pos, cudaStream_t stream);

extern void launch_freeze_decision(
    const bool* freeze_mask, int* freeze_counter, int* freeze_timer,
    bool* is_frozen, bool* newly_frozen_mask, const int* active_indices,
    int N_active, float k_softness, cudaStream_t stream);

extern void launch_timer_tick(
    int* freeze_timer, bool* is_frozen, bool* unfreeze_mask,
    const int* frozen_indices, int N_frozen, cudaStream_t stream);

extern void launch_reset_freeze_state(
    int* freeze_counter, int* freeze_timer, bool* is_frozen,
    const int* indices, int N, cudaStream_t stream);

extern void launch_full_reset(
    int* freeze_counter, int* freeze_timer, bool* is_frozen,
    int max_seq_len, cudaStream_t stream);

extern void launch_build_index_lists(
    const bool* is_frozen, int* active_indices, int* frozen_indices,
    int* d_n_active, int* d_n_frozen, int seq_len, cudaStream_t stream);

extern void launch_compact_indices(
    const bool* mask, const int* src_indices, int* dst_indices,
    int* d_count, int N, cudaStream_t stream);

extern void launch_freeze_transfer(
    const half* K_gpu, const half* V_gpu, half* K_staging, half* V_staging,
    half* K_cpu, half* V_cpu, const int* freeze_indices, int n_freeze,
    int n_layers, int n_heads, int d_k, int max_seq_len, size_t kv_pair_bytes,
    cudaStream_t stream, cudaEvent_t event);

extern void launch_unfreeze_transfer(
    half* K_gpu, half* V_gpu, half* K_staging, half* V_staging,
    const half* K_cpu, const half* V_cpu, const int* unfreeze_indices,
    int n_unfreeze, int n_layers, int n_heads, int d_k, int max_seq_len,
    size_t kv_pair_bytes, cudaStream_t stream, cudaEvent_t event);

extern void sync_transfers_before_compute(
    cudaStream_t compute_stream, cudaEvent_t freeze_event,
    cudaEvent_t unfreeze_event, bool has_freeze, bool has_unfreeze);

extern void launch_clear_kv_slots(
    half* K, half* V, const int* indices, int n_tokens,
    int n_layers, int n_heads, int d_k, cudaStream_t stream);

extern void launch_compute_entropy(
    const float* logits, float* entropy_out, int vocab_size, cudaStream_t stream);

extern void launch_entropy_spike_detection(
    float current_entropy, float* entropy_history, float* running_mean,
    int* recovery_level, int step, int window_size, float sr_threshold,
    float wr_threshold, float fr_threshold, float rr_threshold, cudaStream_t stream);

extern void launch_selective_recovery(
    int* freeze_timer, bool* is_frozen, const int* frozen_indices,
    int N_frozen, cudaStream_t stream);

extern void launch_window_recovery(
    int* freeze_timer, bool* is_frozen, int* freeze_counter,
    const int* frozen_indices, int N_frozen, int current_pos,
    int window_size, cudaStream_t stream);

static cudaStream_t get_cuda_stream() {
    return c10::cuda::getCurrentCUDAStream().stream();
}

class ASRKFCacheEngine {
public:
    int max_seq_len_;
    int n_layers_;
    int n_heads_;
    int d_k_;
    int d_v_;
    float tau_;
    float k_softness_;
    int sliding_window_;
    float sr_threshold_;
    float wr_threshold_;
    float fr_threshold_;
    float rr_threshold_;
    int entropy_window_;
    int max_frozen_tokens_;

    torch::Tensor freeze_counter_;
    torch::Tensor freeze_timer_;
    torch::Tensor is_frozen_;
    torch::Tensor active_indices_;
    torch::Tensor frozen_indices_;
    torch::Tensor n_active_;
    torch::Tensor n_frozen_;

    torch::Tensor K_cache_;
    torch::Tensor V_cache_;

    torch::Tensor K_cpu_pinned_;
    torch::Tensor V_cpu_pinned_;

    torch::Tensor K_staging_;
    torch::Tensor V_staging_;

    torch::Tensor entropy_history_;
    torch::Tensor running_mean_;
    torch::Tensor recovery_level_;

    torch::Tensor scores_;
    torch::Tensor freeze_mask_;
    torch::Tensor newly_frozen_mask_;
    torch::Tensor unfreeze_mask_;
    torch::Tensor layer_scores_;

    cudaStream_t compute_stream_;
    cudaStream_t freeze_stream_;
    cudaStream_t unfreeze_stream_;
    cudaEvent_t freeze_done_event_;
    cudaEvent_t unfreeze_done_event_;

    int current_seq_len_;
    int current_step_;

    ASRKFCacheEngine(
        int max_seq_len, int n_layers, int n_heads, int d_k,
        float tau, float k_softness, int sliding_window,
        float sr_threshold, float wr_threshold,
        float fr_threshold, float rr_threshold,
        int entropy_window, int max_frozen_tokens, int d_v = -1
    ) : max_seq_len_(max_seq_len), n_layers_(n_layers), n_heads_(n_heads),
        d_k_(d_k), d_v_(d_v < 0 ? d_k : d_v), tau_(tau),
        k_softness_(k_softness), sliding_window_(sliding_window),
        sr_threshold_(sr_threshold), wr_threshold_(wr_threshold),
        fr_threshold_(fr_threshold), rr_threshold_(rr_threshold),
        entropy_window_(entropy_window), max_frozen_tokens_(max_frozen_tokens),
        current_seq_len_(0), current_step_(0)
    {
        auto opts_int = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        auto opts_bool = torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA);
        auto opts_fp16 = torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA);
        auto opts_fp32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        auto opts_cpu_fp16 = torch::TensorOptions().dtype(torch::kFloat16).pinned_memory(true);

        freeze_counter_ = torch::zeros({max_seq_len}, opts_int);
        freeze_timer_ = torch::zeros({max_seq_len}, opts_int);
        is_frozen_ = torch::zeros({max_seq_len}, opts_bool);
        active_indices_ = torch::zeros({max_seq_len}, opts_int);
        frozen_indices_ = torch::zeros({max_seq_len}, opts_int);
        n_active_ = torch::zeros({1}, opts_int);
        n_frozen_ = torch::zeros({1}, opts_int);

        K_cache_ = torch::zeros({max_seq_len, n_layers, n_heads, d_k_}, opts_fp16);
        V_cache_ = torch::zeros({max_seq_len, n_layers, n_heads, d_v_}, opts_fp16);

        K_cpu_pinned_ = torch::zeros({max_frozen_tokens, n_layers, n_heads, d_k_}, opts_cpu_fp16);
        V_cpu_pinned_ = torch::zeros({max_frozen_tokens, n_layers, n_heads, d_v_}, opts_cpu_fp16);

        int staging_size = std::min(max_frozen_tokens, 1024);
        K_staging_ = torch::zeros({staging_size, n_layers, n_heads, d_k_}, opts_fp16);
        V_staging_ = torch::zeros({staging_size, n_layers, n_heads, d_v_}, opts_fp16);

        entropy_history_ = torch::zeros({entropy_window}, opts_fp32);
        running_mean_ = torch::zeros({1}, opts_fp32);
        recovery_level_ = torch::zeros({1}, opts_int);

        scores_ = torch::zeros({max_seq_len}, opts_fp32);
        freeze_mask_ = torch::zeros({max_seq_len}, opts_bool);
        newly_frozen_mask_ = torch::zeros({max_seq_len}, opts_bool);
        unfreeze_mask_ = torch::zeros({max_seq_len}, opts_bool);
        layer_scores_ = torch::zeros({max_seq_len, n_layers}, opts_fp32);

        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&freeze_stream_, cudaStreamNonBlocking));
        ASRKF_CHECK_CUDA(cudaStreamCreateWithFlags(&unfreeze_stream_, cudaStreamNonBlocking));
        ASRKF_CHECK_CUDA(cudaEventCreateWithFlags(&freeze_done_event_, cudaEventDisableTiming));
        ASRKF_CHECK_CUDA(cudaEventCreateWithFlags(&unfreeze_done_event_, cudaEventDisableTiming));
    }

    ~ASRKFCacheEngine() {
        cudaStreamDestroy(compute_stream_);
        cudaStreamDestroy(freeze_stream_);
        cudaStreamDestroy(unfreeze_stream_);
        cudaEventDestroy(freeze_done_event_);
        cudaEventDestroy(unfreeze_done_event_);
    }

    py::dict step(
        torch::Tensor Q_i,
        torch::Tensor new_K,
        torch::Tensor new_V,
        torch::optional<torch::Tensor> logits = torch::nullopt
    ) {
        int pos = current_seq_len_;

        K_cache_.index_put_({pos}, new_K);
        V_cache_.index_put_({pos}, new_V);
        current_seq_len_ = pos + 1;

        freeze_counter_.index_put_({pos}, 0);
        freeze_timer_.index_put_({pos}, 0);
        is_frozen_.index_put_({pos}, false);

        launch_build_index_lists(
            (const bool*)is_frozen_.data_ptr(),
            (int*)active_indices_.data_ptr(),
            (int*)frozen_indices_.data_ptr(),
            (int*)n_active_.data_ptr(),
            (int*)n_frozen_.data_ptr(),
            current_seq_len_,
            compute_stream_
        );

        int h_n_active = n_active_.cpu().item<int>();
        int h_n_frozen = n_frozen_.cpu().item<int>();

        if (h_n_active > 1) {
            launch_relevance_score(
                (const half*)Q_i.data_ptr(),
                (const half*)K_cache_.data_ptr(),
                (const int*)active_indices_.data_ptr(),
                (float*)scores_.data_ptr(),
                (bool*)freeze_mask_.data_ptr(),
                h_n_active,
                n_heads_,
                d_k_,
                tau_,
                sliding_window_,
                pos,
                compute_stream_
            );

            launch_freeze_decision(
                (const bool*)freeze_mask_.data_ptr(),
                (int*)freeze_counter_.data_ptr(),
                (int*)freeze_timer_.data_ptr(),
                (bool*)is_frozen_.data_ptr(),
                (bool*)newly_frozen_mask_.data_ptr(),
                (const int*)active_indices_.data_ptr(),
                h_n_active,
                k_softness_,
                compute_stream_
            );
        }

        if (h_n_frozen > 0) {
            launch_timer_tick(
                (int*)freeze_timer_.data_ptr(),
                (bool*)is_frozen_.data_ptr(),
                (bool*)unfreeze_mask_.data_ptr(),
                (const int*)frozen_indices_.data_ptr(),
                h_n_frozen,
                compute_stream_
            );
        }

        int recovery = RECOVERY_NONE;
        if (logits.has_value()) {
            auto logits_t = logits.value();
            int vocab_size = logits_t.size(0);

            torch::Tensor entropy_val = torch::zeros({1}, torch::TensorOptions()
                .dtype(torch::kFloat32).device(torch::kCUDA));

            launch_compute_entropy(
                (const float*)logits_t.data_ptr(),
                (float*)entropy_val.data_ptr(),
                vocab_size,
                compute_stream_
            );

            float h_entropy = entropy_val.cpu().item<float>();

            launch_entropy_spike_detection(
                h_entropy,
                (float*)entropy_history_.data_ptr(),
                (float*)running_mean_.data_ptr(),
                (int*)recovery_level_.data_ptr(),
                current_step_,
                entropy_window_,
                sr_threshold_, wr_threshold_, fr_threshold_, rr_threshold_,
                compute_stream_
            );

            recovery = recovery_level_.cpu().item<int>();

            if (recovery == RECOVERY_SELECTIVE) {
                launch_selective_recovery(
                    (int*)freeze_timer_.data_ptr(),
                    (bool*)is_frozen_.data_ptr(),
                    (const int*)frozen_indices_.data_ptr(),
                    h_n_frozen,
                    compute_stream_
                );
            } else if (recovery == RECOVERY_WINDOW) {
                launch_window_recovery(
                    (int*)freeze_timer_.data_ptr(),
                    (bool*)is_frozen_.data_ptr(),
                    (int*)freeze_counter_.data_ptr(),
                    (const int*)frozen_indices_.data_ptr(),
                    h_n_frozen, pos, sliding_window_ * 4,
                    compute_stream_
                );
            } else if (recovery == RECOVERY_FULL) {
                launch_full_reset(
                    (int*)freeze_counter_.data_ptr(),
                    (int*)freeze_timer_.data_ptr(),
                    (bool*)is_frozen_.data_ptr(),
                    max_seq_len_,
                    compute_stream_
                );
            }
        }

        current_step_++;

        launch_build_index_lists(
            (const bool*)is_frozen_.data_ptr(),
            (int*)active_indices_.data_ptr(),
            (int*)frozen_indices_.data_ptr(),
            (int*)n_active_.data_ptr(),
            (int*)n_frozen_.data_ptr(),
            current_seq_len_,
            compute_stream_
        );

        h_n_active = n_active_.cpu().item<int>();
        h_n_frozen = n_frozen_.cpu().item<int>();

        py::dict stats;
        stats["n_active"] = h_n_active;
        stats["n_frozen"] = h_n_frozen;
        stats["seq_len"] = current_seq_len_;
        stats["compression"] = (current_seq_len_ > 0)
            ? 1.0f - (float)h_n_active / (float)current_seq_len_
            : 0.0f;
        stats["recovery_level"] = recovery;
        return stats;
    }

    std::tuple<torch::Tensor, torch::Tensor> get_active_kv() {
        int h_n_active = n_active_.cpu().item<int>();
        if (h_n_active == 0) {
            auto opts = torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCUDA);
            return {torch::zeros({0, n_layers_, n_heads_, d_k_}, opts),
                    torch::zeros({0, n_layers_, n_heads_, d_v_}, opts)};
        }

        auto indices = active_indices_.slice(0, 0, h_n_active).to(torch::kLong);
        auto K_active = K_cache_.index_select(0, indices);
        auto V_active = V_cache_.index_select(0, indices);
        return {K_active, V_active};
    }

    void update_kv(int pos, torch::Tensor K, torch::Tensor V) {
        K_cache_.index_put_({pos}, K);
        V_cache_.index_put_({pos}, V);
    }

    void reset() {
        current_seq_len_ = 0;
        current_step_ = 0;
        freeze_counter_.zero_();
        freeze_timer_.zero_();
        is_frozen_.zero_();
        n_active_.zero_();
        n_frozen_.zero_();
        entropy_history_.zero_();
        running_mean_.zero_();
        recovery_level_.zero_();
    }

    int get_seq_len() const { return current_seq_len_; }
    int get_active_count() { return n_active_.cpu().item<int>(); }
    int get_frozen_count() { return n_frozen_.cpu().item<int>(); }

    float get_compression_ratio() {
        if (current_seq_len_ == 0) return 0.0f;
        int n_active = n_active_.cpu().item<int>();
        return 1.0f - (float)n_active / (float)current_seq_len_;
    }

    torch::Tensor get_scores() { return scores_; }
    torch::Tensor get_freeze_mask() { return freeze_mask_; }
    torch::Tensor get_entropy_history() { return entropy_history_; }
    torch::Tensor get_K_cache() { return K_cache_; }
    torch::Tensor get_V_cache() { return V_cache_; }

    torch::Tensor get_is_frozen_mask() {
        return is_frozen_.slice(0, 0, current_seq_len_);
    }

    torch::Tensor get_active_indices() {
        int h_n_active = n_active_.cpu().item<int>();
        return active_indices_.slice(0, 0, h_n_active);
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "ASR-KF-EGR CUDA: Adaptive Soft Rolling KV Freeze with Entropy-Guided Recovery";

    py::class_<ASRKFCacheEngine>(m, "ASRKFCacheEngine")
        .def(py::init<int, int, int, int, float, float, int, float, float, float, float, int, int, int>(),
             py::arg("max_seq_len") = 8192,
             py::arg("n_layers") = 32,
             py::arg("n_heads") = 8,
             py::arg("d_k") = 128,
             py::arg("tau") = 0.50f,
             py::arg("k_softness") = 2.0f,
             py::arg("sliding_window") = 32,
             py::arg("sr_threshold") = 1.5f,
             py::arg("wr_threshold") = 2.0f,
             py::arg("fr_threshold") = 3.0f,
             py::arg("rr_threshold") = 4.0f,
             py::arg("entropy_window") = 64,
             py::arg("max_frozen_tokens") = 4096,
             py::arg("d_v") = -1)
        .def("step", &ASRKFCacheEngine::step,
             py::arg("Q_i"), py::arg("new_K"), py::arg("new_V"),
             py::arg("logits") = py::none())
        .def("get_active_kv", &ASRKFCacheEngine::get_active_kv)
        .def("update_kv", &ASRKFCacheEngine::update_kv)
        .def("reset", &ASRKFCacheEngine::reset)
        .def_property_readonly("seq_len", &ASRKFCacheEngine::get_seq_len)
        .def_property_readonly("n_active", &ASRKFCacheEngine::get_active_count)
        .def_property_readonly("n_frozen", &ASRKFCacheEngine::get_frozen_count)
        .def_property_readonly("compression_ratio", &ASRKFCacheEngine::get_compression_ratio)
        .def_property_readonly("scores", &ASRKFCacheEngine::get_scores)
        .def_property_readonly("freeze_mask", &ASRKFCacheEngine::get_freeze_mask)
        .def_property_readonly("entropy_history", &ASRKFCacheEngine::get_entropy_history)
        .def_property_readonly("K_cache", &ASRKFCacheEngine::get_K_cache)
        .def_property_readonly("V_cache", &ASRKFCacheEngine::get_V_cache)
        .def_property_readonly("is_frozen_mask", &ASRKFCacheEngine::get_is_frozen_mask)
        .def("get_active_indices", &ASRKFCacheEngine::get_active_indices);

    m.attr("RECOVERY_NONE") = (int)RECOVERY_NONE;
    m.attr("RECOVERY_SELECTIVE") = (int)RECOVERY_SELECTIVE;
    m.attr("RECOVERY_WINDOW") = (int)RECOVERY_WINDOW;
    m.attr("RECOVERY_FULL") = (int)RECOVERY_FULL;
    m.attr("RECOVERY_REGENERATION") = (int)RECOVERY_REGENERATION;
}
