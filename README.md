# ASR-KF-EGR CUDA

CUDA implementation of Adaptive Soft Rolling KV Freeze with Entropy-Guided Recovery for sublinear KV cache memory growth in LLM inference.

Freezes low-relevance KV pairs during generation and moves them off-GPU. Restores them when entropy spikes. No eviction, no fine-tuning, no quality loss on factual prompts.

## Results

| Model | Tau | Total | Active | Frozen | Compression | KV Saved | tok/s |
|-------|-----|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-3B-Instruct | P50 | 544 | 212 | 332 | **61.0%** | **11.67 MB** | 32.6 |
| Qwen2.5-3B-Instruct | P75 | 544 | 215 | 329 | 60.5% | 11.57 MB | 30.5 |
| Qwen2.5-3B-Instruct | P90 | 544 | 216 | 328 | 60.3% | 11.53 MB | 31.9 |
| TinyLlama-1.1B | P50 | 70 | 69 | 1 | 1.4% | 0.02 MB | 46.9 |

Baseline: Qwen2.5-3B = 30.7 tok/s, TinyLlama = 29.2 tok/s. NVIDIA A40 (48GB).

100% exact match on factual prompts (both models). 43% word-overlap F1 on longer generation at 54% compression.

## Installation

Requires CUDA 11.8+ (sm_80/sm_86), PyTorch 2.0+, Transformers 4.30+.

```bash
git clone https://github.com/MetinovAdik/ASR-KV-CUDA.git
cd ASR-KV-CUDA
pip install -e . --no-build-isolation
pytest asrkf_cuda/tests/ -v
```

## Usage

### HuggingFace drop-in

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from asrkf_cuda import ASRKFHFCache

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    dtype=torch.float16, device_map="cuda",
    attn_implementation="eager",
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

cache = ASRKFHFCache.from_model(model, max_seq_len=2048, tau=50.0)

inputs = tokenizer("Hello, world!", return_tensors="pt").to("cuda")
output = model.generate(
    **inputs,
    past_key_values=cache,
    max_new_tokens=500,
    do_sample=False,
    use_cache=True,
)

print(tokenizer.decode(output[0], skip_special_tokens=True))
print(cache.get_stats_summary())
```

### Engine API

```python
from asrkf_cuda._C import ASRKFCacheEngine

engine = ASRKFCacheEngine(
    max_seq_len=2048,
    n_layers=36, n_heads=2, d_k=128,
    tau=50.0, k_softness=2.0, sliding_window=32,
    d_v=128,
)

engine.step(Q, K, V)
print(f"Active: {engine.n_active}, Frozen: {engine.n_frozen}")
print(f"Compression: {engine.compression_ratio:.1%}")

active_K, active_V = engine.get_active_kv()
```

### patch_model

```python
from asrkf_cuda import patch_model

model, cache = patch_model(model, tau=50.0)
output = model.generate(**inputs, past_key_values=cache, max_new_tokens=500)
```

## How it works

Four CUDA kernel layers run per decode step:

- **L0 (Relevance)**: Scores each active token via `|Q·K^T| / √d_k` averaged across heads. Tokens below threshold `tau` outside the sliding window are flagged.
- **L1 (Freeze)**: Flagged tokens accumulate counter `c`. Freeze duration: `d = floor(sqrt(c) / k)`. Counter resets when a token scores above `tau`.
- **L2 (Transfer)**: Triple-stream pipeline — gather frozen KV to staging, async GPU→CPU on freeze stream, async CPU→GPU on unfreeze stream. Event sync before next attention.
- **L3 (Entropy)**: Shannon entropy of output logits tracked over sliding window. Z-score spikes trigger recovery: SR (selective) → WR (window) → FR (full) → RR (regen).

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `tau` | calibrated | Freeze threshold (use percentile-based calibration) |
| `k_softness` | 2.0 | Freeze timer divisor |
| `sliding_window` | 32 | Recent tokens always active |
| `sr_threshold` | 1.5 | Selective recovery z-score |
| `wr_threshold` | 2.0 | Window recovery z-score |
| `fr_threshold` | 3.0 | Full recovery z-score |
| `rr_threshold` | 4.0 | Regeneration z-score |
| `entropy_window` | 64 | Entropy history size |
| `max_seq_len` | 4096 | Max sequence length |

## Running

### Tests

```bash
pytest asrkf_cuda/tests/ -v
```

Runs unit tests (pure-Python reference + CUDA engine), cross-validation between the two implementations, and needle-in-haystack retrieval regression tests. CUDA tests are skipped automatically if no GPU is available.

### Demo (quick)

```bash
python run_demo.py
```

Loads TinyLlama-1.1B, calibrates tau from attention score distribution, runs baseline vs ASR-KF-EGR generation on several prompts. Prints compression stats, KV memory savings, and text quality comparison. Requires ~3 GB VRAM.

### Multi-model benchmark

```bash
python run_demo_v2.py
```

Runs TinyLlama-1.1B and Qwen2.5-3B-Instruct back-to-back on three long-generation prompts (500 tokens each). Compares baseline throughput against ASR-KF-EGR at P75 and P90 tau levels. Prints a summary table with compression ratios, KV memory saved, and tokens/sec.

### Full evaluation

```bash
python run_full_eval.py
```

Comprehensive evaluation on Qwen2.5-7B-Instruct:

1. Percentile-based tau calibration sweep
2. WikiText-2 perplexity at multiple compression levels
3. Compression scaling across sequence lengths (1K–4K)
4. Baseline comparison against H2O and StreamingLLM
5. Factual accuracy and generation quality tests

Results are saved to `eval_results/`. Requires ~16 GB VRAM. Takes 1–2 hours depending on GPU.

### HuggingFace integration test

```bash
python test_hf_integration.py
```

Tests `ASRKFHFCache` as a drop-in `past_key_values` replacement in `model.generate()`. Runs basic generation, long generation (500 tokens), and baseline quality comparison on Qwen2.5-3B-Instruct.

### Generate paper figures

```bash
pip install seaborn
python generate_paper_figures.py
```

Reads `eval_results/` and generates all paper figures (compression timeline, memory savings, active/frozen breakdown, throughput, tau sensitivity, score distribution, quality agreement, combined summary) into `figures/`. Requires matplotlib and seaborn.

### CUDA kernel benchmarks

```bash
pip install -e ".[profile]"
bash asrkf_cuda/benchmarks/run_benchmarks.sh
```

Options:

```
--all                Run all configs (tiny, small, medium, llama3_8b)
--config NAME        Run specific config
--steps N            Benchmark steps (default: 200)
--memory             Include memory benchmarks
--profile nsys       Profile with Nsight Systems
--profile ncu        Profile with NVIDIA Compute Profiler
```

Example with profiling:

```bash
bash asrkf_cuda/benchmarks/run_benchmarks.sh --all --memory --profile nsys
```

Results are saved to `benchmark_results/<timestamp>/`.

## Project structure

```
asrkf_cuda/
  csrc/
    asrkf_common.h          Shared structs, reductions, config
    relevance_kernel.cu      L0: Q·K scoring
    freeze_decision.cu       L1: soft timer, tick, reset
    index_compaction.cu      Prefix-sum index rebuild
    transfer_manager.cu      L2: gather/scatter, async memcpy
    entropy_monitor.cu       L3: entropy, spike detect, recovery
    state_manager.cu         GPU memory lifecycle
    bindings.cpp             PyBind11 → Python
  python/
    asrkf_cache.py           ASRKFConfig, ASRKFCache, pure-Python ref
    hf_integration.py        ASRKFHFCache (HF Cache subclass)
  tests/
    test_correctness.py      Unit + cross-validation tests
    test_needle_haystack.py  Retrieval regression tests
  benchmarks/
    profile_runner.py        NVTX profiling
    run_benchmarks.sh        Benchmark runner
run_demo.py                  Quick demo (TinyLlama)
run_demo_v2.py               Multi-model benchmark
run_full_eval.py             Full evaluation suite
test_hf_integration.py       HF generate() integration test
generate_paper_figures.py    Paper figure generation
eval_results/                Evaluation outputs + figures
figures/                     Paper figures
```

## Citation

```bibtex
@misc{metinov2025asrkfegr,
  title={ASR-KF-EGR: Adaptive Soft Rolling KV Freeze with Entropy-Guided Recovery for Sublinear KV Cache Growth},
  author={Metinov, Adilet and Kudakeeva, Gulida M. and Bolotbek uulu, Nursultan and Kabaeva, Gulnara D.},
  year={2025},
  eprint={2512.11221},
  archivePrefix={arXiv}
}
```

## License

MIT
