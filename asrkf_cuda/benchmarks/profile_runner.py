import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

import torch

try:
    import nvtx
    HAS_NVTX = True
except ImportError:
    HAS_NVTX = False


def nvtx_range(name):
    if HAS_NVTX:
        return nvtx.annotate(name)
    from contextlib import nullcontext
    return nullcontext()


CONFIGS = {
    "tiny": {
        "max_seq_len": 512,
        "n_layers": 4,
        "n_heads": 4,
        "d_k": 64,
        "desc": "Tiny (4L/4H/64d) - fast iteration",
    },
    "small": {
        "max_seq_len": 2048,
        "n_layers": 12,
        "n_heads": 12,
        "d_k": 64,
        "desc": "Small (12L/12H/64d) - ~125M params equiv",
    },
    "medium": {
        "max_seq_len": 4096,
        "n_layers": 24,
        "n_heads": 16,
        "d_k": 64,
        "desc": "Medium (24L/16H/64d) - ~350M params equiv",
    },
    "llama3_8b": {
        "max_seq_len": 8192,
        "n_layers": 32,
        "n_heads": 8,
        "d_k": 128,
        "desc": "LLaMA-3 8B (32L/8KVH/128d)",
    },
    "llama3_8b_32k": {
        "max_seq_len": 32768,
        "n_layers": 32,
        "n_heads": 8,
        "d_k": 128,
        "desc": "LLaMA-3 8B with 32K context",
    },
}


def benchmark_pure_python(config_name: str, n_steps: int, warmup: int = 10) -> Dict[str, Any]:
    from asrkf_cuda.python.asrkf_cache import ASRKFCachePure, ASRKFConfig

    cfg = CONFIGS[config_name]
    asrkf_config = ASRKFConfig(
        max_seq_len=cfg["max_seq_len"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_k=cfg["d_k"],
        d_v=cfg["d_k"],
    )

    cache = ASRKFCachePure(asrkf_config)
    device = "cuda"

    for i in range(warmup):
        Q = torch.randn(asrkf_config.n_heads, asrkf_config.d_k,
                        dtype=torch.float16, device=device)
        K = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads, asrkf_config.d_k,
                        dtype=torch.float16, device=device)
        V = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads, asrkf_config.d_v,
                        dtype=torch.float16, device=device)
        cache.update(Q, K, V)

    cache.reset()

    step_times = []
    compression_history = []

    torch.cuda.synchronize()
    total_start = time.perf_counter()

    for i in range(n_steps):
        Q = torch.randn(asrkf_config.n_heads, asrkf_config.d_k,
                        dtype=torch.float16, device=device)
        K = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads, asrkf_config.d_k,
                        dtype=torch.float16, device=device)
        V = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads, asrkf_config.d_v,
                        dtype=torch.float16, device=device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with nvtx_range(f"pure_step_{i}"):
            stats = cache.update(Q, K, V)

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        step_times.append((t1 - t0) * 1000)
        compression_history.append(stats["compression"])

    total_end = time.perf_counter()

    return {
        "implementation": "pure_python",
        "config": config_name,
        "n_steps": n_steps,
        "total_time_ms": (total_end - total_start) * 1000,
        "mean_step_ms": sum(step_times) / len(step_times),
        "median_step_ms": sorted(step_times)[len(step_times) // 2],
        "p95_step_ms": sorted(step_times)[int(len(step_times) * 0.95)],
        "p99_step_ms": sorted(step_times)[int(len(step_times) * 0.99)],
        "min_step_ms": min(step_times),
        "max_step_ms": max(step_times),
        "final_compression": compression_history[-1] if compression_history else 0,
        "mean_compression": sum(compression_history) / len(compression_history) if compression_history else 0,
    }


def benchmark_cuda_engine(config_name: str, n_steps: int, warmup: int = 10) -> Dict[str, Any]:
    try:
        from asrkf_cuda._C import ASRKFCacheEngine
    except ImportError:
        return {"error": "CUDA extension not built. Run: pip install -e ."}

    cfg = CONFIGS[config_name]
    engine = ASRKFCacheEngine(
        max_seq_len=cfg["max_seq_len"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_k=cfg["d_k"],
    )

    device = "cuda"
    n_heads = cfg["n_heads"]
    d_k = cfg["d_k"]
    n_layers = cfg["n_layers"]

    for i in range(warmup):
        Q = torch.randn(n_heads, d_k, dtype=torch.float16, device=device)
        K = torch.randn(n_layers, n_heads, d_k, dtype=torch.float16, device=device)
        V = torch.randn(n_layers, n_heads, d_k, dtype=torch.float16, device=device)
        engine.step(Q, K, V)

    engine.reset()

    step_times = []
    compression_history = []

    torch.cuda.synchronize()
    total_start = time.perf_counter()

    for i in range(n_steps):
        Q = torch.randn(n_heads, d_k, dtype=torch.float16, device=device)
        K = torch.randn(n_layers, n_heads, d_k, dtype=torch.float16, device=device)
        V = torch.randn(n_layers, n_heads, d_k, dtype=torch.float16, device=device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with nvtx_range(f"cuda_step_{i}"):
            stats = engine.step(Q, K, V)

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        step_times.append((t1 - t0) * 1000)
        compression_history.append(stats["compression"])

    total_end = time.perf_counter()

    return {
        "implementation": "cuda_engine",
        "config": config_name,
        "n_steps": n_steps,
        "total_time_ms": (total_end - total_start) * 1000,
        "mean_step_ms": sum(step_times) / len(step_times),
        "median_step_ms": sorted(step_times)[len(step_times) // 2],
        "p95_step_ms": sorted(step_times)[int(len(step_times) * 0.95)],
        "p99_step_ms": sorted(step_times)[int(len(step_times) * 0.99)],
        "min_step_ms": min(step_times),
        "max_step_ms": max(step_times),
        "final_compression": compression_history[-1] if compression_history else 0,
        "mean_compression": sum(compression_history) / len(compression_history) if compression_history else 0,
    }


def benchmark_memory(config_name: str, n_steps: int) -> Dict[str, Any]:
    cfg = CONFIGS[config_name]

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    mem_before = torch.cuda.memory_allocated()

    from asrkf_cuda.python.asrkf_cache import ASRKFCachePure, ASRKFConfig
    asrkf_config = ASRKFConfig(
        max_seq_len=cfg["max_seq_len"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        d_k=cfg["d_k"],
        d_v=cfg["d_k"],
    )

    cache = ASRKFCachePure(asrkf_config)

    mem_after_init = torch.cuda.memory_allocated()

    for i in range(n_steps):
        Q = torch.randn(asrkf_config.n_heads, asrkf_config.d_k,
                        dtype=torch.float16, device="cuda")
        K = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads,
                        asrkf_config.d_k, dtype=torch.float16, device="cuda")
        V = torch.randn(asrkf_config.n_layers, asrkf_config.n_heads,
                        asrkf_config.d_v, dtype=torch.float16, device="cuda")
        cache.update(Q, K, V)

    mem_peak = torch.cuda.max_memory_allocated()

    kv_per_token = cfg["n_layers"] * cfg["n_heads"] * cfg["d_k"] * 2
    kv_bytes_per_token = kv_per_token * 2
    baseline_bytes = n_steps * kv_bytes_per_token

    return {
        "config": config_name,
        "n_steps": n_steps,
        "mem_before_mb": mem_before / 1024 / 1024,
        "mem_after_init_mb": mem_after_init / 1024 / 1024,
        "mem_peak_mb": mem_peak / 1024 / 1024,
        "baseline_kv_mb": baseline_bytes / 1024 / 1024,
        "compression_ratio": cache.compression_ratio,
        "n_active": cache.n_active,
        "n_frozen": cache.n_frozen,
    }


def print_report(results: List[Dict[str, Any]]):
    print("\n" + "=" * 80)
    print("ASR-KF-EGR CUDA Benchmark Report")
    print(f"Date: {datetime.now().isoformat()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print("=" * 80)

    for result in results:
        if "error" in result:
            print(f"\n[ERROR] {result.get('implementation', 'unknown')}: {result['error']}")
            continue

        impl = result.get("implementation", "unknown")
        config = result.get("config", "unknown")
        desc = CONFIGS.get(config, {}).get("desc", config)

        print(f"\n--- {impl} | {desc} ---")
        print(f"  Steps: {result['n_steps']}")
        print(f"  Total time: {result['total_time_ms']:.1f} ms")
        print(f"  Mean step:  {result['mean_step_ms']:.3f} ms")
        print(f"  Median:     {result['median_step_ms']:.3f} ms")
        print(f"  P95:        {result['p95_step_ms']:.3f} ms")
        print(f"  P99:        {result['p99_step_ms']:.3f} ms")
        print(f"  Min/Max:    {result['min_step_ms']:.3f} / {result['max_step_ms']:.3f} ms")
        print(f"  Compression: {result['mean_compression']:.1%} avg, {result['final_compression']:.1%} final")

    python_results = [r for r in results if r.get("implementation") == "pure_python"]
    cuda_results = [r for r in results if r.get("implementation") == "cuda_engine"]

    if python_results and cuda_results:
        print("\n--- Speedup (CUDA vs Python) ---")
        for py_r in python_results:
            for cu_r in cuda_results:
                if py_r["config"] == cu_r["config"]:
                    speedup = py_r["mean_step_ms"] / max(cu_r["mean_step_ms"], 0.001)
                    print(f"  {py_r['config']}: {speedup:.1f}x speedup")

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="ASR-KF-EGR CUDA Benchmarks")
    parser.add_argument("--config", default="tiny", choices=list(CONFIGS.keys()),
                       help="Benchmark configuration")
    parser.add_argument("--steps", type=int, default=200,
                       help="Number of decoding steps to benchmark")
    parser.add_argument("--warmup", type=int, default=20,
                       help="Number of warmup steps")
    parser.add_argument("--all-configs", action="store_true",
                       help="Run all configurations")
    parser.add_argument("--cuda-only", action="store_true",
                       help="Only benchmark CUDA engine")
    parser.add_argument("--python-only", action="store_true",
                       help="Only benchmark Python reference")
    parser.add_argument("--memory", action="store_true",
                       help="Run memory benchmarks")
    parser.add_argument("--output", type=str, default=None,
                       help="Save results to JSON file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available")
        sys.exit(1)

    configs_to_run = list(CONFIGS.keys()) if args.all_configs else [args.config]
    results = []

    for config_name in configs_to_run:
        print(f"\nBenchmarking: {CONFIGS[config_name]['desc']}")

        if not args.cuda_only:
            print("  Running pure Python benchmark...")
            r = benchmark_pure_python(config_name, args.steps, args.warmup)
            results.append(r)

        if not args.python_only:
            print("  Running CUDA engine benchmark...")
            r = benchmark_cuda_engine(config_name, args.steps, args.warmup)
            results.append(r)

        if args.memory:
            print("  Running memory benchmark...")
            r = benchmark_memory(config_name, args.steps)
            results.append(r)

    print_report(results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
