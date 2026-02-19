#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$PROJECT_DIR/benchmark_results/$TIMESTAMP"

PROFILE_MODE=""
CONFIGS="tiny"
STEPS=200
WARMUP=20
RUN_MEMORY=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE_MODE="$2"
            shift 2
            ;;
        --all)
            CONFIGS="all"
            shift
            ;;
        --config)
            CONFIGS="$2"
            shift 2
            ;;
        --steps)
            STEPS="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        --memory)
            RUN_MEMORY=true
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --profile nsys|ncu   Run with NVIDIA profiler"
            echo "  --all                Run all benchmark configurations"
            echo "  --config NAME        Run specific config (tiny, small, medium, llama3_8b)"
            echo "  --steps N            Number of benchmark steps (default: 200)"
            echo "  --warmup N           Number of warmup steps (default: 20)"
            echo "  --memory             Include memory benchmarks"
            echo "  --help               Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

mkdir -p "$RESULTS_DIR"

echo "============================================="
echo "ASR-KF-EGR CUDA Benchmark Runner"
echo "============================================="
echo "Timestamp:    $TIMESTAMP"
echo "Results dir:  $RESULTS_DIR"
echo "Config:       $CONFIGS"
echo "Steps:        $STEPS"
echo "Warmup:       $WARMUP"
echo "Profile mode: ${PROFILE_MODE:-none}"
echo "============================================="

BENCH_CMD="python -m asrkf_cuda.benchmarks.profile_runner"
BENCH_ARGS="--steps $STEPS --warmup $WARMUP --output $RESULTS_DIR/results.json"

if [ "$CONFIGS" = "all" ]; then
    BENCH_ARGS="$BENCH_ARGS --all-configs"
else
    BENCH_ARGS="$BENCH_ARGS --config $CONFIGS"
fi

if [ "$RUN_MEMORY" = true ]; then
    BENCH_ARGS="$BENCH_ARGS --memory"
fi

echo "Recording system info..."
{
    echo "Date: $(date)"
    echo "Hostname: $(hostname)"
    nvidia-smi 2>/dev/null || echo "nvidia-smi not available"
    echo ""
    python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0)}')" 2>/dev/null || echo "PyTorch not available"
} > "$RESULTS_DIR/system_info.txt" 2>&1

case "$PROFILE_MODE" in
    nsys)
        echo "Running with Nsight Systems profiler..."
        nsys profile \
            --output "$RESULTS_DIR/nsys_profile" \
            --trace cuda,nvtx \
            --force-overwrite true \
            $BENCH_CMD $BENCH_ARGS 2>&1 | tee "$RESULTS_DIR/benchmark_output.txt"
        echo ""
        echo "Nsight Systems profile saved to: $RESULTS_DIR/nsys_profile.nsys-rep"
        echo "Open with: nsys-ui $RESULTS_DIR/nsys_profile.nsys-rep"
        ;;
    ncu)
        echo "Running with NVIDIA Compute Profiler..."
        NCU_STEPS=$((STEPS / 10))
        if [ $NCU_STEPS -lt 10 ]; then NCU_STEPS=10; fi

        ncu --set full \
            --output "$RESULTS_DIR/ncu_profile" \
            --force-overwrite \
            $BENCH_CMD --steps $NCU_STEPS --warmup 5 --output "$RESULTS_DIR/results.json" 2>&1 | tee "$RESULTS_DIR/benchmark_output.txt"
        echo ""
        echo "Compute profile saved to: $RESULTS_DIR/ncu_profile.ncu-rep"
        echo "Open with: ncu-ui $RESULTS_DIR/ncu_profile.ncu-rep"
        ;;
    "")
        echo "Running benchmark (no profiling)..."
        cd "$PROJECT_DIR" && $BENCH_CMD $BENCH_ARGS 2>&1 | tee "$RESULTS_DIR/benchmark_output.txt"
        ;;
    *)
        echo "Unknown profile mode: $PROFILE_MODE"
        exit 1
        ;;
esac

echo ""
echo "============================================="
echo "Benchmark complete!"
echo "Results saved to: $RESULTS_DIR/"
echo "============================================="
