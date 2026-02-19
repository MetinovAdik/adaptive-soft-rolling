import os
import sys
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0 8.6")

cuda_sources = [
    "asrkf_cuda/csrc/relevance_kernel.cu",
    "asrkf_cuda/csrc/freeze_decision.cu",
    "asrkf_cuda/csrc/state_manager.cu",
    "asrkf_cuda/csrc/index_compaction.cu",
    "asrkf_cuda/csrc/transfer_manager.cu",
    "asrkf_cuda/csrc/entropy_monitor.cu",
    "asrkf_cuda/csrc/bindings.cpp",
]

extra_cuda_flags = [
    "-O3",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_86,code=sm_86",
]

extra_cxx_flags = [
    "-O3",
    "-std=c++17",
]

setup(
    name="asrkf-cuda",
    version="0.1.0",
    description="ASR-KF-EGR: Adaptive Soft Rolling KV Freeze with Entropy-Guided Recovery - CUDA Implementation",
    author="Adilet Metinov et al.",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="asrkf_cuda._C",
            sources=cuda_sources,
            extra_compile_args={
                "cxx": extra_cxx_flags,
                "nvcc": extra_cuda_flags,
            },
            include_dirs=[
                os.path.join(os.path.dirname(__file__), "asrkf_cuda", "csrc"),
            ],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy",
    ],
    extras_require={
        "dev": [
            "pytest",
            "pytest-benchmark",
        ],
        "profile": [
            "nvtx",
        ],
    },
)
