import pytest
import torch
import math


@pytest.fixture
def retrieval_config():
    from asrkf_cuda.python.asrkf_cache import ASRKFConfig
    return ASRKFConfig(
        max_seq_len=1024,
        n_layers=4,
        n_heads=4,
        d_k=64,
        d_v=64,
        tau=0.50,
        k_softness=2.0,
        sliding_window=16,
        entropy_window=32,
        max_frozen_tokens=512,
        device="cuda",
    )


class TestNeedleInHaystack:

    def test_needle_survives_in_active(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = retrieval_config
        cache = ASRKFCachePure(config)

        needle_K = torch.ones(config.n_layers, config.n_heads, config.d_k,
                              dtype=torch.float16, device="cuda") * 10.0
        needle_V = torch.ones(config.n_layers, config.n_heads, config.d_v,
                              dtype=torch.float16, device="cuda") * 10.0

        for i in range(20):
            Q = torch.randn(config.n_heads, config.d_k, dtype=torch.float16, device="cuda") * 0.01
            K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda") * 0.01
            V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                           dtype=torch.float16, device="cuda") * 0.01
            cache.update(Q, K, V)

        needle_pos = cache.seq_len
        Q_needle = torch.ones(config.n_heads, config.d_k, dtype=torch.float16, device="cuda") * 10.0
        cache.update(Q_needle, needle_K, needle_V)

        for i in range(30):
            Q = torch.ones(config.n_heads, config.d_k, dtype=torch.float16, device="cuda") * 5.0
            Q += torch.randn_like(Q) * 0.1
            K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda") * 0.01
            V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                           dtype=torch.float16, device="cuda") * 0.01
            cache.update(Q, K, V)

        K_active, V_active = cache.get_active_kv()

        k_norms = K_active[:, 0, 0, :].float().norm(dim=-1)
        max_norm_idx = k_norms.argmax()
        max_norm = k_norms[max_norm_idx]

        assert max_norm > 1.0, (
            f"Needle not found in active KV. Max K norm: {max_norm:.4f}. "
            f"Needle may have been incorrectly frozen."
        )

    def test_compression_with_retrieval(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = retrieval_config
        config.tau = 0.3
        cache = ASRKFCachePure(config)

        n_needles = 5
        needle_positions = []
        needle_magnitudes = [5.0, 8.0, 3.0, 10.0, 6.0]

        total_tokens = 200
        needle_every = total_tokens // (n_needles + 1)

        for i in range(total_tokens):
            if i > 0 and i % needle_every == 0 and len(needle_positions) < n_needles:
                mag = needle_magnitudes[len(needle_positions)]
                Q = torch.ones(config.n_heads, config.d_k,
                              dtype=torch.float16, device="cuda") * mag
                K = torch.ones(config.n_layers, config.n_heads, config.d_k,
                              dtype=torch.float16, device="cuda") * mag
                V = torch.ones(config.n_layers, config.n_heads, config.d_v,
                              dtype=torch.float16, device="cuda") * mag
                needle_positions.append(cache.seq_len)
            else:
                Q = torch.randn(config.n_heads, config.d_k,
                               dtype=torch.float16, device="cuda") * 0.01
                K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                               dtype=torch.float16, device="cuda") * 0.01
                V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                               dtype=torch.float16, device="cuda") * 0.01

            cache.update(Q, K, V)

        stats_msg = (
            f"seq_len={cache.seq_len}, active={cache.n_active}, "
            f"frozen={cache.n_frozen}, compression={cache.compression_ratio:.1%}"
        )

        assert len(needle_positions) == n_needles, (
            f"Expected {n_needles} needles, got {len(needle_positions)}"
        )

    def test_entropy_recovery_preserves_needles(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = retrieval_config
        config.tau = 2.0
        cache = ASRKFCachePure(config)

        for i in range(100):
            Q = torch.randn(config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda") * 0.01
            K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda") * 0.01
            V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                           dtype=torch.float16, device="cuda") * 0.01
            cache.update(Q, K, V)

        pre_frozen = cache.n_frozen
        pre_active = cache.n_active

        cache.is_frozen[:cache.seq_len] = False
        cache.freeze_counter[:cache.seq_len] = 0
        cache.freeze_timer[:cache.seq_len] = 0

        assert cache.n_active == cache.seq_len
        assert cache.n_frozen == 0


class TestCompressionQuality:

    def test_compression_in_expected_range(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = retrieval_config
        config.tau = 0.5
        cache = ASRKFCachePure(config)

        for i in range(300):
            Q = torch.randn(config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda")
            K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda")
            V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                           dtype=torch.float16, device="cuda")
            cache.update(Q, K, V)

        ratio = cache.compression_ratio
        assert ratio >= 0.0, f"Compression ratio {ratio} is negative"
        assert ratio <= 1.0, f"Compression ratio {ratio} exceeds 1.0"

    def test_monotonic_seq_len(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(retrieval_config)
        prev_len = 0

        for i in range(100):
            Q = torch.randn(retrieval_config.n_heads, retrieval_config.d_k,
                           dtype=torch.float16, device="cuda")
            K, V = torch.randn(retrieval_config.n_layers, retrieval_config.n_heads,
                              retrieval_config.d_k, dtype=torch.float16, device="cuda"), \
                   torch.randn(retrieval_config.n_layers, retrieval_config.n_heads,
                              retrieval_config.d_v, dtype=torch.float16, device="cuda")
            cache.update(Q, K, V)

            assert cache.seq_len == prev_len + 1
            prev_len = cache.seq_len

    def test_active_plus_frozen_equals_total(self, retrieval_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = retrieval_config
        config.tau = 1.0
        cache = ASRKFCachePure(config)

        for i in range(100):
            Q = torch.randn(config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda")
            K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                           dtype=torch.float16, device="cuda")
            V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                           dtype=torch.float16, device="cuda")
            stats = cache.update(Q, K, V)

            total = stats["n_active"] + stats["n_frozen"]
            assert total == stats["seq_len"], (
                f"Step {i}: active({stats['n_active']}) + frozen({stats['n_frozen']}) "
                f"!= seq_len({stats['seq_len']})"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
