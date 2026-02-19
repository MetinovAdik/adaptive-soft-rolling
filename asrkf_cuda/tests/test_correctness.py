import pytest
import torch
import math


@pytest.fixture
def default_config():
    from asrkf_cuda.python.asrkf_cache import ASRKFConfig
    return ASRKFConfig(
        max_seq_len=512,
        n_layers=4,
        n_heads=4,
        d_k=64,
        d_v=64,
        tau=0.50,
        k_softness=2.0,
        sliding_window=8,
        entropy_window=16,
        max_frozen_tokens=256,
        device="cuda",
    )


@pytest.fixture
def large_config():
    from asrkf_cuda.python.asrkf_cache import ASRKFConfig
    return ASRKFConfig(
        max_seq_len=2048,
        n_layers=8,
        n_heads=8,
        d_k=128,
        d_v=128,
        tau=0.50,
        k_softness=2.0,
        sliding_window=16,
        entropy_window=32,
        max_frozen_tokens=1024,
        device="cuda",
    )


def make_random_kv(config, device="cuda"):
    K = torch.randn(config.n_layers, config.n_heads, config.d_k,
                     dtype=torch.float16, device=device)
    V = torch.randn(config.n_layers, config.n_heads, config.d_v,
                     dtype=torch.float16, device=device)
    return K, V


def make_random_query(config, device="cuda"):
    return torch.randn(config.n_heads, config.d_k,
                       dtype=torch.float16, device=device)


class TestPureReference:

    def test_basic_insertion(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        assert cache.seq_len == 0

        Q = make_random_query(default_config)
        K, V = make_random_kv(default_config)
        stats = cache.update(Q, K, V)

        assert stats["seq_len"] == 1
        assert stats["n_active"] >= 1
        assert cache.seq_len == 1

    def test_multiple_insertions(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        n_tokens = 50

        for i in range(n_tokens):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            stats = cache.update(Q, K, V)

        assert cache.seq_len == n_tokens
        assert stats["n_active"] + stats["n_frozen"] == n_tokens

    def test_compression_occurs(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        default_config.tau = 5.0
        cache = ASRKFCachePure(default_config)

        for i in range(100):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        assert cache.n_frozen > 0, "Expected some tokens to be frozen"

    def test_sliding_window_protection(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        default_config.tau = 100.0
        default_config.sliding_window = 8
        cache = ASRKFCachePure(default_config)

        for i in range(50):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        assert cache.n_active >= default_config.sliding_window

    def test_reset(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        for i in range(20):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        cache.reset()
        assert cache.seq_len == 0
        assert cache.n_active == 0
        assert cache.n_frozen == 0

    def test_get_active_kv_shape(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        for i in range(20):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        K_active, V_active = cache.get_active_kv()
        assert K_active.shape[0] == cache.n_active
        assert K_active.shape[1] == default_config.n_layers
        assert K_active.shape[2] == default_config.n_heads
        assert K_active.shape[3] == default_config.d_k

    def test_soft_freeze_timer(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        config = default_config
        config.k_softness = 2.0

        test_cases = [
            (1, 0), (2, 0), (3, 0), (4, 1), (8, 1), (9, 1), (16, 2), (25, 2), (36, 3)
        ]
        for c, expected_d in test_cases:
            d = int(math.sqrt(c) / config.k_softness)
            assert d == expected_d, f"c={c}: expected d={expected_d}, got d={d}"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)
class TestCUDAEngine:

    def _try_import(self):
        try:
            from asrkf_cuda._C import ASRKFCacheEngine
            return ASRKFCacheEngine
        except ImportError:
            pytest.skip("CUDA extension not built")

    def test_engine_creation(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )
        assert engine.seq_len == 0

    def test_engine_step(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )

        Q = make_random_query(default_config)
        K, V = make_random_kv(default_config)
        stats = engine.step(Q, K, V)

        assert stats["seq_len"] == 1
        assert stats["n_active"] >= 1

    def test_engine_multiple_steps(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )

        for i in range(100):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            stats = engine.step(Q, K, V)

        assert stats["seq_len"] == 100
        assert stats["n_active"] + stats["n_frozen"] == 100

    def test_engine_compression(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
            tau=5.0,
        )

        for i in range(200):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            stats = engine.step(Q, K, V)

        assert stats["n_frozen"] > 0
        assert engine.compression_ratio > 0

    def test_engine_get_active_kv(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )

        for i in range(50):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            engine.step(Q, K, V)

        K_active, V_active = engine.get_active_kv()
        assert K_active.shape[0] == engine.n_active
        assert V_active.shape[0] == engine.n_active

    def test_engine_reset(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )

        for i in range(50):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            engine.step(Q, K, V)

        engine.reset()
        assert engine.seq_len == 0

    def test_engine_with_entropy(self, default_config):
        CacheEngine = self._try_import()
        engine = CacheEngine(
            max_seq_len=default_config.max_seq_len,
            n_layers=default_config.n_layers,
            n_heads=default_config.n_heads,
            d_k=default_config.d_k,
        )

        vocab_size = 1000
        for i in range(50):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            logits = torch.randn(vocab_size, dtype=torch.float32, device="cuda")
            stats = engine.step(Q, K, V, logits)

        assert "recovery_level" in stats


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)
class TestCrossValidation:

    def _try_import_cache(self):
        try:
            from asrkf_cuda.python.asrkf_cache import ASRKFCache
            return ASRKFCache
        except ImportError:
            pytest.skip("CUDA extension not built")

    def test_active_count_agreement(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        CUDACache = self._try_import_cache()

        cuda_cache = CUDACache(default_config)
        pure_cache = ASRKFCachePure(default_config)

        torch.manual_seed(42)
        n_tokens = 50

        for i in range(n_tokens):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)

            cuda_stats = cuda_cache.update(Q.clone(), K.clone(), V.clone())
            pure_stats = pure_cache.update(Q.clone(), K.clone(), V.clone())

            active_diff = abs(cuda_stats["n_active"] - pure_stats["n_active"])
            assert active_diff <= 5, (
                f"Step {i}: CUDA active={cuda_stats['n_active']}, "
                f"Pure active={pure_stats['n_active']}, diff={active_diff}"
            )

    def test_seq_len_agreement(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        CUDACache = self._try_import_cache()

        cuda_cache = CUDACache(default_config)
        pure_cache = ASRKFCachePure(default_config)

        for i in range(30):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cuda_cache.update(Q.clone(), K.clone(), V.clone())
            pure_cache.update(Q.clone(), K.clone(), V.clone())

        assert cuda_cache.seq_len == pure_cache.seq_len


class TestEdgeCases:

    def test_single_token(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        Q = make_random_query(default_config)
        K, V = make_random_kv(default_config)
        stats = cache.update(Q, K, V)

        assert stats["n_active"] == 1
        assert stats["n_frozen"] == 0

    def test_all_zeros(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        cache = ASRKFCachePure(default_config)
        Q = torch.zeros(default_config.n_heads, default_config.d_k,
                        dtype=torch.float16, device="cuda")
        K = torch.zeros(default_config.n_layers, default_config.n_heads,
                        default_config.d_k, dtype=torch.float16, device="cuda")
        V = torch.zeros(default_config.n_layers, default_config.n_heads,
                        default_config.d_v, dtype=torch.float16, device="cuda")

        for i in range(10):
            stats = cache.update(Q, K, V)

        assert stats["seq_len"] == 10

    def test_tau_zero(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        default_config.tau = 0.0
        cache = ASRKFCachePure(default_config)

        for i in range(50):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        assert cache.n_frozen == 0

    def test_tau_very_high(self, default_config):
        from asrkf_cuda.python.asrkf_cache import ASRKFCachePure

        default_config.tau = 1000.0
        default_config.k_softness = 1.0
        cache = ASRKFCachePure(default_config)

        for i in range(100):
            Q = make_random_query(default_config)
            K, V = make_random_kv(default_config)
            cache.update(Q, K, V)

        max_cycling = int((100 - default_config.sliding_window) * 0.35)
        assert cache.n_active <= default_config.sliding_window + max_cycling


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
