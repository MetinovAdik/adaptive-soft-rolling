from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn


@dataclass
class ASRKFConfig:

    max_seq_len: int = 8192
    n_layers: int = 32
    n_heads: int = 8
    d_k: int = 128
    d_v: int = -1

    tau: float = 0.50
    k_softness: float = 2.0
    sliding_window: int = 32

    sr_threshold: float = 1.5
    wr_threshold: float = 2.0
    fr_threshold: float = 3.0
    rr_threshold: float = 4.0
    entropy_window: int = 64

    max_frozen_tokens: int = 4096

    enable_entropy_monitor: bool = True
    device: str = "cuda"

    def __post_init__(self):
        if self.d_v < 0:
            self.d_v = self.d_k

    @classmethod
    def from_model_config(cls, model_config, **overrides):
        n_heads = getattr(model_config, "num_key_value_heads",
                         model_config.num_attention_heads)
        d_model = model_config.hidden_size
        d_k = d_model // model_config.num_attention_heads

        return cls(
            n_layers=model_config.num_hidden_layers,
            n_heads=n_heads,
            d_k=d_k,
            d_v=d_k,
            **overrides,
        )


class ASRKFCache:

    def __init__(self, config: ASRKFConfig):
        self.config = config
        self._engine = None
        self._init_engine()
        self._step_stats: Dict[str, Any] = {}

    def _init_engine(self):
        try:
            from asrkf_cuda._C import ASRKFCacheEngine
            self._engine = ASRKFCacheEngine(
                max_seq_len=self.config.max_seq_len,
                n_layers=self.config.n_layers,
                n_heads=self.config.n_heads,
                d_k=self.config.d_k,
                tau=self.config.tau,
                k_softness=self.config.k_softness,
                sliding_window=self.config.sliding_window,
                sr_threshold=self.config.sr_threshold,
                wr_threshold=self.config.wr_threshold,
                fr_threshold=self.config.fr_threshold,
                rr_threshold=self.config.rr_threshold,
                entropy_window=self.config.entropy_window,
                max_frozen_tokens=self.config.max_frozen_tokens,
                d_v=self.config.d_v,
            )
        except ImportError:
            raise ImportError(
                "CUDA extension not found. Build with: pip install -e . "
                "Make sure you have CUDA toolkit and PyTorch with CUDA support."
            )

    def update(
        self,
        Q: torch.Tensor,
        new_K: torch.Tensor,
        new_V: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        Q = Q.half().contiguous()
        new_K = new_K.half().contiguous()
        new_V = new_V.half().contiguous()

        entropy_logits = None
        if logits is not None and self.config.enable_entropy_monitor:
            entropy_logits = logits.float().contiguous()

        self._step_stats = self._engine.step(Q, new_K, new_V, entropy_logits)
        return self._step_stats

    def get_active_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._engine.get_active_kv()

    def reset(self):
        self._engine.reset()
        self._step_stats = {}

    @property
    def seq_len(self) -> int:
        return self._engine.seq_len

    @property
    def n_active(self) -> int:
        return self._engine.n_active

    @property
    def n_frozen(self) -> int:
        return self._engine.n_frozen

    @property
    def compression_ratio(self) -> float:
        return self._engine.compression_ratio

    @property
    def last_stats(self) -> Dict[str, Any]:
        return self._step_stats

    def get_stats_summary(self) -> str:
        return (
            f"ASR-KF-EGR Cache: seq_len={self.seq_len}, "
            f"active={self.n_active}, frozen={self.n_frozen}, "
            f"compression={self.compression_ratio:.1%}"
        )


class ASRKFCachePure:

    def __init__(self, config: ASRKFConfig):
        self.config = config
        self.K_cache = torch.zeros(
            config.max_seq_len, config.n_layers, config.n_heads, config.d_k,
            dtype=torch.float16, device=config.device)
        self.V_cache = torch.zeros(
            config.max_seq_len, config.n_layers, config.n_heads, config.d_v,
            dtype=torch.float16, device=config.device)

        self.freeze_counter = torch.zeros(config.max_seq_len, dtype=torch.int32, device=config.device)
        self.freeze_timer = torch.zeros(config.max_seq_len, dtype=torch.int32, device=config.device)
        self.is_frozen = torch.zeros(config.max_seq_len, dtype=torch.bool, device=config.device)

        self.current_seq_len = 0
        self.current_step = 0
        self.entropy_history = []

    def update(
        self,
        Q: torch.Tensor,
        new_K: torch.Tensor,
        new_V: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        pos = self.current_seq_len

        self.K_cache[pos] = new_K.half()
        self.V_cache[pos] = new_V.half()
        self.freeze_counter[pos] = 0
        self.freeze_timer[pos] = 0
        self.is_frozen[pos] = False
        self.current_seq_len = pos + 1

        active_mask = ~self.is_frozen[:self.current_seq_len]
        active_indices = torch.where(active_mask)[0]
        frozen_mask = self.is_frozen[:self.current_seq_len]
        frozen_indices = torch.where(frozen_mask)[0]

        n_active = len(active_indices)
        n_frozen = len(frozen_indices)

        if n_active > 1:
            Q_f = Q.float()
            K_active = self.K_cache[active_indices].float()

            scores = torch.zeros(n_active, device=self.config.device)
            for i in range(n_active):
                dot = torch.sum(Q_f * K_active[i, 0].float())
                scores[i] = abs(dot.item()) / (self.config.d_k ** 0.5) / self.config.n_heads

            in_window = (pos - active_indices) < self.config.sliding_window
            freeze_mask = (scores < self.config.tau) & ~in_window

            for i in range(n_active):
                gidx = active_indices[i].item()
                if freeze_mask[i]:
                    c = self.freeze_counter[gidx].item() + 1
                    self.freeze_counter[gidx] = c
                    d = int(c**0.5 / self.config.k_softness)
                    if d > 0:
                        self.freeze_timer[gidx] = d
                        self.is_frozen[gidx] = True
                else:
                    self.freeze_counter[gidx] = 0

        for idx in frozen_indices:
            gidx = idx.item()
            t = self.freeze_timer[gidx].item()
            if t > 0:
                t -= 1
                self.freeze_timer[gidx] = t
                if t == 0:
                    self.is_frozen[gidx] = False

        active_mask = ~self.is_frozen[:self.current_seq_len]
        n_active = active_mask.sum().item()
        n_frozen = self.current_seq_len - n_active

        self.current_step += 1

        compression = 1.0 - n_active / self.current_seq_len if self.current_seq_len > 0 else 0.0

        return {
            "n_active": n_active,
            "n_frozen": n_frozen,
            "seq_len": self.current_seq_len,
            "compression": compression,
            "recovery_level": 0,
        }

    def get_active_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        active_mask = ~self.is_frozen[:self.current_seq_len]
        active_indices = torch.where(active_mask)[0]
        return self.K_cache[active_indices], self.V_cache[active_indices]

    def reset(self):
        self.current_seq_len = 0
        self.current_step = 0
        self.freeze_counter.zero_()
        self.freeze_timer.zero_()
        self.is_frozen.zero_()
        self.entropy_history.clear()

    @property
    def seq_len(self) -> int:
        return self.current_seq_len

    @property
    def n_active(self) -> int:
        active_mask = ~self.is_frozen[:self.current_seq_len]
        return active_mask.sum().item()

    @property
    def n_frozen(self) -> int:
        return self.current_seq_len - self.n_active

    @property
    def compression_ratio(self) -> float:
        if self.current_seq_len == 0:
            return 0.0
        return 1.0 - self.n_active / self.current_seq_len
