from typing import Optional, Dict, Any, Tuple
import logging

import torch
import torch.nn as nn

from transformers.cache_utils import Cache

from .asrkf_cache import ASRKFConfig

logger = logging.getLogger(__name__)


class ASRKFCacheLayer:

    is_sliding = False
    is_compileable = False

    def __init__(self, layer_idx: int, parent: "ASRKFHFCache"):
        self.layer_idx = layer_idx
        self.parent = parent
        self.keys: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None
        self.is_initialized = False
        self.dtype = None
        self.device = None
        self._full_seq_len = 0

    @property
    def max_batch_size(self):
        if self.keys is not None:
            return self.keys.shape[0]
        return 0

    @property
    def max_cache_len(self):
        return self.parent.max_seq_len

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.keys = torch.empty(
            key_states.shape[0], key_states.shape[1], 0, key_states.shape[3],
            dtype=self.dtype, device=self.device,
        )
        self.values = torch.empty(
            value_states.shape[0], value_states.shape[1], 0, value_states.shape[3],
            dtype=self.dtype, device=self.device,
        )
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        n_new = key_states.shape[-2]

        active_indices = self.parent._active_indices

        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
        self._full_seq_len = self.keys.shape[-2]

        self.parent._on_layer_updated(self.layer_idx, key_states, value_states, n_new)

        if active_indices is None or n_new > 1:
            return self.keys, self.values

        new_positions = torch.arange(
            self._full_seq_len - n_new, self._full_seq_len,
            device=self.device, dtype=torch.long,
        )

        if len(active_indices) > 0:
            mask = active_indices < (self._full_seq_len - n_new)
            old_active = active_indices[mask]
            gather_indices = torch.cat([old_active, new_positions])
        else:
            gather_indices = new_positions

        active_keys = self.keys[:, :, gather_indices, :]
        active_values = self.values[:, :, gather_indices, :]
        return active_keys, active_values

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys is None or self.keys.numel() == 0:
            return 0

        active_indices = self.parent._active_indices
        if active_indices is None:
            return self._full_seq_len

        n_pending = self._full_seq_len - self.parent._last_engine_seq_len
        return len(active_indices) + n_pending

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: torch.Tensor) -> Tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self._full_seq_len <= max_length:
            return
        self.keys = self.keys[..., :max_length, :]
        self.values = self.values[..., :max_length, :]
        self._full_seq_len = max_length

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if self._full_seq_len > 0:
            self.keys = self.keys.index_select(0, beam_idx.to(self.keys.device))
            self.values = self.values.index_select(0, beam_idx.to(self.values.device))

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self._full_seq_len > 0:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self._full_seq_len > 0:
            self.keys = self.keys[indices, ...]
            self.values = self.values[indices, ...]

    def offload(self):
        pass

    def prefetch(self):
        pass

    def reset(self) -> None:
        if self.is_initialized and self.keys is not None:
            self.keys = torch.empty(
                self.keys.shape[0], self.keys.shape[1], 0, self.keys.shape[3],
                dtype=self.dtype, device=self.device,
            )
            self.values = torch.empty(
                self.values.shape[0], self.values.shape[1], 0, self.values.shape[3],
                dtype=self.dtype, device=self.device,
            )
            self._full_seq_len = 0


class ASRKFHFCache(Cache):

    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        d_k: int,
        max_seq_len: int = 4096,
        tau: float = 0.5,
        k_softness: float = 2.0,
        sliding_window: int = 32,
        sr_threshold: float = 1.5,
        wr_threshold: float = 2.0,
        fr_threshold: float = 3.0,
        rr_threshold: float = 4.0,
        entropy_window: int = 64,
        enable_entropy: bool = True,
    ):
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self._enable_entropy = enable_entropy

        cache_layers = [ASRKFCacheLayer(i, self) for i in range(n_layers)]

        super().__init__(layers=cache_layers)

        self._engine = None
        self._engine_config = {
            "max_seq_len": max_seq_len,
            "n_layers": n_layers,
            "n_heads": n_kv_heads,
            "d_k": d_k,
            "tau": tau,
            "k_softness": k_softness,
            "sliding_window": sliding_window,
            "sr_threshold": sr_threshold,
            "wr_threshold": wr_threshold,
            "fr_threshold": fr_threshold,
            "rr_threshold": rr_threshold,
            "entropy_window": entropy_window,
            "max_frozen_tokens": max(max_seq_len // 2, 256),
            "d_v": d_k,
        }

        self._active_indices: Optional[torch.Tensor] = None
        self._last_engine_seq_len = 0
        self._layers_updated_this_step = set()
        self._pending_kv = {}
        self._step_count = 0
        self._total_frozen = 0
        self._in_prefill = True

        self._compression_history = []

    def _ensure_engine(self):
        if self._engine is None:
            from asrkf_cuda._C import ASRKFCacheEngine
            self._engine = ASRKFCacheEngine(**self._engine_config)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        max_seq_len: int = 4096,
        **kwargs,
    ) -> "ASRKFHFCache":
        mc = model.config
        n_layers = mc.num_hidden_layers
        n_kv_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
        d_k = mc.hidden_size // mc.num_attention_heads

        logger.info(f"Creating ASRKFHFCache: {n_layers}L, {n_kv_heads} KV heads, d_k={d_k}")
        return cls(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            d_k=d_k,
            max_seq_len=max_seq_len,
            **kwargs,
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def reset(self):
        super().reset()
        self._active_indices = None
        self._last_engine_seq_len = 0
        self._layers_updated_this_step.clear()
        self._pending_kv.clear()
        self._step_count = 0
        self._total_frozen = 0
        self._in_prefill = True
        self._compression_history.clear()
        if self._engine is not None:
            self._engine.reset()

    def __iter__(self):
        for layer in self.layers:
            yield layer.keys, layer.values, None

    def __getitem__(self, idx):
        layer = self.layers[idx]
        return (layer.keys, layer.values, None)

    @property
    def seen_tokens(self):
        if len(self.layers) == 0:
            return 0
        return self.layers[0]._full_seq_len

    def _on_layer_updated(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        n_new: int,
    ):
        self._ensure_engine()

        self._layers_updated_this_step.add(layer_idx)
        self._pending_kv[layer_idx] = (key_states, value_states)

        if len(self._layers_updated_this_step) == self.n_layers:
            self._run_engine_step(n_new)
            self._layers_updated_this_step.clear()
            self._pending_kv.clear()

    def _run_engine_step(self, n_new: int):
        if n_new > 1:
            self._in_prefill = True
            for t in range(n_new):
                K_layers = torch.stack([
                    self._pending_kv[l][0][0, :, t, :]
                    for l in range(self.n_layers)
                ], dim=0).half().contiguous()

                V_layers = torch.stack([
                    self._pending_kv[l][1][0, :, t, :]
                    for l in range(self.n_layers)
                ], dim=0).half().contiguous()

                Q_i = self._pending_kv[self.n_layers - 1][0][0, :, t, :].half().contiguous()
                self._engine.step(Q_i, K_layers, V_layers)

            torch.cuda.synchronize()

            self._in_prefill = False
            self._update_active_indices()
            return

        K_layers = torch.stack([
            self._pending_kv[l][0][0, :, 0, :]
            for l in range(self.n_layers)
        ], dim=0).half().contiguous()

        V_layers = torch.stack([
            self._pending_kv[l][1][0, :, 0, :]
            for l in range(self.n_layers)
        ], dim=0).half().contiguous()

        Q_i = self._pending_kv[self.n_layers - 1][0][0, :, 0, :].half().contiguous()

        torch.cuda.synchronize()
        self._engine.step(Q_i, K_layers, V_layers)
        torch.cuda.synchronize()

        self._step_count += 1
        self._update_active_indices()

    def _update_active_indices(self):
        full_seq_len = self.layers[0]._full_seq_len
        self._last_engine_seq_len = full_seq_len

        n_active = self._engine.n_active
        n_frozen = self._engine.n_frozen
        self._total_frozen = n_frozen

        if n_frozen == 0:
            self._active_indices = torch.arange(
                full_seq_len, device="cuda", dtype=torch.long
            )
        else:
            active_K, active_V = self._engine.get_active_kv()

            if active_K.shape[0] == 0:
                self._active_indices = torch.arange(
                    full_seq_len, device="cuda", dtype=torch.long
                )
                return

            layer0_keys = self.layers[0].keys
            if layer0_keys is None or layer0_keys.shape[-2] == 0:
                self._active_indices = None
                return

            active_key_l0 = active_K[:, 0, 0, :]
            full_key_l0 = layer0_keys[0, 0, :, :]

            dists = torch.cdist(
                active_key_l0.float().unsqueeze(0),
                full_key_l0.float().unsqueeze(0),
            ).squeeze(0)

            matched_indices = dists.argmin(dim=1)
            self._active_indices = matched_indices.sort()[0]

        comp = 1.0 - len(self._active_indices) / full_seq_len if full_seq_len > 0 else 0.0
        self._compression_history.append({
            "step": self._step_count,
            "total": full_seq_len,
            "active": len(self._active_indices),
            "frozen": n_frozen,
            "compression": comp,
        })

    @property
    def compression_ratio(self) -> float:
        total = self.seen_tokens
        if total == 0:
            return 0.0
        active = len(self._active_indices) if self._active_indices is not None else total
        return 1.0 - active / total

    @property
    def n_active(self) -> int:
        return len(self._active_indices) if self._active_indices is not None else self.seen_tokens

    @property
    def n_frozen(self) -> int:
        return self._total_frozen

    def get_stats_summary(self) -> str:
        total = self.seen_tokens
        active = self.n_active
        frozen = self.n_frozen
        comp = self.compression_ratio
        return (
            f"ASR-KF-EGR Cache: total={total}, active={active}, "
            f"frozen={frozen}, compression={comp:.1%}"
        )

    def get_compression_timeline(self):
        return self._compression_history


def patch_model(
    model: nn.Module,
    config: Optional[ASRKFConfig] = None,
    **config_overrides,
) -> Tuple[nn.Module, ASRKFHFCache]:
    mc = model.config
    n_layers = mc.num_hidden_layers
    n_kv_heads = getattr(mc, "num_key_value_heads", mc.num_attention_heads)
    d_k = mc.hidden_size // mc.num_attention_heads

    if config is None:
        config = ASRKFConfig(
            n_layers=n_layers,
            n_heads=n_kv_heads,
            d_k=d_k,
            d_v=d_k,
            **config_overrides,
        )

    cache = ASRKFHFCache(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        d_k=d_k,
        max_seq_len=config.max_seq_len,
        tau=config.tau,
        k_softness=config.k_softness,
        sliding_window=config.sliding_window,
        sr_threshold=config.sr_threshold,
        wr_threshold=config.wr_threshold,
        fr_threshold=config.fr_threshold,
        rr_threshold=config.rr_threshold,
        entropy_window=config.entropy_window,
    )

    return model, cache
