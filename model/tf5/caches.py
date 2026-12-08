"""E-0045: KV caches for transformers 5.x = the UNCHANGED 4.x classes + the 5.x Cache API.

The 4.x classes (model/KIVICache.py: KIVIFakeCache, KIVIDynamicCache; model/HQQCache.py: HQQQuantizedCache) subclass
transformers' DynamicCache. Under 5.x that base is a container of per-layer CacheLayerMixin objects; the 4.x classes keep
their own per-layer lists and override update / __len__ / __getitem__ / get_seq_length, so every prefill / stride / decode
/ lazy_update / sink / ThinK / flush statement runs as on 4.x (same function objects, same module globals -> the
`fake_quant` name that kv_rotation / head_bits rebind). What 5.x additionally needs:
- `_seen_tokens` (4.x DynamicCache attribute, gone in 5.x) and, for HQQ, the `key_cache` / `value_cache` lists;
- get_mask_sizes(q_len, layer_idx) -> (past + q_len, 0): masking_utils.create_causal_mask sizes the mask from it (the 5.x
  base would answer (q_len, 0) because `self.layers` stays empty -> wrong decode / stride masks);
- get_query_offset(layer_idx) -> past (position of the first query token);
- get_max_length -> -1; is_compileable stays False (no layers) so generate never compiles.
The model forward calls these BEFORE layer 0 updates the cache, so `past` = tokens already cached (layer-0 count).
"""
from typing import Optional

from model.KIVICache import KIVIFakeCache, KIVIDynamicCache


class _TF5CacheAPI:
    def _tf5_past(self) -> int:
        return int(self.get_seq_length(0))

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0):
        return self._tf5_past() + query_length, 0

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self._tf5_past()

    def get_max_length(self, layer_idx: Optional[int] = None) -> int:
        return -1

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1


class TF5KIVIFakeCache(_TF5CacheAPI, KIVIFakeCache):
    def __init__(self, cache_config) -> None:
        KIVIFakeCache.__init__(self, cache_config)
        self._seen_tokens = 0


class TF5KIVIDynamicCache(_TF5CacheAPI, KIVIDynamicCache):
    def __init__(self, cache_config) -> None:
        KIVIDynamicCache.__init__(self, cache_config)
        self._seen_tokens = 0


def make_kivi_cache(config):
    """4.x kivi_utils.get_past_key_values / generation.py choice: packing -> KIVIDynamicCache, else KIVIFakeCache."""
    kc = config.kivi_config
    return TF5KIVIDynamicCache(kc) if kc.packing else TF5KIVIFakeCache(kc)


KIVI_CACHE_TYPES = (TF5KIVIFakeCache, TF5KIVIDynamicCache)


def _hqq_class():
    from model.HQQCache import HQQQuantizedCache

    class TF5HQQQuantizedCache(_TF5CacheAPI, HQQQuantizedCache):
        """4.x HQQ cache (review correction 2): the inherited 4.x `update` is used as is -- separate K / V quantizer
        arguments (k_bits / k_group_size / axis_key vs v_*) at prefill and at every flush, and the 4.x flush rule
        (4-D residual and residual_len + 1 >= R, the incoming chunk is NOT counted), not 5.x QuantizedLayer's single
        bits/group pair and residual + incoming >= R rule."""

        def __init__(self, cache_config) -> None:
            self.key_cache, self.value_cache = [], []
            HQQQuantizedCache.__init__(self, cache_config)
            self.key_cache, self.value_cache = [], []  # the 5.x base __init__ does not create them
            self._seen_tokens = 0

        def __len__(self):
            return len(self.key_cache)

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
            """code_review_1 item 1: native 5.x attention calls cache.update(k, v, layer_idx, kwargs=kwargs); the 4.x
            update has no **kwargs (TypeError). Accept and drop the 5.x keywords, then run the 4.x update unchanged
            (4.x HQQ ignores cache_kwargs too)."""
            return HQQQuantizedCache.update(self, key_states, value_states, layer_idx, cache_kwargs)

    return TF5HQQQuantizedCache


def make_hqq_cache(cache_config_dict):
    """As 4.51.3 did: GenerationConfig turned the cache_config dict into QuantizedCacheConfig(**dict) (CACHE_CONFIG_MAPPING
    ['quantized'], model/generation.py), so compute_dtype / device take the 4.x QuantizedCacheConfig defaults."""
    from model.HQQCache import QuantizedCacheConfig
    d = dict(cache_config_dict)
    d.pop('backend', None)
    return _hqq_class()(QuantizedCacheConfig(**d))
