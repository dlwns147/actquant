"""E-0045: per-model conversion for transformers 5.x (design.md H1 / H2 / H10).

convert_model_kivi(model, arch): attention forward per layer (model/tf5/attention.py), a thin wrapper around the 5.x
XModel.forward that creates the KIVI cache when use_cache and none is passed (4.x replace_model_forward did the same inside
a copied forward; masks / position ids / rotary now stay transformers' 5.x code), and the per-instance
_prepare_cache_for_generation override used by generate() (4.x model/generation.py::convert_generation patched the class).
"""
import inspect
import types

import torch

from .attention import replace_attention_forward
from .caches import make_kivi_cache, make_hqq_cache, KIVI_CACHE_TYPES

ARCHS = ('qwen3', 'llama')


def _rope_fn(arch):
    if arch == 'qwen3':
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    elif arch == 'llama':
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    else:
        raise NotImplementedError(arch)
    return apply_rotary_pos_emb


def wrap_model_forward(base_model):
    """4.x replace_model_forward semantics on top of the 5.x forward: default KIVI cache + the two 4.x asserts."""
    if getattr(base_model, '_tf5_kivi_wrapped', False):
        return
    orig = base_model.forward  # bound, decorated 5.x forward
    pos_names = [p for p in inspect.signature(orig).parameters if p not in ('cache', 'use_cache', 'kwargs')]

    def forward(self, *args, cache=None, use_cache=None, **kwargs):
        for alias in ('past_key_values', 'past_key_value'):
            if alias in kwargs:
                c = kwargs.pop(alias)
                cache = c if cache is None else cache
        uc = use_cache if use_cache is not None else self.config.use_cache
        if uc and cache is None:
            cache = make_kivi_cache(self.config)
        if cache is not None:
            assert isinstance(cache, KIVI_CACHE_TYPES), "cache must be TF5KIVIDynamicCache or TF5KIVIFakeCache"
            assert self.config.quant_kv_output == False, "quant_kv_output must be False when packing is False"  # noqa: E712
        kwargs.update(zip(pos_names, args))  # positional (input_ids, attention_mask, position_ids, ...) -> keywords
        if cache is None and kwargs.get('attention_mask') is None and kwargs.get('position_ids') is not None:
            # code_review_1 item 2: 4.x built the causal mask from cache_position (= arange) and never looked at
            # position_ids; 5.x create_causal_mask treats non-contiguous position_ids WITHOUT cache and mask as packed
            # sequences and intersects the causal mask with a same-sequence mask. An all-ones 2-D mask switches that
            # detection off and yields the plain causal mask (sdpa: None -> is_causal, as 4.x; eager: 4-D causal).
            ref = kwargs.get('input_ids') if kwargs.get('input_ids') is not None else kwargs.get('inputs_embeds')
            kwargs['attention_mask'] = torch.ones(ref.shape[:2], dtype=torch.long, device=ref.device)
        return orig(cache=cache, use_cache=use_cache, **kwargs)

    base_model.forward = types.MethodType(forward, base_model)
    base_model._tf5_kivi_wrapped = True


def install_generation(model):
    """generate(): KIVI cache (or the 4.x HQQ cache for cache_implementation='quantized' + backend HQQ) instead of
    5.x's DynamicCache / QuantizedCache. A user-passed cache or use_cache=False go to the original 5.x method."""
    if getattr(model, '_tf5_gen_installed', False):
        return
    orig = model._prepare_cache_for_generation

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        if model_kwargs.get('cache') is not None or generation_config.use_cache is False:
            return orig(generation_config, model_kwargs, *args, **kwargs)
        impl = generation_config.cache_implementation
        cc = generation_config.cache_config
        if impl == 'quantized' and isinstance(cc, dict) and cc.get('backend') == 'HQQ':
            model_kwargs['cache'] = make_hqq_cache(cc)
            return
        if getattr(self.config, 'kivi_config', None) is not None and impl in (None, 'dynamic', 'kivi'):
            model_kwargs['cache'] = make_kivi_cache(self.config)
            return
        return orig(generation_config, model_kwargs, *args, **kwargs)

    model._prepare_cache_for_generation = types.MethodType(_prepare_cache_for_generation, model)
    model._tf5_gen_installed = True


def convert_model_kivi(model, arch):
    rope = _rope_fn(arch)
    wrap_model_forward(model.model)
    for layer in model.model.layers:
        replace_attention_forward(layer.self_attn, rope, qk_norm=(arch == 'qwen3'), pass_sliding_window=(arch == 'qwen3'))
    install_generation(model)
    return model
