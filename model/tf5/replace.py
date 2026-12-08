"""E-0045: replace_kv_cache / set_cache_config for transformers 5.x, same signatures and config fields as the 4.x
model/replace_tf4.py (selected by model/replace.py). Dispatch by model class: Qwen3ForCausalLM, LlamaForCausalLM (port order
of the prereg; Mistral / Qwen2 / Gemma3 raise NotImplementedError until ported)."""
from transformers.models.llama.modeling_llama import LlamaForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

from model.KIVICache import KIVICacheConfig
from . import ATTN  # noqa: F401  (importing model.tf5 installs the attention)
from .convert import convert_model_kivi, install_generation


def _arch_of(model):
    if isinstance(model, Qwen3ForCausalLM):
        return 'qwen3'
    if isinstance(model, LlamaForCausalLM):
        return 'llama'
    raise NotImplementedError(f"Unsupported model on the transformers-5 path (E-0045 ports Qwen3, Llama): {model.__class__}")


def _hqq_cache_config(n_block, k_quant_scheme, v_quant_scheme, residual_length):
    return {
        'backend': 'HQQ',
        'k_bits': [16] * n_block,
        'v_bits': [16] * n_block,
        'k_group_size': [0] * n_block,
        'v_group_size': [0] * n_block,
        'k_quant_scheme': k_quant_scheme,
        'v_quant_scheme': v_quant_scheme,
        'residual_length': residual_length,
    }


def replace_kv_cache(model,
                     tokenizer,
                     method='kivi',
                     n_block=-1,
                     k_quant_scheme='channel',
                     v_quant_scheme='token',
                     residual_length=128,
                     packing=False,
                     quant_kv_output=False,
                     k_pruning_dim=0,
                     v_pruning_dim=0,
                     sink=0):
    methods = method if isinstance(method, list) else [method]
    if 'hqq' in methods:
        model.config.cache_implementation = 'HQQ'
        model.generation_config.cache_implementation = "quantized"
        model.generation_config.cache_config = _hqq_cache_config(n_block, k_quant_scheme, v_quant_scheme, residual_length)
        install_generation(model)
    else:
        model.config.kivi_config = KIVICacheConfig(
            k_bits=[16] * n_block,
            v_bits=[16] * n_block,
            k_group_size=[0] * n_block,
            v_group_size=[0] * n_block,
            k_quant_scheme=k_quant_scheme,
            v_quant_scheme=v_quant_scheme,
            residual_length=residual_length,
            packing=packing,
            sink=sink,
        )
        model.config.kv_method = methods
        model.config.kivi_config.enable_think = ('think' in methods)
        model.config.kivi_config.k_pruning_dim = [k_pruning_dim] * n_block
        model.config.kivi_config.v_pruning_dim = [v_pruning_dim] * n_block

        convert_model_kivi(model, _arch_of(model))
        model.config.quant_kv_output = quant_kv_output
        model.config.cache_implementation = None
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.cache_implementation = None
        model.generation_config.pad_token_id = tokenizer.eos_token_id

    return model


def set_cache_config(model,
                     method='kivi',
                     arch=None,
                     n_block=-1,
                     k_quant_scheme='channel',
                     v_quant_scheme='token',
                     residual_length=128,
                     packing=False,
                     quant_kv_output=False,
                     sink=0):
    # 4.x set_cache_config read an undefined name `sink` (NameError on the kivi branch); here it is a parameter (default 0).
    if method == 'hqq':
        model.config.cache_implementation = 'HQQ'
        model.generation_config.cache_implementation = "quantized"
        model.generation_config.cache_config = _hqq_cache_config(n_block, k_quant_scheme, v_quant_scheme, residual_length)
    elif method == 'kivi':
        model.config.kivi_config = KIVICacheConfig(
            k_bits=[16] * n_block,
            v_bits=[16] * n_block,
            k_group_size=[0] * n_block,
            v_group_size=[0] * n_block,
            k_quant_scheme=k_quant_scheme,
            v_quant_scheme=v_quant_scheme,
            residual_length=residual_length,
            packing=packing,
            sink=sink,
        )
    else:
        raise NotImplementedError(f"Unsupported kv cache method: {method}")
    model.config.quant_kv_output = quant_kv_output
    return model
