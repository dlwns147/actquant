"""E-0045: the transformers-5.x port of the actquant KV path (Qwen3, Llama first; mistral / qwen2 / gemma3 later).

Design (experiments/E-0045/results/design.md + the Codex review design_review_1.md):
- the 4.x cache classes / tensor code (model/KIVICache.py, model/kivi_utils.py, model/HQQCache.py) are REUSED unchanged:
  model/tf5/caches.py subclasses them and only adds the 5.x Cache API (mask sizes, query offset, seen-token counter). Every
  fake_quant call therefore still resolves the module-global name `fake_quant` of model.KIVICache / model.kivi_utils, which
  kv_rotation.enable_kv_rotation and head_bits.enable rebind (no shared file is edited).
- model/tf5/attention.py: the patched attention forward with the 5.x signature (cache=..., **kwargs), the 4.51.3 SDPA
  semantics registered under the name 'sdpa' (repeat_kv + contiguous + is_causal rule; boolean masks -> additive), and the
  boolean->additive mask conversion at the packed-GEMV boundary.
- model/tf5/convert.py: per-model conversion (attention forward, model-forward cache wrapper, generate cache override).
- model/tf5/replace.py: replace_kv_cache / set_cache_config with the 4.x signatures (selected by model/replace.py).
Set ACTQUANT_TF5_ATTN=hf_sdpa to keep transformers' own 5.x 'sdpa' (enable_gqa / pack_gqa) instead of the 4.51.3 one.
"""
import transformers as _transformers

TF5 = int(_transformers.__version__.split('.')[0]) >= 5

if TF5:
    from .attention import install_attention as _install_attention
    ATTN = _install_attention()
else:  # importing model.tf5 on transformers 4.x is a no-op (the 4.x path never imports it)
    ATTN = None


def describe(model=None):
    """One line per run: versions, attention, hub-kernel check (design.md §1.8)."""
    import torch
    d = dict(transformers=_transformers.__version__, torch=torch.__version__, cuda=torch.version.cuda, TF5=TF5, attn=ATTN)
    if model is not None:
        d['attn_implementation'] = getattr(model.config, '_attn_implementation', None)
        d['hub_kernels'] = hub_kernels_active(model)
    return d


def hub_kernels_active(model):
    """True if `kernels` hub forwards were activated (model.kernelize() / use_kernels=True); we never call them."""
    return bool(getattr(model, 'use_kernels', False))
