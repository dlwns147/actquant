"""E-0045: attention for the transformers-5.x KV path (design.md H1 / H5 / H9 + design_review_1.md correction 3).

- sdpa_attention_forward_451: transformers 4.51.3 `integrations/sdpa_attention.py::sdpa_attention_forward`, verbatim, plus
  one 5.x adaptation: 5.x SDPA masks are BOOLEAN (True = attend) while 4.51.3 built ADDITIVE masks (0 / dtype-min) --
  a boolean mask is converted to the 4.51.3 additive form before the SDPA call, so the kernel sees what it saw on 4.51.3.
  install_attention() registers it under the name 'sdpa' (both ALL_ATTENTION_FUNCTIONS; the mask function for 'sdpa'
  stays transformers' sdpa_mask, whose None / is_causal-skip rule equals 4.51.3's _ignore_causal_mask_sdpa).
- to_additive_mask: the same conversion, also applied at the packed-GEMV boundary (forward_for_kivi_gemv adds the 4-D
  mask to the logits: a boolean False would add 0 and a padded key would receive attention weight).
- make_attention_forward(qk_norm, sliding): the 4.x qwen3_kivi / llama_kivi attention forward body with the 5.x call
  signature (forward(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs)); the KIVI insertions
  (ThinK keep masks, quant_kv_output, cache.update with the ThinK kwargs, dispatch, lazy_update) call the SAME 4.x
  functions (model.kivi_utils / model.KIVICache) so kv_rotation / head_bits rebinding of `fake_quant` reaches them.
"""
import os
import types
from typing import Optional, Tuple

import torch

import model.kivi_utils as KU
from model.KIVICache import _think_key_pruner_query_driven, _think_value_pruner_attention_driven

HF_SDPA = None  # transformers' own 5.x sdpa_attention_forward (kept for ACTQUANT_TF5_ATTN=hf_sdpa)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def to_additive_mask(mask: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
    """Boolean mask (True = attend) -> additive (0 attend / finfo(dtype).min blocked), as 4.51.3's _update_causal_mask
    produced. Additive (float) masks and None pass through unchanged."""
    if mask is None or not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        return mask
    out = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return out.masked_fill(~mask, torch.finfo(dtype).min)


def sdpa_attention_forward_451(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    if hasattr(module, "num_key_value_groups"):
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    causal_mask = to_additive_mask(attention_mask, query.dtype)  # 5.x adaptation (boolean -> 4.51.3 additive)
    if attention_mask is not None and causal_mask.ndim == 4:
        causal_mask = causal_mask[:, :, :, : key.shape[-2]]

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()

    if is_causal is None:
        is_causal = query.shape[2] > 1 and causal_mask is None

    if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
        is_causal = is_causal.item()

    attn_output = policy_sdpa(query, key, value, causal_mask, dropout, scaling, bool(is_causal))
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, None


# ---------------------------------------------------------------------------------------------------------------------
# Blackwell memory-efficient attention (E-0045 prereg revisions 1-2, D-028 / D-029)
#
# On sm_120 there is no flash-attn package, so 'sdpa' runs every phase. torch picks its SDPA backend per call; a dense
# mask rules out the flash backend and, if the mem-efficient backend also rejects the call, torch silently falls back to
# MATH, which materialises the (q_len x k_len) score matrix (L x L at prefill -> OOM at long context). The policy pins
# the backend per call and never allows MATH on CUDA:
#   square causal, no mask (batch-1 prefill)      -> is_causal=True, mask None, FLASH (else EFFICIENT)
#   single query, no mask (fake-quant decode)      -> is_causal=False, mask None, FLASH (else EFFICIENT)
#   any mask (stride / chunked prefill = offset    -> EFFICIENT forced (additive mask, bottom-right causal rows built
#     causal, padding, sink)                          by transformers' mask function); never is_causal with q != k
#                                                     (torch aligns is_causal top-left)
#   mask None, q_len > 1, q_len != k_len, causal   -> error (would be top-left aligned: wrong), never reached via 5.26
# Each SDPA call is pinned to ONE backend with sdpa_kernel([b]); a backend that cannot run raises "No available kernel",
# (or "No viable backend"), so the backend recorded is the one that ran. If no non-MATH backend runs, RuntimeError (ACTQUANT_ATTN_STRICT=1, the
# default). The eager attention (also an L x L matrix) raises on CUDA under the same flag. CPU calls are not pinned
# (only MATH / CPU-flash exist there) and are recorded as 'cpu'.
# Env: ACTQUANT_SDPA_POLICY=off -> plain torch dispatch (recorded as 'unpinned'); ACTQUANT_ATTN_STRICT=0 -> record and warn
# instead of raising.
# The log: BACKEND_LOG[(phase, kind, backend)] = number of calls; phase is set by the patched attention forward
# (prefill / stride / decode_fake / decode_packed / nocache), 'plain' for an unconverted model.
# ---------------------------------------------------------------------------------------------------------------------
import collections
import warnings

BACKEND_LOG = collections.Counter()
_PHASE = ['plain']
_CHOICE = {}  # (kind, dtype, device) -> backend name that ran (avoids re-trying a backend that failed before)


def _policy_on():
    return os.environ.get('ACTQUANT_SDPA_POLICY', 'on').lower() != 'off'


def _strict():
    return os.environ.get('ACTQUANT_ATTN_STRICT', '1') != '0'


def reset_backend_log():
    BACKEND_LOG.clear()


def backend_log():
    """{'phase|kind|backend': calls} (json-friendly)."""
    return {'|'.join(k): v for k, v in sorted(BACKEND_LOG.items())}


def math_calls():
    return sum(v for (p, k, b), v in BACKEND_LOG.items() if b in ('math', 'eager'))


def classify(q_len: int, k_len: int, has_mask: bool, is_causal: bool) -> str:
    """Shape / mask class of one attention call."""
    if q_len == 1:
        return 'single_q_masked' if has_mask else 'single_q'
    if q_len == k_len:
        return 'square_masked' if has_mask else ('square_causal' if is_causal else 'square_full')
    return 'offset_masked' if has_mask else ('offset_causal_nomask' if is_causal else 'offset_full')


def choose_backends(kind: str):
    """Ordered SDPA backends allowed for a call class (MATH never). Raises for the one class that would be wrong."""
    from torch.nn.attention import SDPBackend
    if kind == 'offset_causal_nomask':
        raise RuntimeError('actquant sdpa policy: is_causal with q_len != k_len is top-left aligned in torch '
                           '(wrong for a chunk after a cache); a bottom-right mask is required')
    if kind.endswith('masked'):
        return [SDPBackend.EFFICIENT_ATTENTION]
    return [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


_NO_KERNEL = ('No available kernel', 'No viable backend')  # torch's messages for a pinned backend that cannot run (CUDA / CPU)
_BNAME = {'FLASH_ATTENTION': 'flash', 'EFFICIENT_ATTENTION': 'mem_efficient', 'CUDNN_ATTENTION': 'cudnn', 'MATH': 'math'}


def _on_cuda(t):  # the CPU tests replace this to exercise the pinned path
    return t.device.type == 'cuda'


def _record(kind, backend):
    BACKEND_LOG[(_PHASE[0], kind, backend)] += 1


def policy_sdpa(query, key, value, attn_mask, dropout, scale, is_causal):
    """F.scaled_dot_product_attention under the per-phase backend policy (see the block comment above)."""
    from torch.nn.attention import sdpa_kernel
    F = torch.nn.functional
    kind = classify(query.shape[-2], key.shape[-2], attn_mask is not None, is_causal)
    if not _on_cuda(query):
        if kind == 'offset_causal_nomask':
            choose_backends(kind)  # raises: same rule on every device
        _record(kind, 'cpu')
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=dropout, scale=scale,
                                              is_causal=is_causal)
    if not _policy_on():
        _record(kind, 'unpinned')
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=dropout, scale=scale,
                                              is_causal=is_causal)
    backends = choose_backends(kind)
    ck = (kind, query.dtype, query.device.index)
    if ck in _CHOICE:
        backends = [b for b in backends if _BNAME[b.name] == _CHOICE[ck]] + [b for b in backends if _BNAME[b.name] != _CHOICE[ck]]
    errors = []
    for b in backends:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with sdpa_kernel([b]):
                    out = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=dropout,
                                                         scale=scale, is_causal=is_causal)
        except RuntimeError as e:
            if not any(t in str(e) for t in _NO_KERNEL):  # OOM and real errors propagate
                raise
            errors.append(f'{b.name}: {str(e).splitlines()[0][:160]}')
            continue
        name = _BNAME[b.name]
        if errors:
            _record(kind, f'rejected:{"+".join(x.split(":")[0] for x in errors)}')
        _CHOICE[ck] = name
        _record(kind, name)
        return out
    msg = (f'actquant sdpa policy: no non-MATH SDPA backend for {kind} q{tuple(query.shape)} k{tuple(key.shape)} '
           f'mask={None if attn_mask is None else (tuple(attn_mask.shape), attn_mask.dtype)} {query.dtype}: {errors}')
    if _strict():
        raise RuntimeError(msg)
    warnings.warn(msg + ' -> MATH')
    _record(kind, 'math')
    return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=dropout, scale=scale,
                                          is_causal=is_causal)


def record_interface(module, attention_interface, query_states, key_states, attention_mask):
    """Log a non-SDPA attention call of the patched forward (packed GEMV, flash_attention_2, eager)."""
    if attention_interface is forward_for_kivi_gemv_tf5:
        _record('single_q', 'kivi_gemv')
        return
    if attention_interface is sdpa_attention_forward_451:
        return  # policy_sdpa records it
    impl = getattr(module.config, '_attn_implementation', None) or 'unknown'
    q_len, k_len = query_states.shape[-2], key_states.shape[-2]
    kind = classify(q_len, k_len, isinstance(attention_mask, torch.Tensor), attention_mask is None and q_len > 1)
    name = {'flash_attention_2': 'fa2', 'eager': 'eager', 'sdpa': 'hf_sdpa(unpinned)'}.get(impl, impl)
    if name == 'eager' and _on_cuda(query_states):
        msg = f'actquant attention policy: eager attention (materialises q x k scores) in phase {_PHASE[0]} {kind}'
        if _strict():
            raise RuntimeError(msg)
        warnings.warn(msg)
    _record(kind, name)


def phase_of(past_key_value, attention_interface):
    if past_key_value is None:
        return 'nocache'
    if attention_interface is forward_for_kivi_gemv_tf5:
        return 'decode_packed'
    if getattr(past_key_value, 'is_prefill', False):
        return 'prefill'
    if getattr(past_key_value, 'is_stride', False):
        return 'stride'
    return 'decode_fake'


def install_attention():
    """Register the 4.51.3 SDPA under 'sdpa' (default) unless ACTQUANT_TF5_ATTN=hf_sdpa. Returns the active choice."""
    global HF_SDPA
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    if HF_SDPA is None:
        HF_SDPA = AttentionInterface._global_mapping['sdpa']
    choice = os.environ.get('ACTQUANT_TF5_ATTN', 'sdpa451').lower()
    if choice == 'hf_sdpa':
        AttentionInterface.register('sdpa', HF_SDPA)
    else:
        choice = 'sdpa451'
        AttentionInterface.register('sdpa', sdpa_attention_forward_451)
    assert ALL_ATTENTION_FUNCTIONS['sdpa'] is (HF_SDPA if choice == 'hf_sdpa' else sdpa_attention_forward_451)
    return choice


def expand_flash_2d_mask_451(module, attention_mask, query_states):
    """4.x kivi_utils.update_causal_mask, applied where 4.x applied it (model forward, before the layers) but at the GEMV
    boundary: with flash_attention_2, a cache that already holds tokens (always true when GEMV runs) and packing, a 2-D
    padding mask is expanded to (bsz, 1, q_len, kv_len) WITHOUT changing its values (code_review_1 item 3). 5.x gives a
    boolean 2-D mask, 4.x the caller's 0/1 integer mask; both add 0 / 1 to the logits in forward_for_kivi_gemv (the
    pre-existing 4.x defect, kept for parity: see report.md "Pre-existing defects")."""
    if (getattr(module.config, '_attn_implementation', None) == 'flash_attention_2' and isinstance(attention_mask, torch.Tensor)
            and attention_mask.dim() == 2 and module.config.kivi_config.packing):
        bsz, seq_len = attention_mask.shape
        if attention_mask.dtype == torch.bool:  # 5.x boolean -> the 0/1 integer mask 4.x received from generate()
            attention_mask = attention_mask.long()
        return attention_mask[:, None, None, :].expand(bsz, 1, query_states.shape[2], seq_len)
    return None


def forward_for_kivi_gemv_tf5(module, query_states, key_states, value_states, attention_mask=None, **kwargs):
    """Packed decode (forward_for_kivi_gemv, unchanged 4.x code). 4-D boolean (sdpa / eager) masks -> 4.51.3 additive
    (design review corr. 3); a 2-D flash_attention_2 mask -> expanded to 4-D with its 0/1 values as 4.x did
    (code_review_1 item 3; NOT converted to additive, parity with the pre-existing 4.x defect)."""
    flash4d = expand_flash_2d_mask_451(module, attention_mask, query_states)
    mask = flash4d if flash4d is not None else to_additive_mask(attention_mask, query_states.dtype)
    return KU.forward_for_kivi_gemv(module, query_states, key_states, value_states, mask, **kwargs)


_DROP_KW = ('position_ids', 'use_cache', 'past_key_values', 'past_key_value', 'cache_position', 'output_attentions')


def make_attention_forward(apply_rotary_pos_emb, qk_norm: bool, pass_sliding_window: bool):
    """The 4.x qwen3_kivi.py (qk_norm=True, sliding_window passed) / llama_kivi.py (qk_norm=False) attention forward,
    re-signatured for transformers 5.x. Statement order and tensor ops follow the 4.x body."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache=None,
        **kwargs,
    ):
        if cache is None:  # deprecated aliases (5.x renames past_key_values -> cache until 5.40)
            cache = kwargs.get('past_key_values', kwargs.get('past_key_value', None))
        kwargs = {k: v for k, v in kwargs.items() if k not in _DROP_KW}
        past_key_value = cache

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if qk_norm:
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # ThinK keep masks (packing=False): 4.x body verbatim
        keep_mask_for_cache = None
        v_keep_mask_for_cache = None
        kivi_config = getattr(self.config, "kivi_config", None)
        if (
            past_key_value is not None
            and kivi_config is not None
            and getattr(kivi_config, "enable_think", False)
            and not getattr(kivi_config, "packing", False)
        ):
            residual_length = getattr(kivi_config, "residual_length", 0) or 0
            bsz, n_kv, seqlen, dim = key_states.shape
            old_len = max(0, seqlen - residual_length) if residual_length > 0 else seqlen
            if old_len > 0:
                key_old = key_states[:, :, :old_len, :]
                try:
                    pruning_dim = int(kivi_config.k_pruning_dim[self.layer_idx])
                except Exception:
                    pruning_dim = 0
                if pruning_dim > 0:
                    with torch.no_grad():
                        _, keep_mask = _think_key_pruner_query_driven(
                            key_old, query_states, pruning_dim=pruning_dim
                        )
                    keep_mask_for_cache = keep_mask
                try:
                    v_pruning_dim = int(kivi_config.v_pruning_dim[self.layer_idx])
                except Exception:
                    v_pruning_dim = 0
                if v_pruning_dim > 0:
                    value_old = value_states[:, :, :old_len, :]
                    with torch.no_grad():
                        _, v_keep_mask = _think_value_pruner_attention_driven(
                            value_old, query_states, key_old, pruning_dim=v_pruning_dim
                        )
                    v_keep_mask_for_cache = v_keep_mask

        key_states, value_states = KU.quant_kv_output(self, key_states, value_states, attention_mask, query_states=query_states)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": None}
            if hasattr(self.config, "kivi_config") and getattr(self.config.kivi_config, "enable_think", False):
                cache_kwargs["query_states"] = query_states
                if keep_mask_for_cache is not None:
                    cache_kwargs["key_keep_mask"] = keep_mask_for_cache
                if v_keep_mask_for_cache is not None:
                    cache_kwargs["value_keep_mask"] = v_keep_mask_for_cache
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        is_prefill, attention_interface = KU.attention_forward(self, past_key_value)
        if attention_interface is KU.forward_for_kivi_gemv:
            attention_interface = forward_for_kivi_gemv_tf5

        extra = {'sliding_window': self.sliding_window} if pass_sliding_window else {}
        prev_phase = _PHASE[0]
        _PHASE[0] = phase_of(past_key_value, attention_interface)  # backend log (Blackwell policy)
        try:
            record_interface(self, attention_interface, query_states, key_states, attention_mask)
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                past_key_value=past_key_value,
                **extra,
                **kwargs,
            )
        finally:
            _PHASE[0] = prev_phase

        KU.lazy_update(self, is_prefill, past_key_value)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    return forward


def replace_attention_forward(attn_module, apply_rotary_pos_emb, qk_norm, pass_sliding_window):
    attn_module.forward = types.MethodType(make_attention_forward(apply_rotary_pos_emb, qk_norm, pass_sliding_window),
                                           attn_module)
