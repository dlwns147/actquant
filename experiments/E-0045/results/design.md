# E-0045 design: porting the actquant KV path from transformers 4.51.3 to 5.26.0 (for Codex cross-review)

Scope: the KV path used by every search / verdict measurement (fake-quant KIVI + ThinK + attention sink + Hadamard KV rotation +
head-granular bits; sdpa), the packed KIVI GEMV path, HQQ, generation, and the evaluator's model build. Sources read: search_tf5
(= search/ at actquant b6866a6, `results/source_state.txt`) and the 5.26.0 wheel (`results/tf5_src/x/transformers`, sha256 2d004b7a…).
No port code exists yet. Port order (prereg): Qwen3, Llama-3.1, then the caches / ThinK / rotation those two need; mistral, qwen2,
gemma3 after.

## 0. What the 4.x code actually does (the behaviour to preserve)

| 4.x piece | what it does |
|---|---|
| `model/replace.py::replace_kv_cache` | sets `config.kivi_config` (KIVICacheConfig: per-layer k/v bits, group sizes, schemes, residual_length, packing, sink, ThinK dims), `config.kv_method`, `config.quant_kv_output`; per-architecture `convert_model_kivi`; clears `cache_implementation`; `convert_generation`; HQQ branch sets `generation_config.cache_config` instead. **Dispatch by isinstance of the model class.** |
| `model/qwen3_kivi.py`, `llama_kivi.py` (`replace_attention_forward`) | per-instance `types.MethodType` replacement of `XAttention.forward`: projections (+ q_norm/k_norm for Qwen3) → RoPE → ThinK keep-mask computation on the pre-residual part (packing=False) → `quant_kv_output` (fake-quant in the NO-cache path when `config.quant_kv_output`) → `past_key_value.update(k, v, layer_idx, cache_kwargs={sin, cos, cache_position, query_states, key_keep_mask, value_keep_mask})` → `attention_forward` picks `ALL_ATTENTION_FUNCTIONS[sdpa]` or `forward_for_kivi_gemv` (packing, decode) → `lazy_update` (FakeCache, decode: quantize the residual once it reaches residual_length). |
| same files (`replace_model_forward`) | replaces `XModel.forward`: creates `KIVIFakeCache` / `KIVIDynamicCache` when `use_cache` and none is passed, asserts the cache type, builds `cache_position`, calls `self._update_causal_mask` (bound from `_mask_compat.py` when transformers removed it), `update_causal_mask` (flash-attn + packing only), rotary, layer loop. |
| `model/KIVICache.py::KIVIFakeCache(DynamicCache)` | own per-layer lists (`key_states_quant_trans_cache`, `key_states_full_cache`, value equivalents, keep masks); `update`: layer 0 decides prefill / stride / decode and bumps `_seen_tokens`. **Prefill returns the FP K/V** (attention of the prefill itself is unquantized), stores fake-quantized `[:T - T%R]` K (channel scheme, sink excluded via `_fake_quant_k_excl_sink`, ThinK mask before+after) and `[:T-R]` V (token scheme, sink restored by overwrite); decode appends FP to the residual and returns `cat(quant, full)`; `lazy_update` quantizes a full residual after that token's attention; stride (`KV_STRIDE_KEEP=1` default) keeps the chunk's own keys FP. `get_seq_length(l) = _seen_tokens` (l==0) else `_seen_tokens-1`. |
| `KIVIDynamicCache(DynamicCache)` (packing) | same split but packed with Triton (`triton_quantize_and_pack_along_last_dim`), K stored **transposed** and **mean-centered** (`km`, subtracted **in place** from `key_states`, softmax-invariant), sink kept FP at the front (rounded up to residual_length); decode uses `forward_for_kivi_gemv` (`cuda_bmm_fA_qB_outer` on packed K/V + FP residual + sink, softmax in fp32). |
| `model/kivi_utils.py` | `quant_kv_output` (residual-aware fake quant for the single-shot no-cache path, + ThinK masking), `attention_forward` (dispatch), `forward_for_kivi_gemv`, `lazy_update`, `update_causal_mask`. Imports `eager_attention_forward` from Llama and `ALL_ATTENTION_FUNCTIONS`. |
| `quant/kivi_utils/new_pack.py::fake_quant` | **the single numeric hook** for every KV fake quantization (CLAUDE.md); `model/kv_rotation.py` and `model/head_bits.py` re-bind the NAME `fake_quant` in `model.kivi_utils`, `model.KIVICache`, the converters and `new_pack`. |
| `model/kv_rotation.py` | `fake_quant_rot(x) = unrot(fake_quant(rot(x)))` (Hadamard 128, per-layer on/off via forward pre/post hooks on modules with `layer_idx` and `o_proj`); default ON in search / post_search. |
| `model/head_bits.py` | per-KV-head bits by broadcasting a bits tensor inside `fake_quant`. |
| `model/HQQCache.py` | copy of 4.x `QuantizedCache` / `HQQQuantizedCache` with per-layer bits / group sizes, registered via `QUANT_BACKEND_CLASSES_MAPPING['HQQ']`. |
| `model/generation.py::convert_generation` | copy of 4.x `_prepare_cache_for_generation` that instantiates the KIVI cache for `generate()`. |
| `model/_mask_compat.py` | 4.50's `_update_causal_mask` bound onto the model when absent (4.57). |
| evaluator / `utils/func.get_hfmodel` | `AutoModelForCausalLM.from_pretrained(torch_dtype=dtype, attn_implementation='sdpa', use_cache=False, rope_scaling=… when ROPE_YARN)`; `config.use_cache=False`; `replace_kv_cache(...)` then `apply_kv(arch)` sets bits / groups / ThinK dims / head bits / rotation per arch. JSD / PPL: one forward without cache (fake-quant via `quant_kv_output`) or prompt-prefill + strided chunks with `use_cache=True` (`utils/eval.py` 170-215, reads `out.past_key_values`). |

Measured configs of (B): `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals` = AWQ weights
+ KIVI (k/v 2-4 bit, g128, R=128) + ThinK + **sink 8** + rotation (pipeline default) → every hook above except packing / HQQ is on
the measured path.

## 1. transformers 5.26 facts that drive the design

1. Attention forward signature: `forward(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs)`;
   `past_key_value(s)` is renamed `cache` (deprecated alias until 5.40 via `@deprecate_kwarg`; outputs carry `.cache` with a
   `past_key_values` property alias in `utils/generic.py`). No `cache_position` anywhere.
2. `cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)` — the cache gets the layer's FlashAttention kwargs,
   **not** `sin/cos/cache_position/query_states`. Anything ThinK needs must still come from a patched attention forward.
3. `Cache` is a container of per-layer `CacheLayerMixin` objects (`DynamicLayer`: `keys`/`values`, `lazy_initialization`,
   `update`, `get_seq_length`, `get_mask_sizes(q_len) -> (kv_len, kv_offset)`, `get_max_length`, `crop`, `reset`, batch ops).
   `Cache.update` dispatches to `self.layers[layer_idx].update(...)`; `layer_class_to_replicate` creates layers lazily.
   The model asks the cache: `get_seq_length()` (position ids), `get_query_offset(l)`, `get_mask_sizes(q_len, l)`,
   `is_sliding / is_linear / is_dummy / is_compileable` (mask creation). A cache that does not implement these per layer breaks
   mask creation.
4. Masks: `XModel.forward` builds them once with `masking_utils.create_causal_mask(config, inputs_embeds, attention_mask, cache,
   position_ids)` (no `_update_causal_mask`). With sdpa and no padding it returns None (is_causal skip) only when the cache reports
   q_len == kv_len.
5. Cache creation: `XModel.forward` hard-codes `cache = DynamicCache(config=self.config)` when `use_cache` and none passed;
   `generate()` builds the cache in `_prepare_cache_for_generation(generation_config, model_kwargs, generation_mode, batch_size,
   max_cache_length)` unless the caller passes `cache=` (then marked user-defined).
6. Attention dispatch: `ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)`;
   `AttentionInterface.register(name, fn)` adds a named implementation (masks use `ALL_MASK_ATTENTION_FUNCTIONS`, keyed by the same
   name).
7. **sdpa differs from 4.51.3**: 4.51 always `repeat_kv` + `.contiguous()` + SDPA(is_causal = q>1 and mask None). 5.26:
   (a) GQA via `enable_gqa=True` when mask is None and head_dim ≤ 256 (no repeat_kv); (b) for q_len==1 with a mask: `pack_gqa`
   reshapes the query to (B, n_kv, n_rep, D) instead of repeat_kv; (c) if is_causal and mask None and kv_len > q_len it **slices
   key/value to the first q_len positions**. (a)/(b) change the SDPA kernel and reduction order → bf16-level differences; (c) is a
   silent-truncation hazard if our cache misreports its length (mask skipped while K/V include cached tokens).
8. `@use_kernel_forward_from_hub("RMSNorm")`, `("rotary_pos_emb")`, `@use_kernelized_func`: `kernels` is a hard dependency of
   5.26, but the hub forward only replaces the Python forward after `model.kernelize()` / `use_kernels=True`; we never call them.
   Must be asserted at load (see §4).
9. RoPE: `config.rope_parameters` (`rope_type`, `rope_theta`); cos/sin computed in fp32 then cast to the activation dtype (same as
   4.51). `rope_scaling` is still accepted on configs (BC setter) — to be checked for the ROPE_YARN path of `get_hfmodel`.
10. Removed names the 4.x converters import: `QWEN3_INPUTS_DOCSTRING`, `_CONFIG_FOR_DOC`/`LLAMA_*_DOCSTRING` (already guarded),
    `CacheConfig` (shimmed), `QUANT_BACKEND_CLASSES_MAPPING` / `NEED_SETUP_CACHE_CLASSES_MAPPING` (shimmed), `DynamicCache._seen_tokens`
    semantics (the 4.x classes keep their own). `from_pretrained(torch_dtype=)` still accepted for BC (`dtype=` is the new name).
11. Present and unchanged in meaning: `eager_attention_forward` (Qwen3 / Llama), `repeat_kv`, `apply_rotary_pos_emb`,
    q/k/v/o_proj + q_norm/k_norm module names (AWQ hooks by name keep working), `modeling_attn_mask_utils`, `utils.deprecation`.

## 2. Hook-by-hook mapping

| # | 4.x hook | 5.26 equivalent | planned file (all new, under `model/tf5/`) | numerics risk |
|---|---|---|---|---|
| H1 | `replace_attention_forward` (MethodType on each `XAttention`) | keep the same mechanism: per-instance forward with the 5.26 signature (`cache=`, `**kwargs`), body = HF 5.26 body + the KIVI insertions at the same points (ThinK keep masks before `quant_kv_output`, `quant_kv_output`, `cache.update(k, v, layer_idx, kwargs={..., 'query_states':…, 'key_keep_mask':…, 'value_keep_mask':…})`, dispatch, `lazy_update`). Projections / norms / RoPE are called through the module's own submodules and the 5.26 `apply_rotary_pos_emb` so they stay byte-for-byte HF 5.26. | `model/tf5/qwen3.py`, `model/tf5/llama.py` (one `convert_model_kivi(model)` each; shared body in `model/tf5/attention.py` with an `qk_norm` switch) | none beyond §1.7 if the attention call is the same function |
| H2 | `replace_model_forward` (whole `XModel.forward` copy) | **thin wrapper** instead of a copy: `wrapped(*a, cache=None, use_cache=None, **kw)`: if `use_cache` (or config.use_cache) and `cache is None` → `cache = make_kivi_cache(config)`; assert cache type ∈ {KIVIFake, KIVIPacked}; assert `not config.quant_kv_output` when a cache is used; call the original 5.26 forward. Masks / position ids / rotary stay HF code. | `model/tf5/model_wrap.py` | mask: depends on H3's `get_mask_sizes`; positions: on `get_seq_length()` (must equal total cached tokens) |
| H3 | `KIVIFakeCache(DynamicCache)` with own lists | `KIVIFakeCache(Cache)` whose layers are `KIVIFakeLayer(DynamicLayer)` (one per decoder layer, built from `config.num_hidden_layers`, so `is_sliding`/`is_linear`/`is_dummy` work). Layer state = `k_quant, k_full, v_quant, v_full, key_keep_mask, value_keep_mask, cumulative_length`. Prefill / decode / stride / lazy_update / sink / ThinK bodies **moved verbatim** from the 4.x class (same tensor ops, same order). Prefill/decode/stride decision moves from "layer 0 sets a flag for all layers" to per-layer (`not is_initialized` → prefill; q_len>1 → stride; else decode) — same outcome for every layer. `get_seq_length()` = `cumulative_length` of the layer (fixes the 4.x `_seen_tokens-1` hack, which only fed the old `_update_causal_mask`); `get_mask_sizes(q) = (cumulative_length + q, 0)`. `lazy_update(layer_idx)` stays a cache method called from H1. | `model/tf5/kivi_cache.py` | the moved bodies call the same `fake_quant` name (rebinding, §H7); mask sizes now exact → for prefill (no past) identical to 4.x (None mask, is_causal); decode q_len 1 → 4.x sdpa got mask None, 5.26 gets None too (q_len==1: no causal mask needed) but uses `enable_gqa` (§1.7a) |
| H4 | `KIVIDynamicCache` (packing) | `KIVIPackedCache(Cache)` + `KIVIPackedLayer(DynamicLayer)`; same bodies (Triton pack, transposed K, km centering, sink, ThinK pruning); **replace the in-place `key_states -= km`** by an explicit `key_states = key_states - km` returned from `update` (5.26 may keep references to the projected key tensor elsewhere, e.g. output recorders; in-place edits are a hidden coupling). `forward_for_kivi_gemv` reads the layer object instead of 8 parallel lists. Not on the measured path; ported after H3. | `model/tf5/kivi_cache.py`, `model/tf5/kivi_attention.py` | packed path is compared to itself (old vs new) only; GEMV kernels are the same .cu built for the new torch (check job) |
| H5 | `attention_forward` dispatch + `forward_for_kivi_gemv` | keep a Python dispatch inside H1 (prefill / stride / FakeCache decode → the standard interface; packed decode → `forward_for_kivi_gemv`). The standard interface is obtained via `ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)`. **Decision for review**: register an `actquant_sdpa` implementation (`AttentionInterface.register` + the matching mask function) that reproduces 4.51.3's sdpa exactly (repeat_kv + contiguous + is_causal rule) and use it by default on the 5.x path, so §1.7 (a)/(b) cannot move numbers; HF's own 5.26 `sdpa` stays selectable by flag (`ACTQUANT_TF5_ATTN=hf_sdpa`) to measure the difference. | `model/tf5/attention.py` | this is THE main controllable source of old-vs-new drift; FP16 sanity row measures it |
| H6 | `quant_kv_output` (no-cache single forward, used by JSD / PPL scoring with `use_cache=False`) | unchanged function (pure tensor code); imported into `model/tf5/attention.py` from `model.kivi_utils`? **No**: `model/kivi_utils.py` imports `transformers.models.llama.modeling_llama.eager_attention_forward` and `model.KIVICache` (4.x classes); importing it under 5.26 pulls the 4.x cache classes. Plan: move nothing; `model/tf5/kivi_ops.py` re-exports `quant_kv_output`, `_repeat_kv_bool_mask`, ThinK pruners by importing the 4.x modules **only if they import cleanly under 5.26** (they do apart from the converters: KIVICache.py only needs DynamicCache + the CacheConfig shim). If they do not, the functions are copied verbatim and `kv_rotation._MODULES` gets the new module names (H7). | `model/tf5/kivi_ops.py` | none if the same function objects are used; a copy must be rebound by rotation / head_bits too |
| H7 | `fake_quant` name rebinding by `kv_rotation.enable_kv_rotation` / `head_bits.enable` (`_MODULES` list) | 5.x modules that call `fake_quant` must (a) import it as a module-global NAME `fake_quant` and (b) be listed in `kv_rotation._MODULES` and `head_bits.enable`. Changing `kv_rotation.py` / `head_bits.py` is editing shared 4.x files → **not allowed** (byte-identical rule). Plan: the tf5 modules call `new_pack.fake_quant` **through the module attribute at call time** (`from quant.kivi_utils import new_pack as _np; _np.fake_quant(...)`), which `enable_kv_rotation` already rebinds (`new_pack.fake_quant = _rotated_fake_quant`); head_bits rebinding of `new_pack` is not done by `head_bits.enable` (it rebinds `model.kivi_utils` / `model.KIVICache` only) → the tf5 cache imports `fake_quant` via `model.KIVICache` module attribute at call time (`import model.KIVICache as _kc; _kc.fake_quant(...)`), which both rotation and head_bits rebind. One helper `_fq()` returns that attribute. | `model/tf5/kivi_ops.py` | if a call site bypasses the helper, rotation / head bits silently turn off → unit test: enable rotation, count calls through `_rotated_fake_quant` per forward, old vs new |
| H8 | `set_layer_rotation` (pre/post forward hooks on modules with `layer_idx` and `o_proj`) | 5.26 `XAttention` still has `layer_idx` and `o_proj` → works unchanged; the layer index is set by the pre-hook of the patched attention forward (hooks fire on `module(...)`, MethodType forward included). | none | none |
| H9 | `_mask_compat.py` / `update_causal_mask` | dropped on the 5.x path (masks from `create_causal_mask`; flash-attn + packing 4D mask case: not used). | none | padding masks (json_kv batch 1, no padding) unaffected |
| H10 | `convert_generation` (`_prepare_cache_for_generation` copy) | override on the instance: `model._prepare_cache_for_generation = MethodType(f)` where `f` calls the original first only when KIVI is off, else puts `make_kivi_cache(config)` into `model_kwargs['cache']`. `generate()` loop, logits processors, stopping unchanged HF 5.26 code. Greedy json_kv (B) goes through this. | `model/tf5/generation.py` | 5.26 `generate` may differ from 4.51 in default generation_config handling (e.g. `do_sample` from the model's generation_config: Qwen3 ships `do_sample=True, temperature 0.6`!) → force `do_sample=False, temperature=None, top_p=None, top_k=None` in the (B) script for both stacks |
| H11 | `HQQCache.py` + `QUANT_BACKEND_CLASSES_MAPPING['HQQ']` | `HQQKVLayer(QuantizedLayer)` per layer with per-layer `nbits` / `q_group_size` / axis from `generation_config.cache_config`, in a `Cache(layers=[...])`; created by H10. | `model/tf5/hqq_cache.py` | the image has the newest `hqq` (requirements pin 0.2.2); HQQ numerics may differ from the old image → HQQ is outside (B); ported last |
| H12 | `replace.py::replace_kv_cache` dispatch | **one switch point**: at the top of `model/replace.py`, `TF5 = version.parse(transformers.__version__).major >= 5`; when TF5, `replace_kv_cache` / `set_cache_config` are re-exported from `model/tf5/replace.py` and the 4.x body (unchanged bytes) is never reached. That requires adding ~4 lines to `model/replace.py` → it is no longer byte-identical. Alternative that keeps it byte-identical: `model/__init__.py` (empty today) does the swap. Both edit an existing file; **review question**: which file is the sanctioned "one dispatch point" (prereg names `model/replace.py` and the evaluator's model-build path). Proposal: `model/replace.py` gets one guarded import block at the top (`if TF5: from .tf5.replace import replace_kv_cache, set_cache_config` + early module end via `else:` wrapping is impossible in Python without re-indenting → instead the 4.x functions are renamed?). Cleanest byte-preserving form: rename nothing; put the guarded block at the **end** of `model/replace.py` (`if TF5: from .tf5.replace import replace_kv_cache, set_cache_config  # noqa: F811`), and guard the 4.x top-level imports that fail under 5.x (none fail today: llama/mistral/qwen2 classes import fine; Gemma3/Qwen3 already try/except). | `model/replace.py` (+3 lines at end), `model/tf5/replace.py` | none |
| H13 | evaluator model build (`get_hfmodel`) | `from_pretrained(dtype=…)` on TF5 (torch_dtype still BC), `attn_implementation='sdpa'` → on TF5 `'actquant_sdpa'` after registration (H5); ROPE_YARN: pass `rope_parameters` on TF5. Change lives in `utils/func.py::get_hfmodel` behind the same `TF5` flag (import from `model/tf5/__init__.py`). `use_cache=False` in `from_pretrained` kwargs: OK in 5.26. Assert after load: `type(model.model.norm).forward is Qwen3RMSNorm.forward` original (no hub kernel) and `model.config._attn_implementation`. | `utils/func.py` (guarded lines), `model/tf5/__init__.py` | dtype resolution `'auto'` (bf16 for both models) — recorded per run |
| H14 | eval loops read `out.past_key_values` and pass `past_key_values=` | 5.26 keeps both aliases (deprecation warning only, removal 5.40) → no change now; a later cleanup can switch to `cache=`. | none | none |

## 3. Places where old vs new can differ numerically (what the sanity / (B) rows will see)

1. **SDPA call** (§1.7): GQA handling (`enable_gqa` vs repeat_kv), `pack_gqa` for decode, `.contiguous()` → kernel choice
   (flash / mem-efficient / cuDNN in torch 2.11 vs 2.5.1). Torch 2.11 SDPA kernel selection itself differs from 2.5.1 (cuDNN
   attention backend availability) even with identical calls → `actquant_sdpa` removes the transformers part only; the torch part
   is what the FP16 tolerance (top-1 ≥ 99.5 %, mean |Δ log p| ≤ 0.01) measures. If FP16 fails, the next check pins the backend
   (`torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION])`) on both stacks.
2. **Rotary**: same formula and dtype path; `rope_parameters` vs `rope_scaling` for Llama-3.1 (`rope_type='llama3'`): verify
   `inv_freq` equality old vs new at load (unit test, exact).
3. **RMSNorm**: same Python code; risk only if hub kernels activate (§1.8) → assert.
4. **Cache layout**: K/V layout (B, n_kv, T, D) unchanged; the packed path's K stays transposed. Per-layer prefill detection
   replaces the layer-0 flag: identical for full-model forwards; differs only if a forward skips layers (none here).
5. **fake_quant call sites**: identical function objects through the H7 helper; the residual split (`T % R`, `T-R`), sink
   rounding (K: up to k_group_size; packed: up to R) and ThinK mask-before-and-after moved verbatim → bitwise-equal K/V for the
   same inputs (unit test: feed the same random K/V/Q through 4.x `KIVIFakeCache.update` and 5.x `KIVIFakeLayer.update` in one
   process? not possible — different transformers versions. Instead: dump per-layer cache tensors for one window on both images and
   compare offline, max |Δ| = 0 expected given equal inputs; with model drift, compare at layer 0 where inputs are equal).
6. **Residual length / lazy_update timing**: unchanged (called from H1 after attention). Position ids now from
   `cache.get_seq_length()` = exact count (4.x: `cache_position` from `_seen_tokens`, same number).
7. **Attention sink** (sk8 on all (B) Qwen3 configs): FakeCache: K sink excluded from groups (rounded up to g128), V restored by
   overwrite — moved verbatim; position-aware `_sink_n` uses the layer's committed quant length (per-layer state in 5.x, same value).
8. **Mask**: 4.x Qwen3 path called `_update_causal_mask` (sdpa → None for unpadded prefill); 5.26 `create_causal_mask` → None for
   unpadded prefill as long as `get_mask_sizes` returns (q, 0) on an empty cache. Stride chunks (prefill_prompt mode): 4.x built a 4D
   mask from `_seen_tokens`; 5.26 builds it from `get_mask_sizes` → must be (past + q). Unit check: mask shape and the
   `kv_length > q_length` truncation branch never fires with a non-None cache.
9. **Generation defaults**: Qwen3's shipped generation_config samples; both stacks must force greedy (H10).
10. **Weights**: AWQ fake-quant runs on module names / Linear weights (unchanged); `from_pretrained` in 5.26 may load with a
    different `low_cpu_mem_usage` / weight-conversion path but the tensors are the same safetensors → checked by FP16 row.
11. **Library versions**: torch 2.11 vs 2.5.1 matmul (cuBLAS / cuBLASLt heuristics) and Triton 3.x kernels used by
    `triton_quantize_and_pack_along_last_dim` (packed path only; fake path is pure torch).

## 4. Version dispatch (one switch point) and layout

```
model/tf5/__init__.py      TF5 = transformers major >= 5; register 'actquant_sdpa'; assert_no_hub_kernels(model)
model/tf5/replace.py       replace_kv_cache / set_cache_config with the 4.x signature; dispatch by model class:
                           Qwen3ForCausalLM -> tf5.qwen3, LlamaForCausalLM -> tf5.llama (later: mistral, qwen2, gemma3)
model/tf5/attention.py     patched attention forward (H1), dispatch (H5), actquant_sdpa (4.51.3 sdpa semantics)
model/tf5/model_wrap.py    XModel.forward wrapper (H2)
model/tf5/kivi_cache.py    KIVIFakeCache/Layer, KIVIPackedCache/Layer (H3, H4)
model/tf5/kivi_ops.py      fake-quant helper resolved at call time (H7), ThinK pruners / quant_kv_output re-export (H6)
model/tf5/generation.py    _prepare_cache_for_generation override (H10)
model/tf5/hqq_cache.py     per-layer HQQ layers (H11)
model/tf5/qwen3.py, llama.py  convert_model_kivi(model)
model/replace.py           +3 lines at the end: `if TF5: from .tf5.replace import replace_kv_cache, set_cache_config`
utils/func.py              get_hfmodel: guarded dtype= / attn_implementation / rope_parameters (TF5 only)
```
The 4.x modules stay byte-identical except `model/replace.py` (3 appended lines) and `utils/func.py` (guarded lines in
`get_hfmodel`); on the old image `TF5` is False and those lines are no-ops, so the same tree runs on both images. Every script
prints `transformers.__version__`, `TF5`, `config._attn_implementation` at start.

## 5. Tests planned before (B)

- unit (new image, CPU/GPU, no model): KIVIFakeLayer prefill/decode/stride/lazy_update on random K/V vs a frozen copy of the 4.x
  method bodies (pure tensor functions extracted into the test) — bitwise; sink 0 / 8 / 130; ThinK on/off; R ∈ {0, 128}.
- rotation / head-bits rebinding reaches every 5.x call site (call counter).
- mask: `create_causal_mask` with the KIVI cache for prefill, stride chunk, decode → shapes; truncation branch never taken.
- old vs new, one window (L40S, Qwen3-8B FP16): logits JSD, top-1 agreement, per-layer K/V of layer 0 bitwise.
- `inv_freq` old vs new (Llama-3.1 llama3 rope), RMSNorm forward identity, `_attn_implementation`.

## 6. Open questions for the Codex review

1. Default attention on the 5.x path: `actquant_sdpa` (4.51.3 semantics) vs HF 5.26 `sdpa`. Proposal: actquant_sdpa for
   comparability; HF sdpa measured as a side row.
2. One switch point: append to `model/replace.py` (+3 lines) vs a new `model/tf5/` entry that callers import (would require
   changing every caller). The prereg allows `model/replace.py` and the evaluator model build as dispatch points.
3. H7: resolve `fake_quant` at call time via `model.KIVICache` module attribute (picked up by both rotation and head_bits without
   editing them) — acceptable coupling, or should `kv_rotation._MODULES` be extended (edits a shared file)?
4. H3: should the tf5 caches subclass `DynamicLayer` (gets `crop` / batch ops that would be wrong for the split state) or
   `CacheLayerMixin` directly with those ops raising NotImplementedError as in 4.x? Proposal: `CacheLayerMixin` + explicit raises.
5. The in-place `key_states -= km` in the packed path (H4): keep bit-exact in-place semantics or return a new tensor?
