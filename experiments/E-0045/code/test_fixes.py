"""E-0045 code-review-1 fix tests (CPU). Same script on both stacks:
  tf4cpu venv (torch 2.5.1 + transformers 4.51.3) -> the 4.x path (reference)
  tf5cpu venv (torch 2.11  + transformers 5.26.0) -> the 5.x port (run before the fixes: --tag pre, after: --tag post)
F1 HQQ prefill + flush (review item 1): tiny Qwen3 / Llama (fp32 weights, identical across stacks via the E-0045 equivalence
   weights), HQQ cache K 4-bit g32 / V 2-bit g32, residual 8. (a) explicit cache: prefill 40 tokens + 20 greedy single-token
   decode steps (flushes at the 4.x rule) -> logits per step + layer-0 dequantized quantized-cache + residual lengths;
   (b) generate(): 40-token prompt, 20 greedy new tokens, output_logits.
F2 no-cache forward with reset position_ids (review item 2): KIVI-converted tiny Qwen3 / Llama, use_cache=False,
   attention_mask=None, position_ids = [0..31, 0..31]; sdpa; plain and quant_kv_output. Control: contiguous ids.
F3 packed GEMV decode with flash_attention_2 + a left-padded 2-D mask (review item 3): one decode query, batch 2 (row 0 left-
   padded by 5, row 1 unpadded), kv 24 FP residual keys, bf16. 4.x: model-level update_causal_mask + forward_for_kivi_gemv;
   5.x: the 2-D mask from masking_utils.create_causal_mask(flash_attention_2) -> forward_for_kivi_gemv_tf5.
  python test_fixes.py --stack tf4|tf5 --tag ref|pre|post --out results/unit/fixes"""
import argparse, json, os, sys, traceback
from types import SimpleNamespace

SEARCH = '/login2-data/leesangjun/SJ/actquant/search_tf5'
sys.path.insert(0, SEARCH)
ap = argparse.ArgumentParser(); ap.add_argument('--stack', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import torch
import transformers
from transformers import Qwen3Config, LlamaConfig, AutoModelForCausalLM

torch.set_grad_enabled(False)
TF5 = int(transformers.__version__.split('.')[0]) >= 5
WDIR = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045/results/unit/equiv'  # E-0045 tiny weights (exec_2)
N_LAYER = 3
RES, ST = {}, {}


def cfg(arch, attn):
    common = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=N_LAYER, num_attention_heads=8,
                  num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if arch == 'qwen3':
        c = Qwen3Config(head_dim=64, rope_theta=1e6, **common)
    else:
        c = LlamaConfig(head_dim=32, rope_theta=5e5, **common,
                        rope_scaling=dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                          original_max_position_embeddings=512))
    c._attn_implementation = attn
    return c


def build(arch, attn='sdpa'):
    m = AutoModelForCausalLM.from_config(cfg(arch, attn), attn_implementation=attn, torch_dtype=torch.float32)
    sd = torch.load(os.path.join(WDIR, f'weights_{arch}.pt'))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all('rotary' in k for k in missing), (missing, unexpected)
    m.eval(); m.config.use_cache = False
    return m


def ids_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 512, (1, n), generator=g)


def run(name, fn):
    try:
        ST[name] = dict(ok=True, **(fn() or {}))
    except Exception as e:  # noqa: BLE001
        ST[name] = dict(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-1500:])
    print(name, json.dumps(ST[name])[:500], flush=True)


# ---------------- F1 HQQ ----------------
HQQ_R = 8


def hqq_dict():
    return {'backend': 'HQQ', 'k_bits': [4] * N_LAYER, 'v_bits': [2] * N_LAYER, 'k_group_size': [32] * N_LAYER,
            'v_group_size': [32] * N_LAYER, 'k_quant_scheme': 'channel', 'v_quant_scheme': 'token', 'residual_length': HQQ_R}


def _cpu_hqq_quantize(self, tensor, axis, nbits, q_group_size):
    """HQQCache.HQQQuantizedCache._quantize without the Quantizer.cuda() device move (CUDA-only); fp32 compute. Same
    patch on both stacks, so the cache logic under test (prefill / flush / K-V args) is the unchanged 4.x code."""
    qtensor, meta = self.quantizer.quantize(tensor, axis=axis, device='cpu', compute_dtype=torch.float32, nbits=nbits,
                                            group_size=q_group_size)
    meta["compute_dtype"] = torch.float32
    return qtensor, meta


import model.HQQCache as _HC
_HC.HQQQuantizedCache._quantize = _cpu_hqq_quantize


def hqq_model(arch):
    from model.replace import replace_kv_cache
    m = build(arch)
    replace_kv_cache(m, SimpleNamespace(eos_token_id=2), method='hqq', n_block=N_LAYER, residual_length=HQQ_R)
    m.generation_config.cache_config = hqq_dict()
    return m


def new_hqq_cache():
    if TF5:
        from model.tf5.caches import make_hqq_cache
        return make_hqq_cache(hqq_dict())
    from model.HQQCache import HQQQuantizedCache, QuantizedCacheConfig
    d = hqq_dict(); d.pop('backend')
    return HQQQuantizedCache(QuantizedCacheConfig(**d))


def fwd(m, ids, cache):
    return m(ids, cache=cache, use_cache=True) if TF5 else m(ids, past_key_values=cache, use_cache=True)


def f1_explicit(arch):
    def f():
        m = hqq_model(arch)
        ids = ids_of(40, 11)
        cache = new_hqq_cache()
        o = fwd(m, ids, cache)
        logits = [o.logits[:, -1].float()]
        nxt = o.logits[:, -1:].argmax(-1)
        res_lens, toks = [], []
        for _ in range(20):
            o = fwd(m, nxt, cache)
            logits.append(o.logits[:, -1].float()); toks.append(int(nxt))
            nxt = o.logits[:, -1:].argmax(-1)
            res_lens.append(int(cache.key_cache[0].shape[-2]) if cache.key_cache[0].dim() == 4 else -1)
        RES[f'F1/{arch}/explicit_logits'] = torch.stack(logits, 1)
        RES[f'F1/{arch}/explicit_tokens'] = torch.tensor(toks)
        RES[f'F1/{arch}/layer0_dequant_k'] = cache._dequantize(cache._quantized_key_cache[0]).float()
        RES[f'F1/{arch}/layer0_dequant_v'] = cache._dequantize(cache._quantized_value_cache[0]).float()
        return dict(cache=type(cache).__name__, seen=int(cache.get_seq_length(0)), residual_len_after_step=res_lens,
                    tokens=toks)
    return f


def f1_generate(arch):
    def f():
        m = hqq_model(arch)
        ids = ids_of(40, 12)
        g = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, min_new_tokens=20, do_sample=False,
                       num_beams=1, temperature=None, top_p=None, top_k=None, pad_token_id=0, eos_token_id=None,
                       return_dict_in_generate=True, output_logits=True)
        RES[f'F1/{arch}/gen_seq'] = g.sequences[0, 40:].clone()
        RES[f'F1/{arch}/gen_logits'] = torch.stack([x[0].float() for x in g.logits])
        pkv = getattr(g, 'past_key_values', None)
        return dict(cache=type(pkv).__name__, tokens=g.sequences[0, 40:].tolist())
    return f


# ---------------- F2 reset position_ids, no cache ----------------
def f2(arch, attn):
    def f():
        from model.replace import replace_kv_cache
        m = build(arch, attn)
        replace_kv_cache(m, SimpleNamespace(eos_token_id=2), method=['kivi'], n_block=N_LAYER, residual_length=32, sink=0)
        kc = m.config.kivi_config
        kc.k_bits = [2] * N_LAYER; kc.v_bits = [2] * N_LAYER; kc.k_group_size = [32] * N_LAYER; kc.v_group_size = [32] * N_LAYER
        ids = ids_of(64, 13)
        reset = torch.cat([torch.arange(32), torch.arange(32)]).unsqueeze(0)
        contig = torch.arange(64).unsqueeze(0)
        out = {}
        for qkv in (False, True):
            m.config.quant_kv_output = qkv
            for nm, pid in (('reset', reset), ('contig', contig), ('none', None)):
                k = f'F2/{arch}/{attn}/{"qkv" if qkv else "plain"}/{nm}'
                RES[k] = m(ids, position_ids=pid, attention_mask=None, use_cache=False).logits.float()
                out[k.split('/', 3)[-1]] = float(RES[k].abs().mean())
        m.config.quant_kv_output = False
        return dict(mean_abs_logit=out)
    return f


# ---------------- F3 packed GEMV decode, flash 2-D mask ----------------
class _Stub:
    def __init__(self, k, v, seen):
        self.key_states_quant_trans_cache = [None]; self.key_states_full_cache = [k]; self.key_scale_trans_cache = [None]
        self.key_mn_trans_cache = [None]; self.value_states_quant_cache = [None]; self.value_states_full_cache = [v]
        self.value_scale_cache = [None]; self.value_mn_cache = [None]; self._seen = seen
        self.is_compileable = False

    def lazy_update(self, layer_idx):
        pass

    def get_seq_length(self, layer_idx=0):
        return self._seen

    def get_mask_sizes(self, q, layer_idx=0):
        return self._seen + q, 0

    def get_query_offset(self, layer_idx=0):
        return self._seen


def f3():
    import model.kivi_utils as KU
    B, H, KVH, D, KV, PAD = 2, 4, 2, 16, 24, 5
    i = torch.arange(B * H * D, dtype=torch.float64).view(B, H, 1, D)
    q = torch.sin(0.37 * i + 0.1).to(torch.bfloat16)
    j = torch.arange(B * KVH * KV * D, dtype=torch.float64).view(B, KVH, KV, D)
    k = torch.cos(0.23 * j).to(torch.bfloat16)
    v = torch.sin(0.11 * j + 0.5).to(torch.bfloat16)
    mask2d = torch.ones(B, KV, dtype=torch.long); mask2d[0, :PAD] = 0            # generate's left-padded 0/1 mask
    kivi = SimpleNamespace(packing=True, k_group_size=[32], v_group_size=[32], k_bits=[2], v_bits=[2])
    mcfg = SimpleNamespace(_attn_implementation='flash_attention_2', kivi_config=kivi, is_causal=True)
    mod = SimpleNamespace(layer_idx=0, num_key_value_groups=H // KVH, config=mcfg)
    stub = _Stub(k, v, KV - 1)                                                   # model forward: past = KV-1, q = 1
    emb = torch.zeros(B, 1, 8, dtype=torch.bfloat16)
    if TF5:
        from transformers.masking_utils import create_causal_mask
        from model.tf5.attention import forward_for_kivi_gemv_tf5
        mk = create_causal_mask(config=mcfg, inputs_embeds=emb, attention_mask=mask2d, cache=stub,
                                position_ids=torch.full((B, 1), KV - 1))
        mk_info = dict(mask_at_attention=list(mk.shape) if mk is not None else None, dtype=str(mk.dtype) if mk is not None else None)
        out, w = forward_for_kivi_gemv_tf5(mod, q, None, None, mk, scaling=D ** -0.5, past_key_value=stub)
    else:
        mk = KU.update_causal_mask(mod, mask2d, emb, stub)                        # 4.x model forward (flash: 2-D -> 4-D)
        mk_info = dict(mask_at_attention=list(mk.shape), dtype=str(mk.dtype))
        out, w = KU.forward_for_kivi_gemv(mod, q, None, None, mk, scaling=D ** -0.5, past_key_value=stub)
    RES['F3/out'] = out.float(); RES['F3/w'] = w.float() if w is not None else torch.zeros(0)
    wp = float(w[0, :, 0, :PAD].float().sum(-1).mean()) if w is not None else None
    return dict(weight_on_padded_keys_row0_mean_over_heads=wp, **mk_info)


for arch in ('qwen3', 'llama'):
    run(f'F1_hqq_explicit_{arch}', f1_explicit(arch))
    run(f'F1_hqq_generate_{arch}', f1_generate(arch))
    for attn in ('sdpa',):  # the 4.x KIVI path has no 'eager' entry in ALL_ATTENTION_FUNCTIONS (KeyError)
        run(f'F2_reset_pos_{arch}_{attn}', f2(arch, attn))
run('F3_gemv_flash_2d_mask', f3)
info = dict(stack=a.stack, tag=a.tag, transformers=transformers.__version__, torch=torch.__version__, status=ST)
torch.save(RES, os.path.join(a.out, f'{a.stack}_{a.tag}.pt'))
json.dump(info, open(os.path.join(a.out, f'{a.stack}_{a.tag}.json'), 'w'), indent=1, default=str)
print('ALL_OK' if all(v['ok'] for v in ST.values()) else 'SOME_ERROR')
