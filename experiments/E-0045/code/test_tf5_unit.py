"""E-0045 unit tests of the transformers-5 port that need no GPU (tf5cpu venv). Writes results/unit/unit_tf5.json.
T1 import of every module the evaluator path needs under 5.26 (+ model.replace selects model.tf5).
T2 review correction 3: one packed-decode query, equal logits for a visible and a padded key -> the padded key gets zero
   softmax weight through forward_for_kivi_gemv_tf5 (and the unconverted boolean mask gives it weight 0.5: the bug).
T3 sdpa 4.51.3: boolean mask == the equivalent additive mask (bitwise); vs transformers 5.26 sdpa (max abs diff recorded).
T4 mask sizes / stride mask: create_causal_mask with a TF5KIVIFakeCache after prefill -> 4-D mask (1,1,q,past+q), None for decode.
T5 review correction 2: TF5 HQQ cache: separate K / V quantizer args at prefill and flush; the flush happens exactly when the
   residual (4-D) length + 1 >= R (4.x rule), never on the 5.x residual + incoming >= R rule.
T6 kv_rotation / head_bits rebinding reaches the 5.x path (counts calls of the rebound fake_quant in one forward)."""
import json, os, sys, traceback
sys.path.insert(0, '/login2-data/leesangjun/SJ/actquant/search_tf5')
import torch
torch.set_grad_enabled(False)
R = {}


def run(name, fn):
    try:
        R[name] = dict(ok=True, **(fn() or {}))
    except Exception as e:  # noqa: BLE001
        R[name] = dict(ok=False, error=repr(e), tb=traceback.format_exc()[-1500:])
    print(name, json.dumps(R[name])[:600], flush=True)


def t1():
    import importlib
    mods = ['model.replace', 'model.tf5', 'model.tf5.caches', 'model.tf5.attention', 'model.tf5.convert', 'model.KIVICache',
            'model.kivi_utils', 'model.HQQCache', 'model.kv_rotation', 'model.head_bits', 'model.llama_kivi', 'model.qwen3_kivi',
            'model.generation', 'utils.func', 'utils.eval', 'utils.data', 'quant.model', 'quant.awq_table', 'evaluator']
    st = {}
    for m in mods:
        try:
            importlib.import_module(m); st[m] = 'ok'
        except Exception as e:  # noqa: BLE001
            st[m] = repr(e)[:200]
    import model.replace as mr
    st['model.replace.TF5'] = mr.TF5
    st['replace_kv_cache.__module__'] = mr.replace_kv_cache.__module__
    need = ['model.replace', 'model.tf5', 'model.KIVICache', 'model.kivi_utils', 'model.HQQCache', 'model.kv_rotation', 'model.head_bits']
    assert all(st[m] == 'ok' for m in need), st
    assert mr.replace_kv_cache.__module__ == 'model.tf5.replace'
    return dict(imports=st)


class _Stub:  # minimal packed-cache state for forward_for_kivi_gemv: no quantized part, 2 FP residual keys
    def __init__(self, k, v):
        self.key_states_quant_trans_cache = [None]; self.key_states_full_cache = [k]; self.key_scale_trans_cache = [None]
        self.key_mn_trans_cache = [None]; self.value_states_quant_cache = [None]; self.value_states_full_cache = [v]
        self.value_scale_cache = [None]; self.value_mn_cache = [None]

    def lazy_update(self, layer_idx):
        pass


def t2():
    from types import SimpleNamespace
    import model.kivi_utils as KU
    from model.tf5.attention import forward_for_kivi_gemv_tf5
    D = 8
    mod = SimpleNamespace(layer_idx=0, num_key_value_groups=1,
                          config=SimpleNamespace(kivi_config=SimpleNamespace(k_group_size=[32], v_group_size=[32], k_bits=[2], v_bits=[2])))
    q = torch.ones(1, 1, 1, D, dtype=torch.bfloat16)
    k = torch.ones(1, 1, 2, D, dtype=torch.bfloat16)           # equal logits for both keys
    v = torch.stack([torch.zeros(D), torch.ones(D)]).view(1, 1, 2, D).to(torch.bfloat16)   # visible key -> 0, padded -> 1
    mask = torch.tensor([True, False]).view(1, 1, 1, 2)         # 5.x boolean: key 0 visible, key 1 padded
    out, w = forward_for_kivi_gemv_tf5(mod, q, None, None, mask, scaling=1.0, past_key_value=_Stub(k, v))
    out_bug, w_bug = KU.forward_for_kivi_gemv(mod, q, None, None, mask, scaling=1.0, past_key_value=_Stub(k, v))
    add = torch.zeros(1, 1, 1, 2, dtype=torch.bfloat16); add[..., 1] = torch.finfo(torch.bfloat16).min
    out_add, w_add = KU.forward_for_kivi_gemv(mod, q, None, None, add, scaling=1.0, past_key_value=_Stub(k, v))
    r = dict(w_padded_converted=float(w[0, 0, 0, 1]), w_visible_converted=float(w[0, 0, 0, 0]),
             w_padded_unconverted_bool=float(w_bug[0, 0, 0, 1]), out_converted=float(out.float().abs().max()),
             equal_to_4x_additive=bool(torch.equal(out, out_add) and torch.equal(w, w_add)))
    assert r['w_padded_converted'] == 0.0 and r['w_visible_converted'] == 1.0 and r['equal_to_4x_additive']
    assert r['w_padded_unconverted_bool'] > 0.1   # documents the hazard the conversion removes
    return r


def t3():
    from types import SimpleNamespace
    from model.tf5.attention import sdpa_attention_forward_451, to_additive_mask
    import model.tf5.attention as A
    torch.manual_seed(0)
    mod = SimpleNamespace(num_key_value_groups=4)
    q = torch.randn(1, 8, 5, 64, dtype=torch.bfloat16); k = torch.randn(1, 2, 12, 64, dtype=torch.bfloat16); v = torch.randn_like(k)
    mb = torch.ones(1, 1, 5, 12, dtype=torch.bool).tril(7)   # stride-like causal mask (past 7)
    o_b, _ = sdpa_attention_forward_451(mod, q, k, v, mb, scaling=0.125)
    o_a, _ = sdpa_attention_forward_451(mod, q, k, v, to_additive_mask(mb, q.dtype), scaling=0.125)
    o_hf, _ = A.HF_SDPA(mod, q, k, v, mb, scaling=0.125)
    q1 = q[:, :, :1]; o1, _ = sdpa_attention_forward_451(mod, q1, k, v, None, scaling=0.125)
    o1hf, _ = A.HF_SDPA(mod, q1, k, v, None, scaling=0.125)
    r = dict(bool_eq_additive=bool(torch.equal(o_b, o_a)), max_abs_vs_hf_sdpa_masked=float((o_b.float() - o_hf.float()).abs().max()),
             max_abs_vs_hf_sdpa_decode=float((o1.float() - o1hf.float()).abs().max()))
    assert r['bool_eq_additive']
    return r


def _tiny_qwen3():
    from transformers import Qwen3Config, AutoModelForCausalLM
    c = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=32, max_position_embeddings=2048, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(c, attn_implementation='sdpa', dtype=torch.float32).eval()
    m.config.use_cache = False
    return m


def _kivi(m):
    from types import SimpleNamespace
    from model.replace import replace_kv_cache
    replace_kv_cache(m, SimpleNamespace(eos_token_id=2), method=['kivi'], n_block=2, residual_length=32, sink=0)
    kc = m.config.kivi_config; kc.k_bits = [2, 2]; kc.v_bits = [2, 2]; kc.k_group_size = [32, 32]; kc.v_group_size = [32, 32]
    return m


def t4():
    from transformers.masking_utils import create_causal_mask
    m = _kivi(_tiny_qwen3())
    from model.tf5.caches import make_kivi_cache
    cache = make_kivi_cache(m.config)
    ids = torch.randint(3, 256, (1, 100))
    m(ids[:, :80], cache=cache, use_cache=True)
    emb = m.model.embed_tokens(ids[:, 80:])
    pos = torch.arange(80, 100).unsqueeze(0)
    mk = create_causal_mask(config=m.config, inputs_embeds=emb, attention_mask=None, cache=cache, position_ids=pos)
    mk1 = create_causal_mask(config=m.config, inputs_embeds=emb[:, :1], attention_mask=None, cache=cache, position_ids=pos[:, :1])
    r = dict(seen=cache.get_seq_length(), mask_sizes=list(cache.get_mask_sizes(20, 0)), stride_mask_shape=list(mk.shape) if mk is not None else None,
             stride_mask_dtype=str(mk.dtype) if mk is not None else None, stride_mask_rowsum=mk[0, 0].sum(-1).tolist() if mk is not None else None,
             decode_mask_is_none=mk1 is None)
    assert r['seen'] == 80 and r['mask_sizes'] == [100, 0] and r['stride_mask_shape'] == [1, 1, 20, 100]
    assert r['stride_mask_rowsum'] == list(range(81, 101)) and r['decode_mask_is_none']
    return r


def t5():
    from model.tf5.caches import _hqq_class
    from model.HQQCache import QuantizedCacheConfig
    calls = []

    class Rec(_hqq_class()):
        def _quantize(self, tensor, axis, nbits, q_group_size):
            calls.append(dict(T=int(tensor.shape[-2]), axis=axis, nbits=nbits, gs=q_group_size)); return tensor.clone()

        def _dequantize(self, q):
            return q

    Rn = 8
    c = Rec(QuantizedCacheConfig(k_bits=[2], v_bits=[4], k_group_size=[64], v_group_size=[32], k_quant_scheme='channel',
                                 v_quant_scheme='token', residual_length=Rn, device='cpu'))
    k = torch.randn(1, 2, 5, 16); c.update(k, k.clone(), 0)
    events = []
    # 4.x rule, computed independently: flush before appending when the stored residual (4-D) has len r with r + 1 >= R
    r_len = 0
    steps = [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1]  # step 6: residual 6 + 2 tokens (R=8): 4.x keeps FP, 5.x would flush
    for i, n in enumerate(steps):
        before = len(calls)
        c.update(torch.randn(1, 2, n, 16), torch.randn(1, 2, n, 16), 0)
        flushed = len(calls) > before
        events.append(dict(step=i, n=n, residual_before=r_len, flushed=flushed))
        r_len = 0 if flushed else r_len + n
    exp = []
    rl, dim4 = 0, False
    for i, n in enumerate(steps):
        f = dim4 and rl + 1 >= Rn
        exp.append(f); rl = 0 if f else rl + n; dim4 = True if not f else False
        # after a flush 4.x stores torch.zeros(0) (1-D): the next step cannot flush (dim()==4 fails), as at prefill
    got = [e['flushed'] for e in events]
    kv_args = [(x['axis'], x['nbits'], x['gs']) for x in calls]
    r = dict(events=events, expected_4x=exp, flush_matches_4x=got == exp, quantizer_args=kv_args[:4],
             five_x_rule_would_flush_at=[i for i, e in enumerate(events) if e['residual_before'] + e['n'] >= Rn])
    assert got == exp and kv_args[0] == (1, 2, 64) and kv_args[1] == (0, 4, 32)
    return r


def t6():
    import model.kv_rotation as KR
    import model.KIVICache as KC
    from model.head_bits import enable as hb
    KR.enable_kv_rotation(parts='kv'); hb()
    m = _kivi(_tiny_qwen3())
    n = {'c': 0}
    f0 = KR._STATE['orig']

    def counting(*a, **k):
        n['c'] += 1; return f0(*a, **k)
    KR._STATE['orig'] = counting
    try:
        ids = torch.randint(3, 256, (1, 100))
        m(ids, use_cache=True)
    finally:
        KR._STATE['orig'] = f0
    r = dict(rotated_fake_quant_calls_in_prefill=n['c'], kc_fake_quant=getattr(KC.fake_quant, '__name__', str(KC.fake_quant)))
    assert n['c'] > 0
    return r


for nm, fn in [('T1_imports', t1), ('T2_gemv_mask', t2), ('T3_sdpa451', t3), ('T4_mask_sizes', t4), ('T5_hqq_flush', t5), ('T6_rebinding', t6)]:
    run(nm, fn)
os.makedirs('results/unit', exist_ok=True)
json.dump(R, open('results/unit/unit_tf5.json', 'w'), indent=1, default=str)
print('ALL_PASS' if all(v['ok'] for v in R.values()) else 'SOME_FAIL')
