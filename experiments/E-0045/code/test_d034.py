"""E-0045 exec_7: CPU tests of the D-034 fixes in search_tf5 (run on the tree before the fix: --tag pre, after: --tag post).
Q-004 (tf5 only) packed GEMV decode mask at the model/tf5 call site (forward_for_kivi_gemv_tf5):
  G1 flash_attention_2 + generate's left-padded 0/1 2-D mask (batch 2, row 0 padded by 5, 24 FP residual keys, bf16; the
     mask built by masking_utils.create_causal_mask as in a 5.26 decode step) -> softmax weight on padded keys must be 0
     and row 0's output must equal the same row computed on its 19 real keys alone with no mask.
  G2 the mask the call site hands to the packed decode function (recorded with a stand-in; what E-0048's
     packed_decode_forward receives after install()): floating, 0 on attended keys, -inf on padded keys, for the 2-D
     flash mask (long and bool) and the 4-D sdpa boolean mask.
  G3 4-D boolean sdpa mask through the real forward_for_kivi_gemv: padded weight 0 (unchanged behaviour).
Q-006 YaRN (both venvs; 4.x documents the unchanged old-stack behaviour):
  Y1 quant/base.py loader statement (AutoConfig of the real Qwen3-8B / Llama-3.1-8B-Instruct config.json, ROPE_YARN=N, then
     what base.py runs) -> rotary embedding built from that config: effective factor (from attention_scaling = 0.1 ln f + 1)
     and inv_freq vs a reference YaRN rotary with factor exactly N (original 32,768 for Qwen3, max_position for Llama).
  Y2 utils/func.get_hfmodel on a tiny random checkpoint saved with the Qwen3-8B / Llama-3.1 rope config: same checks on
     the loaded model's rotary_emb.
  python test_d034.py --tag pre|post --out results/unit/d034"""
import argparse, json, math, os, re, sys, traceback
from types import SimpleNamespace

SEARCH = '/login2-data/leesangjun/SJ/actquant/search_tf5'
sys.path.insert(0, SEARCH)
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--tmp', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.tmp, exist_ok=True)
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

torch.set_grad_enabled(False)
TF5 = int(transformers.__version__.split('.')[0]) >= 5
STACK = 'tf5' if TF5 else 'tf4'
HF = '/data-store1/leesangjun/SSD/huggingface'
MP = {'qwen3': f'{HF}/Qwen/Qwen3-8B', 'llama': f'{HF}/meta-llama/Llama-3.1-8B-Instruct'}
R = {}


def run(name, fn):
    try:
        R[name] = dict(ok=True, **(fn() or {}))
    except Exception as e:  # noqa: BLE001
        R[name] = dict(ok=False, error=repr(e)[:400], tb=traceback.format_exc()[-1200:])
    print(name, json.dumps(R[name], default=str)[:700], flush=True)


# ---------------- Q-004 ----------------
class _Stub:
    def __init__(self, k, v, seen):
        self.key_states_quant_trans_cache = [None]; self.key_states_full_cache = [k]; self.key_scale_trans_cache = [None]
        self.key_mn_trans_cache = [None]; self.value_states_quant_cache = [None]; self.value_states_full_cache = [v]
        self.value_scale_cache = [None]; self.value_mn_cache = [None]; self._seen = seen; self.is_compileable = False

    def lazy_update(self, layer_idx):
        pass

    def get_seq_length(self, layer_idx=0):
        return self._seen

    def get_mask_sizes(self, q, layer_idx=0):
        return self._seen + q, 0

    def get_query_offset(self, layer_idx=0):
        return self._seen


B, H, KVH, D, KV, PAD = 2, 4, 2, 16, 24, 5


def _tensors():
    i = torch.arange(B * H * D, dtype=torch.float64).view(B, H, 1, D)
    q = torch.sin(0.37 * i + 0.1).to(torch.bfloat16)
    j = torch.arange(B * KVH * KV * D, dtype=torch.float64).view(B, KVH, KV, D)
    return q, torch.cos(0.23 * j).to(torch.bfloat16), torch.sin(0.11 * j + 0.5).to(torch.bfloat16)


def _mod(attn):
    kivi = SimpleNamespace(packing=True, k_group_size=[32], v_group_size=[32], k_bits=[2], v_bits=[2])
    mcfg = SimpleNamespace(_attn_implementation=attn, kivi_config=kivi, is_causal=True)
    return SimpleNamespace(layer_idx=0, num_key_value_groups=H // KVH, config=mcfg), mcfg


def _flash_mask(mcfg, stub, dtype=torch.long):
    from transformers.masking_utils import create_causal_mask
    m2 = torch.ones(B, KV, dtype=dtype); m2[0, :PAD] = 0
    emb = torch.zeros(B, 1, 8, dtype=torch.bfloat16)
    return create_causal_mask(config=mcfg, inputs_embeds=emb, attention_mask=m2, cache=stub, position_ids=torch.full((B, 1), KV - 1))


def g1():
    import model.kivi_utils as KU
    from model.tf5.attention import forward_for_kivi_gemv_tf5
    q, k, v = _tensors(); mod, mcfg = _mod('flash_attention_2'); stub = _Stub(k, v, KV - 1)
    mk = _flash_mask(mcfg, stub)
    out, w = forward_for_kivi_gemv_tf5(mod, q, None, None, mk, scaling=D ** -0.5, past_key_value=stub)
    ref, wr = KU.forward_for_kivi_gemv(mod, q[:1], None, None, None, scaling=D ** -0.5,
                                       past_key_value=_Stub(k[:1, :, PAD:], v[:1, :, PAD:], KV - PAD - 1))
    wp = float(w[0, :, 0, :PAD].float().sum(-1).max())
    d0 = float((out[0].float() - ref[0].float()).abs().max())
    r = dict(mask_shape=None if mk is None else list(mk.shape), mask_dtype=None if mk is None else str(mk.dtype),
             max_weight_on_padded_keys=wp, row0_maxabs_vs_unpadded_ref=d0, row1_weight_sum=float(w[1].float().sum(-1).mean()))
    r['pass'] = wp == 0.0 and d0 <= 1e-2
    return r


def g2():
    import model.kivi_utils as KU
    from model.tf5.attention import forward_for_kivi_gemv_tf5
    q, k, v = _tensors(); seen = {}

    def rec(module, qs, ks, vs, mask, **kw):
        seen['m'] = mask
        return qs.transpose(1, 2), None
    orig = KU.forward_for_kivi_gemv; KU.forward_for_kivi_gemv = rec
    res = {}
    try:
        for tag, attn, dt in (('flash2d_long', 'flash_attention_2', torch.long), ('flash2d_bool', 'flash_attention_2', torch.bool),
                              ('sdpa4d_bool', 'sdpa', torch.bool)):
            mod, mcfg = _mod(attn); stub = _Stub(k, v, KV - 1)
            if attn == 'sdpa':
                mk = torch.ones(B, 1, 1, KV, dtype=torch.bool); mk[0, ..., :PAD] = False
            else:
                mk = _flash_mask(mcfg, stub, dt)
            forward_for_kivi_gemv_tf5(mod, q, None, None, mk, scaling=D ** -0.5, past_key_value=stub)
            m = seen['m']
            pad, vis = m[0, ..., :PAD].float(), torch.cat([m[0, ..., PAD:].flatten(), m[1].flatten()]).float()
            res[tag] = dict(in_dtype=str(None if mk is None else mk.dtype), out_dtype=str(m.dtype), out_shape=list(m.shape),
                            padded_values=sorted({float(x) for x in pad.flatten()}), visible_values=sorted({float(x) for x in vis}),
                            ok=bool(m.is_floating_point() and torch.isneginf(pad).all() and (vis == 0).all()))
    finally:
        KU.forward_for_kivi_gemv = orig
    return dict(cases=res, **{'pass': all(x['ok'] for x in res.values())})


def g3():
    import model.kivi_utils as KU
    from model.tf5.attention import forward_for_kivi_gemv_tf5
    q, k, v = _tensors(); mod, _ = _mod('sdpa'); stub = _Stub(k, v, KV - 1)
    mk = torch.ones(B, 1, 1, KV, dtype=torch.bool); mk[0, ..., :PAD] = False
    out, w = forward_for_kivi_gemv_tf5(mod, q, None, None, mk, scaling=D ** -0.5, past_key_value=stub)
    ref, _ = KU.forward_for_kivi_gemv(mod, q[:1], None, None, None, scaling=D ** -0.5,
                                      past_key_value=_Stub(k[:1, :, PAD:], v[:1, :, PAD:], KV - PAD - 1))
    wp = float(w[0, :, 0, :PAD].float().sum(-1).max()); d0 = float((out[0].float() - ref[0].float()).abs().max())
    return dict(max_weight_on_padded_keys=wp, row0_maxabs_vs_unpadded_ref=d0, **{'pass': wp == 0.0 and d0 <= 1e-2})


# ---------------- Q-006 ----------------
def _rotary(model_name, config):
    if model_name == 'qwen3':
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as RE
    else:
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding as RE
    return RE(config=config)


def _ref_rotary(model_name, N, like=None):
    """reference: a fresh config (dims of `like`, else the real checkpoint) whose YaRN factor is N with nothing left for the
    library to recompute."""
    c = AutoConfig.from_pretrained(MP[model_name])
    if like is not None:
        for k in ('hidden_size', 'num_attention_heads', 'head_dim'):
            setattr(c, k, getattr(like, k))
    orig = 32768 if model_name == 'qwen3' else c.max_position_embeddings
    theta = (c.rope_parameters or {}).get('rope_theta') if TF5 else c.rope_theta
    if TF5:
        c.rope_parameters = dict(rope_theta=theta, rope_type='yarn', factor=float(N), original_max_position_embeddings=orig)
    else:  # 4.51.3 recomputes factor = max_position / original when original is given: make the ratio N
        c.max_position_embeddings = int(orig * N)
        c.rope_scaling = dict(rope_type='yarn', factor=float(N), original_max_position_embeddings=orig)
    return _rotary(model_name, c)


def _check(model_name, rot, N, like=None):
    ref = _ref_rotary(model_name, N, like)
    sc = float(rot.attention_scaling)
    f_eff = math.exp((sc - 1) / 0.1) if sc > 1 else 1.0
    inv_eq = bool(torch.equal(rot.inv_freq, ref.inv_freq))
    return dict(attention_scaling=sc, effective_factor=round(f_eff, 4), expected_factor=N,
                inv_freq_equal_to_ref=inv_eq, ok=bool(abs(f_eff - N) < 1e-3 and inv_eq))


def y1(model_name):
    def f():
        import utils.func as UF
        src = open(os.path.join(SEARCH, 'quant/base.py')).read()
        stmt = 'apply_rope_yarn' if re.search(r'_uf\.apply_rope_yarn\(model_config\)', src) else 'rope_scaling=rope_override'
        out = {}
        for N in (2.0, 4.0):
            UF.ROPE_YARN = N
            c = AutoConfig.from_pretrained(MP[model_name], trust_remote_code=True)
            if stmt == 'apply_rope_yarn':
                UF.apply_rope_yarn(c)
            else:  # the pre-fix base.py statement
                c.rope_scaling = UF.rope_override(c.max_position_embeddings, getattr(c, 'model_type', None))
            try:
                out[str(N)] = _check(model_name, _rotary(model_name, c), N)
            except Exception as e:  # noqa: BLE001
                out[str(N)] = dict(ok=False, error=repr(e)[:300])
            out[str(N)]['rope_cfg'] = str(c.rope_parameters if TF5 else c.rope_scaling)[:200]
        UF.ROPE_YARN = 0.0
        return dict(base_py_statement=stmt, by_factor=out, **{'pass': all(x['ok'] for x in out.values())})
    return f


def _tiny_ckpt(model_name):
    d = os.path.join(a.tmp, f'tiny_{model_name}_{STACK}')
    if os.path.exists(os.path.join(d, 'config.json')):
        return d
    c = AutoConfig.from_pretrained(MP[model_name])
    for k, v in dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=1, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=32).items():
        setattr(c, k, v)
    if getattr(c, 'layer_types', None):
        c.layer_types = c.layer_types[:1]
    m = AutoModelForCausalLM.from_config(c, torch_dtype=torch.float32)
    m.save_pretrained(d)
    return d


def y2(model_name):
    def f():
        import utils.func as UF
        d = _tiny_ckpt(model_name); out = {}
        for N in (2.0, 4.0):
            UF.ROPE_YARN = N
            try:
                m = UF.get_hfmodel(d, device_map='cpu', dtype=torch.float32)
                out[str(N)] = _check(model_name, m.model.rotary_emb, N, m.config)
                out[str(N)]['rope_cfg'] = str(m.config.rope_parameters if TF5 else m.config.rope_scaling)[:200]
                del m
            except Exception as e:  # noqa: BLE001
                out[str(N)] = dict(ok=False, error=repr(e)[:300])
        UF.ROPE_YARN = 0.0
        return dict(by_factor=out, **{'pass': all(x['ok'] for x in out.values())})
    return f


if TF5:
    run('G1_flash2d_padded_weight', g1)
    run('G2_mask_handed_to_packed_decode', g2)
    run('G3_sdpa4d_bool_padded_weight', g3)
for mn in ('qwen3', 'llama'):
    run(f'Y1_base_py_{mn}', y1(mn))
    run(f'Y2_get_hfmodel_{mn}', y2(mn))
info = dict(stack=STACK, tag=a.tag, transformers=transformers.__version__, torch=torch.__version__, results=R)
json.dump(info, open(os.path.join(a.out, f'{STACK}_{a.tag}.json'), 'w'), indent=1, default=str)
print('PASS ' + ' '.join(f'{k}={v.get("pass")}' for k, v in R.items()))
