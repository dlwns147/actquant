"""E-0045 rev 1-2 (D-028): CPU tests of the Blackwell attention policy in search_tf5/model/tf5/attention.py.

Run once per stack with identical tiny weights (results/unit/equiv_fix1/weights_*.pt):
  tf4cpu venv (torch 2.5.1 + transformers 4.51.3, the 4.x path) -> reference SDPA calls / logits
  tf5cpu venv (torch 2.11 + transformers 5.26, the port incl. the policy)
Every torch.nn.functional.scaled_dot_product_attention call is captured: (q shape, k shape, is_causal, mask as additive
float tensor or None). Modes (KIVI fake cache + ThinK K16 + sink 8, as port_equiv.py): prefill 236 + answer chunk 64,
stride 64 from 0 (offset causal), greedy generate 20 (prefill + single-query decode), left-padded batch-2 generate 12
(masked square prefill + masked single-query decode), plain FP model without cache.
tf5 only: P1 decision table, P3 backend log per phase, P4 the pinned (CUDA) path exercised on CPU by forcing _on_cuda.
  python test_blackwell_policy.py --stack tf4|tf5 --out <dir>"""
import argparse, json, os, sys
from types import SimpleNamespace

SEARCH = '/login2-data/leesangjun/SJ/actquant/search_tf5'
sys.path.insert(0, SEARCH)
ap = argparse.ArgumentParser(); ap.add_argument('--stack', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--weights', default='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045/results/unit/equiv_fix1')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
os.environ.setdefault('KV_STRIDE_KEEP', '1')
import torch
import transformers
from transformers import Qwen3Config, LlamaConfig, AutoModelForCausalLM

torch.set_grad_enabled(False)
L, P_ANS, STRIDE, GEN_PROMPT, GEN_NEW = 300, 64, 64, 150, 20
N_LAYER = 3
F = torch.nn.functional
_orig_sdpa = F.scaled_dot_product_attention
CALLS = []


def capture(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    m = attn_mask
    if isinstance(m, torch.Tensor) and m.dtype == torch.bool:
        m = torch.zeros(m.shape, dtype=query.dtype).masked_fill(~m, torch.finfo(query.dtype).min)
    CALLS.append(dict(q=list(query.shape), k=list(key.shape), is_causal=bool(is_causal),
                      mask=None if m is None else m.detach().clone()))
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)


def cfg(arch):
    common = dict(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=N_LAYER, num_attention_heads=8,
                  num_key_value_heads=2, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
                  bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if arch == 'qwen3':
        c = Qwen3Config(head_dim=64, rope_theta=1e6, **common)
    else:
        c = LlamaConfig(head_dim=32, rope_theta=5e5, **common,
                        rope_scaling=dict(rope_type='llama3', factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                          original_max_position_embeddings=512))
    c._attn_implementation = 'sdpa'
    return c


def build(arch):
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg(arch), attn_implementation='sdpa', torch_dtype=torch.float32)
    sd = torch.load(os.path.join(a.weights, f'weights_{arch}.pt'))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all('rotary' in k for k in missing), (missing, unexpected)
    m.eval(); m.config.use_cache = False
    return m


def kivi(m):
    from model.replace import replace_kv_cache
    replace_kv_cache(m, SimpleNamespace(eos_token_id=2), method=['kivi', 'think'], n_block=N_LAYER, residual_length=32,
                     sink=8, k_pruning_dim=0, v_pruning_dim=0)
    kc = m.config.kivi_config
    kc.k_bits = [2, 2, 4]; kc.v_bits = [2, 3, 4]
    kc.k_group_size = [32, 32, 32]; kc.v_group_size = [32, 32, 32]
    kc.k_pruning_dim = [16, 0, 16]; kc.v_pruning_dim = [0, 0, 0]; kc.enable_think = True
    return m


GEN = dict(do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None, pad_token_id=0, eos_token_id=None,
           return_dict_in_generate=True, output_logits=True)
res, calls, info = {}, {}, dict(stack=a.stack, transformers=transformers.__version__, torch=torch.__version__)
TF5 = a.stack == 'tf5'
if TF5:
    import model.tf5.attention as A


def run(key, fn):
    CALLS.clear()
    if TF5:
        A.reset_backend_log()
    F.scaled_dot_product_attention = capture
    try:
        out = fn()
        info[f'{key}/error'] = None
    except Exception as e:  # recorded, compared across stacks
        out = None
        info[f'{key}/error'] = f'{type(e).__name__}: {str(e)[:300]}'
    finally:
        F.scaled_dot_product_attention = _orig_sdpa
    calls[key] = list(CALLS)
    if TF5:
        info[f'{key}/backend_log'] = A.backend_log()
    if out is not None:
        res[key] = out
    return out


for arch in ('qwen3', 'llama'):
    torch.manual_seed(1)
    ids = torch.randint(3, 512, (1, L))
    m = build(arch)
    run(f'{arch}/plain_fp', lambda: m(ids, use_cache=False).logits.float())
    m = kivi(m)

    def prefill_answer():
        o1 = m(ids[:, :L - P_ANS], use_cache=True); o2 = m(ids[:, L - P_ANS:], past_key_values=o1.past_key_values, use_cache=True)
        return torch.cat([o1.logits.float(), o2.logits.float()], 1)

    def stride():
        ch, c = [], None
        for s in range(0, L, STRIDE):
            o = m(ids[:, s:s + STRIDE], past_key_values=c, use_cache=True); ch.append(o.logits.float()); c = o.past_key_values
        return torch.cat(ch, 1)

    def gen():
        g = m.generate(ids[:, :GEN_PROMPT], attention_mask=torch.ones(1, GEN_PROMPT, dtype=torch.long), max_new_tokens=GEN_NEW,
                       min_new_tokens=GEN_NEW, **GEN)
        return torch.stack([x[0].float() for x in g.logits])

    def gen_padded():
        P = 64
        x = torch.cat([torch.zeros(1, 7, dtype=torch.long), ids[:, :P - 7]], 1)
        x = torch.cat([x, ids[:, 100:100 + P]], 0)
        am = torch.ones_like(x); am[0, :7] = 0
        g = m.generate(x, attention_mask=am, max_new_tokens=12, min_new_tokens=12, **GEN)
        return torch.stack([y.float() for y in g.logits])

    for name, fn in (('prefill_answer', prefill_answer), ('stride', stride), ('gen', gen), ('gen_padded', gen_padded)):
        run(f'{arch}/{name}', fn)

torch.save(dict(res=res, calls=calls), os.path.join(a.out, f'{a.stack}.pt'))

if TF5:
    from torch.nn.attention import SDPBackend
    chk = {}
    # P1 decision table
    table = {}
    for (q, k, hm, ic) in [(64, 64, False, True), (1, 300, False, False), (64, 300, True, False), (64, 64, True, False),
                           (1, 300, True, False), (64, 300, False, False), (64, 300, False, True)]:
        kind = A.classify(q, k, hm, ic)
        try:
            b = [x.name for x in A.choose_backends(kind)]
        except RuntimeError as e:
            b = f'RAISES: {str(e)[:60]}'
        table[f'q{q}_k{k}_mask{int(hm)}_causal{int(ic)}'] = dict(kind=kind, backends=b)
    chk['P1_table'] = table
    exp = {'q64_k64_mask0_causal1': ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION'],
           'q1_k300_mask0_causal0': ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION'],
           'q64_k300_mask1_causal0': ['EFFICIENT_ATTENTION'], 'q64_k64_mask1_causal0': ['EFFICIENT_ATTENTION'],
           'q1_k300_mask1_causal0': ['EFFICIENT_ATTENTION']}
    chk['P1_pass'] = all(table[k]['backends'] == v for k, v in exp.items()) and \
        str(table['q64_k300_mask0_causal1']['backends']).startswith('RAISES') and \
        all('MATH' not in str(t['backends']) for t in table.values())
    # P2 phases seen per mode (from the backend log)
    chk['P3_phases'] = {k: v for k, v in info.items() if k.endswith('backend_log')}
    # P4 pinned path on CPU (_on_cuda forced True): which backend ran / what raised, strict on and off; output vs unpinned
    q = torch.randn(1, 4, 64, 32); kk = torch.randn(1, 4, 64, 32); v = torch.randn(1, 4, 64, 32)
    k2 = torch.randn(1, 4, 96, 32); v2 = torch.randn(1, 4, 96, 32)
    mask = torch.zeros(1, 1, 64, 96).masked_fill(~torch.ones(64, 96, dtype=torch.bool).tril(32), torch.finfo(torch.float32).min)
    cases = dict(square_causal=(q, kk, v, None, True), offset_masked=(q, k2, v2, mask, False),
                 single_q=(q[:, :, -1:], k2, v2, None, False), offset_causal_nomask=(q, k2, v2, None, True))
    p4 = {}
    orig = A._on_cuda
    A._on_cuda = lambda t: True
    try:
        for strict in ('1', '0'):
            os.environ['ACTQUANT_ATTN_STRICT'] = strict
            for name, (qq, kx, vx, mk, ic) in cases.items():
                A.reset_backend_log(); A._CHOICE.clear()
                try:
                    out = A.policy_sdpa(qq, kx, vx, mk, 0.0, None, ic)
                    ref = _orig_sdpa(qq, kx, vx, attn_mask=mk, is_causal=ic)
                    r = dict(ok=True, max_abs_vs_unpinned=float((out - ref).abs().max()), log=A.backend_log())
                except RuntimeError as e:
                    r = dict(ok=False, error=str(e)[:200], log=A.backend_log())
                p4[f'strict{strict}/{name}'] = r
    finally:
        A._on_cuda = orig
        os.environ.pop('ACTQUANT_ATTN_STRICT', None)
    chk['P4_pinned_on_cpu'] = p4
    json.dump(chk, open(os.path.join(a.out, 'tf5_policy_checks.json'), 'w'), indent=1)
json.dump(info, open(os.path.join(a.out, f'{a.stack}.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in info.items() if 'error' in k}))
