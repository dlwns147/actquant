"""E-0032: locate the NaN of the evaluator FP16 architecture in float16 (plain HF float16 is finite, see fp16_diag/diag.json).
Builds the model exactly as t17_passage_order_v2.py (--arm fp16 --dtype float16), optionally without KV rotation (--no-rot),
hooks every decoder layer / self_attn / mlp on bundle-0 short prompt (prefill of all but last token + cached decode), records first non-finite module."""
import json, sys, os, torch
norot = '--no-rot' in sys.argv
sys.argv = [sys.argv[0], '--one-item', '--arm', 'fp16', '--budget', 'fp16', '--dtype', 'float16']
OUT = '/home1/leesangjun/SJ/actquant/rloop/experiments/E-0032/results/fp16_diag'; os.makedirs(OUT, exist_ok=True)
src = open('tests/rloop/t17_passage_order_v2.py').read(); src = src[:src.index('# known-answer controls')]
if norot: n = src.count(" enable_kv_rotation(parts='kv');"); assert n == 1; src = src.replace(" enable_kv_rotation(parts='kv');", '')
ns = {'__file__': os.path.abspath('tests/rloop/t17_passage_order_v2.py'), '__name__': 't17v2'}
exec(compile(src, 't17v2', 'exec'), ns)
mod, tok = ns['mod'], ns['tok']
b = ns['bundle'](0); b['_mid'] = ''; ids = tok(ns['build'](b, False, 0, False), add_special_tokens=False)['input_ids']
ST = []
def hk(name):
    def f(m, i, o):
        t = o[0] if isinstance(o, tuple) else o
        if torch.is_tensor(t): ST.append((name, float(t.float().abs().nan_to_num(posinf=1e30).max()), bool(torch.isfinite(t).all())))
    return f
for k, l in enumerate(mod.model.layers):
    l.register_forward_hook(hk(f'L{k}')); l.self_attn.register_forward_hook(hk(f'L{k}.attn')); l.mlp.register_forward_hook(hk(f'L{k}.mlp'))
x = torch.tensor([ids], device='cuda'); res = dict(no_rot=norot, cache_type=None)
with torch.no_grad():
    o = mod(x[:, :-1], use_cache=True, logits_to_keep=1); res['cache_type'] = type(o.past_key_values).__name__
    pre = list(ST); ST.clear()
    lg = mod(x[:, -1:], past_key_values=o.past_key_values, use_cache=True).logits[0, -1]
dec = list(ST)
for ph, s in (('prefill', pre), ('decode', dec)):
    bad = next((e for e in s if not e[2]), None); res[ph] = dict(first_nonfinite=bad, max_abs_by_layer=[round(e[1], 1) for e in s if '.' not in e[0]])
    print(ph, 'first non-finite', bad, flush=True)
res['decode_logits_finite'] = bool(torch.isfinite(lg).all()); res['weight_dtype'] = str(mod.lm_head.weight.dtype)
json.dump(res, open(f'{OUT}/diag2{"_norot" if norot else ""}.json', 'w'), indent=1); print('[diag2] done', res['cache_type'], res['decode_logits_finite'])
