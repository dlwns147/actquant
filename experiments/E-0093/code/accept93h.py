"""E-0093 step 7 acceptance for hyb93b (batch-invariant hybrid engine).
 --tiny: random-weight 4-layer Qwen3.5 (exec_1 / test_hybrid93 setup) on CPU or GPU; else Qwen3.5-4B ($M4B).
 arms: bf16 (BF16 weights + KV, FP32 state) and kv2p (W4 AWQ + KIVI KV2 + PACE48 state, as hybrid90's kv2).
 8 test prompts of mixed lengths; B = 1 (each alone), 8, 24 and 40 (fillers with short caps, refilled as they finish; 40 = two
 32-slot slices); greedy, N tokens. Per test row and step: sha of the fp32 logits row, argmax, top-2 margin. PASS = every test
 row's logits identical (bitwise) at every step in every B. Also: engine B=1 vs HF generate (batch 1, sdpa) for one prompt."""
import argparse, hashlib, json, os, sys, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--tiny', action='store_true'); p.add_argument('--arm', default='kv2p')
p.add_argument('--n', type=int, default=1024); p.add_argument('--bs', default='1,8,24,40'); p.add_argument('--out', required=True)
p.add_argument('--device', default='cuda'); a = p.parse_args()
import arms as A, arms68 as R
import hyb93b as H
from transformers import LogitsProcessorList
DEV = a.device; torch.manual_seed(0); t00 = time.time()
quant = a.arm == 'kv2p'
if a.tiny:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    c = json.load(open('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B/config.json'))['text_config']
    c.update(num_hidden_layers=4, layer_types=c['layer_types'][:4], vocab_size=2048, mtp_num_hidden_layers=0); c.pop('model_type', None)
    if os.environ.get('E93H_SMALL'): c.update(hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=32, linear_value_head_dim=32)
    cfg = Qwen3_5TextConfig(**c); cfg._attn_implementation = 'sdpa'
    model = Qwen3_5ForCausalLM(cfg).to(DEV, torch.bfloat16).eval()
    g = torch.Generator().manual_seed(1)
    lens = [5, 21, 33, 40, 64, 70, 97, 130]
    tests = [torch.randint(10, 2048, (L,), generator=g).tolist() for L in lens]
    fill = [torch.randint(10, 2048, (int(torch.randint(3, 60, (1,), generator=g)),), generator=g).tolist() for _ in range(60)]
    pace = A.pace48_int8buf(model, torch.randint(10, 2048, (2, 256 if os.environ.get('E93H_SMALL') else 1024), generator=g).to(DEV))[0] if quant else None
else:
    import mathscore as M
    if DEV == 'cpu':      # CPU smoke only (load_model is cuda-bound)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ['M4B']); model = AutoModelForCausalLM.from_pretrained(os.environ['M4B'], dtype=torch.bfloat16, attn_implementation='sdpa').eval()
    else:
        model, tok = R.load_model(os.environ['M4B'])
    R.set_weights(model, 'awqgptq4' if quant else 'bf16')
    pace = R.calibrate_pace(model, tok)[0] if quant else None
    its = json.load(open(os.environ['E90'] + '/results/items/items.json'))
    enc = lambda x: tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    allp = [tok(enc(x))['input_ids'] for x in its[:int(os.environ.get('E93H_NITEMS', 200))]]
    order = sorted(range(len(allp)), key=lambda i: len(allp[i])); pick = [order[int(q * (len(order) - 1))] for q in (0, .14, .28, .42, .57, .71, .85, 1)]
    tests = [allp[i] for i in pick]; lens = [len(x) for x in tests]
    fill = [allp[i] for i in range(len(allp)) if i not in pick]
for q in model.parameters(): q.requires_grad_(False)
rt = R.ArmRuntime(model, 'a4' if quant else 'a0', pace)
eng = H.Engine(model, kvb={i: 2 for i in H.Engine(model).att} if quant else None, pace_on=quant)
Tmax = ((max(lens) + a.n + 64 + 511) // 512) * 512
gf = torch.Generator().manual_seed(7)
res = dict(arm=a.arm, tiny=a.tiny, device=DEV, lens=lens, n=a.n, mf=H.MF, triton=H.DEV_TRITON, runs={})


def sig(lg):
    x = lg.detach().float().cpu().contiguous()
    tv = torch.topk(x, 2).values
    return hashlib.sha1(x.numpy().tobytes()).hexdigest()[:16], int(torch.argmax(x)), round(float(tv[0] - tv[1]), 4), bool(torch.isnan(x).any())


def run(B):
    rec = {k: [] for k in range(8)}
    def on_step(it, n, lg, tok):
        if it['key'] < 8: rec[it['key']].append(sig(lg))
    if B == 1:
        items = [dict(ids=tests[k], cap=a.n, key=k) for k in range(8)]
    else:
        items = [dict(ids=tests[k], cap=a.n, key=k) for k in range(8)]
        nf = B - 8; fi = 0
        for j in range(nf * 6):                  # fillers resident at the start + refills (short caps)
            items.append(dict(ids=fill[fi % len(fill)], cap=int(torch.randint(8, max(9, a.n // 3), (1,), generator=gf)), key=100 + j)); fi += 1
        # interleave: tests sit at different slots per B (after the first fillers)
        k0 = min(len(items) - 8, B // 3); items = items[8:8 + k0] + items[:8] + items[8 + k0:]
    with torch.no_grad(), rt.context():
        st = eng.run(items, B, Tmax, H.greedy, on_step=on_step, log=print)
    if DEV == 'cuda': torch.cuda.synchronize()
    return rec, st


for B in [int(x) for x in a.bs.split(',')]:
    t0 = time.time(); rec, st = run(B)
    res['runs'][B] = dict(rec=rec, wall=time.time() - t0, calls=st['calls'])
    print(f'[acc] B={B} wall {time.time() - t0:.0f}s calls {st["calls"]}', flush=True)
base = res['runs'][1]['rec']; summ = {}
for B, r in res['runs'].items():
    if B == 1: continue
    per = []
    for k in range(8):
        x, y = base[k], r['rec'][k]
        first = next((j for j in range(min(len(x), len(y))) if x[j][0] != y[j][0]), None)
        per.append(dict(prompt=k, len=lens[k], steps=(len(x), len(y)), first_diff=first, tok_first_diff=next((j for j in range(min(len(x), len(y))) if x[j][1] != y[j][1]), None)))
    summ[B] = dict(bitwise=all(q['first_diff'] is None and q['steps'][0] == q['steps'][1] for q in per), per=per)
res['summary'] = summ; res['nan_steps'] = {B: sum(s[3] for k in r['rec'] for s in r['rec'][k]) for B, r in res['runs'].items()}
# engine B=1 vs HF generate (batch 1, sdpa, same runtime) for test prompt 1: max |logit| gap over the first min(n, 64) steps
n2 = min(a.n, 64); k = 1
with torch.no_grad(), rt.context():
    cache = rt.make_cache(); x = torch.tensor([tests[k]], device=DEV)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=cache, max_new_tokens=n2, do_sample=False, output_logits=True,
                         return_dict_in_generate=True, pad_token_id=0, eos_token_id=None)
hf = torch.stack([l[0].float().cpu() for l in out.logits])
eng_logits = []
it = dict(ids=tests[k], cap=n2, key=0)
with torch.no_grad(), rt.context():
    eng.run([it], 1, Tmax, H.greedy, on_step=lambda it_, n, lg, t: eng_logits.append(lg.float().cpu()))
E = torch.stack(eng_logits); m = min(len(E), len(hf))
res['vs_hf'] = dict(prompt=k, steps=m, note='HF generate here has NO KIVI (no Sess processor); BF16-KV gap only meaningful for arm bf16 and steps before the first K group',
                    max_abs=[round(float((E[j] - hf[j]).abs().max()), 4) for j in range(m)], argmax_eq=int(sum(int(E[j].argmax() == hf[j].argmax()) for j in range(m))))
res['wall_total'] = time.time() - t00
for B in res['runs']: res['runs'][B]['rec'] = {k: v for k, v in res['runs'][B]['rec'].items()}
json.dump(res, open(a.out, 'w'))
print('[acc] summary', {B: (s['bitwise'], [q['first_diff'] for q in s['per']]) for B, s in summ.items()}, 'nan', res['nan_steps'], 'vs_hf max', max(res['vs_hf']['max_abs'][:8] or [0]), flush=True)
