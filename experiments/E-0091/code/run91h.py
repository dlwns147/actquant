"""E-0091 rev 6 hybrid runner on engine93hp (E-0093 step 8: hyb93hp.EnginePK = packed W4 + packed Hadamard-rotated KIVI 2/4 + batch-invariant continuous decode,
PACE48 per-row fake state; W4 = our AWQ build $QW). PREPARED, NOT RUN, NOT SMOKED: it waits for E-0093 step 8 acceptance (guard: results/s8/PASS).
Arms fp (BF16, hyb93b path, no KIVI: EnginePK has no KV16) / kv4 / kv2; items = r5_hybrid.json (same cells / order / caps as r5), greedy, non-thinking
(prompt text already carries the template). --sel smoke | timing | rest (n per cell from results/plan6.json). Rows -> <out>/hybrid/<arm>.jsonl (resumable);
per-cell timing -> <out>/hybrid/timing.jsonl.   python -u run91h.py --arm kv2 --out <dir> --sel timing --bs 50     (env: E-0093 code/env_hybrid.sh + E-0091 env_hybrid.sh)"""
import argparse, json, os, sys, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['fp', 'kv4', 'kv2']); p.add_argument('--out', required=True)
p.add_argument('--sel', required=True, choices=['smoke', 'timing', 'rest']); p.add_argument('--bs', type=int, default=50); p.add_argument('--cap_override', type=int, default=0)
p.add_argument('--mem_gib', type=float, default=88.0); a = p.parse_args()
E93 = '/SSD/actquant_rloop/work/rloop/experiments/E-0093'
if not os.path.exists(f'{E93}/results/s8/PASS'): print('[e91] guard: E-0093 results/s8/PASS missing; hybrid arms wait (step 8)'); raise SystemExit(4)
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import arms68 as R, mathscore as M, hyb93b as H, hyb93hp as HP
E91 = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; I = '/SSD/actquant_rloop/E-0091/items'; t00 = time.time()
if a.sel == 'smoke': its = json.load(open(f'{I}/r5_smoke_hybrid.json'))
else:
    its = json.load(open(f'{I}/r5_hybrid.json'))
    if a.sel == 'timing': its = [x for x in its if x['order'] < 8]
    else:
        n = json.load(open(f'{E91}/results/plan6.json'))['n_rest']['hybrid']; its = [x for x in its if 8 <= x['order'] < 8 + n[x['cell']]]
if a.cap_override: [x.update(cap=a.cap_override) for x in its]
os.makedirs(f'{a.out}/hybrid', exist_ok=True); fn = f'{a.out}/hybrid/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); its = [x for x in its if x['id'] not in done]
if not its: print('[e91] nothing to do', fn); raise SystemExit(0)
assert os.environ['QW'].endswith('w4-awqonly')
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'; assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4')
pace = None if a.arm == 'fp' else R.calibrate_pace(model, tok)[0]
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
att = H.Engine(model).att; bits = dict(kv4=4, kv2=2).get(a.arm)
if bits is None: eng = H.Engine(model, kvb=None, pace_on=False)
else:
    HP.load_w4_packed(model, os.environ.get('W4P', '/SSD/huggingface/actquant_E-0080/w4packed.safetensors')); eng = HP.EnginePK(model, kvb={i: bits for i in att}, pace_on=True)
eng.pad_id = M.EOT; t_load = time.time() - t00
print(f'[e91] hybrid {a.arm} {a.sel} ready {t_load:.0f}s items {len(its)}', flush=True)
def choose(lg, it, n):
    s = lg.float(); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
    it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0] - tv[1])); it['lp'].append(float(lp.max())); return int(s.argmax())
for cell in ('A', 'B'):
    grp = sorted([x for x in its if x['cell'] == cell], key=lambda x: x['order'])
    if not grp: continue
    cap = grp[0]['cap']; items = [dict(ids=tok(x['prompt'], add_special_tokens=False).input_ids, cap=cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[]) for x in grp]
    Tmax = ((max(len(i['ids']) for i in items) + cap + 16 + 511) // 512) * 512; tg = time.time()
    def on_done(it):
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END; body = g[:-1] if stop else g; n = len(g)
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='e93hp', arm=a.arm, task=x['task'], cell=x['cell'], L=x['cell'], tier=x['tier'], phase=x['phase'], order=x['order'], id=x['id'], idx=x['idx'],
                    cap=cap, gen_ids=g, n_tokens=n, hit_cap=not stop, stop=M.IM_END if stop else None, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']],
                    lps=[round(v, 3) for v in it['lp']], ents=[round(v, 3) for v in it['ent']], first_margin=round(it['marg'][0], 2), text=tok.decode(body, skip_special_tokens=True), B=a.bs)) + '\n')
    with torch.no_grad(), rt.context():
        eng.run(items, a.bs, Tmax, choose, on_done=on_done, log=lambda m: print(m, flush=True))
    with open(f'{a.out}/hybrid/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(model='hybrid', engine='e93hp', arm=a.arm, sel=a.sel, cell=cell, cap=cap, n=len(grp), B=a.bs, sec=time.time() - tg, load_sec=t_load, end=time.time())) + '\n')
    print(f'[e91] hybrid {a.arm} {a.sel} cell {cell} n={len(grp)} {time.time() - tg:.0f}s', flush=True)
print(f'[e91] hybrid {a.arm} {a.sel} finished {time.time() - t00:.0f}s', flush=True)
