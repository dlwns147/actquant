"""E-0091 hybrid FP arm (Qwen3.5-4B, BF16 weights, BF16 KV, FP32 GDN state, no quantization) on the batch-invariant hybrid engine in BF16 mode:
hyb93b.Engine(model, kvb=None, pace_on=False) (E-0093 step 7; this is the file the brief calls engine93h; engine93hp.py does not exist: hyb93hp.EnginePK is the packed
W4 / KIVI engine and has no KV16). Items = r5_hybrid.json cells A / B, the n per cell fixed by plan6.json (timing 8 + n_rest, the same item ids as the dense uniform rows' rule),
same caps (A 3072, B 9216). --part i/n takes every n-th item (by order within the cell) so two lanes share both cells.
B sized from measured memory (model bytes after load, KV bytes per slot at Tmax), halved on CUDA OOM and the cell resumed (finished ids skipped).
Rows -> <out>/hybrid/fp.jsonl (resumable); per cell/attempt -> <out>/hybrid/timing_<part>.jsonl with peak memory."""
import argparse, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--sel', required=True, choices=['smoke', 'all'])
p.add_argument('--part', default='0/1'); p.add_argument('--B', type=int, default=0, help='force B (0 = from memory)'); p.add_argument('--cap_override', type=int, default=0)
p.add_argument('--mem_gib', type=float, default=88.0); p.add_argument('--tag', default=''); a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import arms68 as R, mathscore as M, hyb93b as H
E91 = '/SSD/actquant_rloop/work/rloop/experiments/E-0091'; I = '/SSD/actquant_rloop/E-0091/items'; t00 = time.time(); pi, pn = map(int, a.part.split('/'))
if a.sel == 'smoke': its = json.load(open(f'{I}/r5_smoke_hybrid.json'))
else:
    its = json.load(open(f'{I}/r5_hybrid.json')); n = json.load(open(f'{E91}/results/plan6.json'))['n_rest']['hybrid']
    its = [x for x in its if x['order'] < 8 + n[x['cell']]]
its = [x for x in its if x['order'] % pn == pi]
if a.cap_override: [x.update(cap=a.cap_override) for x in its]
os.makedirs(f'{a.out}/hybrid', exist_ok=True); fn = f'{a.out}/hybrid/fp{a.tag}.jsonl'
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'; assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
R.set_weights(model, 'bf16'); rt = R.ArmRuntime(model, 'a0', None)
eng = H.Engine(model, kvb=None, pace_on=False); eng.pad_id = M.EOT; t_load = time.time() - t00; model_gib = torch.cuda.memory_allocated() / 2 ** 30
print(f'[e91h-fp] ready {t_load:.0f}s model {model_gib:.1f} GiB items {len(its)} part {a.part}', flush=True)
def choose(lg, it, n):
    s = lg.float(); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
    it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0] - tv[1])); it['lp'].append(float(lp.max())); return int(s.argmax())
for cell in ('A', 'B'):
    grp = sorted([x for x in its if x['cell'] == cell], key=lambda x: x['order'])
    if not grp: continue
    cap = grp[0]['cap']; B = None
    while True:
        done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); todo = [x for x in grp if x['id'] not in done]
        if not todo: break
        items = [dict(ids=tok(x['prompt'], add_special_tokens=False).input_ids, cap=cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[]) for x in todo]
        Tmax = ((max(len(i['ids']) for i in items) + cap + 16 + 511) // 512) * 512
        if B is None:
            kv_slot = len(eng.att) * 2 * eng.nkv * eng.hd * Tmax * 2 / 2 ** 30; B = a.B or max(1, min(len(items), int((a.mem_gib - model_gib - 8) / (kv_slot * 1.25) // 1)))
            if B > 32: B = B // 32 * 32
        Bu = min(B, len(items)); tg = time.time(); torch.cuda.reset_peak_memory_stats(); err = None
        def on_done(it, Bu=Bu):
            x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END; body = g[:-1] if stop else g
            with open(fn, 'a') as f:
                f.write(json.dumps(dict(model='hybrid', engine='e93h-bf16', arm='fp', task=x['task'], cell=x['cell'], L=x['cell'], tier=x['tier'], phase=x['phase'], order=x['order'], id=x['id'], idx=x['idx'],
                        website=x.get('website'), gold=x['gold'], cap=cap, gen_ids=g, n_tokens=len(g), hit_cap=not stop, stop=M.IM_END if stop else None, prompt_len=len(it['ids']),
                        margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']], ents=[round(v, 3) for v in it['ent']],
                        first_margin=round(it['marg'][0], 2), text=tok.decode(body, skip_special_tokens=True), B=Bu)) + '\n')
        try:
            with torch.no_grad(), rt.context(): eng.run(items, Bu, Tmax, choose, on_done=on_done, log=lambda m: print(m, flush=True))
        except torch.OutOfMemoryError as e: err = 'oom'
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        with open(f'{a.out}/hybrid/timing_fp{a.tag}_{pi}of{pn}.jsonl', 'a') as f:
            f.write(json.dumps(dict(arm='fp', cell=cell, cap=cap, n=len(todo), B=Bu, Tmax=Tmax, sec=time.time() - tg, peak_gib=peak, model_gib=model_gib, err=err, load_sec=t_load, end=time.time())) + '\n')
        print(f'[e91h-fp] cell {cell} B={Bu} n={len(todo)} {time.time() - tg:.0f}s peak {peak:.1f} GiB err={err}', flush=True)
        if err:
            import gc; gc.collect(); torch.cuda.empty_cache()
            if Bu == 1: raise SystemExit('OOM at B=1')
            B = max(1, Bu // 2); continue
        break
print(f'[e91h-fp] finished {time.time() - t00:.0f}s', flush=True)
