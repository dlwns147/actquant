"""E-0093 step 5 acceptance test (dense Qwen3-8B): 8 mixed-length MATH prompts (E-0089 items, thinking template), greedy
1,024-token continuation (no stop tokens), batch 1 / 8 / 24. B = 1: each prompt alone; B = 8: the 8 prompts together;
B = 24: the 8 prompts queued among 40 filler prompts with per-item caps 40..900 (rows finish, move and are refilled while the
test rows run). Per test prompt and step the fp32 logits row is reduced to a 64-bit checksum (sum of bit pattern x fixed
random weights, wrapping int64; equal logits <=> equal checksum up to collisions) + argmax + top-2 logits.
  python accept93.py --arm fp16|w4kv2 --engines e93:fake,e93:packed,e85 --Bs 1,8,24 --out <dir>      (cwd = search_tf5)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93 as E93
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--engines', required=True); ap.add_argument('--Bs', default='1,8,24')
ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t00 = time.time()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
its = [dict(x, ids=tok(chat(x['problem'] + SUF), add_special_tokens=False).input_ids) for x in json.load(open(os.environ['E89'] + '/results/items/math.json'))]
its.sort(key=lambda x: len(x['ids']))
qs = np.linspace(0, len(its) - 1, 8).round().astype(int).tolist()
tests = [dict(its[i], test=j, cap=a.ntok) for j, i in enumerate(qs)]
rng = np.random.default_rng(93); rest = [x for i, x in enumerate(its) if i not in qs]; fill = [dict(rest[i], test=None, cap=int(rng.integers(40, 900))) for i in rng.permutation(len(rest))[:40]]
q24 = list(fill); pos = [0, 3, 7, 12, 20, 26, 33, 40]
for p, t in zip(pos, tests): q24.insert(p, t)
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], flush=True)

ev, cfg = E85.build_ev(); arch = E85.arch_of(a.arm, cfg['linear']); model = ev.sample(arch); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
W = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
summary = {}
for spec in a.engines.split(','):
    if spec == 'e85':
        class Eng(E85.Engine):
            run = E93.Engine.run
        eng = Eng(model, fp=a.arm == 'fp16'); eng.on_step = None; path = 'fp' if a.arm == 'fp16' else 'fake'
    else:
        path = spec.split(':')[1] if a.arm != 'fp16' else 'fp'; eng = E93.Engine(model, mode=path)
    name = f"{spec.split(':')[0]}_{path}"
    if name in summary: continue
    rec = {}
    for B in map(int, a.Bs.split(',')):
        groups = [[t] for t in tests] if B == 1 else ([tests] if B == 8 else [q24])
        R_ = {t['test']: dict(cs=[], am=[], top2=[], prompt_len=len(t['ids'])) for t in tests}
        def on_step(act, lg, prefill=False):
            ix = [i for i, st in enumerate(act) if st['it'].get('test') is not None]
            if not ix: return
            x = lg[ix].float().contiguous(); cs = (x.view(torch.int32).to(torch.int64) * W).sum(1); tv, ti = x.topk(2)
            for j, (c, t2, i2) in enumerate(zip(cs.tolist(), tv.tolist(), ti[:, 0].tolist())):
                r = R_[act[ix[j]]['it']['test']]; r['cs'].append(c); r['am'].append(i2); r['top2'].append(t2)
        eng.on_step = on_step; ts = time.time(); ntok = 0
        for grp in groups:
            eng.alloc(min(B, len(grp)), max(len(x['ids']) for x in grp) + a.ntok + 16)
            def done(it, r):
                nonlocal_ntok[0] += r['n_tokens']
            nonlocal_ntok = [0]
            eng.run(grp, a.ntok, greedy=True, seed=93, on_done=done, stops=(), log=lambda m: print(m, flush=True)); ntok += nonlocal_ntok[0]
            eng.free()
        sec = time.time() - ts
        rec[B] = R_; print(f'[acc] {a.arm} {name} B={B} {sec:.0f}s {ntok} tokens', flush=True)
        assert all(len(R_[t['test']]['cs']) == a.ntok for t in tests), [len(R_[t['test']]['cs']) for t in tests]
    # comparison vs B = 1
    cmp = {}
    for B in rec:
        if B == 1: continue
        per = []
        for t in tests:
            r1, rb = rec[1][t['test']], rec[B][t['test']]
            d = [i for i, (x, y) in enumerate(zip(r1['cs'], rb['cs'])) if x != y]
            dg = [i for i, (x, y) in enumerate(zip(r1['am'], rb['am'])) if x != y]
            per.append(dict(test=t['test'], prompt_len=len(t['ids']), steps=len(r1['cs']), n_diff_steps=len(d), first_diff_step=d[0] if d else None,
                            first_token_divergence=dg[0] if dg else None,
                            top1_abs_diff_at_first_diff=None if not d else abs(r1['top2'][d[0]][0] - rb['top2'][d[0]][0])))
        cmp[f'B1_vs_B{B}'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 for p in per), per_prompt=per)
    summary[name] = cmp
    json.dump(dict(arm=a.arm, engine=name, tests=[dict(id=t['id'], prompt_len=len(t['ids'])) for t in tests], rec={str(k): v for k, v in rec.items()}, cmp=cmp),
              open(f'{a.out}/{a.arm}_{name}.json', 'w'))
    print(f'[acc] {a.arm} {name}', json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), flush=True)
json.dump(summary, open(f'{a.out}/{a.arm}_summary.json', 'w'), indent=1)
print(f'[acc] done {time.time() - t00:.0f}s', flush=True)
