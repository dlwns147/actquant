"""E-0093 step 9 acceptance of engine93s (= accept93x with: reference = engine93x PACKED at B = 1 (its greedy tokens and logits; the
old kernel), tested = engine93s (new kernel + CUDA graphs) at B = 1 / 8 / 24 / 128 forced to the reference tokens; "gap" = engine93s
B = 1 logits vs engine93x packed logits of the same step). Doc of accept93x follows.
E-0093 step 6 acceptance (dense Qwen3-8B, W4 weights + mixed per-layer K / V bits, engine93x).
 1. fake (engine93x mode 'fake' = engine85's fake-quant rule) at B = 1: each of the 8 test prompts alone, greedy, ntok tokens, no
    stop; every step's fp32 logits row kept (CPU).
 2. packed (mode 'packed') at B = 1 / 8 / 24 / 128 with the test rows FORCED to the fake run's tokens (same inputs at every B and
    in both paths). B = 24 / 128: test rows queued among fillers with caps 40..900 (rows finish, move, refill).
    Per test step: 64-bit checksum of the fp32 logits row (bitwise test across B), argmax, top-2; at B = 1 also the gap to the
    fake logits of the same step (max |logit diff| over the vocab, argmax agreement, fake / packed top-1 margin).
  python accept93x.py --cfg mixA|mixB|w4kv2|w4kv4 --Bs 1,8,24,128 --out <dir>      (cwd = search_tf5, env code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X, engine93s as S
from transformers import AutoTokenizer
from accept93x_cfgs import CFGS
ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--Bs', default='1,8,24,128')
ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t00 = time.time()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
its = [dict(x, ids=tok(chat(x['problem'] + SUF), add_special_tokens=False).input_ids) for x in json.load(open(os.environ['E89'] + '/results/items/math.json'))]
its.sort(key=lambda x: len(x['ids']))
qs = np.linspace(0, len(its) - 1, 8).round().astype(int).tolist()
tests = [dict(its[i], test=j, cap=a.ntok) for j, i in enumerate(qs)]
rest = [x for i, x in enumerate(its) if i not in qs]
def queue(B):
    rng = np.random.default_rng(93); nf = max(40, B + 16); perm = rng.permutation(len(rest))
    fill = [dict(rest[perm[i % len(perm)]], test=None, cap=int(rng.integers(40, 900))) for i in range(nf)]
    pos = np.linspace(0, nf, 8).round().astype(int).tolist(); q = list(fill)
    for k, (p, t) in enumerate(zip(pos, tests)): q.insert(p + k, t)
    return q
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], flush=True)

ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of('w4kv4', cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
kb, vb = CFGS[a.cfg]; X.set_kv_bits(model, kb, vb)
print('[acc] cfg', a.cfg, 'k_bits', kb, 'v_bits', vb, flush=True)
W = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
cs_of = lambda x: (x.view(torch.int32).to(torch.int64) * W).sum(1)

# ---- 1. reference: engine93x packed, B = 1
eng = X.Engine(model, mode='packed'); FK = {}
for t in tests:
    rows = []; eng.on_step = lambda act, lg, prefill=False: rows.append(lg[0].float().cpu())
    eng.alloc(1, len(t['ids']) + a.ntok + 16); got = {}
    eng.run([t], a.ntok, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None); eng.free()
    FK[t['test']] = dict(gen=got['gen_ids'], lg=rows); assert len(rows) == a.ntok
    print(f"[acc] ref(e93x packed) test {t['test']} len {len(t['ids'])} done {time.time() - t00:.0f}s", flush=True)
nan_fake = {k: int(sum(torch.isnan(r).any().item() for r in v['lg'])) for k, v in FK.items()}

# ---- 2. packed, forced tokens
eng = S.Engine(model); rec = {}; gap = {}; wall = {}
for B in map(int, a.Bs.split(',')):
    ft = [dict(t, force=FK[t['test']]['gen']) for t in tests]
    groups = [[t] for t in ft] if B == 1 else ([ft] if B == 8 else [[dict(x, force=FK[x['test']]['gen']) if x.get('test') is not None else x for x in queue(B)]])
    R_ = {t['test']: dict(cs=[], am=[], top2=[]) for t in tests}; G_ = {t['test']: [] for t in tests}
    def on_step(act, lg, prefill=False):
        ix = [i for i, st in enumerate(act) if st['it'].get('test') is not None]
        if not ix: return
        x = lg[ix].float().contiguous(); cs = cs_of(x); tv, ti = x.topk(2)
        for j, i in enumerate(ix):
            tid = act[i]['it']['test']; r = R_[tid]; step = len(r['cs'])
            r['cs'].append(int(cs[j])); r['am'].append(int(ti[j, 0])); r['top2'].append([float(tv[j, 0]), float(tv[j, 1])])
            if B == 1:
                f = FK[tid]['lg'][step].to(x.device); d = (x[j] - f).abs()
                G_[tid].append(dict(max_abs=float(d.max()), am_agree=int(f.argmax()) == int(ti[j, 0]), fake_margin=float(f.topk(2).values.diff().abs()),
                                    packed_margin=float(tv[j, 0] - tv[j, 1]), nan=bool(torch.isnan(x[j]).any())))
    eng.on_step = on_step; ts = time.time(); ntok = [0]
    for grp in groups:
        eng.alloc(min(B, len(grp)), max(len(x['ids']) for x in grp) + 900 + a.ntok + 16)
        eng.run(grp, a.ntok, greedy=True, seed=93, on_done=lambda it, r: ntok.__setitem__(0, ntok[0] + r['n_tokens']), stops=(), log=lambda m: print(m, flush=True))
        eng.free()
    wall[B] = time.time() - ts; rec[B] = R_
    if B == 1: gap = G_
    assert all(len(R_[t['test']]['cs']) == a.ntok for t in tests), [len(R_[t['test']]['cs']) for t in tests]
    print(f'[acc] {a.cfg} packed B={B} {wall[B]:.0f}s {ntok[0]} tokens', flush=True)

cmp = {}
for B in rec:
    if B == 1: continue
    per = []
    for t in tests:
        r1, rb = rec[1][t['test']], rec[B][t['test']]; d = [i for i, (x, y) in enumerate(zip(r1['cs'], rb['cs'])) if x != y]
        per.append(dict(test=t['test'], prompt_len=len(t['ids']), n_diff_steps=len(d), first_diff_step=d[0] if d else None))
    cmp[f'B1_vs_B{B}'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 for p in per), per_prompt=per)
gsum = []
for t in tests:
    g = gap[t['test']]; ma = [x['max_abs'] for x in g]; dis = [i for i, x in enumerate(g) if not x['am_agree']]
    gsum.append(dict(test=t['test'], prompt_len=len(t['ids']), max_logit_gap=max(ma), median_logit_gap=float(np.median(ma)), argmax_agree=1 - len(dis) / len(g),
                     n_disagree=len(dis), disagree_steps=dis[:20], fake_margin_at_disagree=[round(g[i]['fake_margin'], 3) for i in dis[:20]],
                     packed_nan_steps=sum(x['nan'] for x in g), fake_nan_steps=nan_fake[t['test']]))
out = dict(cfg=a.cfg, k_bits=kb, v_bits=vb, ntok=a.ntok, wall_s=wall, cmp=cmp, packed_vs_fake=gsum,
           fake_text={t['test']: tok.decode(FK[t['test']]['gen'][:200]) for t in tests[:3]})
json.dump(out, open(f'{a.out}/{a.cfg}_summary.json', 'w'), indent=1)
json.dump(dict(rec={str(k): v for k, v in rec.items()}, gap=gap), open(f'{a.out}/{a.cfg}_steps.json', 'w'))
print('[acc]', a.cfg, json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), json.dumps([(x['max_logit_gap'], x['argmax_agree']) for x in gsum]), flush=True)
print(f'[acc] done {time.time() - t00:.0f}s', flush=True)
