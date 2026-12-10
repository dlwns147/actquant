"""E-0093 step 14 acceptance of engine93sw (packed W GEMM) vs engine93sp3 (bf16 fake weights), same model, same KV path.
  python accept93sw.py --cfg knap5.155|w4kv2 --Bs 1,8,24,128 --ntok 1024 --out <dir>
(a) per linear on real 32-row inputs (hooked from a 300-token prefill): wmm vs F.linear(x, fake): max abs / rel gap, frac bitwise,
    by layer type and bits; plus the packed-rebuild check (k93w4.attach asserts 0 differing values).
(b) sw B1 vs B8 / 24 / 128 (fillers, refills, row moves): checksum of every logits row of the 8 test prompts, bitwise.
(c) sp3 B1 greedy (reference tokens) vs sw B1 forced to them: per step max |logit gap|, argmax agreement, top-2 margins.
Prompts / fillers / queue: exactly accept93sp3's (3 single MATH problems <= 128 tokens, 5 joined prompts of 300-3,000 tokens)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X, engine93sp as SP, engine93sp3 as SP3, engine93sw as SW, k93w4 as W
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--Bs', default='1,8,24,128')
ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t00 = time.time()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
PROB = [x['problem'] for x in json.load(open(os.environ['E89'] + '/results/items/math.json'))]
single = lambda j: dict(problem=PROB[j], ids=tok(chat(PROB[j] + SUF), add_special_tokens=False).input_ids)
def build(start, target):
    j = start; txt = []
    while True:
        txt.append(PROB[j % len(PROB)]); j += 1
        u = 'Solve the last of these problems.\n\n' + '\n\n'.join(f'Problem {i + 1}: {t}' for i, t in enumerate(txt))
        ids = tok(chat(u + SUF), add_special_tokens=False).input_ids
        if len(ids) >= target: return dict(problem=u, ids=ids)
SG = [single(j) for j in range(len(PROB))]
short = []                                                  # three problems as they are, <= R tokens, from three length bands
for lo, hi in ((0, 80), (81, 110), (111, 128)):
    short.append(next(x for x in SG if lo <= len(x['ids']) <= hi and x not in short))
longs = [build(37 * j, T) for j, T in enumerate((300, 600, 1200, 2200, 3000))]
tests = [dict(x, test=j, idx=100000 + j, cap=a.ntok) for j, x in enumerate(short + longs)]
rng0 = np.random.default_rng(931)
rest = [dict(SG[int(rng0.integers(0, len(SG)))], idx=200000 + i) if i % 2 == 0 else dict(build(int(rng0.integers(0, len(PROB))), int(rng0.integers(130, 1500))), idx=200000 + i)
        for i in range(160)]
def queue(B):
    rng = np.random.default_rng(93); nf = max(40, B + 16); perm = rng.permutation(len(rest))
    fill = [dict(rest[perm[i % len(perm)]], test=None, cap=int(rng.integers(40, 900))) for i in range(nf)]
    pos = np.linspace(0, nf, 8).round().astype(int).tolist(); q = list(fill)
    for k, (p, t) in enumerate(zip(pos, tests)): q.insert(p + k, t)
    return q
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], 'fillers <= R:', sum(len(x['ids']) <= X.R for x in rest), '/', len(rest), flush=True)


ev, cfg, model, INFO = SW.build(a.cfg, keep_fake=True)
KV = SP.set_arch_kv(model, None)
print('[acc] cfg', a.cfg, 'linears packed', len(INFO), 'bits', {b: sum(i['bits'] == b for i in INFO) for b in (2, 3, 4)}, 'kv', json.dumps(KV), flush=True)
WB = SW.weight_bytes(model); print('[acc] weight bytes', json.dumps(WB), flush=True)
HW = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
cs_of = lambda x: (x.view(torch.int32).to(torch.int64) * HW).sum(1)

# ---- (a) per-linear gap on real inputs
import torch.nn.functional as F
LG = []; hooks = []
def mkhook(li, n):
    def f(m, inp, out):
        x = inp[0].reshape(-1, m.K)
        if x.shape[0] < 64: return
        for r0 in (0, x.shape[0] - 32):
            x32 = x[r0:r0 + 32].contiguous(); ref = F.linear(x32, m.fake); y = W.wmm(x32, m.wq, m.sc, m.zp, m.b, m.N, m.K); d = (y.float() - ref.float()).abs()
            LG.append(dict(layer=li, name=n, bits=m.b, rows=r0, max_abs=float(d.max()), max_rel=float(d.max() / ref.float().abs().max()),
                           frac_bitwise=float((d == 0).float().mean()), mean_abs=float(d.mean()), ref_absmax=float(ref.float().abs().max())))
    return f
W.set_mode(model, 'fake')
for li, lay in enumerate(model.model.layers):
    for n in W.LIN: hooks.append(lay.get_submodule(n).register_forward_hook(mkhook(li, n)))
_e = SP3.Engine(model); _e.alloc(1, len(tests[3]['ids']) + 64)
with torch.no_grad():
    _e.prefill(tests[3]['ids'], 0)
_e.free(); del _e
for h in hooks: h.remove()
LGS = {}
for r in LG:
    k = f"{r['name'].split('.')[-1]}_w{r['bits']}"; s = LGS.setdefault(k, dict(n=0, max_abs=0, max_rel=0, min_frac_bitwise=1, mean_abs=0))
    s['n'] += 1; s['max_abs'] = max(s['max_abs'], r['max_abs']); s['max_rel'] = max(s['max_rel'], r['max_rel']); s['min_frac_bitwise'] = min(s['min_frac_bitwise'], r['frac_bitwise']); s['mean_abs'] += r['mean_abs']
for s in LGS.values(): s['mean_abs'] /= s['n']
print('[acc] (a) per-linear gap', json.dumps(LGS), flush=True)

# ---- (c) reference: engine93sp3 on the fake weights, B = 1 greedy
W.set_mode(model, 'fake'); eng = SP3.Engine(model); REF = {}
for t in tests:
    rows = []; eng.on_step = lambda act, lg, prefill=False: rows.append(lg[0].to(torch.bfloat16).cpu())
    eng.alloc(1, len(t['ids']) + a.ntok + 16); got = {}
    eng.run([t], a.ntok, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None); eng.free()
    REF[t['test']] = dict(gen=got['gen_ids'], lg=rows); eng.dec_log = []; assert len(rows) == a.ntok
    print(f"[acc] ref(sp3) test {t['test']} len {len(t['ids'])} done {time.time() - t00:.0f}s", flush=True)
del eng; torch.cuda.empty_cache()

# ---- (b) + (c): engine93sw, forced to the reference tokens
W.set_mode(model, 'packed'); eng = SW.Engine(model); rec = {}; gap = {}; wall = {}
for B in map(int, a.Bs.split(',')):
    ft = [dict(t, force=REF[t['test']]['gen']) for t in tests]
    groups = [[t] for t in ft] if B == 1 else ([ft] if B == 8 else [[dict(x, force=REF[x['test']]['gen']) if x.get('test') is not None else x for x in queue(B)]])
    R_ = {t['test']: dict(cs=[], am=[], top2=[]) for t in tests}; G_ = {t['test']: [] for t in tests}
    def on_step(act, lg, prefill=False):
        ix = [i for i, st in enumerate(act) if st['it'].get('test') is not None]
        if not ix: return
        x = lg[ix].float().contiguous(); cs = cs_of(x); tv, ti = x.topk(2)
        for j, i in enumerate(ix):
            tid = act[i]['it']['test']; r = R_[tid]; step = len(r['cs'])
            r['cs'].append(int(cs[j])); r['am'].append(int(ti[j, 0])); r['top2'].append([float(tv[j, 0]), float(tv[j, 1])])
            if B == 1:
                f = REF[tid]['lg'][step].to(x.device).float(); d = (x[j] - f).abs(); fv = f.topk(2).values
                G_[tid].append(dict(max_abs=float(d.max()), am_agree=int(f.argmax()) == int(ti[j, 0]), ref_margin=float(fv[0] - fv[1]),
                                    sw_margin=float(tv[j, 0] - tv[j, 1]), nan=bool(torch.isnan(x[j]).any()), ref_tok=int(f.argmax()), sw_tok=int(ti[j, 0])))
    eng.on_step = on_step; ts = time.time(); ntok = [0]
    for grp in groups:
        eng.alloc(min(B, len(grp)), max(len(x['ids']) for x in grp) + 900 + a.ntok + 16)
        eng.run(grp, a.ntok, greedy=True, seed=93, on_done=lambda it, r: ntok.__setitem__(0, ntok[0] + r['n_tokens']), stops=(), log=lambda m: print(m, flush=True))
        eng.dec_log = []; eng.free()
    wall[B] = time.time() - ts; rec[B] = R_
    if B == 1: gap = G_
    assert all(len(R_[t['test']]['cs']) == a.ntok for t in tests), [len(R_[t['test']]['cs']) for t in tests]
    print(f'[acc] {a.cfg} sw B={B} {wall[B]:.0f}s {ntok[0]} tokens', flush=True)

cmp = {}
for B in rec:
    if B == 1: continue
    per = []
    for t in tests:
        r1, rb = rec[1][t['test']], rec[B][t['test']]; d = [i for i, (x, y) in enumerate(zip(r1['cs'], rb['cs'])) if x != y]
        per.append(dict(test=t['test'], prompt_len=len(t['ids']), n_diff_steps=len(d), first_diff_step=d[0] if d else None))
    cmp[f'B1_vs_B{B}'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 for p in per), per_prompt=per)
gsum = []; examples = []
for t in tests:
    g = gap[t['test']]; ma = [x['max_abs'] for x in g]; dis = [i for i, x in enumerate(g) if not x['am_agree']]; n = len(t['ids'])
    gsum.append(dict(test=t['test'], prompt_len=n, short=n <= X.R, step0_gap=ma[0], max_logit_gap=max(ma), median_logit_gap=float(np.median(ma)),
                     p99_logit_gap=float(np.percentile(ma, 99)), argmax_agree=1 - len(dis) / len(g), n_disagree=len(dis), disagree_steps=dis[:20],
                     ref_margin_at_disagree=[round(g[i]['ref_margin'], 3) for i in dis[:20]], sw_margin_at_disagree=[round(g[i]['sw_margin'], 3) for i in dis[:20]],
                     sw_nan_steps=sum(x['nan'] for x in g)))
    for i in dis[:2]:
        examples.append(dict(test=t['test'], step=i, ref_tok=tok.decode([g[i]['ref_tok']]), sw_tok=tok.decode([g[i]['sw_tok']]), ref_margin=g[i]['ref_margin'], sw_margin=g[i]['sw_margin'],
                             context=tok.decode(REF[t['test']]['gen'][max(0, i - 12):i])))
out = dict(cfg=a.cfg, kv=KV, weight_bytes=WB, n_linears=len(INFO), bits_count={b: sum(i['bits'] == b for i in INFO) for b in (2, 3, 4)}, packed_rebuild_differing_values=0,
           per_linear_gap=LGS, test_prompt_lens=[len(t['ids']) for t in tests], ntok=a.ntok, wall_s=wall, cmp=cmp, sw_vs_sp3=gsum, disagree_examples=examples,
           ref_text={t['test']: tok.decode(REF[t['test']]['gen'][:200]) for t in tests}, kcfg={f'{k[0]}x{k[1]}': v for k, v in W.CFG.items()})
json.dump(out, open(f'{a.out}/{a.cfg}_sw_summary.json', 'w'), indent=1)
json.dump(dict(rec={str(k): v for k, v in rec.items()}, gap=gap, per_linear=LG), open(f'{a.out}/{a.cfg}_sw_steps.json', 'w'))
print('[acc]', a.cfg, json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), json.dumps([(x['max_logit_gap'], round(x['argmax_agree'], 4)) for x in gsum]), flush=True)
