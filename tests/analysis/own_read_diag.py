# 11-26 read of own_text_diag (job 1614834) on the wcur set: rows 2i = ours (s0le), 2i+1 = knapsack-FP16 at budget i.
# Per budget: J (teacher-forced, search documents) and the FREE-RUNNING readings on the same 16 prompts: O = mean sqrt JSD at the
# compressed model's own greedy states, first divergence from FP16's greedy text (tokens), argmax-flip rate, and the per-token JSD split
# by FP16's entropy at that state (lower / upper half). Compared with the verdict macro difference ours - knapsack (headroom_xfit s0le
# column, A100 verdict): which reading has the verdict's sign at each budget? Diagnosis, no rule decides the method here.
import json, csv, glob, numpy as np
V = {'4.548': +2.59, '4.750': -0.79, '4.953': -0.26, '5.155': -1.28, '5.357': +1.63, '5.559': +0.09, '5.762': -1.07, '5.964': -0.60, '6.165': +0.61, '6.368': -0.03}
R = {str(r['idx']): r for r in csv.DictReader(open(glob.glob('save/awq_table/2611262200_Qwen3-8B_*_wcur/archs.csv')[0]))}
D = {str(x['idx']): x for x in map(json.loads, open('save/owntext/Qwen3-8B_wcur_diag.jsonl'))}
def rd(x):
    O = x['O']; tok = np.concatenate([o['tok'] for o in O]); H = np.concatenate([o['fp_H'] for o in O]); fl = np.concatenate([o['flip'] for o in O])
    return dict(J=x['J'], O=np.mean([o['root'] for o in O]), fd=np.mean([o['first_div'] for o in O]), flip=fl.mean(), tok=tok, H=H, O_doc=np.array([o['root'] for o in O]))
print('== budget | verdict ours-knap | 100 ln(J o/k) | 100 ln(O o/k) [doc bootstrap] | first divergence o / k | flip rate o / k | sqrtJSD low-H half o/k | high-H half o/k')
agree = {'J': [], 'O': [], 'fd': []}
for i in range(10):
    o, k = D.get(str(2 * i)), D.get(str(2 * i + 1))
    if o is None or k is None: continue
    b = R[str(2 * i)]['budget']; a, c = rd(o), rd(k); med = np.median(np.r_[a['H'], c['H']])
    rg = np.random.default_rng(0); n = len(a['O_doc']); bs = [100 * np.log(a['O_doc'][j].mean() / c['O_doc'][j].mean()) for j in (rg.integers(0, n, n) for _ in range(2000))]
    lo_ = lambda r, f: np.sqrt(r['tok'][f(r['H'])]).mean()
    dJ, dO = 100 * np.log(a['J'] / c['J']), 100 * np.log(a['O'] / c['O']); v = V.get(b, np.nan)
    agree['J'].append(np.sign(-dJ) == np.sign(v)); agree['O'].append(np.sign(-dO) == np.sign(v)); agree['fd'].append(np.sign(a['fd'] - c['fd']) == np.sign(v))
    print(f'  {b} | {v:+.2f} | {dJ:+6.1f} | {dO:+6.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}] | {a["fd"]:5.1f} / {c["fd"]:5.1f} | {a["flip"]:.3f} / {c["flip"]:.3f} | '
          f'{lo_(a, lambda h: h <= med):.3f} / {lo_(c, lambda h: h <= med):.3f} | {lo_(a, lambda h: h > med):.3f} / {lo_(c, lambda h: h > med):.3f}')
print('  share of budgets where the reading favours the config the verdict favours: ' + ', '.join(f'{k} {np.mean(v_):.2f} ({len(v_)})' for k, v_ in agree.items()))
print(f'  cost per config (s): ' + ', '.join(f'{x["sec_J"]}+{x["sec_gen"]}' for x in list(D.values())[:4]))
