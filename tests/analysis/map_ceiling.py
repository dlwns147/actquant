# 11-22 08:0x reliability ceiling of the axis-alone maps: how well does one benchmark type's per-GiB damage rank the 21 cells of another's,
# vs J / C / dCE (from the ctxfid / ctxce runs)? If benchmark-vs-benchmark agreement ~ J-vs-benchmark, J is at the ceiling of cell ranking.
import os, sys, json, csv, numpy as np
from scipy.stats import spearmanr
src = open('tests/analysis/ctx_an.py').read().split('for m, cf_, KN, kf in')[0]; exec(src)
for m, cf_ in [('Qwen3-8B', 'qwen3'), ('Llama-3.1-8B-Instruct', 'llama')]:
    cfg = json.load(open(f'config/{cf_}.json'))[m]
    mem = lambda a, n: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=n, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
    AD = f'save/awq_table/2611210130_{m}_{T}_axisalone'; AA = list(csv.DictReader(open(AD + '/archs.csv'))); a0 = json.loads(AA[0]['arch_json'])
    lbsub = 'm_lb16k_h200' if m.startswith('Qwen') else 'm_lb16k_pro'
    MAPS = {'HELMET32K': (lambda i: helmet(AD, 'm_helmet50_32768_h200', i, 32768), 32768), 'LongBench16K': (lambda i: lb(AD, lbsub, i), 16384), 'LongGen': (lambda i: lgb(AD, i), 16384)}
    R = {}
    for d in ('2611220600_ctxfid', '2611220730_ctxce'):
        for sh in range(4):
            f = f'save/awq_table/{d}/{m}/L32768/shard{sh}.jsonl'
            if os.path.exists(f):
                for x in map(json.loads, open(f)): R.setdefault(x['id'], {}).update({k: float(np.mean(v)) for k, v in x.items() if k in ('J', 'C', 'dCE')})
    V = {}
    for nm, (fn, L) in MAPS.items():
        F = fn(0); v = {}
        for r in AA[1:]:
            X = fn(int(r['idx'])); g = mem(a0, L) - mem(json.loads(r['arch_json']), L)
            v[r['who']] = ((np.mean([F[k] - X[k] for k in F]) if isinstance(F, dict) else F - X) / g, g)
        V[nm] = v
    cells = [r['who'] for r in AA[1:]]
    print(f'== {m}: Spearman per GiB over 21 cells (benchmark vs benchmark; readings vs each benchmark at that benchmark\'s length)')
    names = list(MAPS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            print(f'   {a} vs {b}: {spearmanr([V[a][c][0] for c in cells], [V[b][c][0] for c in cells])[0]:+.2f}')
    mean_other = {c: np.mean([np.argsort(np.argsort([V[n][cc][0] for cc in cells]))[cells.index(c)] for n in names]) for c in cells}
    for nm in names:
        oth = [n for n in names if n != nm]
        avg = [np.mean([np.argsort(np.argsort([V[n][cc][0] for cc in cells]))[cells.index(c)] for n in oth]) for c in cells]
        line = f'   {nm}: mean rank of the OTHER two benchmarks {spearmanr(avg, [V[nm][c][0] for c in cells])[0]:+.2f}'
        for k in ('J', 'C', 'dCE'):
            line += f' | {k} {spearmanr([R[c][k] / V[nm][c][1] for c in cells], [V[nm][c][0] for c in cells])[0]:+.2f}'
        print(line)
