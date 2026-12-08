# 11-26 EFFICIENCY (registered in PROJECT.md before the run; zero GPU): how many stage-2 evaluations does our search need before its pick
# (lowest J with memory <= b, s0le rule) has J <= the baseline's J at the same budget? Baselines: knapsack-FP16, knapJ (knapsack on the
# JSD table), grid. Their J = the same 16 search documents on A100 (jr4k / longJ shards; grid = the archive j); S0 rows check that the
# shard J equals the archive J. The knapsack's own cost is ~2,000 table evaluations (pick_convergence.py header). Usage: M=<m> python3 ...
import os, sys, json, csv, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
m = os.environ.get('M', 'Qwen3-8B'); cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ni = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
ids = {}
for p in (f'save/awq_table/2611220900_jr4k/{m}/shard*.jsonl', f'save/awq_table/2611231400_longJ/{m}/shard*.jsonl'):
    for f in glob.glob(p):
        for x in map(json.loads, open(f)): ids[x['id'].replace('knapJ:16384:', 'knapJ:')] = float(np.mean(x['J']))
B = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
D = f'save/awq_table/bo3/{m}_eps_moo4_keep'; H = json.load(open(D + '/iter_history.json'))
A = json.load(open(D + '/iter_200.stats'))['archive']; J = np.array([float(e[1]) for e in A]); M_ = np.array([ni(e[0]) for e in A])
gr = {float(r['budget']): float(r['j']) for r in csv.DictReader(open(f'save/awq_table/2611230600_{m}_{T}_grid/archs.csv')) if r['j']}
kid = {b: [k for k in ids if k.split(':')[0] in ('knap', 'S0', 'knapJ') and abs(float(k.split(':')[1]) - b) < 0.002] for b in B}
best = lambda b, n: J[:n][M_[:n] <= b].min() if (M_[:n] <= b).any() else np.inf
print(f'== {m}: {len(A)} evaluations archive; J of S0 rows in shards vs archive best (memory <= b):')
for b in B:
    s0 = [ids[k] for k in kid[b] if k.startswith('S0:')]
    if s0: print(f'   {b}: shard S0 J {s0[0]:.4f} vs archive best {best(b, len(A)):.4f}')
print('   evaluations until our pick has J <= baseline J (inf = never in the archive; seeds = 520)')
hist = [0] + list(range(1, len(H) + 1)); nev = [520] + [int(H[str(k)]['n_archive']) for k in range(1, 201) if str(k) in H]
nev = sorted(set(nev)); res = {}
for name, get in (('knapsack-FP16', lambda b: [ids[k] for k in kid[b] if k.startswith('knap:')]), ('knapJ', lambda b: [ids[k] for k in kid[b] if k.startswith('knapJ:')]),
                  ('grid', lambda b: [gr[b]] if b in gr else [])):
    out = []
    for b in B:
        v = get(b)
        if not v: out.append((b, None, None)); continue
        n = next((k for k in nev if best(b, k) <= v[0]), np.inf); out.append((b, n, v[0] / best(b, len(A))))
    res[name] = out
    print(f'  {name:14s} ' + ' | '.join(f'{b} {"n/a" if n is None else n} (J_base/J_ours {("n/a" if r is None else f"{r:.2f}")})' for b, n, r in out))
for name in res:
    v = [n for _, n, _ in res[name] if n is not None]
    print(f'  {name}: ours reaches its J within 520 evals at {sum(x <= 520 for x in v)}/{len(v)} budgets, within 2,000 at {sum(x <= 2000 for x in v)}/{len(v)}, ever {sum(np.isfinite(x) for x in v)}/{len(v)}')
