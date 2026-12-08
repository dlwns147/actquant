# REGISTERED 11-22 13:44 G2 RULE: J_r finals vs the knapsack (8-family verdict, the h12_judge verdict function: WIN / LOSS / ND by item
# bootstrap) and vs S0; long generation (MATH-500 thinking, lgb:30) paired vs S0 at 4.750 / 4.953 / 5.155 / 5.762.
# Usage: M=<model> JRD=<jrfinals dir name> python3 tests/analysis/jr_verdict.py
import os, sys, json, csv, glob, numpy as np
exec(open('tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
m = os.environ.get('M', 'Qwen3-8B'); Q = m.startswith('Qwen')
JD = f"save/awq_table/{os.environ['JRD']}"; S0P = f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep'
KN = f'save/awq_table/2611101700_{m}_{TAG}_finals' if Q else f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep'
JR = list(csv.DictReader(open(JD + '/archs.csv'))); rg2 = np.random.default_rng(0)
def lg(D, sub, i, s):
    f = glob.glob(f'{D}/{sub}/longgen_{i}/{s}_s0_n*.jsonl')
    return {x['input_sha256']: float(x['score']) for x in map(json.loads, open(f[0]))} if f else None
def pdiff(a, b):
    if a is None or b is None: return 'n/a'
    k = sorted(set(a) & set(b)); d = np.array([a[x] - b[x] for x in k]) * 100
    bs = [d[rg2.integers(len(d), size=len(d))].mean() for _ in range(2000)]; return f'{d.mean():+.1f} [{np.percentile(bs, 2.5):+.1f},{np.percentile(bs, 97.5):+.1f}]'
n_loss = {'S0': 0, 'JR': 0}
for i, r in enumerate(JR):
    b = r['budget']; ik = 2 * i + 1 if Q else i; kn = load(KN, H, L, ik); s0 = load(S0P, H, L, i)
    if 'same_as_jr' in r:   # I2 finals: rows equal to the J_r finals are read from there (FALLBACK = the J_r finals dir name)
        FB = f"save/awq_table/{os.environ['FALLBACK']}"; same = False; jr = load(FB, H, L, i) if r['same_as_jr'] == 'True' else load(JD, H, L, i)
    else:
        same = r['same_as_s0'] == 'True'; jr = s0 if same else load(JD, H, L, i)
    v0, v1 = verdict(s0, kn), verdict(jr, kn); vs = verdict(jr, s0) if not same else ('=', 'same config')
    n_loss['S0'] += v0[0] == 'LOSS'; n_loss['JR'] += v1[0] == 'LOSS'
    line = f'{b}: S0 vs knap {v0[0]} {v0[1]} | J_r vs knap {v1[0]} {v1[1]} | J_r vs S0 {vs[0]} {vs[1]}'
    if b in ('4.750', '4.953', '5.155', '5.762') and not same:
        line += f" | MATH vs S0 {pdiff(lg(JD, 'm_lgv2_a100', i, 'math500'), lg(S0P, 'm_lgv2_a100', i, 'math500'))} | lgb vs S0 {pdiff(lg(JD, 'm_lgb_h200', i, 'lgb_30'), lg(S0P, 'm_lgb_h200', i, 'lgb_30'))}"
    print(line)
print(f'8-family LOSS count vs the knapsack: S0 {n_loss["S0"]}, J_r {n_loss["JR"]}')
