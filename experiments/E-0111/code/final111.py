"""E-0111 exec_6: final tables, exactly-once check, results/metrics.json and results/per_unit.jsonl (for scripts/score.py). Plain python.
python final111.py <results/final dir> <results dir>"""
import json, sys, collections, statistics as st
F, R = sys.argv[1], sys.argv[2]
U = [json.loads(l) for l in open(f'{F}/per_unit_final.jsonl')]; cov = json.load(open(f'{R}/gs15/items/cov111.json'))
A = json.load(open(f'{F}/analysis111_final.json')); RU = json.load(open(f'{F}/ruler_summary.json')); res = json.load(open(f'{R}/reservation.json'))
arms = ['K3S5', 'K2', 'PK', 'LS', 'LSP_pm']; bn = lambda n: 'lt4' if n < 4096 else 'b4_8' if n < 8192 else 'b8_16' if n < 16384 else 'cap'
elig = [i for i in json.load(open(f'{R}/gs15/items/eligible111.json'))]
C = collections.Counter((u['arm'], u['set'], u['id'], u['k']) for u in U)
dups = sum(1 for v in C.values() if v > 1)
core = [u for u in U if u['set'] == 'pm' and u['arm'] in arms]
by = {(u['arm'], u['id'], u['k']): u for u in core}
b816 = sorted({u['id'] for u in core if bn(cov[u['id']]['a0_len']) == 'b8_16'})
full = [i for i in b816 if all((a, i, k) in by for a in arms for k in (0, 1, 2))]
exact = dict(duplicate_keys=dups, items_8_16_with_all_arms_seeds=len(full), cells_expected=len(full) * 15, cells_found=sum(1 for i in full for a in arms for k in (0, 1, 2) if (a, i, k) in by))
def tab(ids, seeds=(0, 1, 2)):
    out = {}
    for a in arms:
        rows = [by[(a, i, k)] for i in ids for k in seeds if (a, i, k) in by]
        n = len(rows); cap = sum(1 for r in rows if r['hit_cap']); ok = sum(r['value'] for r in rows)
        wrong = sum(1 for r in rows if not r['hit_cap'] and r['value'] < 0.5)
        out[a] = dict(n_items=len(ids), n_gen=n, acc=ok / n, capped=cap / n, wrong_uncapped=wrong / n, mean_n_gen=st.fmean(r['n_gen'] for r in rows))
    return out
lt8 = sorted(i for i in {u['id'] for u in core} if bn(cov[i]['a0_len']) in ('lt4', 'b4_8') and all((a, i, k) in by for a in arms for k in (0, 1, 2)))
T = dict(math_8_16=tab(full), math_lt8=tab(lt8))
Z = [u for u in U if u['set'] == 'pz' and u['arm'] in arms]; zb = {(u['arm'], u['id'], u['k']): u for u in Z}
zi = sorted(i for i in {u['id'] for u in Z} if all((a, i, k) in zb for a in arms for k in (0, 1, 2)))
zt = {}
for a in arms:
    rows = [zb[(a, i, k)] for i in zi for k in (0, 1, 2)]
    zt[a] = dict(n_items=len(zi), cell_acc=st.fmean(r['value'] for r in rows), exact=st.fmean(r['exact'] for r in rows), capped=sum(r['hit_cap'] for r in rows) / len(rows))
T['zebra'] = zt
# per_unit for score.py: one row per (arm, item), seed-averaged MATH 8-16K correctness
with open(f'{R}/per_unit.jsonl', 'w') as f:
    for a in arms:
        for i in full:
            f.write(json.dumps(dict(metric='math_8_16_acc', group=a, unit=i, value=st.fmean(by[(a, i, k)]['value'] for k in (0, 1, 2)), ran_on='gs15')) + '\n')
k = A['math_8_16 (accept_if endpoint)']
M = dict(experiment='E-0111', endpoint='MATH 8-16K, 556 items x 3 seeds, adjusted (external) primary and unadjusted beside', exactly_once=exact, tables=T,
         means=k['means'], LS=dict(ext_all=k['LS']['ext_all'], unadj_all=k['LS']['unadj_all'], cuped_est=k['LS']['cuped_est']),
         LSP_pm=dict(ext_all=k['LSP_pm']['ext_all'], unadj_all=k['LSP_pm']['unadj_all'], cuped_est=k['LSP_pm']['cuped_est']),
         secondary={s: {c: A[s][c]['unadj_all'] for c in ('LS', 'LSP_pm')} for s in ('math_4_16', 'zebra_4_16', 'pooled_4_16')},
         guard_math_lt8=A['guard_math_lt8'], guard_ruler=RU['ruler_ok'], ruler_table=RU['table'], decisions={d: A[d] for d in A if d.startswith('decision')},
         reservation_MB=dict(math=res['math']['R_MB'], math_peaks_MB={a: v['peak'] / 1e6 for a, v in res['math']['arms'].items()},
                             **{L: dict(R_MB=res[L]['R_MB'], peaks_MB={a: v['peak'] / 1e6 for a, v in res[L]['arms'].items()}) for L in ('ruler_8k', 'ruler_16k', 'ruler_32k')}),
         verdict='no switch policy qualifies; both retired (upper bound < +0.04); ship best incumbent among arms 1-3 = PK (progressive KV + fp32 state)')
json.dump(M, open(f'{R}/metrics.json', 'w'), indent=1)
print(json.dumps(exact)); 
for n, t in T.items():
    print(n)
    for a, v in t.items(): print(' ', a, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()})
