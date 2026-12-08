"""MLP vs attention price check (PROJECT.md 11-09 22:42): one layer's attention or MLP linears at 2 bits, rest FP16 (twin/wprice_plan_<m>.json).
Price per nat p = charge / J (J = end-to-end JSD, the real damage on the same documents). R = (sum_mlp charge / sum_mlp J) / (sum_attn charge /
sum_attn J), layer bootstrap 2000. ATTENTION-BIASED iff CI upper of ln R < 0 in both models. Charges: T = sum F (Ah + Ch), S = sum F Ah.
Also reported: J corrected by the FP16-twice floor (reference_shard0.json), and the price by depth thirds.
Usage: python tests/wprice_ana.py Llama-3.1-8B-Instruct,Qwen2.5-7B-Instruct"""
import json, sys
import numpy as np

rng = np.random.default_rng(0); ok = {}
for m in sys.argv[1].split(','):
    F = np.array(json.load(open(f'save/awq_table/2611090200_route/{m}_fisher/fisher.json'))['F'])
    d = f'save/awq_table/2611092240_wprice/{m}'
    R = {r['id']: r for r in map(json.loads, open(f'{d}/shard0.jsonl'))}
    J0 = float(np.mean(json.load(open(f'{d}/reference_shard0.json'))['J']))
    L = sorted({int(k.split('_L')[1]) for k in R if f'attn_L{k.split("_L")[1]}' in R and f'mlp_L{k.split("_L")[1]}' in R})
    def val(p, l, kind, floor=False):
        r = R[f'{p}_L{l}']; J = float(np.mean(r['J'])) - (J0 if floor else 0.0)
        A = (F * np.array(r['Ah'])).sum(); C = (F * np.array(r['Ch'])).sum()
        return J, (A + C if kind == 'T' else A)
    print(f'{m}: {len(L)} layers with both parts; FP16-twice J floor {J0:+.2e}')
    for kind in ('T', 'S'):
        for floor in (False, True):
            X = np.array([[*val('mlp', l, kind, floor), *val('attn', l, kind, floor)] for l in L])   # Jm, Cm, Ja, Ca
            lr = lambda X_: np.log((X_[:, 1].sum() / X_[:, 0].sum()) / (X_[:, 3].sum() / X_[:, 2].sum()))
            b = [lr(X[rng.integers(0, len(L), len(L))]) for _ in range(2000)]; lo, hi = np.percentile(b, [2.5, 97.5])
            thirds = [slice(0, len(L) // 3), slice(len(L) // 3, 2 * len(L) // 3), slice(2 * len(L) // 3, len(L))]
            th = ' '.join(f'{np.exp(lr(X[s])):.2f}' for s in thirds)
            print(f'   {kind} {"floor-corrected" if floor else "as registered  "}  R {np.exp(lr(X)):.3f} [{np.exp(lo):.3f}, {np.exp(hi):.3f}]  by depth thirds {th}'
                  f'   real damage sum MLP {X[:, 0].sum():.4f} attention {X[:, 2].sum():.4f}')
            if kind == 'T' and not floor:
                ok[m] = hi < 0
print('ATTENTION-BIASED' if ok and all(ok.values()) else 'NOT SHOWN BIASED', ok)
