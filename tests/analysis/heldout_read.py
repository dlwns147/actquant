# 11-30 OPTIMIZER'S-CURSE READ (registered PROJECT.md 11-30 17:09): shift = ln J(held-out 16 docs) - ln J(search 16 docs) per pick; s0le vs knapsack / grid
import sys, json, numpy as np
sys.path.insert(0, '.')
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
for m, kd, kf in (('Qwen3-8B', '2611101700_{m}_{T}_finals', lambda b: 2 * b + 1), ('Llama-3.1-8B-Instruct', '2610150100_{m}_{T}_mckpfp16keep', lambda b: b)):
    H = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f'save/aoe/{m}_heldout.jsonl'))}
    S = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f'save/aoe/{m}_verdict.jsonl'))}
    sh = lambda k: np.log(H[k]) - np.log(S[k]) if k in H and k in S else np.nan
    s0 = f'save/awq_table/2611231600_{m}_{T}_s0le'; K = 'save/awq_table/' + kd.format(m=m, T=T); G = f'save/awq_table/2611230600_{m}_{T}_grid'
    print(f'== {m}: per budget shift = ln J held-out - ln J search docs (s0le | knapsack | grid{" | old-ours" if "Qwen3" in m else ""}) and held-out ln J(knapsack) - ln J(s0le)')
    D = {'knap': [], 'grid': []}
    for b in range(10):
        a, k, g = sh((s0, str(b))), sh((K, str(kf(b)))), sh((G, str(b))); o = sh((K, str(2 * b))) if 'Qwen3' in m else np.nan
        dk_h = np.log(H.get((K, str(kf(b))), np.nan)) - np.log(H.get((s0, str(b)), np.nan)); dk_s = np.log(S.get((K, str(kf(b))), np.nan)) - np.log(S.get((s0, str(b)), np.nan))
        D['knap'].append(a - k); D['grid'].append(a - g)
        print(f'  b{b}: {a:+.3f} | {k:+.3f} | {g:+.3f}' + (f' | {o:+.3f}' if 'Qwen3' in m else '') + f'   knapsack - s0le ln J: search {dk_s:+.3f} -> held-out {dk_h:+.3f}')
    for nm, v in D.items():
        v = np.array(v); v = v[~np.isnan(v)]; B = [rng.choice(v, len(v)).mean() for _ in range(5000)]; lo, hi = np.percentile(B, [2.5, 97.5])
        print(f'  shift(s0le) - shift({nm}): mean {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(v)} budgets' + ('  BIAS CONFIRMED' if lo > 0 else ''))
