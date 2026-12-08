# 11-30 HEAD-GRANULAR K PRECISION FEASIBILITY DOE (registered PROJECT.md 11-30; model/head_bits.py). Qwen3-8B s0le picks at the two
# losing budgets (5.155 = idx 3, 5.762 = idx 6). Per budget: base (no 'h'), identity control (every head = its layer's bits, must equal
# base exactly), and R random equal-memory reallocations: every layer with K at 3 bits gets 4 of its 8 KV heads at 4 bits and 4 at 2
# (mean 3 -> memory unchanged; layers at 2 / 4 bits cannot move inside {2, 3, 4}). Seed 0. Writes archs.csv for correlation_eval.
import os, csv, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; m = 'Qwen3-8B'; R = int(os.environ.get('R', 4)); H = 8
src = list(csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))); rng = np.random.default_rng(0)
O = f'save/awq_table/2611301000_{m}_{T}_headdoe'; os.makedirs(O, exist_ok=True); rows = []
for b in (3, 6):
    a = json.loads(src[b]['arch_json']); L = [l for l, x in enumerate(a['q']['k']) if x[0] == 3]
    rows.append(dict(idx=len(rows), budget=src[b]['budget'], variant='base', arch_json=json.dumps(a, sort_keys=True)))
    ident = dict(a, h={'k': {str(l): [3] * H for l in L}}); rows.append(dict(idx=len(rows), budget=src[b]['budget'], variant='identity', arch_json=json.dumps(ident, sort_keys=True)))
    for r in range(R):
        hk = {}
        for l in L:
            bits = np.array([2] * H); bits[rng.permutation(H)[:H // 2]] = 4; hk[str(l)] = bits.tolist()
        rows.append(dict(idx=len(rows), budget=src[b]['budget'], variant=f'rand{r}', arch_json=json.dumps(dict(a, h={'k': hk}), sort_keys=True)))
    print(f'budget {src[b]["budget"]}: {len(L)} of {len(a["q"]["k"])} layers at K = 3 bits can be split per head')
with open(O + '/archs.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['idx', 'budget', 'variant', 'arch_json']); w.writeheader(); w.writerows(rows)
print(f'{len(rows)} configs -> {O}/archs.csv')
