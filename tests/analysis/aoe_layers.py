# 11-30 which layers carry the knapsack's attention-fidelity advantage at the Qwen3 loss budgets (AOE rows, knapsack row 2b+1 vs s0le row b)
import sys, json, csv, numpy as np
sys.path.insert(0, '.')
m = 'Qwen3-8B'; T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; S = f'save/awq_table/2611231600_{m}_{T}_s0le'; K = f'save/awq_table/2611101700_{m}_{T}_finals'
R = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/aoe/{m}_verdict.jsonl'))}
ks = list(csv.DictReader(open(K + '/archs.csv'))); s0 = list(csv.DictReader(open(S + '/archs.csv')))
for b in (3, 6, 0, 4):
    k, s = R[(K, str(2 * b + 1))], R[(S, str(b))]; ak, as_ = np.array(k['attn']), np.array(s['attn']); mk, ms = np.array(k['mlp']), np.array(s['mlp'])
    d = np.log(ak) - np.log(as_); dm = np.log(mk) - np.log(ms)
    A = json.loads(ks[2 * b + 1]['arch_json']); B = json.loads(s0[b]['arch_json'])
    att = lambda a, l: np.mean([a['q']['w'][f'self_attn.{x}_proj'][l] for x in 'qkvo'])
    print(f'== b{b}: ln(attn rel err) knapsack - ours, per layer (negative = knapsack better); first layer where |d| > 0.1: {next((l for l in range(len(d)) if abs(d[l]) > 0.1), None)}')
    print('  attn ' + ' '.join(f'{x:+.2f}' for x in d)); print('  mlp  ' + ' '.join(f'{x:+.2f}' for x in dm))
    print('  attnW bits k-o ' + ' '.join(f'{att(A, l) - att(B, l):+.1f}' for l in range(len(d))))
    print('  K bits  k-o    ' + ' '.join(f'{A["q"]["k"][l][0] - B["q"]["k"][l][0]:+d}' for l in range(len(d))))
    print(f'  last-third attn mean d {d[24:].mean():+.3f}, first-third {d[:12].mean():+.3f}; corr(d_attn, attnW diff) {np.corrcoef(d, [att(A, l) - att(B, l) for l in range(len(d))])[0, 1]:+.2f}')
