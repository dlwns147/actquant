# 12-01: J and per-layer MLP / attention block-output error of the ICL part-swap hybrids vs the s0le / knapsack picks (same A100 protocol).
import json, csv, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
V = {(x['dir'].rstrip('/').split('_')[-1], str(x['idx'])): x for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
H = {str(x['idx']): x for x in map(json.loads, open('save/tail/Qwen3-8B_icswap.jsonl'))}
rows = {r['idx']: r for r in csv.DictReader(open(f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap/archs.csv'))}
th = lambda v: ' '.join('%.3f' % np.mean(c) for c in np.array_split(np.array(v), 3))
for b, kb, B in (('3', '7', '5.155'), ('6', '13', '5.762')):
    s, k = V[('s0le', b)], V[('finals', kb)]
    print(f'== {B}: s0le J {s["J"]:.4f} MOE {s["MOE"]:.4f} AOE {s["AOE"]:.4f} mlp/third {th(s["mlp"])} | knap J {k["J"]:.4f} MOE {k["MOE"]:.4f} AOE {k["AOE"]:.4f} mlp/third {th(k["mlp"])}')
    for i, r in rows.items():
        if r['budget'] != B or i not in H: continue
        h = H[i]; print(f'   swap {r["part"]:4s} mem {r["memory_gib"]} J {h["J"]:.4f} (ln vs s0le {np.log(h["J"] / s["J"]):+.3f}) MOE {h["MOE"]:.4f} AOE {h["AOE"]:.4f} mlp/third {th(h["mlp"])} attn/third {th(h["attn"])}')
    print('   per-layer MLP err s0le ', ' '.join('%.2f' % x for x in s['mlp'])); print('   per-layer MLP err knap ', ' '.join('%.2f' % x for x in k['mlp']))
