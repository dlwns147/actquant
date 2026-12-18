import numpy as np, json, glob, collections
R = '/SSD/actquant_rloop/E-0154'; out = {}
for k in range(4):
    top = collections.Counter(); per = {}
    for f in sorted(glob.glob(f'{R}/out/main_s{k}/*_pert-1.npz')):
        t = np.load(f)['cw'].sum(0); o = np.argsort(-t)[:2]; top[tuple(sorted(int(x) for x in o))] += 1; per[f.split('/')[-1][:-11]] = [(int(i), round(float(t[i] / t.sum()), 3)) for i in o]
    out[k] = dict(top2_position_pairs=top.most_common(3), per_plan=per)
json.dump({str(k): dict(top2_position_pairs=[[list(a), b] for a, b in v['top2_position_pairs']], per_plan=v['per_plan']) for k, v in out.items()}, open(f'{R}/out/top_tokens.json', 'w'), indent=0)
for k, v in out.items(): print(k, v['top2_position_pairs'], 'P50D7', v['per_plan']['P50D7'], 'G7k3', v['per_plan']['G7k3'])
