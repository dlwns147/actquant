"""mkhg7.py: plans/HG7.pt (widths of E-0128 p69 HG7 on the HX1017 template) and specs/dHG7_{0,1}.json (the 200 non-benchmark prompts, RSR). container, cwd D/E-0190"""
import torch, copy, json, os, numpy as np
C = os.path.dirname(os.path.abspath(__file__)); tm = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'], key=int); w = np.load(f'{C}/bits_HG7.npy').astype(int).ravel(); e = copy.deepcopy(tm)
for i, k in enumerate(ks): b, *rest = e['plan'][k]; e['plan'][k] = type(e['plan'][k])([torch.as_tensor(w[32 * i:32 * i + 32]).to(b.dtype), *rest])
assert (np.concatenate([np.asarray(e['plan'][k][0]) for k in ks]).astype(int) == w).all(); torch.save(e, 'plans/HG7.pt'); print('HG7', {int(v): int((w == v).sum()) for v in np.unique(w)})
for k in (0, 1):
    s = json.load(open(f'specs/dRSR_{k}.json')); s['plan'] = 'HG7'
    for x in s['rows']: x['rid'] = f"{x['group']}_HG7_k{k}"; x['meta']['arm'] = 'HG7'; assert x['sched'] == [[1, ['rsr']]]
    json.dump(s, open(f'specs/dHG7_{k}.json', 'w'))
