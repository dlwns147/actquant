"""mkplanw5.py NAME (container, CPU, cwd D/E-0190): plans/NAME.pt = the HX1017 template with the widths of code/bits_NAME.npy (only widths differ), and specs/sNAME_{smoke,00..07}.json from the stage 3 DBR specs."""
import torch, copy, json, os, sys, numpy as np
A = '/SSD/actquant_rloop/'; nm = sys.argv[1]; C = os.path.dirname(os.path.abspath(__file__)); tm = torch.load(A + 'E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'], key=int); w = np.load(f'{C}/bits_{nm}.npy').astype(int).ravel(); assert w.shape == (768,)
e = copy.deepcopy(tm); os.makedirs('plans', exist_ok=True)
for i, k in enumerate(ks): b, *rest = e['plan'][k]; e['plan'][k] = type(e['plan'][k])([torch.as_tensor(w[32 * i:32 * i + 32]).to(b.dtype), *rest])
g = np.concatenate([np.asarray(e['plan'][k][0]) for k in ks]).astype(int); assert (g == w).all(); torch.save(e, f'plans/{nm}.pt'); print(nm, {int(v): int((w == v).sum()) for v in np.unique(w)})
for c in ['smoke'] + [f'{i:02d}' for i in range(8)]:
    s = json.load(open(f'specs/s3DBR_{c}.json')); s['plan'] = nm
    for x in s['rows']: x['rid'] = f"{x['group']}_{nm}"; x['meta']['arm'] = nm; assert x['sched'] == [[1, ['rsr']]]
    json.dump(s, open(f'specs/s{nm}_{c}.json', 'w'))
