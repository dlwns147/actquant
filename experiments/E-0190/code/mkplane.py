"""mkplane.py: plans/W5E.pt from bits_W5E.npy on the HX1017 template (as mkplanw5.py, no specs). container, cwd D/E-0190"""
import torch, copy, numpy as np, os
C = os.path.dirname(os.path.abspath(__file__)); tm = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'], key=int); w = np.load(f'{C}/bits_W5E.npy').astype(int).ravel(); e = copy.deepcopy(tm)
for i, k in enumerate(ks): b, *rest = e['plan'][k]; e['plan'][k] = type(e['plan'][k])([torch.as_tensor(w[32 * i:32 * i + 32]).to(b.dtype), *rest])
assert (np.concatenate([np.asarray(e['plan'][k][0]) for k in ks]).astype(int) == w).all(); torch.save(e, 'plans/W5E.pt'); print('W5E', {int(v): int((w == v).sum()) for v in np.unique(w)})
