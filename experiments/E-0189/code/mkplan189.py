"""mkplan189.py (container, CPU): plans/{G7,G7M3,DPM4,DB7,F3}.pt = the HX1017 template with the widths of code/bits_*.npy (only widths differ between arms)."""
import torch, copy, numpy as np
A = '/SSD/actquant_rloop/'; X = A + 'E-0189/'
L = lambda f: torch.load(f, map_location='cpu', weights_only=False)
def bits(e): return np.concatenate([np.asarray(e['plan'][k][0]) for k in sorted(e['plan'], key=int)]).astype(int)
tm = L(A + 'E-0183/plans/HX1017.pt'); ks = sorted(tm['plan'], key=int); assert len(ks) == 24
for nm in ('G7', 'G7M3', 'DPM4', 'DB7', 'F3'):
    w = np.load(X + f'code/bits_{nm}.npy').astype(int); assert w.shape == (768,); e = copy.deepcopy(tm)
    for i, k in enumerate(ks): b, *rest = e['plan'][k]; e['plan'][k] = type(e['plan'][k])([torch.as_tensor(w[32 * i:32 * i + 32]).to(b.dtype), *rest])
    assert (bits(e) == w).all(); torch.save(e, X + f'plans/{nm}.pt'); print(nm, {int(v): int((w == v).sum()) for v in np.unique(w)})
for nm in ('G7', 'DB7'):   # reference plan files of E-0168
    r = L(A + f'E-0168/plans/plan_{nm}.pt'); m = L(X + f'plans/{nm}.pt'); print('ref', nm, 'width diff', int((bits(r) != bits(m)).sum()), 'other fields equal', all(torch.equal(torch.as_tensor(a), torch.as_tensor(b)) for k in ks for a, b in zip(r['plan'][k][1:], m['plan'][k][1:])), 'keys', sorted(r) == sorted(m))
