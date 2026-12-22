"""mkplan187s5.py (container, CPU): plans/{P2,PW,A8}.pt = HX1017.pt with 2-bit heads / wider heads / all heads at 8 bit (w unchanged)."""
import torch, copy, os, json
P = '/SSD/actquant_rloop/E-0187/plans'; os.makedirs(P, exist_ok=True)
tm = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False)
for nm, f in (('P2', lambda b: b == 2), ('PW', lambda b: b != 2), ('A8', lambda b: b > 0)):
    e = copy.deepcopy(tm); n = 0; hist = {}
    for k in e['plan']:
        b, *rest = e['plan'][k]; b = b.clone(); m = f(b) & (b != 8); n += int(m.sum()); b[m] = 8; e['plan'][k] = type(e['plan'][k])([b, *rest])
        for x in b.tolist(): hist[int(x)] = hist.get(int(x), 0) + 1
    torch.save(e, f'{P}/{nm}.pt'); print(nm, 'changed', n, 'widths', json.dumps(dict(sorted(hist.items()))))
