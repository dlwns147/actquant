"""E-0187: write plans/D4F.pt = HX1017.pt with the funded D4F widths (bytes187_bits.npz, layer-major 24 x 32); second element (w) unchanged.
Checks: the HX1017.pt widths == bits_HX1017.npy (the ledger's input). usage (container): mkplan187.py"""
import torch, numpy as np, hashlib, json, copy
P = '/SSD/actquant_rloop/E-0187'; tm = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'])
Z = np.load(f'{P}/code/bytes187_bits.npz'); hx = np.concatenate([tm['plan'][k][0].numpy() for k in ks]).astype(int)
assert (hx == Z['HX']).all(), 'HX1017.pt widths != ledger input'
out = {}
for nm in ('D4F',):
    b = Z[nm]; e = copy.deepcopy(tm)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
    f = f'{P}/plans/{nm}.pt'; torch.save(e, f); out[nm] = dict(sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest(), changed=int((b != hx).sum()), keys=ks[:2])
print(json.dumps(out)); json.dump(out, open(f'{P}/plans/plans187.json', 'w'))
