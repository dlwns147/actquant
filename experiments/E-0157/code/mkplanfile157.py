"""container: write plan .pt files from bits npy using the weights of a template plan (checked identical across DB7 / HX1017 / HG7). usage: mkplanfile157.py <template.pt> <out_dir> <name>=<bits.npy> ..."""
import torch, sys, copy, numpy as np, hashlib, json
t = torch.load(sys.argv[1], map_location='cpu'); out = sys.argv[2]; ks = sorted(t['plan']); res = {}
for a in sys.argv[3:]:
    nm, f = a.split('='); b = np.load(f).astype(int); e = copy.deepcopy(t)
    for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=t['plan'][k][0].dtype), t['plan'][k][1])
    torch.save(e, f'{out}/plan_{nm}.pt'); res[nm] = hashlib.sha256(open(f'{out}/plan_{nm}.pt', 'rb').read()).hexdigest()
print(json.dumps(res))
