"""p74 smoke: compare carried state at chunk boundaries. usage cmp74.py ref.pt test.pt  (dicts (layer, win, rel) -> [H,V,K] fp32)"""
import sys, torch
A = torch.load(sys.argv[1]); B = torch.load(sys.argv[2]); keys = sorted(set(A) & set(B)); print('common keys', len(keys), 'of', len(A), len(B))
by = {}
for k in keys:
    a, b = A[k], B[k]; d = (a - b).abs(); sc = a.abs().max().clamp_min(1e-30)
    by.setdefault(k[0], []).append((float(d.max() / sc), float(d.norm() / a.norm().clamp_min(1e-30)), int(k[2])))
for j, v in sorted(by.items()):
    mx = max(v); rel = [x[1] for x in v]
    print(f'layer {j}: n {len(v)}  max|d|/max|S| {mx[0]:.3e} (rel {mx[2]})  frob rel: mean {sum(rel)/len(rel):.3e} max {max(rel):.3e}  at rel 16: {v[0][1]:.3e} last: {v[-1][1]:.3e}')
