"""lin194r.py: lin194.py with its own a for every ROW: spec row meta['heads'] = list of (layer, head) that lose old content at constants E191_LIN (others 0). One batch then holds the same text under many head subsets. b = c = 0 required"""
import sys, json, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0191/code'); import lin191 as L1
R = json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows']; A = np.zeros((len(R), 24, 32), np.float32)
for r, x in enumerate(R):
    for l, h in x['meta']['heads']: A[r, l, h] = L1.CO['a'][l, h]
assert not L1.CO['b'].any() and not L1.CO['c'].any()
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m == len(R); dev = f.device
    if j not in L1.ST:
        i = L1.ORD[j]; r, h = np.nonzero(A[:, i]); L1.ST[j] = dict(r=torch.tensor(r, device=dev), h=torch.tensor(h, device=dev), P=torch.zeros(len(r), L1.M_, 128, device=dev), V=torch.zeros(len(r), L1.M_, 128, device=dev), a=torch.tensor(A[r, i, h], device=dev), z=torch.zeros(len(r), device=dev))
    q = L1.ST[j]; r, h = q['r'], q['h']
    if r.numel() == 0: return L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    F = f.view(n, H, 128, 128); Sb = F[r, h]; out = L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; k = k.repeat_interleave(H // k.shape[1], 1)[r, h]; Sn = F[r, h]
    L1.law(Sb, Sn, q['P'], q['V'], k, gc.float().reshape(n, H)[r, h].exp(), bc.float().reshape(n, H)[r, h], vc.float().reshape(n, H, 128)[r, h], q['a'], q['z'], q['z'], (d['mode'] == 0).float()[r]); F[r, h] = Sn; return out
if __name__ == '__main__':
    L1.BN.ls126.step_ls = step_lin; L1.BN.EI.build = L1.build; L1.BN.main(); print(f'[lin194r] {L1.PLAN} rows {len(R)} head-rows {int((A != 0).sum())} layers {len(L1.ST)}', flush=True)
