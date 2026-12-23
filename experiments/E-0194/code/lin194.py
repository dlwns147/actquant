"""lin194.py: = E-0191 lin191.py, but the law is computed only for heads with a non-zero a, b or c (others are the identity in lin191). Same arguments; layers with no such head cost nothing extra"""
import sys, torch
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0191/code')
import lin191 as L1
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m; dev = f.device
    if j not in L1.ST:
        i = L1.ORD[j]; h = [x for x in range(H) if any(L1.CO[c][i][x] != 0 for c in 'abc')]; z = n * len(h)
        L1.ST[j] = dict(h=torch.tensor(h, device=dev, dtype=torch.long), P=torch.zeros(z, L1.M_, 128, device=dev), V=torch.zeros(z, L1.M_, 128, device=dev), **{c: torch.tensor(L1.CO[c][i][h], device=dev).repeat(n) for c in 'abc'})
    q = L1.ST[j]; h = q['h']; N = h.numel()
    if N == 0: return L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    Sb = f.view(n, H, 128, 128)[:, h].reshape(n * N, 128, 128); r = L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; pick = lambda t, *e: t.float().reshape(n, H, *e)[:, h].reshape(n * N, *e)
    k = k.repeat_interleave(H // k.shape[1], 1)[:, h].reshape(n * N, 128); Sn = f.view(n, H, 128, 128)[:, h].reshape(n * N, 128, 128)
    L1.law(Sb, Sn, q['P'], q['V'], k, pick(gc).exp(), pick(bc), pick(vc, 128), q['a'], q['b'], q['c'], (d['mode'] == 0).float().repeat_interleave(N)); f.view(n, H, 128, 128)[:, h] = Sn.reshape(n, N, 128, 128); return r
if __name__ == '__main__':
    L1.BN.ls126.step_ls = step_lin; L1.BN.EI.build = L1.build; L1.BN.main(); print(f'[lin194] {L1.PLAN} layers {len(L1.ST)} heads {sum(q["h"].numel() for q in L1.ST.values())}', flush=True)
