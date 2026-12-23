"""lin194s.py: the loss of old content applied only to content from chosen SOURCES. Row meta: heads = [(layer, head)], prompt = 0 | 1, src = [[i, j), ...] token positions in gen whose writes count as source.
Shadow C = the part of the state that came from the source (same decay and erasure, own queue of 8 writes): C_new = g (C - be k k'C) + be k v' f_t; the law of lin191 (a only) on C gives the lost part d; S += d. All tokens + prompt as source = lin194r (checked by the arm 'full').
Works inside the captured graph: step counter and flags are tensors."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0191/code'); import lin191 as L1
R = json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows']; A = np.zeros((len(R), 24, 32), np.float32); TM = max(len(x['hist']) for x in R) + 64; FL = np.zeros((len(R), TM), np.float32); PR = np.array([x['meta']['prompt'] for x in R], np.float32)
for r, x in enumerate(R):
    for l, h in x['meta']['heads']: A[r, l, h] = L1.CO['a'][l, h]
    for i, j in x['meta']['src']: FL[r, i:j] = 1
assert not L1.CO['b'].any() and not L1.CO['c'].any()
def step_lin(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; assert f.shape[2:] == (128, 128) and n == m == len(R); dev = f.device
    if j not in L1.ST:
        i = L1.ORD[j]; r, h = np.nonzero(A[:, i]); z = lambda *e: torch.zeros(len(r), *e, device=dev); T = lambda x: torch.tensor(x, device=dev)
        L1.ST[j] = dict(r=T(r), h=T(h), P=z(L1.M_, 128), V=z(L1.M_, 128), C=z(128, 128), a=T(A[r, i, h]), z=z(), F=T(FL[r]), p=T(PR[r]), t=torch.zeros(1, dtype=torch.long, device=dev))
    q = L1.ST[j]; r, h = q['r'], q['h']
    if r.numel() == 0: return L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    F = f.view(n, H, 128, 128); C = torch.where(q['t'][0] == 0, F[r, h] * q['p'][:, None, None], q['C']); out = L1.s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; k = k.repeat_interleave(H // k.shape[1], 1)[r, h]
    g = gc.float().reshape(n, H)[r, h].exp(); be = bc.float().reshape(n, H)[r, h]; v = vc.float().reshape(n, H, 128)[r, h] * q['F'].index_select(1, q['t'].clamp(max=TM - 1)); on = (d['mode'] == 0).float()[r]
    kC = (k[:, None] @ C)[:, 0]; N = g[:, None, None] * C; N.baddbmm_((be[:, None] * k)[..., None], (v - g[:, None] * kC)[:, None]); n0 = N.clone()
    L1.law(C.clone(), N, q['P'], q['V'], k, g, be, v, q['a'], q['z'], q['z'], on); F[r, h] = F[r, h] + (N - n0); q['C'].copy_(N); q['t'].add_(1); return out
if __name__ == '__main__':
    L1.BN.ls126.step_ls = step_lin; L1.BN.EI.build = L1.build; L1.BN.main(); print(f'[lin194s] {L1.PLAN} rows {len(R)} layers {len(L1.ST)}', flush=True)
