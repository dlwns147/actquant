"""lin191s.py: lin191 + SHADOW check inside the engine (use with --no-graph). For layers 3, 12, 20 the matrix M and the 8 queued writes are kept as full explicit matrices
(M' = T + a M0 + b (A - M0) + c E written out, no factored form); after each token compare with the stored state. Prints the largest relative difference per head."""
import sys, torch, lin191 as L
SH = {}; X = {}; s1 = L.step_lin
def step(GS, s, j, qc, kc, vc, gc, bc, o, Lx, d, SS, l2, m, *a):
    f = d['f32']; n, H = f.shape[:2]; i = L.ORD.get(j); hit = i in (3, 12, 20); Sb = f.reshape(n * H, 128, 128).clone() if hit else None
    r = s1(GS, s, j, qc, kc, vc, gc, bc, o, Lx, d, SS, l2, m, *a)
    if not hit: return r
    if j not in SH: SH[j] = [Sb.clone(), [torch.zeros_like(Sb) for _ in range(8)]]
    M, q = SH[j]; c_ = L.ST[j]; e = lambda z: z[:, None, None]; g = gc.reshape(-1).float().exp(); be = bc.reshape(-1).float(); v = vc.reshape(n * H, 128).float()
    k = kc.reshape(n, -1, 128).float(); k = k / (k.pow(2).sum(-1, keepdim=True) + 1e-6).sqrt() if l2 else k; k = k.repeat_interleave(H // k.shape[1], 1).reshape(n * H, 128); h = lambda Y: e(g) * (Y - e(be) * k[..., None] * (k[:, None] @ Y))
    A = h(M); q = [h(z) for z in q]; E = q.pop(0); N = A + E + e(c_['a']) * M + e(c_['b']) * (A - M) + e(c_['c']) * E; q.append(e(be) * k[..., None] * v[:, None]); on = (d['mode'] == 0).repeat_interleave(H); S = f.reshape(n * H, 128, 128)
    if on.any(): df = ((S - N - sum(q))[on].flatten(1).norm(dim=1) / S[on].flatten(1).norm(dim=1)); w = X.setdefault(i, [0, 0., 0.]); w[0] += 1; w[1] = max(w[1], float(df.max())); w[2] = float(df.median())
    off = ~on; N[off] = S[off]; q = [z * e(on.float()) for z in q]; SH[j] = [N, q]
    if i == 20 and i in X and X[i][0] in (1, 10, 100, 300, 600, 1000): print('[shadow] tokens, largest so far, median now:', X, flush=True)
    return r
if __name__ == '__main__':
    L.BN.ls126.step_ls = step; L.BN.EI.build = L.build; L.BN.main(); print('[shadow] END', X, flush=True)
