"""att193.py: step 4 measurement. S7 / KV3 on the forced texts; at sampled steps after 12,544 cached tokens, per attention layer and head, with the query the model really used: attention over the 3-bit cache against
the same cache narrowed to 2 bit (K only, V only, both; old stored values only, window exact). CHECK: attention output rebuilt here from the 3-bit cache against the kernel's own output.
Added over att193: lse_old = log sum exp(score) over old tokens, 2 bit minus 3 bit (the push of attention out of the window); mean_eps, half_var = mean and half variance of the score error under the 3-bit
attention among old tokens (half_var = convexity: noise alone raises the sum); gain = slope of 2-bit on 3-bit scores of old tokens (plain); mean_all = plain mean score error; err_K_fix, tv_fix = read / attention error once
lse_old is subtracted from the old 2-bit scores (window share restored); tv_old = attention moved AMONG old tokens. OUT.att.npz: arr [n, 8 layers, 16 heads, M], names in 'cols'; rid, pos per n. Usage as brk193 with E193_UNTIL = 18432 everywhere."""
import os, sys, numpy as np, torch
import brk193 as B, engine98i as EI, engine98f as EF, score98 as S8
T0, EV = int(os.environ.get('E193_T0', '12544')), int(os.environ.get('E193_EV', '128')); COL = ['tv_K', 'err_K', 'err_V', 'err_KV', 'norm', 'ent', 'dent_K', 'top1_moved', 'mass_window', 'dmass_window', 'lse_old', 'mean_eps', 'half_var', 'gain', 'mean_all', 'err_K_fix', 'tv_fix', 'tv_old', 'check']; Q = {}; R = []; ID = []
f0 = EI.attend_arena_i; b0 = EI.build


def att(qr, Ly, meta, done, lens, scaling, nsp):
    o = f0(qr, Ly, meta, done, lens, scaling, nsp); k = Ly.li
    if k not in Q: Q[k] = [torch.zeros_like(qr), torch.zeros_like(o), scaling]
    Q[k][0].copy_(qr); Q[k][1].copy_(o); return o


def measure(eng, sl, r, n, d0):
    W = EF.W; pos = torch.arange(d0, n + 1, device=eng.dev); out = []
    for i in eng.att:
        Ly = sl.cache.layers[i]; st = sl.rows[r][i]; wk, wv, T = st[0][st[2]]; assert (wk, wv) == (3, 3)
        K3 = Ly.get(r, 'K', 3, T, d0); V3 = Ly.get(r, 'V', 3, T, d0); K2, V2 = S8._fqK(K3, 2), S8._fqV(V3, 2); wK, wV = Ly.wk[r][:, pos % W].float(), Ly.wv[r][:, pos % W].float()
        q, o, sc = Q[i][0][r].float(), Q[i][1][r].float(), Q[i][2]; rep = q.shape[0] // K3.shape[0]
        c = lambda a, w: torch.cat([a.float(), w], 1).repeat_interleave(rep, 0)
        k3, k2, v3, v2 = c(K3, wK), c(K2, wK), c(V3, wV), c(V2, wV); s3, s2 = ((k @ q[:, :, None])[..., 0] * sc for k in (k3, k2)); p3, p2 = torch.softmax(s3, -1), torch.softmax(s2, -1); rd = lambda p, v: (p[:, None] @ v)[:, 0]
        a = rd(p3, v3); N = a.norm(dim=-1); H = lambda p: -(p * p.clamp_min(1e-30).log()).sum(-1); m3, m2 = p3[:, d0:].sum(-1), p2[:, d0:].sum(-1)
        x3, x2 = s3[:, :d0], s2[:, :d0]; e = x2 - x3; w = torch.softmax(x3, -1); me = (w * e).sum(-1); hv = (w * (e - me[:, None]) ** 2).sum(-1) / 2; ls = torch.logsumexp(x2, -1) - torch.logsumexp(x3, -1)
        z = x3 - x3.mean(-1, keepdim=True); gn = (z * x2).sum(-1) / (z * z).sum(-1); sf = s2.clone(); sf[:, :d0] -= ls[:, None]; pf = torch.softmax(sf, -1); tvo = (torch.softmax(x2, -1) - w).abs().sum(-1) / 2
        out.append(torch.stack([(p3 - p2).abs().sum(-1) / 2, (rd(p2, v3) - a).norm(dim=-1), (rd(p3, v2) - a).norm(dim=-1), (rd(p2, v2) - a).norm(dim=-1), N, H(p3), H(p2) - H(p3), (p3.argmax(-1) != p2.argmax(-1)).float(), m3, m2 - m3, ls, me, hv, gn, e.mean(-1), (rd(pf, v3) - a).norm(dim=-1), (p3 - pf).abs().sum(-1) / 2, tvo, (o - a).norm(dim=-1) / N], -1))
    return torch.stack(out).cpu().numpy()


def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step

    def step(sl, toks, m=None):
        L = {r: (int(sl.lens[r]), sl.done.get(r, 0)) for r in range(EF.MF) if sl.items[r] is not None}; pk = eng._pack_rows; eng._pack_rows = lambda s: None      # measure before the window is packed
        try: lg = st0(sl, toks, m)
        finally: eng._pack_rows = pk
        for r, (n, d0) in L.items():
            if n >= T0 and (n - T0) % EV == EV // 2: R.append(measure(eng, sl, r, n, d0)); ID.append((sl.items[r]['x']['rid'], n))
        pk(sl); return lg
    eng.step = step; return eng, ctx


EI.attend_arena_i = att; EI.build = build
if __name__ == '__main__':
    B.BR.main(); A = np.stack(R); np.savez(sys.argv[sys.argv.index('--out') + 1] + '.att.npz', arr=A, cols=np.array(COL), rid=np.array([x for x, _ in ID]), pos=np.array([n for _, n in ID]))
    print(f'[att193] {A.shape} rebuilt output against the kernel: median {np.median(A[..., -1]):.2e}, 99 % {np.quantile(A[..., -1], .99):.2e}'); m = A.mean((0, 2)); [print('[att193] layer', j, ' '.join(f'{c} {m[j, i]:.3f}' for i, c in enumerate(COL)), flush=True) for j in range(8)]
