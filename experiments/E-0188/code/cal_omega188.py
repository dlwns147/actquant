"""E-0188 cal_omega188: Omega_bar calibration from the R0 record passes of the CALIBRATION histories only (no eval history is read).
Per calibration history h and write n in [t_b, t_b + W) with n % STEP == 0, per (layer, value head):
  O_n  = tracenorm(sum_{s=1..64} g_s g_s^T), g_s = A_{n+1} .. A_{n+s} q_{n+s} (hook185.oracle_reads; the target)
  C_n  = tracenorm(sum of q q^T over the past 64 queries incl. q_n) (= the hook's Cp / V source)
Pass 1: S_h = sum_n O_n. Pass 2 (leave-one-history-out pool, so the pooled feature is never fitted on its own writes):
  P_-h = tracenorm(sum_{h' != h} S_h'); features (C_n, P_-h, I/K); NNLS per head of the Frobenius fit to O_n over all writes / histories
  (Omega is linear in the QERA objective, so its conditional mean is what matters; least squares in the feature span estimates it).
Output cal/omega.pt: Opool = tracenorm(sum_h S_h) [NL, H, K, K] fp32 (the eval-time pooled feature), nnls [NL, H, 3], fit diagnostics
(LOO relative Frobenius error of: Cp alone (best nonneg scale), pool alone, isotropic, NNLS mix), the history list.
usage: cal_omega188.py --rec f1.npz ... --out cal/omega.pt [--step 4] [--tb 1024 --W 256]"""
import argparse, json, time, torch, numpy as np
import hook185 as H5
import lib188 as L8

K = 128


def main():
    p = argparse.ArgumentParser(); p.add_argument('--rec', nargs='+', required=True); p.add_argument('--out', required=True)
    p.add_argument('--step', type=int, default=4); p.add_argument('--tb', type=int, default=1024); p.add_argument('--W', type=int, default=256)
    a = p.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; t0 = time.time()
    recs = []
    for f in a.rec:
        z = np.load(f); recs.append(dict(n0=int(z['n0']), q=torch.tensor(z['q']), k=torch.tensor(z['k']), a=torch.tensor(z['a']), b=torch.tensor(z['b'])))
    NL, Hk = recs[0]['q'].shape[1:3]; H = recs[0]['a'].shape[2]; REP = H // Hk

    def feats(F, n):
        i0 = n + 1 - F['n0']
        q = F['q'][i0:i0 + 64].to(dev).float().repeat_interleave(REP, 2).reshape(64, NL * H, K)
        k = F['k'][i0:i0 + 64].to(dev).float().repeat_interleave(REP, 2).reshape(64, NL * H, K)
        Gm = H5.oracle_reads(q, k, F['a'][i0:i0 + 64].to(dev).float().reshape(64, NL * H), F['b'][i0:i0 + 64].to(dev).float().reshape(64, NL * H)).double()
        O = L8.tracenorm(Gm.transpose(-1, -2) @ Gm)
        Qp = F['q'][i0 - 64:i0].to(dev).double().repeat_interleave(REP, 2).reshape(64, NL * H, K).transpose(0, 1)
        C = L8.tracenorm(Qp.transpose(-1, -2) @ Qp)
        return O, C
    ns = list(range(a.tb, a.tb + a.W, a.step))
    S = torch.zeros(len(recs), NL * H, K, K, dtype=torch.float64, device=dev)
    for h, F in enumerate(recs):
        for n in ns: S[h] += feats(F, n)[0]
        print(f'[cal_omega] pass1 {h + 1}/{len(recs)} {time.time() - t0:.0f}s', flush=True)
    I = torch.eye(K, dtype=torch.float64, device=dev) / K
    G = torch.zeros(NL * H, 3, 3, dtype=torch.float64, device=dev); b = torch.zeros(NL * H, 3, dtype=torch.float64, device=dev); oo = torch.zeros(NL * H, dtype=torch.float64, device=dev)
    ip = lambda A, B: (A * B).sum((-2, -1))
    St = S.sum(0)
    for h, F in enumerate(recs):
        P = L8.tracenorm(St - S[h])
        for n in ns:
            O, C = feats(F, n); f = [C, P, I.expand_as(C)]
            for x in range(3):
                b[:, x] += ip(f[x], O)
                for y in range(3): G[:, x, y] += ip(f[x], f[y])
            oo += ip(O, O)
        print(f'[cal_omega] pass2 {h + 1}/{len(recs)} {time.time() - t0:.0f}s', flush=True)
    w = L8.nnls_small(G, b)
    rel = lambda ww: float(((ww[:, None, :] @ G @ ww[:, :, None])[:, 0, 0] - 2 * (b * ww).sum(-1) + oo).sum() / oo.sum())
    def single(x):
        ww = torch.zeros_like(w); ww[:, x] = (b[:, x] / G[:, x, x]).clamp_min(0); return ww
    diag = dict(rel_err_nnls=rel(w), rel_err_cp=rel(single(0)), rel_err_pool=rel(single(1)), rel_err_iso=rel(single(2)),
                w_mean=w.mean(0).tolist(), w_median=w.median(0).values.tolist(), share_zero=[float((w[:, x] == 0).float().mean()) for x in range(3)],
                writes_per_hist=len(ns), hist=a.rec, wall_s=time.time() - t0)
    print('[cal_omega]', json.dumps(diag), flush=True)
    torch.save(dict(Opool=L8.tracenorm(St).float().reshape(NL, H, K, K).cpu(), nnls=w.float().reshape(NL, H, 3).cpu(), diag=diag), a.out)
    json.dump(diag, open(a.out + '.json', 'w'), indent=1)


if __name__ == '__main__': main()
