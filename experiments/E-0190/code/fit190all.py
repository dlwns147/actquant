"""E-0190 stage 1: the RSR table of the engine. W per value head fitted on ALL calibration histories with calw190.py's own functions; written as basis npz (calw190 keys) and as the kernel
table UT [2 (RSR-W, FLIP), layers, H, 128, 9]: columns 0..7 = U[j] sqrt(w) exactly as replay190.build_arms makes them (top 8, weights scaled to sum 8, FLIP sign diagonal seed 0), 8 = their
squared norm. Also refits folds A and B from the same statistics and compares them with the stage-0 bases (--check DIR).
usage: fit190all.py --jobs specs/replay_calho.txt --only rec_cal_ --root /SSD/actquant_rloop/E-0187 --out out/basis_all [--check out/basis] [--dev cpu] [--max N]"""
import os, sys, json, time, argparse, hashlib
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calw190 as CW, replay190 as R9


def table(basis, heads, NL, H):
    """basis: calw190.fit dict -> UT [2, NL, H, K, 9] fp32"""
    assert heads == [(j, h) for j in range(NL) for h in range(H)]
    arms, U, sw = R9.build_arms({'all': basis}, list(range(len(heads))), heads, (32.0,)); bi = {a[0]: a[3] for a in arms}
    Ug = (U * sw[:, :, None])[..., :8]; o = torch.stack([Ug[:, bi['RSR-W']], Ug[:, bi['FLIP']]])
    return torch.cat([o, (o * o).sum(-1, keepdim=True)], -1).view(2, NL, H, CW.K, 9).contiguous()


def share(U, Uo):
    """mean squared cosine between two orthonormal r-frames, per head"""
    return np.einsum('nkr,nks->nrs', U, Uo).__pow__(2).sum((1, 2)) / U.shape[-1]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default=''); p.add_argument('--root', default=''); p.add_argument('--out', required=True); p.add_argument('--check', default='')
    p.add_argument('--dev', default='cpu'); p.add_argument('--hor', type=int, default=64); p.add_argument('--step', type=int, default=4); p.add_argument('--max', type=int, default=0); a = p.parse_args(); st = {}; dev = torch.device(a.dev)
    for f, _ in CW.job_list(a.jobs, a.only, a.root, a.max):
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; hd = CW.head_list(R, 'all'); r = str(R['rid']); assert r not in st
        st[r] = CW.hist_stats(R, hd, dev, a.hor, a.step); NL, H = R['NL'], R['H']; print(f'[fit190all] {r} {time.time() - t0:.1f}s', flush=True)
    rids = sorted(st); B = CW.fit(st, rids); T = table(B, hd, NL, H); os.makedirs(a.out, exist_ok=True); assert bool(torch.isfinite(T).all())
    np.savez(f'{a.out}/basis_all.npz', **B, heads=np.array(hd), fit_rids=np.array(rids), hor=a.hor, step=a.step)
    np.savez(f'{a.out}/rsr_table_all.npz', UT=T.numpy(), fit_rids=np.array(rids), hor=a.hor, step=a.step, r=8, kinds=np.array(['RSR-W', 'FLIP']))
    o = dict(histories=len(rids), sha256=hashlib.sha256(T.numpy().tobytes()).hexdigest(), weight_sum=[float(T[k, ..., 8].sum(-1).min()) for k in (0, 1)] + [float(T[k, ..., 8].sum(-1).max()) for k in (0, 1)])
    if a.check:
        F = CW.folds(rids)
        for n in 'AB':
            z = np.load(f'{a.check}/basis_{n}.npz'); assert sorted(map(str, z['fit_rids'])) == F[n]; b = CW.fit(st, F[n]); s = share(z['U_W'][..., :8].astype(float), b['U_W'][..., :8].astype(float)); q = share(z['U_W'][..., :8].astype(float), B['U_W'][..., :8].astype(float))
            o[f'fold_{n}'] = dict(refit_overlap_min=float(s.min()), refit_ev_rel=float(np.abs(b['ev_W'] / z['ev_W'] - 1)[:, :8].max()), overlap_with_all=[float(q.mean()), float(q.min())])
    json.dump(o, open(f'{a.out}/fit190all.json', 'w'), indent=1); print(json.dumps(o, indent=1), flush=True)


if __name__ == '__main__': main()
