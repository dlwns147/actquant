"""E-0188 mkconsts188: freeze the calibration constants (all from calibration histories / static weights) into cal/consts.pt.
  s_V   = sum <G E, G D_V> / sum ||G D_V||^2 over every CAL write and head (aggregated signed cross terms, review v1 item 1; D_V = V V^T E,
          G = the 64 recorded future reads): the scalar attenuation of the causal V correction (arm Vs). Per-layer values are diagnostics.
  gamma [NL, H] = sum z.c / sum |z|^2 per head over CAL window reads (H3g);  gamma_pool = the pooled ratio (H3pool).
  Opool, nnls from cal/omega.pt; Lc from cal/lc.pt; Lw from cal/lw.pt.
usage: mkconsts188.py --cal out/cal_0.jsonl.cal.json ... --omega cal/omega.pt --lc cal/lc.npz --lw cal/lw.pt --out cal/consts.pt"""
import argparse, json, hashlib, torch, numpy as np


def main():
    p = argparse.ArgumentParser(); p.add_argument('--cal', nargs='+', required=True); p.add_argument('--omega', required=True); p.add_argument('--lc', required=True)
    p.add_argument('--lw', required=True); p.add_argument('--out', required=True)
    a = p.parse_args()
    rows = {}
    for f in a.cal: rows.update(json.load(open(f)))
    NL = 24
    acc = {k: np.zeros((NL, 32)) for k in ('zc', 'zz', 'cc', 'gegd', 'gd2', 'ge2')}
    for rid, d in rows.items():
        for k in acc:
            for j in range(NL):
                if f'{k}{j}' in d: acc[k][j] += np.asarray(d[f'{k}{j}'])
    s_V = float(acc['gegd'].sum() / acc['gd2'].sum())
    a_ = acc['gd2'].sum() / acc['ge2'].sum(); b_ = 2 * acc['gegd'].sum() / acc['ge2'].sum() - a_
    gamma = acc['zc'] / np.maximum(acc['zz'], 1e-30); gamma_pool = float(acc['zc'].sum() / acc['zz'].sum())
    expl = float((acc['zc'] ** 2 / np.maximum(acc['zz'], 1e-30)).sum() / acc['cc'].sum())        # c energy explained by per-head gamma z (calibration, in-sample)
    om = torch.load(a.omega, weights_only=False); lc = dict(np.load(a.lc)); lc = dict(U=torch.tensor(lc['U']), top4_share=float(lc['top4_share'])); lw = torch.load(a.lw, weights_only=False)
    diag = dict(cal_rows=sorted(rows), s_V=s_V, V_a=float(a_), V_b_unit=float(b_), V_red_unit=float(b_), V_red_at_sV=float(s_V * (a_ + b_) - s_V ** 2 * a_),
                s_V_layer=(acc['gegd'].sum(1) / acc['gd2'].sum(1)).tolist(), gamma_pool=gamma_pool, gamma_median=float(np.median(gamma)),
                gamma_neg_share=float((gamma < 0).mean()), h3_cal_explained=expl, omega_diag=om['diag'], lc_top4_share=lc.get('top4_share'),
                lw_overlap4_norm=float(np.mean(lw['overlap4_norm'])))
    C = dict(s_V=s_V, gamma=torch.tensor(gamma).float(), gamma_pool=gamma_pool, Opool=om['Opool'], nnls=om['nnls'], Lc=lc['U'], Lw=lw['U'], diag=diag)
    torch.save(C, a.out)
    h = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
    json.dump(dict(diag, sha256=h), open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(dict(s_V=s_V, V_a=a_, V_b=b_, gamma_pool=gamma_pool, gamma_neg_share=diag['gamma_neg_share'], h3_cal_explained=expl, sha256=h[:12]), indent=1))


if __name__ == '__main__': main()
