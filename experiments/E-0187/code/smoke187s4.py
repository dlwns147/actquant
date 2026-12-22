"""E-0187 step 4 smoke gates (1 pair, 8 rows: EX HX Q9 Q9x2 Q9xH Q9fc + Q9s Q9xA), frozen in step4.md. numpy only.
  G-B  batched QB == stage-1 per-row Q (init stored): Q9s row's KL column = KL(Q9 || Q9s): mean <= 1e-4 and max |lp_forced(Q9) - lp_forced(Q9s)| <= 0.05
  G-X  restore 'all' row equals EX: KL(EX || Q9xA) mean <= 1e-6, max <= 1e-4
  G-P  phase convention: Q9 phase at index i == i % 9 (decode write i + 1); Q9fc phase == natural before c - 1 and 0 at the close read (index c - 1)
  G-C  forced token at c is </think> (lp_forced == lp_think_end at c - 1) and every row complete
  INFO HX row: share of sampler picks == forced token over the first 256 steps and first divergence (deployed sampler path); Q9 vs HX dKL; close-point
       log p per arm; s/step and projected GPU-h per step-4 job (max_len x s/step; the smoke has 8 rows, the jobs 45-114: the per-step time
       grows with rows, so the projection is a LOWER bound; the scaling is read from the first 10 min of s4a_00, see step4.md)
usage: smoke187s4.py out/s4/s4smoke_00.jsonl specs/s4_manifest.json"""
import sys, json
import numpy as np


def main():
    f, man = sys.argv[1], sys.argv[2]
    z = np.load(f + '.npz'); R = {}
    for l in open(f):
        r = json.loads(l); R[r['meta']['arm']] = (r, z[r['rid']].astype(np.float64))
    info = json.load(open(f + '.info.json')); m = R['EX'][0]['meta']; c = m['c']; i = c - 1; ok = True; out = {}
    q, qs = R['Q9'][1], R['Q9s'][1]
    gb = dict(kl_mean=float(qs[:, 4].mean()), kl_max=float(qs[:, 4].max()), dlp_max=float(np.abs(q[:, 0] - qs[:, 0]).max()))
    gb['pass'] = gb['kl_mean'] <= 1e-4 and gb['dlp_max'] <= 0.05
    xa = R['Q9xA'][1]; gx = dict(kl_mean=float(xa[:, 4].mean()), kl_max=float(xa[:, 4].max())); gx['pass'] = gx['kl_mean'] <= 1e-6 and gx['kl_max'] <= 1e-4
    n = q.shape[0]; nat = np.arange(n) % 9
    fc = R['Q9fc'][1][:, 5]; exp_fc = np.where(np.arange(n) < i, nat, (np.arange(n) - i) % 9)
    gp = dict(q9=bool((q[:, 5] == nat).all()), fc=bool((fc == exp_fc).all()), q9s=bool((qs[:, 5] == nat).all())); gp['pass'] = all(gp.values())
    gc = dict(te_at_c=bool(m['c_is_te'] and abs(R['EX'][1][i, 0] - R['EX'][1][i, 1]) < 1e-6), complete=all(r['complete'] for r, _ in R.values()))
    gc['pass'] = all(gc.values())
    hx = R['HX']; fid = dict(eq256=float(hx[1][:256, 8].mean()), first_div=hx[0]['first_div'])
    close = {a: dict(lpTE_c=float(x[i, 1]), kl_mean=float(x[:, 4].mean()) if a != 'EX' else 0.0) for a, (_, x) in R.items()}
    sps = info['s_per_step']; proj = {}
    for j in json.load(open(man)):
        if j['job'].startswith('s4smoke'): continue
        proj[j['job']] = dict(rows=j['rows'], max_len=j['max_len'], gpu_h_lower=round(j['max_len'] * sps / 3600, 2))
    out = dict(G_B=gb, G_X=gx, G_P=gp, G_C=gc, fidelity_HX=fid, close=close, s_per_step=sps, peak_gib=info['peak_gib'], projection=proj,
               PASS=bool(gb['pass'] and gx['pass'] and gp['pass'] and gc['pass']))
    print(json.dumps(out, indent=1)); json.dump(out, open(f + '.smoke.json', 'w'), indent=1)
    sys.exit(0 if out['PASS'] else 1)


if __name__ == '__main__': main()
