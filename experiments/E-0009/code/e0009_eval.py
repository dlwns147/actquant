"""E-0009 sealed hold-out evaluation with the frozen discovery models. Verifies the frozen file's sha256 and the scoring-code
hashes recorded in it before reading any hold-out response.
Gains: held-out MSE(control) - MSE(hinge) in squared percentage points (responses and predictions centered within the
inventory). Simultaneous 95 % intervals over the four gains (2 budgets x 2 controls): Bonferroni percentile intervals
(0.625 % / 99.375 %) from a joint bootstrap that resamples hold-out configurations (per budget) and whole shared episodes
(the same episode draw for both budgets; all queries and FP16 pairs move with the episode), recentering each replicate.
    python3 -u tests/rloop/e0009_eval.py --manifest M --frozen frozen.json --hold f.jsonl ... --out_dir results/"""
import argparse, csv, glob, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0009_lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--frozen', required=True); ap.add_argument('--hold', nargs='+', required=True)
ap.add_argument('--out_dir', required=True); ap.add_argument('--B', type=int, default=10000); a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
FZ_TXT = open(a.frozen).read(); assert hashlib.sha256(FZ_TXT.encode()).hexdigest() == open(a.frozen + '.sha256').read().strip(), 'frozen file changed'
FZ = json.loads(FZ_TXT)
for f, h in FZ['code_sha'].items(): assert hashlib.sha256(open(os.path.join(here, f), 'rb').read()).hexdigest() == h, f'{f} changed after freeze'
MAN = json.load(open(a.manifest)); assert hashlib.sha256(open(a.manifest, 'rb').read()).hexdigest() == FZ['manifest_sha']
HOLD = ['fp16'] + [c['name'] for c in MAN['configs'] if c['split'] == 'hold']
R = L.load_runs(a.hold, 'hold', FZ['manifest_sha'], HOLD)
GOLD = L.gold_map(R['fp16'])
mat = lambda x, k: L.resp_mat(x, k, gold=GOLD)
fpW, fpM = mat(R['fp16'], 'wrong'), mat(R['fp16'], 'margin')
BK = list(MAN['budgets']); res = {}; Dh, Wh, models = {}, {}, {}
for bk in BK:
    cf = [c for c in MAN['configs'] if c['budget'] == bk and c['split'] == 'hold']
    Wh[bk] = np.array([c['widths'] for c in cf]); m = FZ['budgets'][bk]['model']; models[bk] = m
    Dh[bk] = np.array([L.damage_matrix(mat(R[c['name']], 'wrong')[None], fpW)[0] for c in cf])
    g1, g2, mse = L.gains(Wh[bk], Dh[bk].mean(1), m)
    ev = {}; per = []
    for c in cf:
        x = R[c['name']]; e_ = {}
        for r in x['recs']: e_[r['event']] = e_.get(r['event'], 0) + 1; ev[r['event']] = ev.get(r['event'], 0) + 1
        cross = [int(c['widths'][j] < cu) for j, cu in zip(m['modules'], m['cutoffs'])]
        per.append(dict(name=c['name'], acc=1 - float(mat(x, 'wrong').mean()), damage_pp=float(Dh[bk][len(per)].mean()), margin_change=float((mat(x, 'margin') - fpM).mean()),
                        gold_lp=float(mat(x, 'gold_lp').mean()), events=e_, crossings=cross, any_crossing=int(any(cross)),
                        pred_hinge_pp=None, widths_at_modules=[c['widths'][j] for j in m['modules']]))
    ph = L.predict(Wh[bk], m, 'hinge'); pr = L.predict(Wh[bk], m, 'raw')
    for p, h, rr in zip(per, ph, pr): p['pred_hinge_pp'] = float(h); p['pred_raw_pp'] = float(rr)
    res[bk] = dict(gain_over_mean=g1, gain_over_raw=g2, mse=mse, events=ev, configs=per, mean_acc=float(np.mean([p['acc'] for p in per])),
                   mean_damage_pp=float(Dh[bk].mean()), mean_margin_change=float(np.mean([p['margin_change'] for p in per])),
                   n_crossing=int(sum(p['any_crossing'] for p in per)))
r = np.random.default_rng(20261203); bs = np.full((a.B, 4), np.nan)
for b in range(a.B):
    ei = r.integers(32, size=32); row = []
    for bk in BK:
        ci = r.integers(16, size=16); W = Wh[bk][ci]; y = Dh[bk][np.ix_(ci, ei)].mean(1)
        g1, g2, _ = L.gains(W, y, models[bk]); row += [g1, g2]
    bs[b] = row
lo, hi = np.nanquantile(bs, 0.05 / 8, axis=0), np.nanquantile(bs, 1 - 0.05 / 8, axis=0); names = [f'{k}_{bk}' for bk in BK for k in ('gain_over_mean', 'gain_over_raw')]
iv = {n: dict(point=res[bk][k], lo=float(l), hi=float(h)) for n, l, h, (bk, k) in zip(names, lo, hi, [(bk, k) for bk in BK for k in ('gain_over_mean', 'gain_over_raw')])}
# frozen s0le picks: widths at the frozen modules vs cutoffs (s0le = project's divergence-selected configuration)
S0 = {r_['budget']: json.loads(r_['arch_json']) for r_ in csv.DictReader(open(glob.glob('/login2-data/leesangjun/SJ/actquant/search/save/awq_table/*Qwen3-8B*t16384_s0le')[0] + '/archs.csv'))}
s0 = {}
for bk in BK:
    w = L.widths(S0[bk]); m = models[bk]
    s0[bk] = dict(modules=m.get('module_names', []), cutoffs=m['cutoffs'], s0le_widths=[int(w[j]) for j in m['modules']],
                  crossing=[int(w[j] < c) for j, c in zip(m['modules'], m['cutoffs'])], any_crossing=bool(any(w[j] < c for j, c in zip(m['modules'], m['cutoffs']))))
allpos = all(v['lo'] > 0 for v in iv.values())
out = dict(intervals=iv, all_four_lower_bounds_positive=allpos, per_budget=res, s0le=s0, B=a.B, frozen_sha=hashlib.sha256(FZ_TXT.encode()).hexdigest(),
           fp16_hold_wrong_rate=float(fpW.mean()), bootstrap=bs.tolist())
json.dump(out, open(os.path.join(a.out_dir, 'holdout_eval.json'), 'w'), indent=1)
grp = {'5.155': 'heldout_5_155_GiB', '5.762': 'heldout_5_762_GiB'}
metrics = {'mse_gain_over_mean': {grp[bk]: [res[bk]['gain_over_mean']] for bk in BK}, 'mse_gain_over_raw': {grp[bk]: [res[bk]['gain_over_raw']] for bk in BK}}
json.dump(metrics, open(os.path.join(a.out_dir, 'metrics.json'), 'w'), indent=1)
for n, v in iv.items(): print(f'[eval] {n}: {v["point"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}] pp^2', flush=True)
for bk in BK: print(f'[eval] {bk}: acc {res[bk]["mean_acc"]:.3f}, damage {res[bk]["mean_damage_pp"]:.2f} pp, margin change {res[bk]["mean_margin_change"]:+.3f} nats, events {res[bk]["events"]}, crossing configs {res[bk]["n_crossing"]}/16; s0le {s0[bk]}', flush=True)
print(f'[eval] all four lower bounds > 0: {allpos}', flush=True)
