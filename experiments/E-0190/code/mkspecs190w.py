"""E-0190 stage 5: recorder spec of the long subset and the two replay job files (CPU, json only). cwd /SSD/actquant_rloop/E-0190.
Short set: the 24 calibration histories with E-0187's own specs rec_cal_00 / rec_cal_01 (recorded again with rec190w.py for z, x; W = 256).
Long subset: specs/recwl_cal.json = the rows of rec_cal_00 (EX + R0 pairs) with the window raised to W (default 1535: T = 1536 writes, 512 past the 1,024th), per basis fold the first
--per-fold histories in rid order whose forced history is long enough (len >= t_b + W + 1). Only calibration histories.
Writes specs/replay_w.txt and specs/replay_wl.txt (lines: <record> <name>.npz, relative to E-0190).
usage: mkspecs190w.py [--e187 /SSD/actquant_rloop/E-0187] [--basis out/basis] [--W 1535] [--per-fold 4] [--out specs]"""
import json, os, argparse
import numpy as np


def rids_of(spec): return [r['rid'] for r in spec['rows'] if r['meta']['arm'] == 'R0']


def lines(tag, rids): return [f'out/rec190w/{tag}.jsonl.rec_{r}.pt {r.replace("_R0", "")}.npz' for r in rids]


def long_spec(spec, folds, W, per_fold):
    """spec of rec_cal_00, fold -> set of rids  ->  (spec with W changed for the chosen histories, their R0 rids)"""
    R0 = {r['rid']: r for r in spec['rows'] if r['meta']['arm'] == 'R0'}; pick = []
    for f in sorted(folds):
        ok = [r for r in sorted(folds[f]) if r in R0 and len(R0[r]['hist']) >= R0[r]['t_b'] + W + 1]
        assert len(ok) >= per_fold, (f, 'histories long enough', len(ok)); pick += ok[:per_fold]
    groups = {R0[r]['group'] for r in pick}
    rows = [dict(r, n_end=r['t_b'] + W + 1, meta=dict(r['meta'], W=W)) for r in spec['rows'] if r['group'] in groups]
    assert len(rows) == 2 * len(pick)
    return dict(spec, rows=rows), [r['rid'] for r in rows if r['meta']['arm'] == 'R0']


def main():
    p = argparse.ArgumentParser(); p.add_argument('--e187', default='/SSD/actquant_rloop/E-0187'); p.add_argument('--basis', default='out/basis'); p.add_argument('--W', type=int, default=1535)
    p.add_argument('--per-fold', type=int, default=4); p.add_argument('--out', default='specs'); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    S = {t: json.load(open(f'{a.e187}/specs/{t}.json')) for t in ('rec_cal_00', 'rec_cal_01')}
    folds = {f: set(map(str, np.load(f'{a.basis}/basis_{f}.npz')['fit_rids'])) for f in 'AB'}; short = [r for t in S for r in rids_of(S[t])]
    assert set(short) == folds['A'] | folds['B'] and len(short) == 24, 'the specs do not hold the 24 calibration histories of the bases'
    lg, lr = long_spec(S['rec_cal_00'], folds, a.W, a.per_fold); json.dump(lg, open(f'{a.out}/recwl_cal.json', 'w'))
    open(f'{a.out}/replay_w.txt', 'w').write('\n'.join(l for t in S for l in lines(t, rids_of(S[t]))) + '\n')
    open(f'{a.out}/replay_wl.txt', 'w').write('\n'.join(lines('recwl_cal', lr)) + '\n')
    print(json.dumps(dict(short=len(short), long=lr, W=a.W, long_by_fold={f: sum(r in folds[f] for r in lr) for f in folds})))


if __name__ == '__main__': main()
