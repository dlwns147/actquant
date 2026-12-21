"""E-0188 mkspecs188: stage-1 specs from the E-0185 cluster specs (same histories, windows, seeds as r46 / r54).
EVAL (held out): T c001-c008, S d2008-d2053 (the fm/fc histories), one job per history, 33 rows: R0, EX + the 31 arms of hook188
  (t0 = t_b = 1024, nw = W = 256; future record = the E-0185 R0 record pass of the history; lor = cal/lor_<hid>.pt).
CALIBRATION (disjoint): T c010 c011 c013 c014 c017 c018 c019 c020 c021, S d2058 d2062 d2063 d2098 d2108 d2113 d2118 (16), one CAL row each,
  two jobs of 8 (cal_0, cal_1).
SMOKE: c001 with every eval row, window shortened to 64 writes (n_end = t_b + 65); pipeline / timing / sidecar diagnostic only, not scored.
usage: mkspecs188.py SRC_SPECS_DIR OUT_DIR"""
import json, sys, copy, os
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
CON = '/SSD/actquant_rloop/E-0188/cal/consts.pt'
ROWS = ['F', 'Xn', 'Rn', 'Vn', 'Vs', 'OBn', 'CpQ', 'ObQ', 'ES', 'XQ', 'CR', 'mX', 'mR', 'mV', 'mOB', 'mES', 'mObQ', 'Lor', 'Lc', 'Lw', 'Lrand',
        'SCor', 'SCc', 'SCw', 'SC8or', 'SC8c', 'SC8w', 'H3g', 'H3par', 'H3perp', 'H3pool']
EVAL = dict(T=['c001', 'c002', 'c003', 'c004', 'c005', 'c006', 'c007', 'c008'], S=['d2008', 'd2013', 'd2018', 'd2023', 'd2033', 'd2038', 'd2048', 'd2053'])
CAL = dict(T=['c010', 'c011', 'c013', 'c014', 'c017', 'c018', 'c019', 'c020', 'c021'], S=['d2058', 'd2062', 'd2063', 'd2098', 'd2108', 'd2113', 'd2118'])
rec = lambda w, hid: f'/SSD/actquant_rloop/E-0185/out/x1rec{w}_00.jsonl.rec_{hid}{w}r.npz'
assert not set(EVAL['T'] + EVAL['S']) & set(CAL['T'] + CAL['S'])

base = {}
for f in sorted(os.listdir(SRC)):
    if not (f.startswith('fm') or f.startswith('x1Tfh_') or f.startswith('x1Sfp_')): continue
    for r in json.load(open(f'{SRC}/{f}'))['rows']:
        if r['meta'].get('arm') == 'R0' and r['meta']['hid'] not in base: base[r['meta']['hid']] = r
LAY = list(range(24))


def row(hid, w, arm, W, cfg):
    x = copy.deepcopy(base[hid]); assert x['t_b'] == 1024 and x['meta']['window'] == w
    x['n_end'] = x['t_b'] + W + 1; x['hist'] = x['hist'][:x['n_end'] + 1]
    x['rid'] = f'{hid}{w}e_{arm}'; x['group'] = f'{hid}{w}e'; x['klref'] = None if arm in ('EX', 'CAL') else f'{hid}{w}e_EX'
    x['actions'] = ['stopq@' + ','.join(map(str, LAY))] if arm == 'EX' else []; x['sched'] = []
    x['meta'] = dict(x['meta'], arm=arm, W=W, row='forced'); x.pop('arm', None)
    if cfg is not None: x['arm'] = cfg
    return x


def ev_rows(hid, w, W):
    rows = [row(hid, w, 'R0', W, None), row(hid, w, 'EX', W, None)]
    for kd in ROWS:
        c = dict(kind=kd, layers=LAY, t0=1024, nw=W, fut=rec(w, hid))
        if kd in ('Lor', 'SCor', 'SC8or') or kd in ('Lc', 'Lw', 'Lrand'): c['lor'] = f'/SSD/actquant_rloop/E-0188/cal/lor_{hid}.pt'
        rows.append(row(hid, w, kd, W, c))
    return rows


n = 0
for w, hs in EVAL.items():
    for hid in hs:
        json.dump(dict(seed=188, plan='HX1017', consts=CON, rank=8, m=4, rows=ev_rows(hid, w, 256)), open(f'{OUT}/ev{w}_{hid}.json', 'w')); n += 1
json.dump(dict(seed=188, plan='HX1017', consts=CON, rank=8, m=4, rows=ev_rows('c001', 'T', 64)), open(f'{OUT}/smoke.json', 'w'))
cal = [(w, h) for w in 'TS' for h in CAL[w]]
for i in range(2):
    rows = [row(h, w, 'CAL', 256, dict(kind='CAL', layers=LAY, t0=1024, nw=256, fut=rec(w, h))) for w, h in cal[8 * i:8 * i + 8]]
    json.dump(dict(seed=188, plan='HX1017', consts=None, rank=8, m=4, rows=rows), open(f'{OUT}/cal_{i}.json', 'w'))
print('eval specs', n, 'rows/job', 2 + len(ROWS), 'cal jobs 2 x 8; calibration records:')
for w, h in cal: print(' ', rec(w, h))
