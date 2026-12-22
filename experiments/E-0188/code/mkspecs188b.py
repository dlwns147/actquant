"""E-0188 step 2 item 3 spec: ONE calibration history (c010, T stratum; disjoint from the eval histories, its record from the E-0185 R0
pass), t_b 1024, W 256, forced, one job, rows: R0, EX (stopq@all at t_b), ObQ (stage-1 dense), ObQo (dense, own-query ring), B2f, B4f,
B2, B4, B2w, B4w, B2o, B4o (hook188b), SC8c (stage-1 8-bit sidecar, 520 B/head: same-history per-byte reference). KL(EX || row) per step.
usage: mkspecs188b.py SPECS_DIR OUT.json [HID] [W]   (W < 256: smoke window, not scored)"""
import json, sys, copy
SRC, OUT = sys.argv[1], sys.argv[2]; HID = sys.argv[3] if len(sys.argv) > 3 else 'c010'; WS = int(sys.argv[4]) if len(sys.argv) > 4 else 256
CON = '/SSD/actquant_rloop/E-0188/cal/consts.pt'; LAY = list(range(24))
ARMS = ['ObQ', 'ObQo', 'B2f', 'B4f', 'B2', 'B4', 'B2w', 'B4w', 'B2o', 'B4o', 'SC8c']
src = [r for f in ('cal_0.json', 'cal_1.json') for r in json.load(open(f'{SRC}/{f}'))['rows'] if r['meta']['hid'] == HID]
assert len(src) == 1, (HID, len(src)); b = src[0]; w = b['meta']['window']; fut = b['arm']['fut']
rows = []
for arm in ['R0', 'EX'] + ARMS:
    x = copy.deepcopy(b); x.pop('arm', None)
    if WS != x['meta']['W']: x['n_end'] = x['t_b'] + WS + 1; x['hist'] = x['hist'][:x['n_end'] + 1]; x['meta'] = dict(x['meta'], W=WS)
    x['rid'] = f'{HID}{w}e_{arm}'; x['klref'] = None if arm == 'EX' else f'{HID}{w}e_EX'
    x['actions'] = ['stopq@' + ','.join(map(str, LAY))] if arm == 'EX' else []; x['sched'] = []
    x['meta'] = dict(x['meta'], arm=arm, stage='s2b')
    if arm not in ('R0', 'EX'): x['arm'] = dict(kind=arm, layers=LAY, t0=x['t_b'], nw=x['meta']['W'], fut=fut)
    rows.append(x)
json.dump(dict(seed=188, plan='HX1017', consts=CON, rank=8, m=4, rows=rows), open(OUT, 'w'))
print(OUT, HID, w, len(rows), 'rows', [r['meta']['arm'] for r in rows])
