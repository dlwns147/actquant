"""E-0137 stage-1 analyzer. usage: python analyze137.py --items <items.json> --d "<pu files>" --g "<pu files>" --dargs "K3 DK93 20004192" --gargs "K3 JG20 19998304" --reservation <reservation.json> --nseeds 4 --out verdict_record.json [--perunit per_unit.jsonl]
Run where sched121 is importable (gs15 aqrl_main, env128a). --arena <arena.json> (arena137.py / mkarena.py): GATING peak per row = arena_bytes_2048 + (n_in + n_gen - 2048) x kv_bytes_per_token (packed engine, per arm, E-0126);
ledger_peak per row = state_bytes + EX + QRING + KV(n_in+n_gen) from sched121 (cummax), as ana_p12.py, reported only (dev-comparable column). Dev-to-held-out peak errors: --devd/--devg = dev pu files (E-0128 p12 rows, same arms), compared with the held-out mean ledger peak.
Decision (prereg): memory qualifies = gating D peak <= 96 MB and gating G peak >= gating D peak - 3 MB; accept if qualifies and one-sided 95% lower bound of mean paired D-G > 0; defeat if qualifies and upper bound <= 0; else unconfirmed; 'unconfirmed (memory)' if memory fails; 'incomplete' if any item x seed is missing.
Bootstrap: within-stratum (bin) resampling of items, 10000 draws, seed 137; estimate = pooled item mean of (D - G), each item = mean over seeds."""
import json, sys, os, argparse, math
os.environ['E111_LSTAR'] = '0'
import numpy as np
p = argparse.ArgumentParser()
for a in ('items', 'd', 'g', 'dargs', 'gargs', 'reservation', 'out', 'arena'): p.add_argument('--' + a, required=True)
p.add_argument('--devd', default=''); p.add_argument('--devg', default='')
p.add_argument('--nseeds', type=int, default=4); p.add_argument('--perunit', default=''); p.add_argument('--boot', type=int, default=10000)
A = p.parse_args()
import sched121 as S
ARENA = json.load(open(A.arena))
# arena gate (launch_2 issue 2): refuse (exit 8, no verdict file) an arena record whose plan sha256 differs from the frozen plan files (code/frozen_plans.json), whose resident-layout check
# (arena137.py: live state layout vs frozen plan) is missing or failed, or whose 2,048-token calibration / KV linear-slope check fails.
FROZEN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frozen_plans.json')))
def arena_refuse(why): print('ARENA REFUSED: ' + why, file=sys.stderr); sys.exit(8)
def num(v, what):
    # launch_4 issue 3: a stored NaN / inf / non-number never reaches the gate (NaN would slip through absolute-difference checks)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)): arena_refuse(f'{what} is not a finite number: {v!r}')
    return float(v)
ARENAV = {}
for _arm, _row in (('D93', 'K3D93'), ('G93', 'K3G93')):
    _r = ARENA.get(_arm)
    if not isinstance(_r, dict): arena_refuse(f'{_arm} missing')
    if _r.get('arena_row') != _row: arena_refuse(f'{_arm}: arena_row {_r.get("arena_row")} != {_row}')
    if _r.get('plan_sha256') != FROZEN[_arm]['sha256']: arena_refuse(f'{_arm}: plan sha256 {_r.get("plan_sha256")} != frozen {FROZEN[_arm]["sha256"]}')
    if _r.get('plan_path') != FROZEN[_arm]['path']: arena_refuse(f'{_arm}: plan path differs')
    if _r.get('resident_check_pass') is not True or not isinstance(_r.get('resident'), dict) or _r['resident'].get('pass') is not True or not _r['resident'].get('resident_layout_sha256'): arena_refuse(f'{_arm}: resident layout check missing or failed')
    if _r.get('calib_tokens') != 2048 or _r.get('calib_tokens_requested') != 2048: arena_refuse(f'{_arm}: calibration tokens {_r.get("calib_tokens")} != 2048')
    if _r.get('kv_slope_linear_check') is not True: arena_refuse(f'{_arm}: KV slope check failed')
    # launch_3 issue 2: recompute the numbers the gate uses from the measured components and refuse a record whose stored numbers disagree or whose slope is far from the analytic K3 g128 slope (6,656 B/token)
    for _k in ('arena_bytes_2048', 'kv_bytes_per_token', 'state_bytes_per_seq'): num(_r.get(_k), f'{_arm}.{_k}')
    _c = _r.get('components')
    if not isinstance(_c, dict) or _c.get('kv_endpoint_tokens') != [2048, 16384]: arena_refuse(f'{_arm}: measured components / KV endpoint counts missing')
    try: _a2048 = sum(num(_c[q], f'{_arm}.components.{q}') for q in ('slice_alloc_per_row', 'scratch_bytes_per_row', 'conv_state_bytes_per_row', 'recurrent_fp32_bytes_per_row')); _slope = (num(_c['kv_bytes_at_16384'], f'{_arm}.kv16384') - num(_c['kv_bytes_at_2048'], f'{_arm}.kv2048')) / (16384 - 2048)
    except (KeyError, TypeError): arena_refuse(f'{_arm}: components incomplete')
    if abs(_a2048 - float(_r.get('arena_bytes_2048', -1))) > 1 or abs(_slope - float(_r.get('kv_bytes_per_token', -1))) > 1e-6: arena_refuse(f'{_arm}: stored arena_bytes_2048 / kv_bytes_per_token ({_r.get("arena_bytes_2048")}, {_r.get("kv_bytes_per_token")}) != recomputed from components ({_a2048}, {_slope})')
    if not (0.9 * 6656 <= _slope <= 1.1 * 6656): arena_refuse(f'{_arm}: KV slope {_slope} B/token outside [0.9, 1.1] x 6656 (analytic K3 g128)')
    if not 1e6 < _a2048 < 2e8: arena_refuse(f'{_arm}: arena at 2,048 tokens {_a2048} implausible')
    # launch_4 issue 3: the LIVE PW queue tensors (shape, dtype, bytes per layer) must equal the frozen layout (frozen_plans.json pw_queue + heads_per_layer); recomputed here from the stored per-layer records
    _Q = FROZEN['pw_queue']; _Hf = FROZEN[_arm]['heads_per_layer']; _pq = _r.get('pw_queue'); _rq = _r['resident'].get('pw_queue')
    if not isinstance(_pq, dict) or _pq != _rq or not isinstance(_pq.get('layers'), list) or len(_pq['layers']) != len(_Hf): arena_refuse(f'{_arm}: PW queue record missing / inconsistent / wrong layer count')
    _tot = 0
    for _e, _h in zip(_pq['layers'], _Hf):
        if _e.get('H') != _h: arena_refuse(f'{_arm}: PW queue layer {_e.get("layer")} head count {_e.get("H")} != frozen {_h}')
        for _nm, _shp, _eb in (('qp', (_Q['MF'], _Q['M_PW'], _h, _Q['K']), 1), ('qps', (_Q['MF'], _Q['M_PW'], _h), 4), ('qv', (_Q['MF'], _Q['M_PW'], _h, _Q['V']), 1), ('qvs', (_Q['MF'], _Q['M_PW'], _h), 4)):
            _t = _e.get(_nm)
            if not isinstance(_t, dict) or tuple(_t.get('shape', ())) != _shp or _t.get('dtype') != _Q['dtypes'][_nm] or _t.get('bytes') != math.prod(_shp) * _eb: arena_refuse(f'{_arm}: PW queue layer {_e.get("layer")} {_nm} live {_t} != frozen shape {_shp} dtype {_Q["dtypes"][_nm]}')
            _tot += _t['bytes']
    if _pq.get('bytes_total_slice') != _tot or abs(num(_pq.get('bytes_per_row'), f'{_arm}.pw bytes_per_row') - _tot / _Q['MF']) > 0: arena_refuse(f'{_arm}: PW queue total bytes != sum of frozen layer bytes')
    ARENAV[_arm] = dict(arena_bytes_2048=_a2048, kv_bytes_per_token=_slope, pw_queue_bytes_per_row=_tot / _Q['MF'])
MODEL = json.load(open(A.reservation))['model']; EX = S.S118.SCR + S.S118.CONV
def peakfn(args):
    kv, _, sb = args.split(); fx = int(sb) + EX; s = S.Sched(MODEL, kv, 'X', 1e9, fixed=fx)
    cm = np.maximum.accumulate(np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
items = {x['id']: x for x in json.load(open(A.items))}
DUP = {}
def load(files, args, arm, filt=True):
    pk = peakfn(args); rows = {}; ar = ARENAV.get({'D': 'D93', 'G': 'G93'}[arm[0]]) if arm in ('D', 'G') else None   # launch_4 issue 3: the gate uses the VALIDATED RECOMPUTED arena and slope, never the stored copies
    for f in files.split(','):
        for l in open(f):
            r = json.loads(l)
            if (r['id'] in items) or not filt:
                L = r['n_in'] + r['n_gen']; gp = (ar['arena_bytes_2048'] + (L - 2048) * ar['kv_bytes_per_token']) / 1e6 if ar else float('nan')
                if r['k'] in rows.get(r['id'], {}): DUP.setdefault(arm, set()).add(r['id'])   # a repeated (item, seed) cell invalidates the item
                rows.setdefault(r['id'], {})[r['k']] = dict(v=r['value'], peak=gp, ledger_peak=pk(L), n_gen=r['n_gen'], cap=bool(r['hit_cap']), arm=arm)
    return rows
D = load(A.d, A.dargs, 'D'); G = load(A.g, A.gargs, 'G')
SEEDS = set(range(A.nseeds))   # launch_4 issue 5: the registered seed identities, exactly, in BOTH arms for every item (a replaced / extra seed or a repeated cell makes the item missing)
ok = sorted(i for i in items if i in D and i in G and set(D[i]) == SEEDS and set(G[i]) == SEEDS and i not in DUP.get('D', ()) and i not in DUP.get('G', ()))
miss = sorted(set(items) - set(ok))
bins = ['2-4K', '4-8K', '8-12K', '12-16K']
im = lambda R, i: float(np.mean([x['v'] for x in R[i].values()])) * 100
d = {i: im(D, i) - im(G, i) for i in ok}; bin_of = {i: items[i]['bin'] for i in ok}
if not ok:
    # launch_4 issue 5: no complete pair at all -> an 'incomplete' record is written BEFORE any bootstrap (nothing to divide by)
    rec = dict(registered_verdict_of_record='analyze137.py', verdict='incomplete', n_items=0, n_missing=len(miss), missing_ids=miss[:20], nseeds=A.nseeds, expected_seeds=sorted(SEEDS), note='no item has exactly the registered seed set in both arms', duplicate_cells={k: sorted(v)[:20] for k, v in DUP.items()},
               comparator=None, mean_diff_pt=None, lower95_onesided=None, upper95_onesided=None, memory_qualifies=False)
    json.dump(rec, open(A.out, 'w'), indent=1); print(json.dumps(rec, indent=1))
    if A.perunit: open(A.perunit, 'w').close()
    sys.exit(0)
est = float(np.mean(list(d.values())))
rng = np.random.default_rng(137); groups = [np.array([d[i] for i in ok if bin_of[i] == b]) for b in bins if any(bin_of[i] == b for i in ok)]
n = sum(len(g) for g in groups)
bs = np.zeros(A.boot)
for t in range(A.boot): bs[t] = sum(g[rng.integers(0, len(g), len(g))].sum() for g in groups) / n
lo, hi = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
allrows = lambda R: [x for i in ok for x in R[i].values()]
pkD = float(np.mean([x['peak'] for x in allrows(D)])) if ok else float('nan'); pkG = float(np.mean([x['peak'] for x in allrows(G)])) if ok else float('nan')
qual = bool(ok) and pkD <= 96 and pkG >= pkD - 3
complete = len(miss) == 0
if not all(math.isfinite(x) for x in (pkD, pkG, est, lo, hi)): arena_refuse(f'non-finite gate / estimate value: pkD {pkD} pkG {pkG} est {est} lo {lo} hi {hi}')
verdict = 'incomplete' if not complete else ('unconfirmed (memory)' if not qual else ('accept' if lo > 0 else ('defeat' if hi <= 0 else 'unconfirmed')))
ledD = float(np.mean([x['ledger_peak'] for x in allrows(D)])) if ok else float('nan'); ledG = float(np.mean([x['ledger_peak'] for x in allrows(G)])) if ok else float('nan')
rec = dict(registered_verdict_of_record='analyze137.py (prereg Verdict of record; scripts/score.py has no predictions block for E-0137)', n_items=len(ok), n_missing=len(miss), missing_ids=miss[:20], nseeds=A.nseeds, mean_diff_pt=est, se_boot=float(bs.std()), lower95_onesided=lo, upper95_onesided=hi, peak_D_MB=pkD, peak_G_MB=pkG, gating_peak_D_MB=pkD, gating_peak_G_MB=pkG, ledger_peak_D_MB=ledD, ledger_peak_G_MB=ledG, gating_minus_ledger_D_MB=pkD - ledD, gating_minus_ledger_G_MB=pkG - ledG, arena_plan_sha256=dict(D=ARENA['D93']['plan_sha256'], G=ARENA['G93']['plan_sha256']), arena_resident_layout_sha256=dict(D=ARENA['D93']['resident_layout_sha256'], G=ARENA['G93']['resident_layout_sha256']), arena_gate='plan sha256 == frozen, resident check pass (incl. live PW queue tensors == frozen layout), calib 2048, KV slope ok, all numbers finite; gate on recomputed arena + slope', arena_file=os.path.abspath(A.arena),
           expected_seeds=sorted(SEEDS), duplicate_cells={k: sorted(v)[:20] for k, v in DUP.items()},
           gate_arena_recomputed={a: ARENAV[a] for a in ('D93', 'G93')},
           comparator=dict(D93=dict(label=FROZEN['D93']['label'], plan_path=FROZEN['D93']['path'], plan_sha256=FROZEN['D93']['sha256'], ledger_state_bytes_arg=int(A.dargs.split()[2]), measured_state_bytes_per_seq=ARENA['D93']['state_bytes_per_seq'], measured_resident_state_row_bytes=ARENA['D93']['resident'].get('resident_state_row_bytes')),
                           G93=dict(label=FROZEN['G93']['label'], source=FROZEN['G93']['source'], plan_path=FROZEN['G93']['path'], plan_sha256=FROZEN['G93']['sha256'], ledger_state_bytes_arg=int(A.gargs.split()[2]), measured_state_bytes_per_seq=ARENA['G93']['state_bytes_per_seq'], measured_resident_state_row_bytes=ARENA['G93']['resident'].get('resident_state_row_bytes'))),
           gate_D_le_96=bool(pkD <= 96), gate_G_ge_D_minus_3=bool(pkG >= pkD - 3),
           memory_qualifies=qual, verdict=verdict, per_stratum={}, per_arm={})
for b in bins:
    ii = [i for i in ok if bin_of[i] == b]
    if ii: rec['per_stratum'][b] = dict(n=len(ii), accD=float(np.mean([im(D, i) for i in ii])), accG=float(np.mean([im(G, i) for i in ii])), diff=float(np.mean([d[i] for i in ii])))
for nm, R in (('D', D), ('G', G)):
    rr = allrows(R)
    if rr: rec['per_arm'][nm] = dict(acc=float(np.mean([x['v'] for x in rr])) * 100, cap_hits=int(sum(x['cap'] for x in rr)), rows=len(rr), mean_n_gen=float(np.mean([x['n_gen'] for x in rr])), mean_peak_MB=float(np.mean([x['peak'] for x in rr])), mean_ledger_peak_MB=float(np.mean([x['ledger_peak'] for x in rr])),
                                    per_bin={b: dict(acc=float(np.mean([x['v'] for i in ok if bin_of[i] == b for x in R[i].values()])) * 100, cap_hits=int(sum(x['cap'] for i in ok if bin_of[i] == b for x in R[i].values())), mean_n_gen=float(np.mean([x['n_gen'] for i in ok if bin_of[i] == b for x in R[i].values()]))) for b in bins if any(bin_of[i] == b for i in ok)})
if A.devd and A.devg:
    dd, dg = load(A.devd, A.dargs, 'D', False), load(A.devg, A.gargs, 'G', False); m = lambda R, k: float(np.mean([x[k] for r in R.values() for x in r.values()]))
    rec['dev_to_heldout'] = dict(dev_rows_D=sum(len(r) for r in dd.values()), dev_rows_G=sum(len(r) for r in dg.values()),
        dev_ledger_D=m(dd, 'ledger_peak'), dev_ledger_G=m(dg, 'ledger_peak'), dev_gating_D=m(dd, 'peak'), dev_gating_G=m(dg, 'peak'),
        heldout_ledger_D=ledD, heldout_ledger_G=ledG, heldout_gating_D=pkD, heldout_gating_G=pkG)
    q = rec['dev_to_heldout']; q['err_ledger_D_dev_minus_heldout'] = q['dev_ledger_D'] - ledD; q['err_ledger_G_dev_minus_heldout'] = q['dev_ledger_G'] - ledG
    q['err_dev_ledger_vs_heldout_gating_D'] = q['dev_ledger_D'] - pkD; q['err_dev_ledger_vs_heldout_gating_G'] = q['dev_ledger_G'] - pkG
json.dump(rec, open(A.out, 'w'), indent=1); print(json.dumps(rec, indent=1))
if A.perunit:
    with open(A.perunit, 'w') as f:
        for nm, R in (('D', D), ('G', G)):
            for i in ok:
                f.write(json.dumps(dict(metric='acc_pt', group=nm, unit=i, value=im(R, i), by=dict(arm=nm, bin=bin_of[i], budget='93MB'), split='eval')) + '\n')
        for i in ok: f.write(json.dumps(dict(metric='diff_pt', group='D-G', unit=i, value=d[i], by=dict(arm='D-G', bin=bin_of[i], budget='93MB'), split='eval')) + '\n')
