"""E-0188 step 2 specs (review v2: funded all-head sidecar test). Rows are the stage-1 R0 / EX rows of the same 8 T + 8 S eval histories
(specs/ev<w>_<hid>.json: identical prompt, forced history, seed, t_b 1024, window W 256), one job per (plan, stratum):
  s2HX_<w>  plan HX1017: R0 (arm 1), EX (save_lp: full log-probs from t_b = the common reference), SCP (diagnostic: HX1017 + packed
            SC8c, UNFUNDED, 399,360 B over budget; reproduces stage-1 SC8c with packed storage)
  s2DPF_<w> plan DPF:    R0 (arm 2), EX
  s2DPR_<w> plan DPR:    R0 (arm 3), EX, SCP (arm 4 = DPR + packed SC8c on all 768 heads), SCI (ideal fp64 sidecar: 8-bit realisability
            under the reduced widths)
Every row of a funded job also carries klext = the HX job's EX log-probs of its history (KL(EX_HX || row), secondary measure); every row
has klref = its own job's EX (KL(EX_plan || row), primary measure: window damage from the plan's own boundary state, stage-1 convention).
Sidecar: kind SCP / SCI, layers all 24, t0 = t_b = 1024, nw = W, consts = cal/consts.pt (L_c frozen from calibration, sha in consts.pt.json).
alloc_expect (from mkplan188s2's plans188s2.json): state+queue runtime bytes and widths hash of the plan, sidecar bytes per row.
Smoke (sm*): c001 only, W = 64, same three plans, same row sets (pipeline, allocation check, klext, timing; not scored).
usage: mkspecs188s2.py SPECS_DIR PLANS_JSON OUT_DIR"""
import json, sys, copy, os
SRC, PJ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
PL = json.load(open(PJ))
CON = '/SSD/actquant_rloop/E-0188/cal/consts.pt'
EVAL = dict(T=['c001', 'c002', 'c003', 'c004', 'c005', 'c006', 'c007', 'c008'], S=['d2008', 'd2013', 'd2018', 'd2023', 'd2033', 'd2038', 'd2048', 'd2053'])
SC = 24 * 32 * (128 * 4 + 4 * 2)
JOBS = dict(HX=('HX1017', ['R0', 'EX', 'SCP']), DPF=('DPF', ['R0', 'EX']), DPR=('DPR', ['R0', 'EX', 'SCP', 'SCI']))
OUTDIR = '/SSD/actquant_rloop/E-0188/out'


def base(w, hid):
    rows = json.load(open(f'{SRC}/ev{w}_{hid}.json'))['rows']
    return {r['meta']['arm']: r for r in rows if r['meta']['arm'] in ('R0', 'EX')}


def shorten(x, W):
    x['n_end'] = x['t_b'] + W + 1; x['hist'] = x['hist'][:x['n_end'] + 1]; x['meta'] = dict(x['meta'], W=W)
    return x


def rows_for(job, w, hid, W, hxtag):
    b = base(w, hid); plan, arms = JOBS[job]; out = []
    for arm in arms:
        x = copy.deepcopy(b['R0'] if arm in ('R0', 'SCP', 'SCI') else b['EX']); x.pop('arm', None)
        x = shorten(x, W)
        x['rid'] = f'{hid}{w}e_{arm}'; x['meta'] = dict(x['meta'], arm=arm, plan=plan, stage='s2')
        if arm == 'EX': x['klref'] = None; assert x['actions'] == ['stopq@' + ','.join(map(str, range(24)))]
        else: x['klref'] = f'{hid}{w}e_EX'; x['actions'] = []
        if arm in ('SCP', 'SCI'): x['arm'] = dict(kind=arm, layers=list(range(24)), t0=x['t_b'], nw=W)
        if job == 'HX' and arm == 'EX': x['save_lp'] = 1
        if job != 'HX': x['klext'] = f'{OUTDIR}/{hxtag}.jsonl.lp_{hid}{w}e_EX.pt'
        out.append(x)
    return out


def spec(job, hs, W, hxtag):
    plan, arms = JOBS[job]; pk = plan
    rows = [r for w, hid in hs for r in rows_for(job, w, hid, W, hxtag)]
    exp = dict(state_plus_queue=PL[pk]['state_plus_queue'], sidecar=SC if 'SCP' in arms else 0, bits_sha=PL[pk]['bits_sha'])
    return dict(seed=188, plan=plan, consts=CON, m=4, pack_init=True, alloc_expect=exp, rows=rows)


n = 0
for w, hs in EVAL.items():
    for job in JOBS:
        s = spec(job, [(w, h) for h in hs], 256, f's2HX_{w}'); json.dump(s, open(f'{OUT}/s2{job}_{w}.json', 'w')); n += 1
        print(f's2{job}_{w}: plan {s["plan"]} rows {len(s["rows"])} expect {s["alloc_expect"]}')
for job in JOBS:
    s = spec(job, [('T', 'c001')], 64, 'smHX'); json.dump(s, open(f'{OUT}/sm{job}.json', 'w')); n += 1
print('specs', n)
