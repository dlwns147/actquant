"""Unit test of score187fresh.py on synthetic outputs in the real gen187 file format, built from the REAL frozen specs (s2_*.json, s2f_*.json:
same rids, prompt ids, seeds, caps, meta) with synthetic generations, .info.json files, and a stand-in score169 with the same CLI and output format
(value = 1 iff the first generated id is 7 and the row stopped; hit_cap = not stopped).
Checks: (1) planted outcomes -> the scorer's n, accuracies, d_acc / d_cap / d_finished_wrong and the pooled bootstrap CI equal an independent
recomputation; verdict as planted (a PASS case and a LOSS case); devfill rows are ignored (dropping devfill rows from one arm changes nothing);
(2) guard: a MATH CI upper < 0 with pooled lower > 0 -> not PASS; (3) refusals: a missing fresh row, a duplicate row, a fresh MATH row relabelled
devfill, a gold mismatch and a seed mismatch each raise. usage: test_score187fresh.py SPECDIR ITEMS ITEMS_FRESH WORKDIR"""
import sys, os, json, glob, shutil, subprocess, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SPEC, ITEMS, ITEMSF, WD = sys.argv[1:5]
FAKE = f'{WD}/fake169.py'
os.makedirs(WD, exist_ok=True)
open(FAKE, 'w').write('''import json, argparse
ap = argparse.ArgumentParser(); ap.add_argument('f'); ap.add_argument('--task'); ap.add_argument('--out'); a = ap.parse_args()
with open(a.out, 'w') as o:
    for l in open(a.f):
        r = json.loads(l); ok = r['text'].split(' ')[0] == '7'
        o.write(json.dumps(dict(task=a.task, arm=r['arm'], id=r['id'], idx=r['idx'], seed=r['seed'], value=0.0 if r['hit_cap'] else float(ok), hit_cap=bool(r['hit_cap']))) + '\\n')
''')


def outcome(rid, arm, task, scen):
    """planted (correct, capped) per row; deterministic from a hash of rid"""
    u = (int.from_bytes(rid.encode(), 'little') * 2654435761) % 1000 / 1000.0
    if scen == 'pass':      # Q9 better on zebra and math
        hx = (u < 0.55, 0.90 < u); q9 = (u < 0.68, 0.95 < u)
    elif scen == 'loss':
        hx = (u < 0.68, 0.95 < u); q9 = (u < 0.50, 0.90 < u)
    else:                   # 'guard': zebra much better, math much worse
        if task == 'zebra': hx = (u < 0.40, 0.90 < u); q9 = (u < 0.70, 0.95 < u)
        else: hx = (u < 0.80, False); q9 = (u < 0.30, False)
    c, cap = hx if arm == 'HX' else q9
    return (c and not cap), cap


def build(src, scen, mutate=None):
    if os.path.exists(src): shutil.rmtree(src)
    os.makedirs(src)
    for sf in sorted(glob.glob(f'{SPEC}/s2_[0-9][0-9].json')) + sorted(glob.glob(f'{SPEC}/s2f_[0-9][0-9].json')):
        tag = os.path.basename(sf)[:-5]; rows = json.load(open(sf))['rows']
        for arm in ('HX', 'Q9'):
            out = []
            for x in rows:
                ok, cap = outcome(x['rid'], arm, x['meta']['task'], scen)
                g = [7 if ok else 8] + [11] * 5 + ([] if cap else [248046])
                r = dict(rid=x['rid'], group=x['group'], t_b=x['t_b'], after=x['after'], kind=x['kind'], actions=[], sched=[], arm=None, probe=0, prompt_ids=x['prompt_ids'],
                         seed=x['seed'], n_end=x['n_end'], gen=g, stat_from=0, st=[], stopped=not cap, meta=dict(x['meta'], arm=arm))
                out.append(r)
            if mutate: out = mutate(tag, arm, out)
            fn = f'{src}/{arm}_{tag}.jsonl'; open(fn, 'w').write(''.join(json.dumps(r) + '\n' for r in out))
            win = [dict(t=60.0 * (i + 1), sec=60.0, steps=100, tokens=(9000 if arm == 'HX' else 8500), live=len(rows), tok_s=0) for i in range(3)]
            json.dump(dict(arm=arm, tokens=27000, decode_wall=180.0, rows=len(rows), gpu='NVIDIA L40S', tok_s_windows=win), open(fn + '.info.json', 'w'))


def run(src, od):
    return subprocess.run([sys.executable, f'{HERE}/score187fresh.py', od, '--src', src, '--items', ITEMS, '--items-fresh', ITEMSF, '--score169', FAKE, '--tok', 'ids'],
                          capture_output=True, text=True)


def expect(scen):
    I = json.load(open(ITEMS)); F = json.load(open(ITEMSF))
    ids = [('math', f"s2m{int(x['idx'])}") for x in I['fresh_math']] + [('zebra', f"s2fz{int(x['idx'])}") for x in F['fresh_zebra']]
    ids.sort(key=lambda z: z[1])
    def arr(arm, sel):
        o = [outcome(r, arm, t, scen) for t, r in ids if sel(t)]; return np.array([a for a, _ in o], float), np.array([c for _, c in o], float)
    E = {}
    for name, sel in (('pooled', lambda t: True), ('math', lambda t: t == 'math'), ('zebra', lambda t: t == 'zebra')):
        (ah, ch), (aq, cq) = arr('HX', sel), arr('Q9', sel); d = aq - ah
        b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
        E[name] = dict(n=len(d), m=d.mean() * 100, lo=np.percentile(b, 2.5) * 100, hi=np.percentile(b, 97.5) * 100, dcap=(cq - ch).mean() * 100,
                       dfw=((1 - aq - cq) - (1 - ah - ch)).mean() * 100)
    return E


fails = []
def check(cond, msg):
    print(('ok   ' if cond else 'FAIL ') + msg); (None if cond else fails.append(msg))


for scen, want in (('pass', 'PASS'), ('loss', 'LOSS'), ('guard', None)):
    src = f'{WD}/src_{scen}'; od = f'{WD}/od_{scen}'; build(src, scen); r = run(src, od)
    check(r.returncode == 0, f'{scen}: runs ({r.stderr[-300:]})')
    if r.returncode: continue
    S = json.load(open(f'{od}/stage2_fresh.json')); E = expect(scen)
    check(S['inputs']['n_pairs'] == 634 and S['inputs']['n_math'] == 88 and S['inputs']['n_zebra'] == 546, f'{scen}: 634 = 88 + 546 pairs')
    for k in ('pooled', 'math', 'zebra'):
        B = S['by'][k]; e = E[k]
        check(B['n'] == e['n'] and abs(B['d_acc_pp']['m'] - e['m']) < 1e-9 and abs(B['d_acc_pp']['lo'] - e['lo']) < 1e-9 and abs(B['d_acc_pp']['hi'] - e['hi']) < 1e-9,
              f"{scen}/{k}: d_acc {B['d_acc_pp']['m']:.3f} [{B['d_acc_pp']['lo']:.3f}, {B['d_acc_pp']['hi']:.3f}] == independent {e['m']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]")
        check(abs(B['d_cap_pp']['m'] - e['dcap']) < 1e-9 and abs(B['d_finished_wrong_pp']['m'] - e['dfw']) < 1e-9 and
              abs(B['d_acc_pp']['m'] + B['d_cap_pp']['m'] + B['d_finished_wrong_pp']['m']) < 1e-9, f'{scen}/{k}: cap / finished-wrong decomposition sums to -d_acc')
    if want: check(S['verdict'] == want, f"{scen}: verdict {S['verdict']} == {want}")
    else:
        check(S['verdict_detail']['task_guard_failed']['math'] and S['verdict'] != 'PASS', f"guard: math CI hi {S['by']['math']['d_acc_pp']['hi']:.2f} < 0 -> {S['verdict']} (pooled lo {S['verdict_detail']['pooled_lo']:.2f})")
    t = S['throughput']; check(t['per_job_pair'] and abs(t['median_q9_over_hx_sustained'] - 8500 / 9000) < 1e-9 and len(t['per_job_pair']) == 9, f'{scen}: per-job tok/s ratio over the 9 job pairs holding fresh rows (s2_00, s2_01, s2f_00..06): {sorted(t["per_job_pair"])}')

# devfill rows are not read: drop every devfill row of Q9 -> identical primary numbers
src = f'{WD}/src_nodev'; od = f'{WD}/od_nodev'
build(src, 'pass', lambda tag, arm, out: [r for r in out if not (arm == 'Q9' and r['meta']['label'] == 'devfill')]); r = run(src, od)
check(r.returncode == 0 and json.load(open(f'{od}/stage2_fresh.json'))['by']['pooled'] == json.load(open(f'{WD}/od_pass/stage2_fresh.json'))['by']['pooled'], 'devfill rows ignored')


def first_fresh_math(out):
    for r in out:
        if r['meta']['label'] == 'fresh' and r['meta']['task'] == 'math': return r


refusals = dict(
    missing_fresh_math=lambda tag, arm, out: [r for r in out if not (arm == 'Q9' and r is first_fresh_math(out))],
    missing_fresh_zebra=lambda tag, arm, out: out[1:] if (arm == 'HX' and tag == 's2f_03') else out,
    duplicate=lambda tag, arm, out: out + [copy.deepcopy(out[0])] if (arm == 'HX' and tag == 's2f_00') else out,
    relabel=lambda tag, arm, out: [dict(r, meta=dict(r['meta'], label='devfill')) if (arm == 'HX' and r is first_fresh_math(out)) else r for r in out],
    gold=lambda tag, arm, out: [dict(r, meta=dict(r['meta'], gold='WRONG')) if (r is out[0] and tag == 's2f_01') else r for r in out],
    seed=lambda tag, arm, out: [dict(r, seed=r['seed'] + 1) if (r is out[0] and tag == 's2f_02' and arm == 'Q9') else r for r in out])
for nm, mut in refusals.items():
    src = f'{WD}/src_{nm}'; build(src, 'pass', mut); r = run(src, f'{WD}/od_{nm}')
    check(r.returncode != 0 and 'AssertionError' in r.stderr, f'refuses {nm}: {r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else "no error"}')
print('ALL PASS' if not fails else f'{len(fails)} FAILED'); sys.exit(1 if fails else 0)
