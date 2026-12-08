"""E-0009 discovery fit and freeze. Reads ONLY discovery-split probe outputs. Writes frozen.json (module identities,
cutoffs, coefficients, raw-width control, sha256 of the scoring code) before any hold-out response is opened.
    python3 -u tests/rloop/e0009_fit.py --manifest M --disc f1.jsonl f2.jsonl ... --out frozen.json"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0009_lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--disc', nargs='+', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
MAN = json.load(open(a.manifest)); MSHA = hashlib.sha256(open(a.manifest, 'rb').read()).hexdigest()
DISC = ['fp16'] + [c['name'] for c in MAN['configs'] if c['split'] == 'disc']
R = L.load_runs(a.disc, 'disc', MSHA, DISC)
GOLD = L.gold_map(R['fp16'])
wrong_mat = lambda x: L.resp_mat(x, 'wrong', gold=GOLD)
fp = wrong_mat(R['fp16']); here = os.path.dirname(os.path.abspath(__file__))
code_sha = {f: hashlib.sha256(open(os.path.join(here, f), 'rb').read()).hexdigest() for f in ('e0009_lib.py', 'e0009_eval.py')}
out = dict(manifest_sha=MSHA, code_sha=code_sha, fp16_wrong_rate=float(fp.mean()), budgets={})
for bk in MAN['budgets']:
    cf = [c for c in MAN['configs'] if c['budget'] == bk and c['split'] == 'disc']
    Wd = np.array([c['widths'] for c in cf])
    Wh = np.array([c['widths'] for c in MAN['configs'] if c['budget'] == bk and c['split'] == 'hold'])   # widths only (response-free)
    el = L.candidates(Wd, Wh); assert sorted({j for j, _ in el}) == sorted(MAN['budgets'][bk]['eligible_modules'])
    D = np.array([L.damage_matrix(wrong_mat(R[c['name']])[None], fp)[0] for c in cf]); y = D.mean(1)
    m = L.discover(Wd, y, el); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); m['module_names'] = [MAN['modules'][j] for j in m['modules']]
    ev = {}
    for c in cf:
        for r in R[c['name']]['recs']: ev[r['event']] = ev.get(r['event'], 0) + 1
    out['budgets'][bk] = dict(model=m, disc_damage_pp=y.tolist(), disc_wrong_rate=[float(wrong_mat(R[c['name']]).mean()) for c in cf], disc_events=ev)
    print(f'[fit] {bk}: damage mean {y.mean():.2f} pp (sd {y.std(ddof=1):.2f}); model {m}', flush=True)
txt = json.dumps(out, sort_keys=True); open(a.out, 'w').write(txt); sha = hashlib.sha256(txt.encode()).hexdigest()
open(a.out + '.sha256', 'w').write(sha + '\n'); print(f'[fit] frozen sha256 {sha}', flush=True)
