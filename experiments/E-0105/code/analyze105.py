"""E-0105 analyzer: python analyze105.py <dest> --raw DIR[,DIR...] [--boot 10000] [--cap 32768 (smoke: 2048)]. Runs in the tf5 container (E-0087 finalize87.score, mathscore, tokenizer); CPU only.
Rows: <raw>/<arm>.jsonl for arm in H1024 H4096 H8192 X1024 X4096 X8192 C (+ S5i / Ri references if present); units = the eligible items (results/eligible.json:
R correct and S5 capped in E-0100 raw98g). Each row scored with finalize87.score at cap 32,768 (capped = 0), as E-0100 finalize100.
Per arm: recovery = share correct, cap rate, tokens, closed share, repeat ratio of capped rows, switched share; 95% bootstrap CI over items (10k).
Net of the control (prereg: 'reported net of (1 - acc_C)'): net = recovery - (1 - acc_C) [registered form, paired bootstrap]; also reported:
recovery - acc_C (paired) and recovery / acc_C. Breakdowns: fp-length bin, MATH level, t. WIN / KILL read on the registered net form:
WIN = net(H4096) >= 0.50, KILL = net(H1024) <= 0.15 (point estimates, with the CI). Writes per_unit.jsonl, metrics.json, tables.md."""
import argparse, collections, json, os, sys
import numpy as np
E = '/SSD/actquant_rloop/work/rloop/experiments'; X = os.environ.get('E105', f'{E}/E-0105'); sys.path.insert(0, f'{E}/E-0087/code')
ap = argparse.ArgumentParser(); ap.add_argument('dest'); ap.add_argument('--raw', required=True); ap.add_argument('--boot', type=int, default=10000)
ap.add_argument('--eligible', default=f'{X}/results/eligible.json'); ap.add_argument('--cap', type=int, default=32768); a = ap.parse_args(); os.makedirs(a.dest, exist_ok=True)
from finalize87 import score
from transformers import AutoTokenizer
try:
    from hybridquant.eval import repeat_ratio
except Exception:   # noqa: BLE001
    repeat_ratio = lambda g: float('nan')
tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
EL = {e['id']: e for e in json.load(open(a.eligible))['items']}
ARMS = ['H1024', 'H4096', 'H8192', 'X1024', 'X4096', 'X8192', 'C', 'S5i', 'Ri']
C = {g: {} for g in ARMS}; inv = {}
for g in ARMS:
    info = collections.Counter()
    for d in a.raw.split(','):
        fn = f'{d}/{g}.jsonl'
        for line in (open(fn) if os.path.exists(fn) else []):
            x = json.loads(line); i = x['id']; info['rows'] += 1
            if i not in EL: info['foreign'] += 1; continue
            if i in C[g]: info['duplicate'] += 1; continue
            if x['cap'] != a.cap: info['wrong_cap'] += 1; continue
            if not x['engine'].startswith('p98i-packed-') or x['path'] != 'packed': info['not_packed'] += 1
            r = score(x, a.cap, tok)
            C[g][i] = dict(id=i, arm=g, acc=int(r['correct']), cap_hit=int(r['hit_cap']), closed=int(bool(r['think_closed'])), ftype=r['ftype'], n_tokens=x['n_tokens'],
                           switched=int(x.get('switched', False)), rep=float(repeat_ratio(x['gen_ids'])), fp_bin=EL[i]['fp_bin'], level=EL[i]['level'], t=x.get('t'), raw=fn)
    info['units'] = len(C[g]); inv[g] = dict(info)
rng = np.random.default_rng(0)
mean = lambda v: float(np.mean(v)) if len(v) else float('nan')


def boot(v):
    v = np.asarray(v, float)
    if len(v) < 2: return [float('nan')] * 2
    b = v[rng.integers(0, len(v), (a.boot, len(v)))].mean(1); return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


def summ(Z):
    return dict(n=len(Z), recovery=mean([z['acc'] for z in Z]), ci=boot([z['acc'] for z in Z]), cap=mean([z['cap_hit'] for z in Z]), closed=mean([z['closed'] for z in Z]),
                tokens_mean=mean([z['n_tokens'] for z in Z]), tokens_median=float(np.median([z['n_tokens'] for z in Z])) if Z else None, switched=mean([z['switched'] for z in Z]),
                rep_capped=mean([z['rep'] for z in Z if z['cap_hit']]), ftype=dict(collections.Counter(z['ftype'] for z in Z)))


def net(g):
    """paired over items present in g and C."""
    k = sorted(set(C[g]) & set(C['C']))
    if not k: return None
    h = np.array([C[g][i]['acc'] for i in k], float); c = np.array([C['C'][i]['acc'] for i in k], float)
    ix = rng.integers(0, len(k), (a.boot, len(k)))
    reg = h + c - 1; bs = (h[ix] + c[ix] - 1).mean(1); d = h - c; bd = d[ix].mean(1)
    return dict(n=len(k), acc_arm=float(h.mean()), acc_C=float(c.mean()), net_registered=float(reg.mean()), net_registered_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                minus_C=float(d.mean()), minus_C_ci=[float(np.quantile(bd, .025)), float(np.quantile(bd, .975))], ratio_C=float(h.mean() / c.mean()) if c.mean() > 0 else float('nan'))


M_ = dict(inventory=inv, n_eligible=len(EL), arms={g: summ(list(C[g].values())) for g in ARMS if C[g]}, net={g: net(g) for g in ARMS if g != 'C' and C[g] and C['C']},
          by_bin={g: {b: summ([z for z in C[g].values() if z['fp_bin'] == b]) for b in ('4-8K', '8-16K', '16-32K', 'cap')} for g in ARMS if C[g]},
          by_level={g: {l: summ([z for z in C[g].values() if z['level'] == l]) for l in sorted({e['level'] for e in EL.values()})} for g in ARMS if C[g]})
nt = M_['net']
rule = dict(win=dict(arm='H4096', net=(nt.get('H4096') or {}).get('net_registered'), threshold=.50), kill=dict(arm='H1024', net=(nt.get('H1024') or {}).get('net_registered'), threshold=.15))
complete = all(len(C[g]) == len(EL) for g in ('H1024', 'H4096', 'C'))
w, k_ = rule['win']['net'], rule['kill']['net']
rule['label'] = ('INCOMPLETE' if not complete else 'WIN' if w is not None and w >= .5 else 'KILL' if k_ is not None and k_ <= .15 else 'HOLD')
M_['rule'] = rule
json.dump(M_, open(f'{a.dest}/metrics.json', 'w'), indent=1)
with open(f'{a.dest}/per_unit.jsonl', 'w') as f:
    for g in ARMS:
        for z in C[g].values():
            for mt, key in (('acc', 'acc'), ('cap', 'cap_hit'), ('tokens', 'n_tokens')):
                f.write(json.dumps(dict(metric=mt, group=g, unit=z['id'], value=z[key], by=dict(fp_bin=z['fp_bin'], level=z['level'], t=z['t'], switched=z['switched']))) + '\n')
pc = lambda v: '-' if v != v else f'{100 * v:.1f}'
L = [f"## E-0105 rule: {rule['label']} (WIN: net(H4096) {rule['win']['net']} >= .50; KILL: net(H1024) {rule['kill']['net']} <= .15; net = recovery - (1 - acc_C), registered form)", '',
     f'eligible items {len(EL)}; rows per arm: ' + ', '.join(f'{g} {len(C[g])}' for g in ARMS if C[g]), '',
     '| arm | n | recovery % [95% CI] | cap % | closed % | tokens mean / median | switched % | rep (capped) | net reg. [CI] | arm - C [CI] | arm / C |', '|' + '---|' * 11]
for g in ARMS:
    if not C[g]: continue
    s = M_['arms'][g]; n_ = nt.get(g) or {}
    nr = f"{n_['net_registered']:+.3f} [{n_['net_registered_ci'][0]:+.3f}, {n_['net_registered_ci'][1]:+.3f}] (n {n_['n']})" if n_ else '-'
    mc = f"{n_['minus_C']:+.3f} [{n_['minus_C_ci'][0]:+.3f}, {n_['minus_C_ci'][1]:+.3f}]" if n_ else '-'
    L.append(f"| {g} | {s['n']} | {pc(s['recovery'])} [{pc(s['ci'][0])}, {pc(s['ci'][1])}] | {pc(s['cap'])} | {pc(s['closed'])} | {s['tokens_mean']:.0f} / {s['tokens_median']:.0f} | {pc(s['switched'])} | {s['rep_capped']:.3f} | {nr} | {mc} | {n_.get('ratio_C', float('nan')):.2f} |")
for nm, key, levels in (('fp length bin', 'by_bin', ('4-8K', '8-16K', '16-32K', 'cap')), ('MATH level', 'by_level', sorted({e['level'] for e in EL.values()}))):
    arms = [g for g in ARMS if C[g]]
    L += ['', f'## By {nm}: n; recovery % / cap %', '', '| level | ' + ' | '.join(arms) + ' |', '|' + '---|' * (len(arms) + 1)]
    for lv in levels:
        L.append(f'| {lv} | ' + ' | '.join(f"{M_[key][g][lv]['n']}; {pc(M_[key][g][lv]['recovery'])} / {pc(M_[key][g][lv]['cap'])}" for g in arms) + ' |')
open(f'{a.dest}/tables.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
