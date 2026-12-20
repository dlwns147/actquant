"""E-0184 Exp 1 analysis (frozen outcome definitions of results/exp1/prereg.md). Reads out/exp1_*.jsonl + results/panel184.json, writes results/exp1_rows.jsonl, results/exp1_tables.json/.md.
usage (gs15, env184.sh-like env for finalize87 / tasks99): python ana1_184.py [glob]"""
import json, sys, glob, collections, numpy as np
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']; sys.path.insert(0, X + '/E-0099/code')
import finalize87 as F, tasks99
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop/E-0184'
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); TE = tok.convert_tokens_to_ids('</think>')
PAN = {h['hid']: h for h in json.load(open(f'{R}/results/panel184.json'))}
files = sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else f'{R}/out/exp1_*.jsonl'))
CTRL = dict(Q='R0', F='H0')


def loop_end(g, n=64, tail=256):
    seen = {}
    for i in range(len(g) - n + 1): seen.setdefault(tuple(g[i:i + n]), i)
    return any(seen[tuple(g[i:i + n])] < i for i in range(max(0, len(g) - tail - n + 1), len(g) - n + 1))


rows = []
for f in files:
    for l in open(f):
        r = json.loads(l); m = r['meta']; h = PAN[m['hid']]; g = r['gen']; t = r['t_b']; o = dict(job=f.split('/')[-1][:-6], rid=r['rid'], hid=m['hid'], task=m['task'], stratum=m['stratum'],
                                                                                                   point=m['point'], arm=m['arm'], row=m['row'], k=m.get('k'), full=m.get('full', False), t_b=t, n=len(g))
        br = g[t:]
        if m['row'] == 'free' or m['row'] == 'exp0':
            o['closed'] = TE in br; o['stopped'] = r['stopped']; o['think_any'] = TE in g
            if o['full'] if m['row'] == 'free' else False:
                o['nostop'] = not r['stopped']; o['open_cap'] = o['nostop'] and not o['think_any']
                text = tok.decode(g, skip_special_tokens=False)
                if m['task'] == 'math':
                    rr = dict(model='hybrid', text=text, gen_ids=g, n_gen=len(g), hit_cap=not r['stopped'], gold=h['gold'], bench='math', task='math')
                    o['correct'] = float(F.score(rr, 16384, tok)['correct']) * (0 if o['nostop'] else 1)
                else:
                    zs = tasks99.zebra_score(text.split('</think>')[-1], h['gold']) if not o['nostop'] else dict(value=0.0, parsed=False)
                    o['correct'] = 0.0 if o['nostop'] else float(zs['value']); o['parsed'] = bool(zs.get('parsed')) if not o['nostop'] else None
            else:
                o['loop_end'] = loop_end(g)
            if m['row'] == 'exp0':
                hh = h['hist']; o['repro'] = next((i - t for i in range(t, min(len(g), len(hh))) if g[i] != hh[i]), min(len(g), len(hh)) - t); o['twin'] = m['twin']; o['gen_sha'] = hash(tuple(g))
        else:
            st = np.array(r['st']); w = st[t - r['stat_from']:]
            o['lp_tok'] = float(w[:, 0].mean()); o['kl'] = float(w[:, 4].mean()); o['kl_first'] = float(w[0, 4]); o['ent'] = float(w[:, 3].mean()); o['lpTE_max'] = float(w[:, 1].max())
            if m['stratum'] in ('QF', 'FH') and m['point'] == 3:
                te = h['event']; i = te - r['stat_from']
                o['lpTE_at_close'] = float(st[i, 1]) if 0 <= i < len(st) else None
        rows.append(o)
with open(f'{R}/results/exp1_rows.jsonl', 'w') as fo:
    for o in rows: fo.write(json.dumps(o, default=str) + '\n')
rng = np.random.default_rng(0)


def boot(d, B=4000):
    d = np.asarray(d, float)
    if len(d) == 0: return None
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return [float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), len(d)]


def table(sel, metric, strata, points, sign):
    """paired per-history difference (arm - control) of the per-history mean of metric; sign=+1 reports arm - ctrl."""
    out = {}
    for sname, sset in strata.items():
        for p in points:
            per = collections.defaultdict(lambda: collections.defaultdict(list))
            for o in rows:
                if o['stratum'] in sset and o['point'] == p and sel(o) and o.get(metric) is not None: per[o['hid']][o['arm']].append(float(o[metric]))
            arms = sorted({a for v in per.values() for a in v}); ctrl = CTRL['F' if 'FH' in sset else 'Q']
            for a in arms:
                lev = [np.mean(v[a]) for v in per.values() if a in v]
                d = [np.mean(v[a]) - np.mean(v[ctrl]) for v in per.values() if a in v and ctrl in v]
                out[f'{sname}|p{p}|{a}'] = dict(level=float(np.mean(lev)) if lev else None, n=len(lev), diff=boot(d) if a != ctrl else None)
    return out


T = {}
SQ = dict(Qcap=('QL', 'QO'), QL=('QL',), QO=('QO',), QF=('QF',), FH=('FH',))
full = lambda o: o['row'] == 'free' and o['full']
scr = lambda o: o['row'] == 'free' and not o['full']
frc = lambda o: o['row'] == 'forced'
for met in ('nostop', 'open_cap', 'correct'):
    T[f'full_{met}'] = table(full, met, SQ, (0, 1, 2, 3), 1)
T['full_parsed_zebra'] = table(lambda o: full(o) and o['task'] == 'zebra' and o.get('parsed') is not None, 'parsed', SQ, (0, 1, 2, 3), 1)
for met in ('loop_end', 'closed', 'stopped'):
    T[f'scr_{met}'] = table(scr, met, SQ, (2, 3), 1)
for met in ('lp_tok', 'kl', 'kl_first', 'lpTE_max', 'lpTE_at_close'):
    T[f'forced_{met}'] = table(frc, met, SQ, (0, 1, 2, 3), 1)
ex = [o for o in rows if o['row'] == 'exp0']
tw = collections.defaultdict(dict)
for o in ex: tw[(o['hid'], o['point'])][o['twin']] = o
T['exp0'] = dict(pairs=len(tw), twins_equal=sum(1 for v in tw.values() if len(v) == 2 and v['a']['gen_sha'] == v['b']['gen_sha']),
                 repro_median_Q=float(np.median([o['repro'] for o in ex if o['twin'] == 'a' and o['stratum'] != 'FH'])) if ex else None,
                 repro_median_F=float(np.median([o['repro'] for o in ex if o['twin'] == 'a' and o['stratum'] == 'FH'])) if ex else None,
                 repro_Q=sorted(o['repro'] for o in ex if o['twin'] == 'a' and o['stratum'] != 'FH'), repro_F=sorted(o['repro'] for o in ex if o['twin'] == 'a' and o['stratum'] == 'FH'))
json.dump(T, open(f'{R}/results/exp1_tables.json', 'w'), indent=0)
md = ['# Exp 1 tables (paired arm - control over histories, mean [95% bootstrap], n histories)']
for k, v in T.items():
    if k == 'exp0': md.append(f'\n## exp0\n{json.dumps({a: b for a, b in v.items() if not a.startswith("repro_") or "median" in a})}'); continue
    md.append(f'\n## {k}\n| stratum|point|arm | level | n | arm - ctrl |\n|---|---|---|---|')
    for kk, vv in v.items():
        d = vv['diff']; md.append(f"| {kk} | {vv['level']:.3f} | {vv['n']} | " + (f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] n={d[3]}" if d else '-') + ' |')
open(f'{R}/results/exp1_tables.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
