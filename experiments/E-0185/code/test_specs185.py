"""E-0185 CPU test of the spec builders and the scoring on SYNTHETIC outputs (no model): mkspecs185 exp2a / gates / exp0, then fake Phase A
outputs -> exp1 / exp2b specs, then fake outputs -> ana185 exp1 / exp2a / exp2b run end to end. usage: test_specs185.py WORKDIR"""
import sys, os, json, subprocess, random, glob
W = sys.argv[1]; C = os.path.dirname(os.path.abspath(__file__)); os.makedirs(W, exist_ok=True)
TE, IM = 248069, 248046; ok = []


def sh(*a): subprocess.run([sys.executable, *a], check=True)


def check(n, c, info=''): ok.append(c); print(('PASS ' if c else 'FAIL ') + n, info, flush=True)


S = f'{W}/specs'; O = f'{W}/out'; os.makedirs(O, exist_ok=True)
for cmd in ('exp2a', 'gates', 'exp0'): sh(f'{C}/mkspecs185.py', cmd, S)
x2a = [r for f in sorted(glob.glob(f'{S}/x2a_[0-9]*.json')) for r in json.load(open(f))['rows']]
check('exp2a 800 rows, 4 arms x 200 items', len(x2a) == 800 and len({r['meta']['hid'] for r in x2a}) == 200)
check('exp2a seeds common per item', all(len({r['seed'] for r in x2a if r['meta']['hid'] == h}) == 1 for h in {r['meta']['hid'] for r in x2a}))
check('exp2a jobs <= 240 rows', all(len(json.load(open(f))['rows']) <= 240 for f in glob.glob(f'{S}/x2a_[0-9]*.json')))
J = '11,12,14'; je = [r for r in x2a if r['meta']['arm'] == 'JE'][0]
check('JE action', je['actions'] == [f'stopq@{J}'] and je['t_b'] == 1)
oe = [r for r in x2a if r['meta']['arm'] == 'OE'][0]; check('OE = the other 21 layers', len(oe['actions'][0].split('@')[1].split(',')) == 21 and '11' not in oe['actions'][0].split('@')[1].split(','))
e0 = [r for f in glob.glob(f'{S}/e0_[0-9]*.json') for r in json.load(open(f))['rows']]
check('exp0 16 probe rows on calibration items only', len(e0) == 16 and all(r['probe'] == 1 and r['meta']['item'].startswith(('ds182c', 'st182c')) for r in e0))
main_items = {r['meta']['item'] for r in x2a}; check('calibration items disjoint from the main panel', not ({r['meta']['item'] for r in e0} & main_items))
# fake Phase A
rnd = random.Random(0)
for f in sorted(glob.glob(f'{S}/x2a_[0-9]*.json')):
    with open(f'{O}/{os.path.basename(f)[:-5]}.jsonl', 'w') as fo:
        base = {}
        for r in json.load(open(f))['rows']:
            h = r['meta']['hid']; b = base.setdefault(h, [rnd.randrange(100, 5000) for _ in range(3000)])
            arm = r['meta']['arm']; nd = rnd.randrange(3, 50)
            g = list(b) if arm in ('QQ', 'EE') else b[:nd] + [b[nd] + 1] + [rnd.randrange(100, 5000) for _ in range(2000)]
            stop = rnd.random() < 0.5
            if arm == 'QQ':
                if stop: te = rnd.randrange(1500, 2500); g = g[:te] + [TE] + g[te + 1:te + 200] + [IM]
                else: g = g[:2048]
            elif stop: g = g + [IM]
            fo.write(json.dumps(dict(rid=r['rid'], group=r['group'], gen=g, stopped=stop and arm != 'QQ' or (arm == 'QQ' and stop), seed=r['seed'], meta=r['meta'], st=[], stat_from=0)) + '\n')
sh(f'{C}/mkspecs185.py', 'exp1', S, O, '--rank', '8'); sh(f'{C}/mkspecs185.py', 'exp2b', S, O)
sel = json.load(open(f'{S}/x1_selection.json')); check('exp1 selection T <= 40, A <= 32', len(sel['T']) <= 40 and len(sel['A']) <= 32, f"T {len(sel['T'])} A {len(sel['A'])}")
x1 = [r for f in sorted(glob.glob(f'{S}/x1T_[0-9]*.json')) for r in json.load(open(f))['rows']]
nh = len({r['meta']['hid'] for r in x1}); check('exp1 T free rows = 43 per history', len(x1) == 43 * nh, f'{len(x1)} / {nh}')
check('exp1 jobs <= 258 rows', all(len(json.load(open(f))['rows']) <= 258 for f in glob.glob(f'{S}/x1*_[0-9]*.json')))
r0 = [r for r in x1 if r['meta']['arm'] == 'V_G2_256'][0]
check('V_G2_256 arm cfg', r0['arm'] == dict(kind='V', layers=[10, 11, 12, 13, 14], t0=1024, nw=256, rank=8, wq=64) and r0['t_b'] == 1024 and r0['n_end'] == 1024 + 4096 and len(r0['hist']) == 1024)
fo1 = [r for f in sorted(glob.glob(f'{S}/x1Tf_[0-9]*.json')) for r in json.load(open(f))['rows']]
check('forced rows klref EX', all((r['klref'] is None) == (r['meta']['arm'] == 'EX') for r in fo1) and all(r['after'] == 'forced' for r in fo1))
xa = [r for f in sorted(glob.glob(f'{S}/x1A_[0-9]*.json')) for r in json.load(open(f))['rows']]
if xa:
    r = xa[0]; check('answer window t_b = te + 1 (reads </think> first)', r['hist'][r['t_b'] - 1] == TE, str(r['t_b']))
x2b = [r for f in sorted(glob.glob(f'{S}/x2b_[0-9]*.json')) for r in json.load(open(f))['rows']]
gb = {}
for r in x2b: gb.setdefault(r['group'], {})[r['meta']['arm']] = r
g = next(iter(gb.values())); n = g['BASE']['t_b']
check('exp2b SWAP forces JE token at n*', g['SWAP']['hist'][:n] == g['BASE']['hist'] and g['SWAP']['t_b'] == n + 1)
check('exp2b inject sched', g['INJP']['sched'][1] == [n, [f"inject:{g['SRC']['rid']}:+1@{oe['actions'][0].split('@')[1]}"]] and g['INJM']['sched'][1][1][0].split(':')[2].startswith('-1'))
check('exp2b SRC alive at n*', g['SRC']['n_end'] == n + 1 and g['SRC']['after'] == 'forced')
# fake outputs for exp1 / exp2b and run the scorers
for pat in ('x1T_', 'x1A_', 'x1Tf_', 'x1Af_', 'x2b_'):
    for f in sorted(glob.glob(f'{S}/{pat}[0-9]*.json')):
        if 'manifest' in f: continue
        with open(f'{O}/{os.path.basename(f)[:-5]}.jsonl', 'w') as fo:
            for r in json.load(open(f))['rows']:
                gg = r['hist'] + ([TE] if rnd.random() < 0.4 else []) + [rnd.randrange(100, 5000) for _ in range(30)]
                sf = max(0, r['t_b'] - 16)
                st = [[0, 0, 0, 0, rnd.random() * 0.1] for _ in range(len(gg) - sf)]
                fo.write(json.dumps(dict(rid=r['rid'], group=r['group'], gen=gg, stopped=rnd.random() < 0.5, seed=r['seed'], meta=r['meta'], st=st, stat_from=sf)) + '\n')
for cmd in ('exp1', 'exp2a', 'exp2b'): sh(f'{C}/ana185.py', cmd, O, '--out', f'{W}/{cmd}.json')
e1 = json.load(open(f'{W}/exp1.json')); check('ana exp1 decision keys', set(e1['decision']) == {'T', 'A'} and 'G1_pass' in e1['decision']['T'])
print(f'{sum(ok)}/{len(ok)} passed'); sys.exit(0 if all(ok) else 1)
