"""E-0098 exec_10: read the acceptance outputs (run from the experiment folder: python3 code/cmp_x10.py) -> results/exec_10/acceptance.json + a table on stdout.
Per case: every batch run's 8 token lists and top-2 logit lists vs B1 (lists normalised: JSON turns tuples into lists), tok/s, peak, graph,
moves; known (stored == oracle); old-engine tokens (exec_7 batch_<case>_B1.json, same items / sampler / 1,024 tokens) vs the new B1."""
import glob, json, os
R = 'results/exec_10/acc'; out = {}
norm = lambda t: [[float(a), float(b)] for a, b in t]
for f in sorted(glob.glob(f'{R}/batch_*_B1.json')):
    case = f.split('batch_')[1].rsplit('_B1', 1)[0]; b1 = json.load(open(f))['items']; c = out.setdefault(case, {})
    for g in sorted(glob.glob(f'{R}/batch_{case}_*.json')):
        run = g.rsplit('_', 1)[1][:-5]
        if run == 'B1': continue
        d = json.load(open(g)); it = d['items']
        c[run] = dict(B=d['B'], MF=d['MF'], Tmax=d['Tmax'], tok_per_s=round(d['tok_per_s'], 1), sec=round(d['sec']), peak_gib=round(d['peak_gib'], 1), graph=d['graph'], moves=d['moves'], forwards=d['forwards'],
                      tokens_same=sum(it[k]['gen'] == b1[k]['gen'] for k in b1), top2_same=sum(norm(it[k]['top']) == norm(b1[k]['top']) for k in b1), n=len(b1),
                      first_token_diff=[next((i for i, (x, y) in enumerate(zip(it[k]['gen'], b1[k]['gen'])) if x != y), None) for k in b1])
    old = f'results/exec_7/batch_{case}_B1.json'
    if os.path.exists(old):
        o = json.load(open(old))['items']; ks = [k for k in b1 if k in o]
        fd = [next((i for i, (x, y) in enumerate(zip(o[k]['gen'], b1[k]['gen'])) if x != y), None) for k in ks]
        c['vs_old_engine_B1'] = dict(n=len(ks), tokens_same=sum(o[k]['gen'] == b1[k]['gen'] for k in ks), first_token_diff=fd)
for f in sorted(glob.glob(f'{R}/known_*.json')):
    case = f.split('known_')[1][:-5]; d = json.load(open(f)); out.setdefault(case, {})['known'] = {k: {x: y for x, y in v.items() if x != 'gen'} for k, v in d['items'].items()}
    out[case]['known_oracle'] = d.get('oracle', 're-rotated (first run)')
for f in sorted(glob.glob(f'{R}/w4_*.json')): out.setdefault('w4', {})[f.split('w4_')[1][:-5]] = json.load(open(f))
json.dump(out, open('results/exec_10/acceptance.json', 'w'), indent=1)
for case, c in out.items():
    if case == 'w4': continue
    for run, v in c.items():
        if run.startswith('known'): continue
        print(case, run, json.dumps(v))
    if 'known' in c:
        for k, v in c['known'].items(): print(case, 'known', k, json.dumps(v.get('kv', v.get('state_mismatch'))))
