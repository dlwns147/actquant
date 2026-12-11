"""E-0098 exec_11: acceptance summary (login node, small JSON only). Run from experiments/E-0098 after `bash code/x11.sh pull`.
-> results/exec_11/acceptance.json + a printed table.
  batch_<case>_{Bmax,mv,short,eager}.json: tokens / top-2 identical to B1 (8 items x 1,024), tok/s, peak GiB, graph replays
  fast-store B1 vs the OLD store's B1 (results/exec_10/acc/batch_<S2|S3>_B1.json, engine98f + packed98.StateStore): identical tokens, first diff
  GDN on (acc_gdn) vs off B1: U2 vs results/exec_10/acc_gdn/batch_U2_B1.json (repacked W4, GDN off); A3 vs acc_a3 B1 (repacked W4, GDN off)
  known_*.json: state / queue / join mismatches (S2, S3, Sb), KV oracle (fp, A0)"""
import glob, json, os

R = 'results/exec_11/gs15'; OLD = 'results/exec_10'
out = dict(batch={}, old_store={}, gdn_vs_off={}, known={})


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def cmp_b1(new, old):
    if not (os.path.exists(new) and os.path.exists(old)): return None
    a, b = json.load(open(new))['items'], json.load(open(old))['items']; ks = sorted(set(a) & set(b))
    return dict(n=len(ks), same_tokens=sum(a[k]['gen'] == b[k]['gen'] for k in ks), same_top2=sum(a[k]['top'] == b[k]['top'] for k in ks),
                first_diff={k: first_diff(a[k]['gen'], b[k]['gen']) for k in ks})


for f in sorted(glob.glob(f'{R}/acc*/batch_*_*.json')):
    r = json.load(open(f))
    if r.get('run') in (None, 'B1') or 'B1_vs' in f: continue
    out['batch'][f.split('/', 3)[-1]] = {k: r.get(k) for k in ('case', 'run', 'B', 'MF', 'Tmax', 'sec', 'tok_per_s', 'peak_gib', 'graph', 'moves', 'same_tokens', 'same_top2', 'first_diff')}
for c in ('S2', 'S3'):
    out['old_store'][c] = cmp_b1(f'{R}/acc/batch_{c}_B1.json', f'{OLD}/acc/batch_{c}_B1.json')
out['gdn_vs_off']['U2'] = cmp_b1(f'{R}/acc_gdn/batch_U2_B1.json', f'{OLD}/acc_gdn/batch_U2_B1.json')
out['gdn_vs_off']['A3'] = cmp_b1(f'{R}/acc_gdn/batch_A3_B1.json', f'{R}/acc_a3/batch_A3_B1.json')
for f in sorted(glob.glob(f'{R}/acc*/known_*.json')) + sorted(glob.glob(f'{R}/acc*/gdn_*.json')):
    out['known'][f.split('/', 3)[-1]] = json.load(open(f))
json.dump(out, open('results/exec_11/acceptance.json', 'w'), indent=1)
for k, v in out['batch'].items():
    print(k, v['B'], f"{v['tok_per_s']:.0f} tok/s" if v['tok_per_s'] else '', f"peak {v['peak_gib']:.1f}" if v['peak_gib'] else '', 'graph', v['graph'], 'moves', v['moves'], 'tokens', v['same_tokens'], 'top2', v['same_top2'], v['first_diff'])
print('old store', json.dumps(out['old_store'])); print('gdn vs off', json.dumps(out['gdn_vs_off']))
for k, v in out['known'].items(): print(k, json.dumps(v)[:600])
