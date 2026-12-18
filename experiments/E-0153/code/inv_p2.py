"""E-0153 p2 step 1: per-row records (value, cap, n_gen, contest, rep64 onset for capped rows) from gs15-local E-0132 acc*/{ARM}_pm.jsonl + pu_{ARM}.jsonl. CPU, 8 procs.
usage: inv_p2.py out.json"""
import json, glob, os, sys
from multiprocessing import Pool
R = '/SSD/actquant_rloop/E-0132'
def rep64_onset(g, N=64):
    """position (start index of the second occurrence) where the first repeated 64-gram begins; None if none"""
    if not g or len(g) < N: return None
    seen = set()
    for i in range(len(g) - N + 1):
        t = hash(tuple(g[i:i + N]))
        if t in seen: return i
        seen.add(t)
    return None
def one(f):
    arm = os.path.basename(f)[:-9]; d = os.path.basename(os.path.dirname(f)); pu = f'{os.path.dirname(f)}/pu_{arm}.jsonl'
    if not os.path.exists(pu): return None
    vals = {}
    for l in open(pu):
        r = json.loads(l)
        if r.get('id') is not None and ('value' in r or 'cell_acc' in r): vals[(r['id'], r['k'])] = r
    rows = []; r0 = None
    for l in open(f):
        x = json.loads(l); r0 = r0 or x
        v = vals.get((x['id'], x['k']))
        if v is None: continue
        on = rep64_onset(x.get('gen_ids'))
        rows.append((x['id'], x['k'], x.get('seed'), float(v['value'] if 'value' in v else v['cell_acc']), bool(x['hit_cap']), x['n_gen'], on, x.get('finish'), bool(v['hit_cap']) == bool(x['hit_cap']), float(v.get('exact', -1))))
    if not rows: return None
    return dict(key=f'{d}/{arm}' if d != 'out' else f'E0142/{arm}', file=f, arm=arm, kv=r0['kv'], kvplan=r0.get('kvplan'), s32=r0.get('s32'), state=r0['state'], cap=r0['cap'], contest=r0.get('contest'), rows=rows)
if __name__ == '__main__':
    files = sorted(glob.glob(f'{R}/acc*/*_pm.jsonl'))
    files += ['/SSD/actquant_rloop/E-0142/out/QQ_pm.jsonl', '/SSD/actquant_rloop/E-0142/out/FF_pm.jsonl']
    files += sorted(glob.glob('/SSD/actquant_rloop/work/rloop/experiments/E-0128/results/p18/acc18/Z*_pm.jsonl'))
    with Pool(8) as p: res = [r for r in p.map(one, files, chunksize=2) if r]
    json.dump(res, open(sys.argv[1], 'w'))
    print(len(files), 'files', len(res), 'arms', sum(len(r['rows']) for r in res), 'rows')
