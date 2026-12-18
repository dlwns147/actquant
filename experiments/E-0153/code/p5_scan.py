"""E-0153 p5 scan: usage p5_scan.py MODE(fin|all) SPEC.json GOLDSWAP.json JOBFILE_REL OUT.jsonl
Reads E-0132/<job>_pm.jsonl + pu_<arm>.jsonl; rows restricted to the 480 common cells (SPEC['cells']). MODE fin = finished rows only (calibration)."""
import json, sys, os
import p5_det as D
mode, spec, gs, job, out = sys.argv[1:6]
spec = json.load(open(spec)); GS = json.load(open(gs)); cells = set(spec['cells'])
R = '/SSD/actquant_rloop/E-0132'
d, arm = job.split('/'); f = f'{R}/{d}/{arm}_pm.jsonl'; pu = f'{R}/{d}/pu_{arm}.jsonl'
vals = {}
for l in open(pu):
    r = json.loads(l)
    if r.get('id') is not None and ('value' in r or 'cell_acc' in r): vals[(r['id'], r['k'])] = float(r['value'] if 'value' in r else r['cell_acc'])
def rep64(g, N=64):
    if not g or len(g) < N: return None
    seen = set()
    for i in range(len(g) - N + 1):
        t = hash(tuple(g[i:i + N]))
        if t in seen: return i
        seen.add(t)
    return None
o = open(out, 'w'); n = 0
for l in open(f):
    x = json.loads(l); key = f"{x['id']}|{x['seed']}"
    if key not in cells: continue
    v = vals.get((x['id'], x['k']))
    if v is None: continue
    cap = bool(x['hit_cap'])
    if mode == 'fin' and cap: continue
    t = x['text']; gold = x['gold']; cs = D.cands(t)
    sw = [D.first_hit(cs, g) for g in GS[x['id']]]
    rec = dict(key=key, job=job, cap=cap, val=v, n_gen=x['n_gen'], L=len(t), gold=gold, A=D.first_hit(cs, gold, 'A'), B=D.first_hit(cs, gold, 'B'),
        ANY=cs[0][0] if cs else None, nbox=sum(1 for c in cs if c[2] == 'A'), ncand=len(cs), sw=sw, rep=rep64(x.get('gen_ids')),
        think=t.find('</think>'))
    o.write(json.dumps(rec) + '\n'); n += 1
print(job, mode, n)
