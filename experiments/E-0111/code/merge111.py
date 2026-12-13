"""E-0111 exec_6: merge all production row dirs into $X111/merged (one file per arm/set), keeping the FIRST row per (arm, pm, set, id, k); writes dedupe counts."""
import json, glob, os, collections
X = '/SSD/actquant_rloop/E-0111'; order = ['prod', 'prod2', 'prod2e1', 'prod2k2_s0', 'prod2k2_s1', 'prod2pk_r0', 'prod2pk_r1']
seen = {}; out = collections.defaultdict(list); dropped = collections.Counter()
for d in order:
    for f in sorted(glob.glob(f'{X}/{d}/*.jsonl')):
        if os.path.basename(f).startswith('timing'): continue
        for l in open(f):
            r = json.loads(l); k = (r['arm'], bool(r.get('pm')), r['set'], r['id'], r.get('k', 0))
            if k in seen: dropped[(d, seen[k])] += 1; continue
            seen[k] = d; out[f"{r['arm']}_{r['set']}"].append(l if l.endswith('\n') else l + '\n')
os.makedirs(f'{X}/merged', exist_ok=True)
for n, ls in out.items(): open(f'{X}/merged/{n}.jsonl', 'w').writelines(ls)
json.dump(dict(kept=len(seen), dropped={f'{a}|first_in_{b}': v for (a, b), v in dropped.items()}, files={n: len(v) for n, v in out.items()}), open(f'{X}/merged/merge_info.json', 'w'), indent=1)
print(len(seen), dict(dropped))
