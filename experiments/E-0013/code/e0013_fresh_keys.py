"""E-0013 (rloop iter 26, S7): dump the verified-fresh cluster keys of the six fresh tasks.
Runs the unchanged E-0001 v3 inventory (tests/rloop/e0001_inventory_v3.py, SKIP_RESCORE=1) in-process and, from its own
POOL / EXPOSED / VLINK / DEMO_UNVER state, writes <out>/fresh_keys.json = {task: sorted fresh cluster keys}. Asserts the counts equal
the verified counts quoted in the E-0013 prereg (json_kv 373, kilt_nq 792, kilt_triviaqa 756, kilt_hotpotqa 753, banking77 2375, clinic150 2392).
    SKIP_RESCORE=1 python3 -u tests/rloop/e0013_fresh_keys.py <out_dir>"""
import os, sys, json, runpy
OUT = sys.argv[1]; os.environ['SKIP_RESCORE'] = '1'
g = runpy.run_path('tests/rloop/e0001_inventory_v3.py', run_name='__main__')
EXPECT = {'json_kv': 373, 'kilt_nq': 792, 'kilt_triviaqa': 756, 'kilt_hotpotqa': 753, 'icl_banking77': 2375, 'icl_clinic150': 2392}
res = {}
for t, n in EXPECT.items():
    fam = g['FAMILY'][t]
    fresh = sorted(k for k in g['POOL'][t] if k not in g['EXPOSED'][fam] and k not in g['VLINK'][t] and k not in g['DEMO_UNVER'][t])
    print('[e0013] fresh', t, len(fresh), 'expected', n, flush=True)
    res[t] = fresh
json.dump(res, open(os.path.join(OUT, 'fresh_keys.json'), 'w'), indent=0)
bad = {t: len(res[t]) for t in EXPECT if len(res[t]) != EXPECT[t]}
print('[e0013] count mismatch' if bad else '[e0013] all counts match', bad, flush=True)
sys.exit(1 if bad else 0)
