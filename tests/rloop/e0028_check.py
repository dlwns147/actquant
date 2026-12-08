"""E-0028 sanity gate: tests 1 (spike locates blocks / sink), 2 (within-block permutation no-op), 3 (parity with unwrapped cache) from a --sanity run."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
san = [r['sanity'] for r in rows if 'sanity' in r]; par = [r['parity_maxdiff'] for r in rows if r.get('layout') == 'sanity3']
assert len(san) == 1 and len(par) == 1, ('sanity outputs missing', len(san), len(par))
s = san[0]; print('[e0028_check]', json.dumps(dict(spike=s['spike'], spike_ok=s['spike_ok'], noop_maxdiff=s['noop_maxdiff'], parity_maxdiff=par[0])))
assert s['spike_ok'] and s['noop_ok'] and par[0] == 0.0, 'sanity failed'
print('[e0028_check] sanity 1-3 PASS')
