"""E-0038 smoke known-answer check for lock_tf5.py: planted objective records with a known lock.
Plant A: every endpoint JSD 0.05, dep2 0.02, matv2_5 0.01 -> dependency pick dep2, matched pick matv2_5, identical_picks false.
Plant B: every endpoint JSD 0.05, dep2 0.02 -> both arms pick dep2, identical_picks true.
Plant C: plant A without matv2_7 -> matched arm HOLD (missing record).
usage: python3 known_answer_lock.py <out dir>"""
import json, os, subprocess, sys
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0038'; O = sys.argv[1]; os.makedirs(O, exist_ok=True)
eps = json.load(open(f'{E}/results/rank_v2/endpoints.json'))
def plant(name, jsd, drop=()):
    p = f'{O}/plant_{name}.jsonl'
    with open(p, 'w') as f:
        for e in eps:
            if e['name'] in drop: continue
            f.write(json.dumps(dict(name=e['name'], arch_hash=e['arch_hash'], repeat=0, jsd=jsd.get(e['name'], 0.05))) + '\n')
    subprocess.run([sys.executable, f'{E}/code/lock_tf5.py', '--obj', p, '--out', f'{O}/lock_{name}'], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(f'{O}/lock_{name}/lock.json'))
A = plant('A', {'dep2': 0.02, 'matv2_5': 0.01}); B = plant('B', {'dep2': 0.02}); C = plant('C', {'dep2': 0.02, 'matv2_5': 0.01}, drop=('matv2_7',))
res = dict(A=dict(expected=['dep2', 'matv2_5', False], actual=[A['dependency']['name'], A['matched']['name'], A['identical_picks']]),
           B=dict(expected=['dep2', 'dep2', True], actual=[B['dependency']['name'], B['matched']['name'], B['identical_picks']]),
           C=dict(expected=['dep2', 'HOLD', True], actual=[C['dependency'].get('name'), 'HOLD' if C['matched'].get('hold') else C['matched'].get('name'), C['hold']]))
res['pass'] = all(v['expected'] == v['actual'] for v in res.values())
json.dump(res, open(f'{O}/known_answer_lock.json', 'w'), indent=1); print('KNOWN_ANSWER_LOCK', json.dumps(res))
