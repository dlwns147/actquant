"""grade198.py (container): N4 (KV 4 bit throughout) graded as E-0197's natural runs (final194.grade -> score169.py): N4a, N4b, with their end-rule texts from E4_0 -> E-0198/out/results/pu_{N4a,N4b}_{math,zebra}[_e35].jsonl"""
import os, sys, json, subprocess
A = '/SSD/actquant_rloop/'; O = A + 'E-0198/out/'; os.makedirs(O + 'results', exist_ok=True); TE = 248069
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16'); E = {r['rid']: r for r in map(json.loads, open(O + 'E4_0.jsonl')) if '#pad' not in r['rid']}; used = 0
for s in 'ab':
    W = {'math': [], 'zebra': []}; seen = set()
    for k in range(4):
        assert os.path.exists(O + f'N4{s}_{k}.jsonl.info.json')
        for r in map(json.loads, open(O + f'N4{s}_{k}.jsonl')):
            g = r['gen']; q = r; assert r['group'] not in seen; seen.add(r['group'])
            if r['stopped'] and TE not in g: q = E[r['group'] + '_N4' + s + 'e']; used += 1; n = len(g); assert q['gen'][:n - 1] == g[:n - 1] and q['gen'][n - 1] == TE and q['meta']['item'] == r['meta']['item'], r['rid']; g = q['gen']
            m = r['meta']; W[m['task']].append(dict(model='hybrid', bench=m['task'], task=m['task'], arm='N4' + s, seed=r['seed'], id=r['group'], idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not q['stopped'], prompt_len=0, n_tokens=len(g), n_gen=len(g), text=T.decode(g, skip_special_tokens=False)))
    assert len(seen) == 245
    for t, w in W.items():
        f = O + f'results/rows_N4{s}_{t}.jsonl'; open(f, 'w').writelines(json.dumps(x) + '\n' for x in w); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', f, '--task', t, '--out', O + f'results/pu_N4{s}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL); print('N4' + s, t, len(w), 'graded')      # no score printed: the reader is frozen first
assert used == len(E), (used, len(E)); print('JOB DONE')
