"""grade198h.py ARM.. (container): step 1e: H3, H4 (and HL) natural texts by score169.py, end-rule texts from out/E_ARM.jsonl -> out/results/pu_{ARM}{0,1}_{math,zebra}.jsonl; no score printed"""
import os, sys, json, glob, subprocess
A = '/SSD/actquant_rloop/'; O = A + 'E-0198/out/'; TE = 248069; os.makedirs(O + 'results', exist_ok=True)
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16')
for a in sys.argv[1:]:
    f = O + f'E_{a}.jsonl'; E = {r['rid']: r for r in map(json.loads, open(f)) if '#pad' not in r['rid']} if os.path.exists(f) else {}; W = {}; n = used = 0
    for k in range(8):
        assert os.path.exists(O + f'{a}_{k}.jsonl.info.json'), k
        for r in map(json.loads, open(O + f'{a}_{k}.jsonl')):
            q = r; g = r['gen']; n += 1
            if r['stopped'] and TE not in g: q = E[r['rid'] + 'e']; used += 1; t = len(g); assert q['gen'][:t - 1] == g[:t - 1] and q['gen'][t - 1] == TE, r['rid']; g = q['gen']
            m = r['meta']; W.setdefault((m['s'], m['task']), []).append(dict(model='hybrid', bench=m['task'], task=m['task'], arm=a, seed=r['seed'], id=r['group'], idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not q['stopped'], prompt_len=0, n_tokens=len(g), n_gen=len(g), text=T.decode(g, skip_special_tokens=False)))
    assert n == 366 and used == len(E), (n, used, len(E))
    for (s, t), w in W.items():
        p = O + f'results/rows_{a}{s}_{t}.jsonl'; open(p, 'w').writelines(json.dumps(x) + '\n' for x in w); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', p, '--task', t, '--out', O + f'results/pu_{a}{s}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL); print(a, s, t, len(w), 'graded')
print('JOB DONE')
