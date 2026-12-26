"""grade198x.py (container): HL (lowered to 2.31 bits) and HC (its control: 3 bit, same batch, same forced text) for ALL 366 attempts: own continuation where H3 reaches the first lowering, the H3 text elsewhere -> pu_{HL,HC}{0,1}_{task}.jsonl (also what E-0194's read135.py reads); results/exposed.json = attempts with an own text. No score printed"""
import os, sys, json, glob, subprocess
A = '/SSD/actquant_rloop/'; O = A + 'E-0198/out/'; R = O + 'results/'; TE = 248069
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16'); E = {r['rid']: r for r in map(json.loads, open(O + 'E_X.jsonl')) if '#pad' not in r['rid']} if os.path.exists(O + 'E_X.jsonl') else {}; G = {}; used = 0
for f in sorted(glob.glob(A + 'E-0198/specs/X_*.json')):
    n = os.path.basename(f)[:-5]; assert os.path.exists(O + n + '.jsonl.info.json'), n
    for r in map(json.loads, open(O + n + '.jsonl')):
        q = r; g = r['gen']
        if r['stopped'] and TE not in g: q = E[r['rid'] + 'e']; used += 1; t = len(g); assert q['gen'][:t - 1] == g[:t - 1]; g = q['gen']
        m = r['meta']; k = (m['arm'], m['s'], r['group']); assert k not in G; G[k] = (g, not q['stopped'])
assert used == len(E); x = sorted((s, g) for a, s, g in G if a == 'HL'); assert x == sorted((s, g) for a, s, g in G if a == 'HC'); json.dump(x, open(R + 'exposed.json', 'w')); print('own texts', len(x))
for a in ('HL', 'HC'):
    for s in (0, 1):
        for t in ('math', 'zebra'):
            w = []
            for y in map(json.loads, open(R + f'rows_H3{s}_{t}.jsonl')):
                v = G.get((a, s, y['id'])); y['arm'] = a
                if v: y.update(gen_ids=v[0], hit_cap=v[1], n_tokens=len(v[0]), n_gen=len(v[0]), text=T.decode(v[0], skip_special_tokens=False))
                w.append(y)
            p = R + f'rows_{a}{s}_{t}.jsonl'; open(p, 'w').writelines(json.dumps(y) + '\n' for y in w); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', p, '--task', t, '--out', R + f'pu_{a}{s}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL); print(a, s, t, len(w), 'graded')
print('JOB DONE')
