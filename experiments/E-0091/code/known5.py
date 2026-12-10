"""E-0091 rev 5 known-answer contrast through finalize5 (production tables), synthetic rows on real dense cell items (main split):
cell B, 10 items (order 8-17): FP (fp16) returns the reference trace + solution (accuracy 1); the arm (w4kv2) returns the reference on 4 items and a
  wrong solution on 6, and 3 of the 6 are marked capped. Expected: gap = FP - arm = (10 - 4) / 10 = +0.600; finish gap (arm cap rate - FP) = +0.300.
cell A, 6 items (order 8-13): both arms return the reference TSV. Expected gap 0.000. Pilot items (order 0-7) present in both arms with the arm
  wrong everywhere: must NOT enter the gap (expected unchanged).
  python code/known5.py <out.json>"""
import json, os, subprocess, sys, tempfile, shutil
I = json.load(open('/SSD/actquant_rloop/E-0091/items/r5_dense.json')); d = tempfile.mkdtemp(dir=os.environ.get('TMPD', '/tmp')); os.makedirs(f'{d}/dense')
def row(arm, x, text, cap=False):
    return dict(model='dense', arm=arm, task=x['task'], cell=x['cell'], L=x['cell'], tier=x['tier'], phase=x['phase'], order=x['order'], id=x['id'], idx=x['idx'], cap=x['cap'],
                text=text, gen_ids=[1, 2, 3], n_tokens=3, hit_cap=cap, stop=None if cap else 151645, prompt_len=x['n_in'], margins=[1.0, 2.0, 3.0], lps=[0, 0, 0], first_margin=1.0)
ref = lambda x: x['gold'][0] if x['task'] == 'countdown' else '```tsv\n' + x['gold'][0] + '\n```'
wrong = '# Search Procedure\nx\n<Solution>\n1 + 1 = 2\n2 + 2 = 4\n4 + 4 = 8\n</Solution>'
B = sorted([x for x in I if x['cell'] == 'B' and 8 <= x['order'] < 18], key=lambda x: x['order']); A = [x for x in I if x['cell'] == 'A' and 8 <= x['order'] < 14]
P = [x for x in I if x['order'] < 8 and x['cell'] == 'B'][:3]
with open(f'{d}/dense/fp16.jsonl', 'w') as f:
    for x in B + A + P: f.write(json.dumps(row('fp16', x, ref(x))) + '\n')
with open(f'{d}/dense/w4kv2.jsonl', 'w') as f:
    for k, x in enumerate(B): f.write(json.dumps(row('w4kv2', x, ref(x) if k < 4 else wrong, cap=k >= 7)) + '\n')
    for x in A: f.write(json.dumps(row('w4kv2', x, ref(x))) + '\n')
    for x in P: f.write(json.dumps(row('w4kv2', x, wrong)) + '\n')
subprocess.run([sys.executable, os.path.dirname(os.path.abspath(__file__)) + '/finalize5.py', '--raw', d, '--res', d + '/res'], check=True, capture_output=True)
M = json.load(open(d + '/res/metrics.json'))['metrics']; out = {}
for k, fld, e in (('gap|dense|B|w4kv2', 'gap', 0.6), ('gap|dense|B|w4kv2', 'finish_gap', 0.3), ('gap|dense|A|w4kv2', 'gap', 0.0), ('gap|dense|B|w4kv2', 'n', 10)):
    v = M[k][fld]; out[f'{k}:{fld}'] = dict(expected=e, actual=round(v, 6), ok=abs(v - e) < 1e-9); print(k, fld, out[f'{k}:{fld}'])
out['pilot_score_arm'] = M['dense|B|w4kv2|pilot']['score']
print('ALL OK' if all(o['ok'] for o in out.values() if isinstance(o, dict)) else 'FAIL'); json.dump(out, open(sys.argv[1], 'w'), indent=1)
shutil.rmtree(d)
