"""E-0091 known-answer contrast through finalize91 (production tables): synthetic raw rows on the dense smoke items.
FP (fp16) answers every short item with the gold text and every html item with the reference TSV; the arm (w4kv2) answers the
4 vt / mk3 items correctly and the 6 BABILong items wrongly, the 2 html_0.5k items with the reference. Expected (formula):
short-tier gap per L = FP - arm = (5 - 2) / 5 = +0.600 (16K and 32K: vt, mk3 right, qa1-3 wrong); medium gap = 0;
change short -> medium = 0 - 0.6 = -0.600."""
import json, os, subprocess, sys, tempfile
I = json.load(open('/SSD/actquant_rloop/E-0091/items/smoke_dense.json')); d = tempfile.mkdtemp(dir=os.environ.get('TMPD', '/tmp')); os.makedirs(f'{d}/dense')
def row(arm, x, text):
    return dict(model='dense', arm=arm, task=x['task'], L=x['L'], tier=x['tier'], id=x['id'], idx=x['idx'], gold=x['gold'], question=x.get('question'), cap=x['cap'],
                text=text, gen_ids=[1, 2, 3], n_tokens=3, hit_cap=False, stop=151645, prompt_len=x['n_in'], margins=[1.0, 2.0, 3.0], lps=[0, 0, 0], first_margin=1.0)
good = lambda x: (' ' + ' '.join(x['gold'])) if x['task'] in ('vt', 'mk3') else (f"The answer is {x['gold'][0]}." if x['task'].startswith('qa') else '```tsv\n' + x['gold'][0] + '\n```')
bad = lambda x: 'The answer is nowhere.'
its = [x for x in I if x['task'] != 'html_2k']
with open(f'{d}/dense/fp16.jsonl', 'w') as f:
    for x in its: f.write(json.dumps(row('fp16', x, good(x))) + '\n')
with open(f'{d}/dense/w4kv2.jsonl', 'w') as f:
    for x in its: f.write(json.dumps(row('w4kv2', x, bad(x) if x['task'].startswith('qa') else good(x))) + '\n')
subprocess.run([sys.executable, os.path.dirname(os.path.abspath(__file__)) + '/finalize91.py', '--raw', d, '--res', d + '/res'], check=True, capture_output=True)
M = json.load(open(d + '/res/metrics.json'))['metrics']; out = {}
for k, e in (('gap|dense|w4kv2|16384|short', 0.6), ('gap|dense|w4kv2|32768|short', 0.6), ('gap|dense|w4kv2|16384|medium', 0.0), ('gapdiff|dense|w4kv2|16384|short->medium', -0.6)):
    v = M[k]['gap'] if k.startswith('gap|') else M[k]['diff']; out[k] = dict(expected=e, actual=round(v, 6), ok=abs(v - e) < 1e-9); print(k, out[k])
print('ALL OK' if all(o['ok'] for o in out.values()) else 'FAIL'); json.dump(out, open(sys.argv[1], 'w'), indent=1)
import shutil; shutil.rmtree(d)
