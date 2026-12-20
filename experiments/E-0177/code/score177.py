"""E-0177 p1 scorer (aqrl_main, python of env_x19 + E-0176 score176 rule): rows OUTDIR/{arm}_{task}_s{1,2}.jsonl -> one scored record per row. value = score168 rule (math finalize87.score(r,16384,tok); zebra tasks99.zebra_score after </think>; a capped row = 0). usage: python score177.py OUTDIR out.jsonl"""
import json, sys, os, glob
X = '/SSD/actquant_rloop/work/rloop/experiments'; OUTD, OUT = sys.argv[1:3]
sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']; sys.path.insert(0, X + '/E-0099/code')
import finalize87 as F, tasks99
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
out = []
for f in sorted(glob.glob(f'{OUTD}/*.jsonl')):
    b = os.path.basename(f)[:-6]
    if b.startswith('timing_') or b.startswith('pu_'): continue
    tk = b.replace('_pm', '').split('_'); tk = tk[1:] if tk[0] == 'pf' else tk; arm, task = tk[0], tk[1]; s = tk[2] if len(tk) > 2 else 's1'    # pace rows are TAG_pm.jsonl; pf rows have no seed suffix
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l); r.setdefault('model', 'hybrid'); text = r['text']
        cap = bool(r['hit_cap']) if 'hit_cap' in r else (r.get('n_gen', 0) >= 16384 and '<|im_end|>' not in text[-20:])
        if task == 'math': r['bench'] = 'math'; v = float(F.score(r, 16384, tok)['correct']) * (0 if cap else 1)
        else: v = 0.0 if cap else float(tasks99.zebra_score(text.split('</think>')[-1], r['gold'])['value'])
        out.append(dict(arm=arm, task=task, seed=172000 + int(s[1]), id=r['id'], value=v, hit_cap=cap, n_gen=r['n_gen'], prompt_len=r.get('prompt_len', r.get('n_in')), think_closed='</think>' in text, text=text))
with open(OUT, 'w') as fo:
    for o in out: fo.write(json.dumps(o) + '\n')
print('rows', len(out))
