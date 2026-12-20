"""E-0176 p1 scorer (runs in aqrl_main after `source env168e.sh`-like env: needs finalize87 / tasks99 paths as score168.py): per-row records from the run176 row files.
  value  : score168 rule (math finalize87.score(r, 16384, tok); zebra tasks99.zebra_score on text after </think>; a capped row = 0)
  think_closed : '</think>' present in the generated text (capped & not closed = open-thinking cap; capped & closed = post-thinking cap)
  rep_onset    : first position i such that the 64-gram g[i:i+64] occurred earlier in g (None if none) - recorded for every row, reported for capped rows
usage: python score176.py OUTDIR out.jsonl     (rows: OUTDIR/{arm}_{task}_s{1,2}.jsonl, arm in a1..a4)"""
import json, sys, os, glob
X = '/SSD/actquant_rloop/work/rloop/experiments'; OUTD, OUT = sys.argv[1:3]
sys.path[:0] = [X + '/E-0087/code', X + '/E-0074/code', X + '/E-0068/code']; sys.path.insert(0, X + '/E-0099/code')
import finalize87 as F, tasks99
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
def onset(g, n=64):
    seen = set()
    for i in range(len(g) - n + 1):
        t = tuple(g[i:i + n])
        if t in seen: return i
        seen.add(t)
    return None
out = []
for f in sorted(glob.glob(f'{OUTD}/*_s[12].jsonl')):
    b = os.path.basename(f)[:-6]; arm, task, s = b.split('_')
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l); cap = bool(r['hit_cap'])
        if task == 'math': r['bench'] = 'math'; v = float(F.score(r, 16384, tok)['correct']) * (0 if cap else 1)
        else: v = 0.0 if cap else float(tasks99.zebra_score(r['text'].split('</think>')[-1], r['gold'])['value'])
        out.append(dict(arm=arm, task=task, seed=r['seed'], id=r['id'], value=v, hit_cap=cap, n_gen=r['n_gen'], prompt_len=r['prompt_len'], think_closed='</think>' in r['text'], rep_onset=onset(r['gen_ids'])))
with open(OUT, 'w') as fo:
    for o in out: fo.write(json.dumps(o) + '\n')
print('rows', len(out))
