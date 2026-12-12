"""E-0107: per-item correctness of the E-0100 g32 generation arms (raw98g, scored as E-0100 lowbit100 / finalize87, cap 32768) + fp length / prompt length -> results/gen_acc.json.
Run in the tf5 container (CPU job): python gen107.py <out.json>"""
import sys, json, os
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0068/code', f'{X}/E-0074/code', f'{X}/E-0087/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3.5-4B')
R = '/SSD/actquant_rloop/E-0100/raw98g'
FP = {}
for l in open(f'{X}/E-0097/results/outputs.jsonl'):
    z = json.loads(l)
    if z['group'] == 'T/fp': FP[z['id']] = dict(n=z['n_tokens'], prompt=z.get('prompt_len', 0))
import glob
G15 = f'{X}/E-0100/results/gs15raw'
def load_part(a):
    d = {}
    for fn in sorted(glob.glob(f'{R}/{a}_*.jsonl')) + sorted(glob.glob(f'{G15}/{a}_*.jsonl')):
        if 'short200' in fn or os.path.basename(fn).startswith('timing'): continue
        for l in open(fn):
            try: r = json.loads(l)
            except Exception: continue
            d[r['id']] = int(F.score(r, 32768, tok)['correct'])
    return d or None
def load(a):
    d = {}
    for p in ('e90', 'new200'):
        fn = f'{R}/{a}_{p}.jsonl'
        if not os.path.exists(fn): return None
        for l in open(fn):
            r = json.loads(l); d[r['id']] = int(F.score(r, 32768, tok)['correct'])
    return d if len(d) == 400 else None
out = dict(fp=FP, acc={})
for a in ['R', 'K', 'K2', 'Sb', 'S5', 'K3S5', 'K2S5']:
    v = load(a) if a not in ('K3S5', 'K2S5') else load_part(a); print(a, None if v is None else (len(v), round(sum(v.values()) / len(v), 3)), flush=True)
    if v: out['acc'][a] = v
json.dump(out, open(sys.argv[1], 'w'))
