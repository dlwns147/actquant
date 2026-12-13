"""E-0120 new MATH pool (rule fixed before any measurement).
Pool = MATH TRAIN rows (EleutherAI/hendrycks_math train arrow files, /SSD/huggingface/datasets; boxed gold present; ALL levels)
MINUS (whitespace-stripped problem text) Suite v1 MATH (E-0100 short200, E-0090 items, E-0097 new200), E-0111 pool111_math, E-0119 held119,
MINUS every earlier MATH-train use (E-0097 calib48; E-0113 calib113 / smoke113 / thr113, which cover E-0115 / E-0116 / E-0117).
Locked order = sha256(id). id = mathtrain|<subject>|<row in subject file> (E-0113 form); idx = 300000 + position in the locked order
(sampler seeds 120000 + idx never meet an earlier item's).
Screen set = the first N (default 256) of the locked order.
usage: python prep120.py <out_dir> [N=256]"""
import collections, glob, hashlib, json, os, sys
import pyarrow as pa
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
key = lambda t: ''.join(t.split())
def boxed(s):
    i = s.rfind('\\boxed{')
    if i < 0: return None
    j = i + 7; d = 1; o = j
    while j < len(s) and d:
        d += {'{': 1, '}': -1}.get(s[j], 0); j += 1
    return s[o:j - 1] if d == 0 else None
rows = []
for f in sorted(glob.glob('/SSD/huggingface/datasets/EleutherAI___hendrycks_math/*/0.0.0/*/hendrycks_math-train.arrow')):
    sub = f.split('/')[-4]
    for i, r in enumerate(pa.ipc.open_stream(open(f, 'rb')).read_all().to_pylist()):
        rows.append(dict(sub=sub, i=i, problem=r['problem'], level=r['level'], gold=boxed(r['solution'])))
X = '/SSD/actquant_rloop'; W = f'{X}/work/rloop/experiments'
ex_txt = set(); src = {}
for fi in (f'{X}/E-0100/short200.json', f'{W}/E-0090/results/items/items.json', f'{W}/E-0097/results/items/new200.json', f'{X}/E-0111/items/pool111_math.json',
           f'{X}/E-0119/items/held119.json', f'{W}/E-0097/results/items/calib48.json', f'{X}/E-0113/items/calib113.json', f'{X}/E-0113/items/smoke113.json',
           f'{X}/E-0113/items/thr113.json'):
    L = json.load(open(fi)); src[fi] = len(L)
    for x in L:
        t = x.get('user') or x.get('problem') or x.get('question'); assert t, (fi, list(x))
        ex_txt.add(key(t.replace(SUF, '')))
el = [r for r in rows if r['gold'] and key(r['problem']) not in ex_txt]
for r in el: r['id'] = f"mathtrain|{r['sub']}|{r['i']}"
el.sort(key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
items = [dict(id=r['id'], bench='math', idx=300000 + n, user=r['problem'] + SUF, gold=r['gold'], level=r['level'], subject=r['sub']) for n, r in enumerate(el)]
os.makedirs(OUT, exist_ok=True)
json.dump(items, open(f'{OUT}/pool120.json', 'w')); json.dump(items[:N], open(f'{OUT}/screen120.json', 'w'))
cnt = lambda L: dict(sorted(collections.Counter(x['level'] for x in L).items()))
info = dict(rule=__doc__.split('usage:')[0], train_rows=len(rows), boxed=sum(bool(r['gold']) for r in rows), excluded_sources=src, excluded_texts=len(ex_txt),
            pool=len(items), pool_levels=cnt(items), screen=N, screen_levels=cnt(items[:N]))
json.dump(info, open(f'{OUT}/pool120_info.json', 'w'), indent=1); print(json.dumps({k: v for k, v in info.items() if k != 'rule'}))
