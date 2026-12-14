"""E-0111 exec_2: score the A0 screen, write the eligible list and the locked CUPED covariates (tf5 env, cd $TF5; CPU).
  python select111.py <X111>
Inputs: <X111>/screen/A0_s*_{pm,pz}.jsonl (run111b --arm A0, seed 111000 + idx, cap 16,384), pools <X111>/items/pool111_{math,zebra}.json;
exec_1 items: E-0098 exec_17 A0 rows (short200 / e90, the A0 run exec_1 binned by) and E-0108 zebra_prod A0 (E-0106 items).
Eligible (Revision 2): A0 output 4,096 <= n_gen < 16,384 and stopped (not capped). Covariates per item: a0_len = n_gen, a0_correct = MATH finalize87
correct / Zebra puzzle exact (tasks99.zebra_score value), source = screen111 | x17 | z108.
Writes <X111>/items/eligible111.json (new-pool ids, sorted), <X111>/items/cov111.json (new + exec_1 items), <X111>/items/select111_info.json."""
import collections, glob, json, os, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0099/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0106/code']
import finalize87 as F
from tasks99 import zebra_score
from transformers import AutoTokenizer
X = sys.argv[1]; A = '/SSD/actquant_rloop'
tok = AutoTokenizer.from_pretrained(f'{A}/models/Qwen/Qwen3.5-4B')
ZG = {x['id']: x['gold'] for x in json.load(open(f'{X}/items/pool111_zebra.json'))}
ZG.update({x['id']: x['gold'] for x in json.load(open(f'{A}/work/rloop/experiments/E-0106/results/raw/items/zebra.json'))})
def math_ok(r):
    r = dict(r); r.setdefault('model', 'hybrid'); return float(F.score(r, 16384, tok)['correct'])
def zeb_ok(r):
    g = ZG[r['id']]; g = json.loads(g.replace("'", '"')) if isinstance(g, str) else g
    return float(zebra_score(r['text'].split('</think>')[-1], g)['value'])
cov = {}; info = collections.Counter(); el = []
for fn in sorted(glob.glob(f'{X}/screen/A0_s*_pm.jsonl') + glob.glob(f'{X}/screen/A0_s*_pz.jsonl')):
    for l in open(fn):
        r = json.loads(l); n = int(r['n_gen']); cap = bool(r['hit_cap']) or n >= 16384
        ok = math_ok(r) if r['set'] == 'pm' else zeb_ok(r)
        cov[r['id']] = dict(a0_len=n, a0_correct=ok, a0_capped=cap, set=r['set'], source='screen111')
        b = 'cap' if cap else ('lt4' if n < 4096 else ('b4_8' if n < 8192 else 'b8_16'))
        info[f"{r['set']}|{b}"] += 1
        if b in ('b4_8', 'b8_16'): el.append(r['id'])
for s in ('short200', 'e90'):
    for l in open(f'{A}/E-0098/x17/prod/A0_{s}.jsonl'):
        r = json.loads(l); n = int(r['n_tokens']); cov[r['id']] = dict(a0_len=n, a0_correct=math_ok(r), a0_capped=n >= 16384, set=s, source='x17')
for l in open(f'{A}/E-0108/zebra_prod/zebra/A0.jsonl'):
    r = json.loads(l); n = int(r['n_gen']); cov[r['id']] = dict(a0_len=n, a0_correct=zeb_ok(r), a0_capped=n >= 16384, set='zebra', source='z108')
el = sorted(set(el))
json.dump(el, open(f'{X}/items/eligible111.json.part', 'w')); os.replace(f'{X}/items/eligible111.json.part', f'{X}/items/eligible111.json')
json.dump(cov, open(f'{X}/items/cov111.json', 'w'))
inf = dict(screen_bins=dict(sorted(info.items())), eligible=len(el), eligible_math=sum(i.startswith('math|') for i in el), eligible_zebra=sum(i.startswith('zebra|') for i in el),
           a0_acc_eligible=dict(math=sum(cov[i]['a0_correct'] for i in el if i.startswith('math|')) / max(1, sum(i.startswith('math|') for i in el)),
                                zebra=sum(cov[i]['a0_correct'] for i in el if i.startswith('zebra|')) / max(1, sum(i.startswith('zebra|') for i in el))),
           cov_items=len(cov))
json.dump(inf, open(f'{X}/items/select111_info.json', 'w'), indent=1); print(json.dumps(inf, indent=1))
