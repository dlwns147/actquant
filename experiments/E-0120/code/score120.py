"""E-0120: score the 4-arm generations of run120 --gen rows (finalize87.score(row, 16384, tok), hybrid; a capped row = 0), in place -> gen[arm].correct.
Env: E-0098 env.sh, cwd $TF5 (as E-0111 score111b). usage: python score120.py <dev dir>"""
import glob, json, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
sel = {x['key']: x for x in json.load(open(sys.argv[2]))['dev']} if len(sys.argv) > 2 else {}
for fn in sorted(glob.glob(f'{sys.argv[1]}/*.json')):
    r = json.load(open(fn))
    if not r.get('gen'): continue
    gold = sel[r['key']]['gold']
    for nm, g in r['gen'].items():
        sc = F.score(dict(model='hybrid', bench='math', gen_ids=g['gen_ids'], gold=gold), 16384, tok)
        g.update(correct=bool(sc['correct']) and not g['hit_cap'], ftype=sc.get('ftype'), answer=str(sc.get('answer')))
    json.dump(r, open(fn, 'w')); print(r['key'], {k: (v['correct'], v['n_gen'], v['hit_cap']) for k, v in r['gen'].items()})
