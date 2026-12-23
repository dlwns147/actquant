"""keys191.py: guard of E-0191 step 1: required-key retention among CLOSED structured answers (the guard), stopped-only beside it, swap cells and pure arms (parser of E-0190 keys190.py). container, cwd D/E-0190; -> ../E-0191/results/keys191.json"""
import json, os
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); I = {i['id']: i for i in json.load(open('specs/items182a.json'))}; N = {}
src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0190/code/keys190.py').read(); exec(src[src.index('def objs'):src.index("for a in ('HG7'")])
F = [f'out/d/{a}_{k}.jsonl' for a in ('RSR', 'DBR') for k in (0, 1)] + [f'../E-0191/out/mix/m{k}_{g}.jsonl' for k in (0, 1) for g in range(4)]
for f in F:
    for r in map(json.loads, open(f)):
        if r['meta']['kind'] != 'struct' or 248069 not in r['gen']: continue
        t = T.decode(r['gen'], skip_special_tokens=False); q = I[r['meta']['item']]['required_keys']; n = N.setdefault(r['meta']['arm'], [0, 0, 0, 0]); k = any(all(x in o for x in q) for o in objs(t.rsplit('</think>', 1)[1])); n[0] += 1; n[1] += k; n[2] += r['stopped']; n[3] += k and r['stopped']
o = {a: dict(closed=n[0], all_keys=n[1], missing_pct=round(100 * (1 - n[1] / n[0]), 1), stopped=n[2], stopped_all_keys=n[3]) for a, n in N.items()}; print(o); os.makedirs('../E-0191/results', exist_ok=True); json.dump(o, open('../E-0191/results/keys191.json', 'w'), indent=1)
