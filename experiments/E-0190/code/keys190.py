"""keys190.py: required-key retention among FINISHED structured answers (E-0182 parser) and HG7 specs for the 634 items. container, cwd D/E-0190"""
import json
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); I = {i['id']: i for i in json.load(open('specs/items182a.json'))}
def objs(t):
    o = []; d = json.JSONDecoder(); i = 0
    while (j := t.find('{', i)) >= 0:
        try: x, e = d.raw_decode(t[j:]); o += [x] if isinstance(x, dict) else []; i = j + e
        except Exception: i = j + 1
    return o
for a in ('HG7', 'RSR', 'DBR', 'W5S', 'W5E', 'EE'):
    n = ok = 0
    for k in ((0,) if a == 'EE' else (0, 1)):
        for r in map(json.loads, open(f'out/d/{a}_{k}.jsonl')):
            if r['meta']['kind'] != 'struct' or not r['stopped']: continue
            t = T.decode(r['gen'], skip_special_tokens=False); n += 1; q = I[r['meta']['item']]['required_keys']; ok += '</think>' in t and any(all(x in o for x in q) for o in objs(t.rsplit('</think>', 1)[1]))
    print(a, 'finished struct', n, 'all keys', ok)
for c in [f'{i:02d}' for i in range(8)]:
    s = json.load(open(f'specs/s3DBR_{c}.json')); s['plan'] = 'HG7'
    for x in s['rows']: x['rid'] = f"{x['group']}_HG7"; x['meta']['arm'] = 'HG7'; assert x['sched'] == [[1, ['rsr']]]
    json.dump(s, open(f'specs/sHG7_{c}.json', 'w'))
print('specs ok')
