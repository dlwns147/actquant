import json
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); G = json.load(open('../E-0191/specs/gold_math.json')); I = {i['id']: i for i in json.load(open('specs/items182a.json'))}; n = 0
for r in map(json.loads, open('../E-0191/out/f/fGH_0.jsonl')):
    q = r['meta']['item']
    if q not in G or not r['stopped']: continue
    t = T.decode(r['gen']); print('##', q, 'GOLD', G[q], '| Q', I[q]['user'][:160].replace('\n', ' '), '| END', repr(t.split('</think>')[-1][-160:])); n += 1
    if n > 9: break
