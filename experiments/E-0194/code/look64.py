import json
from transformers import AutoTokenizer
B='/SSD/actquant_rloop';T=AutoTokenizer.from_pretrained(f'{B}/models/q35_4b_w4awqclipstd_bf16')
r=json.loads(open(f'{B}/E-0191/specs/hy_A2u.json').read())['rows'][3];p=T.decode(r['prompt_ids']);print(p[-1700:]);print(r['meta']['gold'])
W=[json.loads(l) for l in open(f'{B}/E-0194/b/results/rows_SW_zebra.jsonl')][:400:80]
for w in W[:3]:
    t=w['text'].split('</think>')[-1];print('=====',repr(t[:300]),'.....',repr(t[-700:]))
r=json.loads(open(f'{B}/E-0191/specs/hy_A2u.json').read())['rows'];print(max(len(x['meta']['gold']['rows'])*len(x['meta']['gold']['header']) for x in r))
