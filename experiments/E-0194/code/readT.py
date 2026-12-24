"""readT.py: where the JSON of F1's answers breaks (steps 43, 47): brace balance and the last tokens, by arm"""
import json,collections
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');C=collections.defaultdict(collections.Counter);S=collections.defaultdict(list)
def bal(m):
    """depth of braces outside strings at the end, None if a string stays open"""
    d=0;q=False;e=False
    for c in m:
        if e: e=False;continue
        if c=='\\' and q: e=True;continue
        if c=='"': q=not q
        elif not q: d+=(c=='{')-(c=='}')
    return 'string open' if q else f'braces {d:+d}'
for f in('ansF1_0','ansF1_1','ansF1_T'):
    for r in map(json.loads,open(R+f'E-0194/b/{f}.jsonl')):
        a=T.decode(r['gen'],skip_special_tokens=False).split('</think>')[-1].replace('<|im_end|>','').replace('```json','').replace('```','').replace('<|endoftext|>','').strip();m=r['meta']['arm']
        try: json.loads(a[a.find('{'):a.rfind('}')+1]);C[m]['ok']+=1;continue
        except Exception: pass
        b=bal(a[a.find('{'):]) if r['stopped'] else 'cut';C[m][b]+=1;S[m,b].append((r['rid'],a[-90:]))
for m in C: print(m,dict(C[m]))
for k in S:
    if k[0] in('T','R0','L10_17'): print(k,len(S[k]));[print('    ',r,repr(x)) for r,x in S[k][:2]]
