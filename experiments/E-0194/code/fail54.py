"""fail54.py ARM...: where the JSON of a finished-wrong puzzle answer breaks: char before / at the parser's error, and whether one repair (comma after the explanation) makes it parse"""
import json,re,sys,collections
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
for a in sys.argv[1:]:
    d=B if a!='RSR' else '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0190/results/s2/'
    W={w['id']:w for w in map(json.loads,open(d+f'rows_{a}_zebra.jsonl'))};C=collections.Counter();ex=collections.defaultdict(list)
    for u in map(json.loads,open(d+f'pu_{a}_zebra.jsonl')):
        if u['value']>0 or u['hit_cap']: continue
        t=W[u['id']]['text']
        if '</think>' not in t: C['no </think>']+=1;continue
        s=t.split('</think>')[-1].replace('<|im_end|>','').strip();i=s.find('{');k=s.rfind('}');x=s[i:k+1]
        try: o=json.loads(x);e='parses, '+('no solution key' if 'solution' not in o else 'cells wrong');p=0
        except json.JSONDecodeError as z:
            p=z.pos;y=re.sub(r'"(\s*\n\s*"solution")',r'",\1',x,1)
            try: json.loads(y);e='only the comma before solution missing'
            except json.JSONDecodeError: q=x.find('"solution"');e=z.msg+(' inside explanation' if q<0 or p<q-3 else ' in the grid')+('' if q>=0 else ', no solution')
        C[e]+=1;ex[e].append((u['id'],x[max(0,p-60):p+40]))
    print('##',a,sum(C.values()),dict(C.most_common()));[print('   ',e,repr(z)[:170]) for e,v in ex.items() for z in v[:2]] if a=='F3' else 0
