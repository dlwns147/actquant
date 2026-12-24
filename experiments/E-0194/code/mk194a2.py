"""mk194a2.py [KEEP]: step 44. E-0191/out/f/a44.jsonl -> specs/s44.json: texts of the exact model that closed, ended by themselves and hold every required part; meta.mask = positions (in hist) of the structural tokens of the answer: JSON punctuation outside strings, quotes that open / close a string, field names; heading lines in prose. KEEP = longest prompt + text kept (8,192)"""
import json,sys,collections,numpy as np
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');MX=int(sys.argv[1]) if len(sys.argv)>1 else 8192;C=collections.Counter();O=[];S={r['rid']:r for r in json.load(open(R+'E-0191/specs/a44.json'))['rows']}
def spans(g):
    """character span of every token (a character split over tokens belongs to the last of them)"""
    s=[];p=0;buf=[]
    for i in range(len(g)):
        t=T.decode(g[max(0,i-4):i+1],skip_special_tokens=False);u=T.decode(g[max(0,i-4):i],skip_special_tokens=False);s.append(t[len(u):] if t.startswith(u) else '')
    return s
def struct_json(a):
    i=a.find('{');m=[False]*len(a);ins=False;esc=False;st=0;last=None
    for j in range(i,len(a)):
        c=a[j]
        if ins:
            if esc: esc=False
            elif c=='\\': esc=True
            elif c=='"':
                ins=False;m[j]=True;r=a[j+1:].lstrip()
                if r[:1]==':': m[st:j+1]=[True]*(j+1-st)
        elif c=='"': ins=True;st=j;m[j]=True
        elif c in '{}[],:': m[j]=True
    return m
for l in open(R+'E-0191/out/f/a44.jsonl'):
    r=json.loads(l);g=r['gen'];me=r['meta'];C['all '+me['kind']]+=1
    if not r['stopped'] or 248069 not in g: C['not closed or not ended']+=1;continue
    c=g.index(248069)+1;e=len(g)-1 if g[-1] in(248046,248044) else len(g);s=spans(g[c:e]);a=''.join(s)
    if me['kind']=='json':
        try: J=json.loads(a[a.find('{'):a.rfind('}')+1]);ok=all(k in J for k in me['need'])
        except Exception: ok=False
        m=struct_json(a) if ok else None
    else:
        ln=a.split('\n');hd=[x.strip() for x in ln if x.startswith('## ')];ok=hd==['## '+h for h in me['need']];m=[]
        for x in ln: m+=[x.startswith('## ')]*len(x)+[False]
        m=m[:len(a)]
    if not ok: C['a part missing '+me['kind']]+=1;continue
    if len(r['prompt_ids'])+len(g)>MX: C['too long']+=1;continue
    k=[];p=0
    for i,x in enumerate(s):
        if any(m[p:p+len(x)]): k.append(c+i)
        p+=len(x)
    C['kept '+me['kind']]+=1;O.append(dict(rid=r['rid'],prompt_ids=r['prompt_ids'],hist=g[:e],meta=dict(kind=me['kind'],think=None,mask=k,cut=c)))
    if C['kept '+me['kind']]<=1: print(me['kind'],'structural tokens:',[T.decode([g[q]]) for q in k][:60],'\nof answer',a[:500])
print(dict(C));q=lambda v:np.percentile(v,(5,50,95)).tolist();print('tokens',q([len(o['prompt_ids'])+len(o['hist']) for o in O]),'thinking',q([o['meta']['cut'] for o in O]),'structural',q([len(o['meta']['mask']) for o in O]));json.dump(dict(plan='EX',rows=O),open(R+'E-0191/specs/s44.json','w'))
