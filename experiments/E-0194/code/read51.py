"""read51.py: step 51, A1: what is wrong in the wrong cells, and which plan carries how much weak write"""
import json,sys,numpy as np,torch,collections
R='/SSD/actquant_rloop/';sys.argv=['x'];C=R+'E-0191/out/coef/';W={w:np.load(C+f'U{w}_lin.npz') for w in(2,3,4,6,8)};mem=np.load(C+'RES16.npz')['mem'].ravel();lay=np.arange(768)//32
def wd(f): p=torch.load(R+f,weights_only=False,map_location='cpu')['plan'];return np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
for n,f in dict(A1='E-0194/A1.pt',F1='E-0194/F1.pt',HX1017='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',D9='E-0194/D9.pt').items():
    w=wd(f);g={x:np.array([W[q][x].ravel()[i] for i,q in enumerate(w)]) for x in 'abc'};l=np.exp(np.maximum(g['a'],0)*np.minimum(mem,16384))-1
    print(n,'sum b %.1f c %.1f'%(g['b'].sum(),g['c'].sum()),'by depth b',[round(float(g['b'][(lay>=x)&(lay<y)].sum()),1) for x,y in((0,10),(10,18),(18,24))],'heads that keep too much',int((l>.05).sum()),'2/3-bit heads per depth',[(int(((w==2)&(lay>=x)&(lay<y)).sum()),int(((w==3)&(lay>=x)&(lay<y)).sum())) for x,y in((0,10),(10,18),(18,24))])
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');n=0
for r in map(json.loads,open(R+'E-0194/b/ansK_A1.jsonl')):
    a=T.decode(r['gen'],skip_special_tokens=False).split('</think>')[-1];g=r['meta']['gold'];i=a.rfind('"solution"')
    try: s,_=json.JSONDecoder().raw_decode(a[a.index('{',i):])
    except Exception: continue
    d=[(f'H{x[0]} {c}',str(s.get(f'House {x[0]}',{}).get(c)) if isinstance(s.get(f'House {x[0]}'),dict) else None,v) for x in g['rows'] for c,v in zip(g['header'][1:],x[1:])];b=[z for z in d if str(z[1]).lower().strip()!=str(z[2]).lower().strip()]
    if b: n+=1;print(r['rid'],len(b),'of',len(d),b[:4]) if n<=9 else None
print('answers with a wrong cell',n)
