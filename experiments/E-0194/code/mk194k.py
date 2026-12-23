"""mk194k.py: step 6d specs. 32 texts of step 6c x 8 sources of the old content that the 22 heads lose: none, full, prompt, doubt sentences, conclusion sentences, ordinary sentences matched to the doubt ones (tokens, place), first 1,024 thinking tokens, everything but prompt and doubt. s_0, s_1.json. Prints label shares and samples"""
import json,re,numpy as np
from transformers import AutoTokenizer
D='/SSD/actquant_rloop/E-0191/';T=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16');W=None;X=[]
for c in range(4):
    for x in json.load(open(D+f'specs/q_{c}.json'))['rows']:
        if x['meta']['set']=='all': X.append(x);W=x['meta']['heads']
DB=re.compile(r"\b(wait|hmm|let me (re-?|double[- ]?)?(check|verify|re-?read|re-?examine|re-?calculate|reconsider|think)|double[- ]?check|re-?check|alternatively|maybe|perhaps|not sure|is (it|there|this|that)|what if|could (it|the|this)|did i|am i|mistake|typo|unless|actually)\b|\?\s*$",re.I)
CN=re.compile(r"\b(answer|therefore|thus|hence|final(ly)?|so,? (the|it|we|this|that)|conclusion|confirms?|matches|consistent|correct|this works|holds)\b",re.I)
def sents(g,n):
    out=[];b=0;s=''
    for i in range(n):
        p=T.decode([g[i]]);s+=p
        if '\n' in p or re.search(r'[.?!]\s*$',s) and i+1<n and T.decode([g[i+1]])[:1] in(' ','\n'): out.append((b,i+1,s));b=i+1;s=''
    if b<n: out.append((b,n,s))
    return out
RW=[];sh=[];smp={'doubt':[],'concl':[],'ord':[]}
for x in X:
    n=x['meta']['think'];S=[(i,j,'doubt' if DB.search(s) else 'concl' if CN.search(s) else 'ord',s) for i,j,s in sents(x['hist'],n)];iv=lambda k:[[i,j] for i,j,l,_ in S if l==k];d=iv('doubt');o=iv('ord');used=set();m=[]
    for i,j in d:
        need=j-i
        for q in sorted((q for q in range(len(o)) if q not in used),key=lambda q:abs(o[q][0]-i)):
            if need<=0: break
            e=min(o[q][1],o[q][0]+need);m.append([o[q][0],e]);used.add(q);need-=e-o[q][0]
    N=len(x['hist']);cnt=lambda v:sum(j-i for i,j in v);sh.append([cnt(d)/n,cnt(iv('concl'))/n,cnt(o)/n,cnt(m)/n]);[smp[l].append(s.strip()) for *_,l,s in S if len(s)>15]
    inv=[];b=0
    for i,j in d+[[N,N]]:
        if i>b: inv.append([b,i])
        b=j
    for k,p,v in(('none',0,[]),('full',1,[[0,N]]),('prompt',1,[]),('doubt',0,d),('concl',0,iv('concl')),('match',0,m),('early',0,[[0,min(1024,n)]]),('rest',0,inv)): RW.append(dict(x,rid=f"{x['meta']['src']}#{k}",meta=dict(x['meta'],heads=W,set=k,textid=x['meta']['src'],prompt=p,src=v,ntok=cnt(v))))
print('texts',len(X),'share of thinking tokens: doubt, conclusion, ordinary, matched',np.mean(sh,0).round(3).tolist());rng=np.random.default_rng(1)
for k,v in smp.items(): print('##',k,len(v),[v[i][:90] for i in rng.choice(len(v),7,replace=False)])
J=json.load(open(D+'specs/q_0.json'))
for c in(0,1): R=RW[c*128:(c+1)*128];json.dump(dict(J,rows=R),open(D+f'specs/s_{c}.json','w'));print(c,len(R))
