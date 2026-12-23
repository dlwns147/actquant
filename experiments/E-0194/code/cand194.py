"""cand194.py: candidate-answer places in exact's free maths texts: end of a paragraph that states an answer. Counts and samples, no arm compared"""
import json,re,numpy as np
from transformers import AutoTokenizer
R='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(R+'models/q35_4b_w4awqclipstd_bf16');G=json.load(open(R+'E-0191/specs/gold_math.json'))
AN=re.compile(r"(\\boxed|\b(final|the|our|correct|so,? the)\s+(answer|result|solution|value|probability|area|sum|number|length|total)\b[^\n]{0,60}?(\bis\b|=|:|\bwould be\b)[^\n]*[\d\\$]|\banswer\s*[:=])",re.I)
def cands(g,n):
    out=[];b=0
    for i in range(n):
        if '\n' in T.decode([g[i]]):
            s=T.decode(g[b:i+1])
            if AN.search(s) and i+1<n: out.append((i+1,s))
            b=i+1
    return out
if __name__=='__main__':
    n=0;C=[];ex=[]
    for l in open(R+'E-0190/out/d/EE_0.jsonl'):
        i=l.index('"st": [');r=json.loads(l[:i]+l[l.rindex('"stopped"'):])
        if r['meta']['item'] not in G: continue
        g=r['gen'];c=g.index(248069) if 248069 in g else len(g);k=cands(g,c);C.append([p for p,_ in k]);n+=1;ex+=[(r['group'],p,s,T.decode(g[p:p+30])) for p,s in k if p>=2048][:1]
    print('texts',n,'places per text, quartiles',np.percentile([len(c) for c in C],[0,25,50,75,100]),'with a place in 1,024-8,192:',sum(any(1024<=p<8192 for p in c) for c in C),'first place, quartiles',np.percentile([c[0] for c in C if c],[25,50,75]))
    for j in range(0,len(ex),14): print(ex[j][0],ex[j][1],repr(ex[j][2][-110:]),'>>',repr(ex[j][3]))
