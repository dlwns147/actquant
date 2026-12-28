"""early228.py (container, CPU): N8 .50, before memory is full. Until total token 5,120 X and XW differ ONLY by the 162 heads at 2 bit from the first token (no cut of X, no later cut of XW yet; p111). Reads right answers closed and ended by then, over all 200 items x 2 seeds (no selection), and what X made of the same texts in the end. XW's final right rate is NOT printed (frozen reading of step 224)"""
import json,collections,numpy as np
import read179a as A
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(A.A+'models/q35_4b_w4awqclipstd_bf16');TE=248069;L=5120
V=A.both('50','b','XW');X=A.both('50','b','X');SX=json.load(open(A.RES+'side_q179b50X.json'))['rows'];O={}
def early(V,nm):
    W=collections.defaultdict(list);o={}
    for g,(x,q,_) in V.items():
        m=x['meta'];i=x['group']+'#'+g[-1];e=q['stopped'] and TE in q['gen'] and len(q['gen'])+len(x['prompt_ids'])<=L;o[i]=dict(task=m['task'],e=bool(e),right=0.,ins=bool(q['stopped'] and TE not in q['gen']))
        if e: W[m['task']].append(dict(model='hybrid',bench=m['task'],task=m['task'],arm=nm,seed=q['seed'],id=i,idx=m['idx'],gold=m['gold'],gen_ids=q['gen'],hit_cap=False,prompt_len=0,n_tokens=len(q['gen']),n_gen=len(q['gen']),text=T.decode(q['gen'],skip_special_tokens=False)))
    for t,w in W.items():
        for i,y in A.score(w,nm,t,24576).items(): o[i]['right']=float(y['value']>0)
    return o
a,b=early(V,'early228XW'),early(X,'early228X');assert set(a)==set(b)==set(SX);rg=np.random.default_rng(228)
for t in('math','zebra',''):
    I=[i for i in a if t in('',a[i]['task'])];J=sorted({i[:-2] for i in I});d=np.array([50*sum(a[j+s]['right']-b[j+s]['right'] for s in('#1','#2')) for j in J]);q=d[rg.integers(0,len(d),(10000,len(d)))].mean(1)
    print(t or 'all',len(I),'ended closed by 5,120: XW',sum(a[i]['e'] for i in I),'X',sum(b[i]['e'] for i in I),'| right by then XW %.1f X %.1f, diff %+.1f [%.1f, %.1f]'%(100*np.mean([a[i]['right'] for i in I]),100*np.mean([b[i]['right'] for i in I]),d.mean(),*np.percentile(q,[2.5,97.5])))
    E=[i for i in I if a[i]['e']];print('   XW early texts: right now / X right in the end:',collections.Counter((int(a[i]['right']),int(SX[i]['right'])) for i in E))
