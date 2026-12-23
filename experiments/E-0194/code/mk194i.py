"""mk194i.py: step 6. L22 constants = LHa's a in the HX-only heads (mk194e.py), 0 elsewhere; free specs fL22_{k}{a,b} (halves of fLUa_k); replay specs p_{long,short}.json of exact's seed-0 maths texts: long = to the close or to 8,192 cached tokens, short = those still thinking at 2,048 and 4,096; then </think>, opened box, gold answer, all forced"""
import numpy as np,json
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';D=B+'E-0191/';C=D+'out/coef/';d,h=(dict(np.load(C+f'{n}_lin.npz')) for n in('LDa','LHa'));s=(h['a']<-.01)&~(d['a']<-.01);assert s.sum()==22
z=dict(h);z['a']=np.where(s,h['a'],0);assert not z['b'].any() and not z['c'].any();np.savez(C+'L22_lin.npz',**z);print('sum a',z['a'].sum(),'heads',(z['a']!=0).sum())
for k in(0,1):
    J=json.load(open(D+f'specs/fLUa_{k}.json'));R=J['rows']
    for n,q in(('a',R[:100]),('b',R[100:])): json.dump(dict(J,rows=q),open(D+f'specs/fL22_{k}{n}.json','w'))
T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');G=json.load(open(D+'specs/gold_math.json'));X=json.load(open(B+'E-0193/specs/b_F3.json'))['rows'][0]['hist'];X=X[len(X)-X[::-1].index(248069)-1:]
S={x['group']:x for x in json.load(open(D+'specs/fLUa_0.json'))['rows']};L,H=[],[];n0=0
for l in open(B+'E-0190/out/d/EE_0.jsonl'):
    r=json.loads(l);i=r['meta']['item']
    if i not in G: continue
    n0+=1;g=r['gen'];c=g.index(248069) if 248069 in g else None;x=S[r['group']]
    for t,W in((2048,H),(4096,H),(8192,L)):
        n=t-len(r['prompt_ids'])-2;done=(c is not None and c<n) or len(g)<=n
        if done and t<8192: continue
        gold=T.encode(str(G[i])+'}',add_special_tokens=False);hist=g[:c+1] if done and c is not None else g[:n]+X+gold;W.append(dict(x,rid=f"{r['rid']}@{t}",hist=hist,t_b=len(hist),n_end=len(hist)+1,actions=[],sched=[[1,x['actions']]],meta=dict(x['meta'],arm='p',T=t,think=(c if done else n),ngold=0 if done else len(gold),closed=bool(done))))
J=json.load(open(D+'specs/fLUa_0.json'))
for n,W in(('long',L),('short',H)):
    W.sort(key=lambda x:len(x['hist']));json.dump(dict(J,rows=W),open(D+f'specs/p_{n}.json','w'));print(n,len(W),'tokens',max(len(x['hist']) for x in W),'closed by itself',sum(x['meta']['closed'] for x in W))
print('maths texts',n0,'gold sample',T.decode(L[-1]['hist'][-L[-1]['meta']['ngold']-14:]))
