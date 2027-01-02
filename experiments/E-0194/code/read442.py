"""read442.py (host): frozen reading of mk442.py"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');n=100;I=[S.gen(i) for i in range(n)];W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);K={};Y={}
A=('OgM','OaM','OnM','OdM','HM')
for a in A:
    for b in(a,a+'B'):
        o={}
        for l in open(G.D+f'E-0194/b/q179kr1{b}.jsonl'): r=json.loads(l);o[int(r['rid'].split('_')[1])]=r['gen']
        assert sorted(o)==list(range(n)),b;K[b]=o
h=max(len(g) for b in('HM','HMB') for g in K[b].values());print('limit: longest text of HM, HMB',h)
for b,o in K.items():
    Y[b]=np.stack([G.one(*I[i],T.decode(o[i][:h])) for i in range(n)]);r=Y[b][:,:,4]>0;print(b,'right %.1f inside the limit'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'tokens, whole',int(np.mean([len(o[i]) for i in o])))
for s in('','B'): print('draw',s or 'A','OdM and HM the same up to token 2,000:',sum(K['OdM'+s][i][:2000]==K['HM'+s][i][:2000] for i in range(n)),'of 100; OdM and OnM:',sum(K['OdM'+s][i][:2000]==K['OnM'+s][i][:2000] for i in range(n)))
m=lambda a:50*((Y[a][:,:,4]>0).mean(1)+(Y[a+'B'][:,:,4]>0).mean(1));ci=lambda d:(d.mean(),*np.percentile(W@d/n,(2.5,97.5)));f=lambda d:'%+.2f [%.2f, %.2f]'%ci(d)
def both(a,b): return np.mean([[100*((y[i,k,4]>0).mean()-(z[i,k,4]>0).mean()) if (k:=(y[i,:,3]==0)&(z[i,:,3]==0)).any() else 0. for i in range(n)] for y,z in((Y[a+s],Y[b+s]) for s in('','B'))],0)
for a,b,t in(('OgM','HM','LEAD'),('OgM','OaM','state falls'),('OaM','OnM','waiting'),('OnM','OdM','UNITS'),('OdM','HM','START')):
    d=m(a)-m(b);c=ci(d);print(t,a,'-',b,f(d),'| both wrote',f(both(a,b)),'| draws',*('%+.2f'%(100*((Y[a+s][:,:,4]>0).mean()-(Y[b+s][:,:,4]>0).mean())) for s in('','B')),'|','>= 1.9 SHOWN' if c[0]>=1.9 and c[1]>0 else 'above 0' if c[1]>0 else 'upper end < 1.9' if c[2]<1.9 else 'OPEN')
