"""read443.py (host): frozen reading of mk443.py; written 2027-01-02 18:3x before any output of the four arms"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');n=100;I=[S.gen(i) for i in range(n)];W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);K={};Y={}
for a in('Og','Of','Gs','Gr','Ch','Cc'):
    o={}
    for l in open(G.D+f'E-0194/b/q179kr6{a}.jsonl'): r=json.loads(l);o[int(r['rid'].split('_')[1])]=r['gen']
    assert sorted(o)==list(range(n)),a;K[a]=o;Y[a]=np.stack([G.one(*I[i],T.decode(o[i])) for i in range(n)]);r=Y[a][:,:,4]>0
    w=Y[a][:,:,3]==0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*w.mean()),'right of the written %.1f'%(100*r[w].mean()),'tokens',int(np.mean([len(o[i]) for i in o])))
m=lambda a:100*(Y[a][:,:,4]>0).mean(1);ci=lambda d:(d.mean(),*np.percentile(W@d/n,(2.5,97.5)));f=lambda d:'%+.2f [%.2f, %.2f]'%ci(d)
def both(a,b): y,z=Y[a],Y[b];return np.array([100*((y[i,k,4]>0).mean()-(z[i,k,4]>0).mean()) if (k:=(y[i,:,3]==0)&(z[i,:,3]==0)).any() else 0. for i in range(n)])
print('uniform: Of - Og',f(m('Of')-m('Og')),'| both wrote',f(both('Of','Og')))
for a,b in(('Gs','Gr'),('Gr','Gs'),('Ch','Cc')):
    x,y=m(a)-m('Og'),m(a)-m(b);c,d=ci(x),ci(y);print(a,'- Og',f(x),'| both wrote',f(both(a,'Og')),'|',a,'-',b,f(y),'|',a,'- Of',f(m(a)-m('Of')),'| VERDICT','PASSES' if c[0]>=1.9 and c[1]>0 and d[1]>0 else 'DEAD' if c[2]<1.9 or d[2]<=0 else 'OPEN')
print('beside: Cc - Og',f(m('Cc')-m('Og')))
