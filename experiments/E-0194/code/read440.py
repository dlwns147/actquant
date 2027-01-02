"""read440.py (host): frozen reading of mk440.py"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');n=100;I=[S.gen(i) for i in range(n)];W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);Y={}
for a in('Og','H','I','N','A'):
    for b in(a,a+'M'):
        o={}
        for l in open(G.D+f'E-0194/b/q179kr1{b}.jsonl'): r=json.loads(l);o[int(r['rid'].split('_')[1])]=r['gen']
        assert sorted(o)==list(range(n)),b;Y[b]=np.stack([G.one(*I[i],T.decode(o[i])) for i in range(n)]);r=Y[b][:,:,4]>0;print(b,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[b][:,:,3]==0).mean()),'tokens',int(np.mean([len(o[i]) for i in o])))
m=lambda a:100*(Y[a][:,:,4]>0).mean(1);q=lambda d,a:np.percentile(W@d/n,(50-a/2,50+a/2));f=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*q(d,95))
def both(a,b): y,z=Y[a],Y[b];k=(y[:,:,3]==0)&(z[:,:,3]==0);return np.array([100*((y[i,k[i],4]>0).mean()-(z[i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
for r in 'HINA':
    L=m('OgM')-m(r+'M');D=m('Og')-m(r)-L;v='STANDS' if L.mean()>=1.9 and q(L,98.75)[0]>0 else 'GONE' if q(L,95)[1]<1.9 else 'OPEN';print('over',r,'lead with one code',f(L),'| both wrote',f(both('OgM',r+'M')),'| loss of lead',f(D),'| code for the rival',f(m(r+'M')-m(r)),'|',v)
print('code for the method',f(m('OgM')-m('Og')))
