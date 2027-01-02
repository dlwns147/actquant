"""read439.py (host): frozen reading of mk439.py"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');n=100;I=[S.gen(i) for i in range(n)];W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);Y={};K={}
for a in('Oa','On','OaB','OnB','OaN','OnN','OaNB','OnNB'):
    o={}
    for l in open(G.D+f'E-0194/b/q179kr1{a}.jsonl'): r=json.loads(l);o[int(r['rid'].split('_')[1])]=r['gen']
    assert sorted(o)==list(range(n)),a;K[a]=o;Y[a]=np.stack([G.one(*I[i],T.decode(o[i])) for i in range(n)]);r=Y[a][:,:,4]>0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'tokens',int(np.mean([len(o[i]) for i in o])))
tab=json.load(open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179kr1On.json'))['rows'];c=[min(t for t,e in y['meta']['tab'] if 'l' in e)-len(y['prompt_ids']) for y in tab]
for a,b in(('On','OnN'),('OnB','OnNB'),('Oa','OaN'),('OaB','OaNB')): print('equal up to the first KV cut of On',a,b,sum(K[a][i][:c[i]]==K[b][i][:c[i]] for i in range(n)),'of 100')
m=lambda a:50*((Y[a][:,:,4]>0).mean(1)+(Y[a[:2]+('N' if 'N' in a[2:] else '')+'B'][:,:,4]>0).mean(1));ci=lambda d:(d.mean(),*np.percentile(W@d/n,(2.5,97.5)));f=lambda d:'%+.2f [%.2f, %.2f]'%ci(d)
def both(a,b):
    o=[]
    for x,y in((a,b),(a+'B',b+'B')):
        y,z=Y[x],Y[y];k=(y[:,:,3]==0)&(z[:,:,3]==0);o.append([100*((y[i,k[i],4]>0).mean()-(z[i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
    return np.mean(o,0)
g,gn=m('Oa')-m('On'),m('OaN')-m('OnN');A,B,C=ci(g),ci(gn),ci(g-gn)
print('G  waiting, code as it is',f(g),'| both wrote',f(both('Oa','On')));print('GN waiting, one code a width',f(gn),'| both wrote',f(both('OaN','OnN')));print('D = G - GN',f(g-gn),'| VERDICT','PATH' if C[1]>0 else 'EXPOSURE' if C[1]<=0<=C[2] and B[1]>0 else 'OPEN')
for a,b in(('OnN','On'),('OaN','Oa')): print('beside: nested fresh code',a,'-',b,f(m(a)-m(b)),'| both wrote',f(both(a,b)))
