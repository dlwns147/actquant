"""read398d.py (host): reading of mk398c.py (SP, L5), lines as read398c.py"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');X=json.load(open(R.D+'E-0191/specs/an398_P5.json'))['rows'];ids=[x['id'] for x in X];I=[S.gen(int(i.split('|')[1])) for i in ids];n=len(ids);RE={a:json.load(open(R.D+f'E-0191/specs/an398_{a}.json'))['rows'][0]['plan']['reach'] for a in('P4','P5','P6','P8')};W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);Y={}
for a in ['U','P4','G2','SP','F5','L5','P5']:
    o={};
    for l in open(R.D+('E-0194/b/gate322_h1r7.jsonl' if a[0]=='U' else f'E-0194/b/an398_{a}.jsonl')): r=json.loads(l);r['gen']=r['gen'] if 'gen' in r else r['tokens'];o[r.get('rid') or r.get('id')]=r
    Y[a]=np.stack([G.one(*g,R.form(T.decode(o[i]['gen'][:14336 if a=='U' else RE['P'+a[1]] if a[0]=='U' else 14336]))) for g,i in zip(I,ids)]);r=Y[a][:,:,4]>0
    print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'recall slips a 100 written %.2f'%(100*((Y[a][:,:,0]>0)&(Y[a][:,:,3]==0)).sum()/(Y[a][:,:,3]==0).sum()),'tokens',int(np.mean([len(o[i]['gen']) for i in ids])))
m=lambda a:100*(Y[a][:,:,4]>0).mean(1);f=lambda d,q=2.5:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/n,(q,100-q)))
def both(a,b): k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);return np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
for t,a,b in(('HEAD SCORE','SP','G2'),('KV PRICE','F5','L5'),('one at a time in plain order','L5','P5'),('lead','SP','P4'),('left','U','SP')): print(t,a,'-',b,f(m(a)-m(b)),'| both wrote',f(both(a,b)))
