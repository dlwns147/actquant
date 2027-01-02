"""read435.py (host): frozen reading of mk435.py; written before output"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');Q=json.load(open(R.D+'E-0191/specs/an435_Gs1.json'))['rows'];ids=[x['id'] for x in Q];end={x['plan']['reach'] for x in Q};assert end=={13644}
I=[S.gen(int(i.split('|')[1])) for i in ids];n=len(ids);W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);Y={}
for a,f in(('Gs1','an435_Gs1'),('Gs2','an435_Gs2'),('Gx1','an435_Gx1'),('Gx2','an435_Gx2'),('old80','an403_G2s')):
    X={r['id']:r for r in map(json.loads,open(R.D+f'E-0194/b/{f}.jsonl'))};assert set(ids)<=set(X) and all(len(X[i]['tokens'])<=13644 for i in ids),a
    Y[a]=np.stack([G.one(*g,R.form(T.decode(X[i]['tokens']))) for g,i in zip(I,ids)]);r=Y[a][:,:,4]>0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'tokens',int(np.mean([X[i]['n'] for i in ids])),'memory full',sum(X[i]['reason']=='full' for i in ids))
m=lambda a:100*(Y[a][:,:,4]>0).mean(1);ci=lambda d:(d.mean(),*np.percentile(W@d/n,(2.5,97.5)));f=lambda d:'%+.2f [%.2f, %.2f]'%ci(d)
def both(a,b): y,z=Y[a],Y[b];k=(y[:,:,3]==0)&(z[:,:,3]==0);return np.array([100*((y[i,k[i],4]>0).mean()-(z[i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
d=(m('Gx1')+m('Gx2')-m('Gs1')-m('Gs2'))/2;p,l,h=ci(d);print('EXACT STATE - STOCHASTIC, inside the method',f(d),'| both wrote',f((both('Gx1','Gs1')+both('Gx2','Gs2'))/2),'| VERDICT','RETIRE' if h<1.9 else 'ROOM' if p>=1.9 and l>0 else 'OPEN')
for k in '12': print('draw',k,f(m('Gx'+k)-m('Gs'+k)))
print('beside: 60 against 80 slots',f(m('Gs1')-m('old80')))
