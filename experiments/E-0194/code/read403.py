"""read403.py (host): frozen reading of mk403.py; written before output"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');F=dict(U='gate322_h1r7',Z0='an400_Z0',G2='an398_G2',F4='an400_F4',P4='an398_P4',XC='an402_XC',**{a:'an403_'+a for a in('Z0s','G2s','F4s','P4s')})
ids=[x['id'] for x in json.load(open(R.D+'E-0191/specs/an403_Z0s.json'))['rows']];I=[S.gen(int(i.split('|')[1])) for i in ids];n=len(ids);W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);X,Y={},{}
for a,f in F.items():
    X[a]={(r.get('rid') or r.get('id')):(r['gen'] if 'gen' in r else r['tokens']) for r in map(json.loads,open(R.D+f'E-0194/b/{f}.jsonl'))};assert set(ids)<=set(X[a]),a
    Y[a]=np.stack([G.one(*g,R.form(T.decode(X[a][i][:14336]))) for g,i in zip(I,ids)]);r=Y[a][:,:,4]>0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'tokens',int(np.mean([len(X[a][i]) for i in ids])))
m=lambda y:100*(y[:,:,4]>0).mean(1);f=lambda d,q=2.5:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/n,(q,100-q)))
def both(y,z): k=(y[:,:,3]==0)&(z[:,:,3]==0);return np.array([100*((y[i,k[i],4]>0).mean()-(z[i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
def say(t,a,b,q=2.5):
    d=m(Y[a])-m(Y[b]);l,h=np.percentile(W@d/n,(q,100-q));print(t,a,'-',b,f(d,q),'| both wrote',f(both(Y[a],Y[b]),q),'|','YES' if d.mean()>=1.9 and l>0 else 'NO (under 1.9)' if h<1.9 else 'open')
say('CAUSE','Z0s','Z0')
for a in('G2','F4','P4'): say('METHOD',a+'s',a,2.5/3)
for b in('P4s','F4s'): say('ALLOCATION','G2s',b,1.25)
say('on demand','F4s','P4s');say('left to uncompressed','U','Z0s');say('beside, exact state','XC','Z0s')
