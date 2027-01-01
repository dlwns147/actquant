"""read400.py (host): frozen reading of mk400.py, lines as read398c.py / read398d.py; written before output"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');sp=lambda a:json.load(open(R.D+f"E-0191/specs/an{400 if a in('Z0','F4','F6','F8') else 398}_{a}.json"))['rows'];ids=[x['id'] for x in sp('G2')];I=[S.gen(int(i.split('|')[1])) for i in ids];n=len(ids);W=np.random.default_rng(0).multinomial(n,[1/n]*n,20000);X,Y={},{}
A=['U','Z0','G2','F4','F5','F6','F8','P4'];re={a:sp(a)[0]['plan']['reach'] for a in A[1:]};gr=lambda a,N:np.stack([G.one(*g,R.form(T.decode(X[a][i][:N]))) for g,i in zip(I,ids)])
for a in A:
    f='gate322_h1r7' if a=='U' else f"an{400 if a in('Z0','F4','F6','F8') else 398}_{a}";X[a]={(r.get('rid') or r.get('id')):(r['gen'] if 'gen' in r else r['tokens']) for r in map(json.loads,open(R.D+f'E-0194/b/{f}.jsonl'))};assert set(ids)<=set(X[a]),a
    Y[a]=gr(a,14336);r=Y[a][:,:,4]>0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(n,4,-1).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'tokens',int(np.mean([len(X[a][i]) for i in ids])),'reach',re.get(a))
m=lambda y:100*(y[:,:,4]>0).mean(1);f=lambda d,q=2.5:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/n,(q,100-q)))
def both(y,z): k=(y[:,:,3]==0)&(z[:,:,3]==0);return np.array([100*((y[i,k[i],4]>0).mean()-(z[i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(n)])
for t,a,b in(('ROOM','Z0','G2'),('start codes','U','Z0')): print(t,a,'-',b,f(m(Y[a])-m(Y[b])),'| both wrote',f(both(Y[a],Y[b])))
for b in('F4','F5','F6','F8'): N=re[b];y,z=gr('G2',N),gr(b,N);print('JOINT G2 -',b,f(m(Y['G2'])-m(Y[b]),.625),'| both wrote',f(both(Y['G2'],Y[b]),.625),'| both cut at its reach',N,f(m(y)-m(z),.625))
print('F4 - P4 (on demand against two lots, same state)',f(m(Y['F4'])-m(Y['P4'])),'| both wrote',f(both(Y['F4'],Y['P4'])))
d=[sum(a!=b for a,b in zip(X['Z0'][i][:1990],X['G2'][i][:1990]))>0 for i in ids];print('texts of Z0 and G2 apart before the first cut',sum(d),'of',n)
