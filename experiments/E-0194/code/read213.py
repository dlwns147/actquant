"""read213.py [test]: step 213. Extra loss a token of an arm = log p(token) under R - under the arm, same given text; windows in new tokens; mean over the text's window, then texts; 95 % intervals by resampling texts (20,000)
PRIMARY, same absolute place: A = [11,392, 13,440). r_W = W1 / W9 there: widths held about 10,200 to 12,300 tokens against 2,000 to 4,100. TIME HELD if lower end > 1.0 and r_W >= 1.25; NOT if upper end < 1.25; else OPEN. r_S the same with queue 0
TOLD beside: each arm by window after its cut (1-2K, 2-4K, 4-6K, 6-8K, 8-10K, 10-12K), K1 by the same windows (KV: flat?), S1 / W1; R's own loss by window (the text's place alone)"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_'
rd=lambda a:{x['rid'].split('_')[0]:x for x in map(json.loads,open(D+a+'.jsonl'))}
def st(x): return np.array(x['st'],float)[:,0]
if sys.argv[1:]==['test']:
    G=[json.loads(l) for l in open(D+'t.jsonl')]
    for g in G: s=np.array(g['st'],float);print(g['rid'],len(g['gen']),s.shape,'mean log p by 512:',[round(float(s[i:i+512,0].mean()),4) for i in range(0,2048,512)])
    sys.exit()
A=('R','W1','W9','S1','S9','K1');X={a:rd(a) for a in A};K=sorted(X['R']);assert len(K)==64 and all(sorted(X[a])==K and all(X[a][k]['gen']==X['R'][k]['gen'] for k in K) for a in A)
L={a:np.stack([st(X['R'][k])-st(X[a][k]) for k in K]) for a in A[1:]};g=np.random.default_rng(0);I=g.integers(0,64,(20000,64))
def m(v): b=v[I].mean(1);return f'{v.mean():.4f} [{np.quantile(b,.025):.4f}, {np.quantile(b,.975):.4f}]'
def ratio(u,v): b=u[I].mean(1)/v[I].mean(1);return u.mean()/v.mean(),np.quantile(b,.025),np.quantile(b,.975)
w=lambda a,i,j:L[a][:,i:j].mean(1);P=(11392,13440)
for a in A[1:]:
    c=9216 if a[1]=='9' else 1024;print(a,'before the cut',m(w(a,0,c)),'| after it:',' '.join(f'{i//1024}-{j//1024}K {m(w(a,c+i,c+j))}' for i,j in((0,256),(256,1024),(1024,2048),(2048,4096),(4096,6144),(6144,8192),(8192,10240),(10240,12288)) if c+j<=13440))
for n,u,v in(('r_W',w('W1',*P),w('W9',*P)),('r_S',w('S1',*P),w('S9',*P)),('S1 / W1 at the end',w('S1',*P),w('W1',*P)),('S1 / W1, 1-2K after',w('S1',2048,3072),w('W1',2048,3072)),('W1 8-10K / 1-2K after its cut',w('W1',9216,11264),w('W1',2048,3072)),('S1 8-10K / 1-2K',w('S1',9216,11264),w('S1',2048,3072)),('K1 8-10K / 1-2K',w('K1',9216,11264),w('K1',2048,3072))):
    r,lo,hi=ratio(u,v);print(f'{n}: {r:.2f} [{lo:.2f}, {hi:.2f}]',('TIME HELD' if lo>1 and r>=1.25 else 'NOT' if hi<1.25 else 'OPEN') if n in('r_W','r_S') else '')
