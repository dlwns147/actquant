"""read344.py (host): step 344, rules frozen in mk344.py; written before output"""
import json,numpy as np,tokenizers,mk305 as S5,mk318c as S8,mk344 as S4,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');rng=np.random.default_rng(0);W=[rng.multinomial(100,[.01]*100,20000)/100 for _ in range(3)]
def load(f,S):
    o={int(r['group'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl')) if int(r['group'].split('_')[1])<900};assert len(o)==100;Y=np.stack([G.one(*S.gen(i),T.decode(o[i]['gen'][:10881])) for i in range(100)]);return Y,np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(100)])
A={}
for s,S,F in(('318',S8,dict(EE='q179kvEF',E8='q179kvE8',Z4='q179kvZF',C8='q179kvC8',C8b='q179ku8G',G='q179kd1G')),('344',S4,dict(EE='q179kyEF',E8='q179kyE8',Z4='q179kyZF',C8='q179kyC8',G='q179ky1G')),('305b',S5,dict(C8b='q179t69ZL',G='q179t69GL'))):
    for a,f in F.items(): A[s,a]=load(f,S);print(s,a,'right of 720 %.1f'%(100*(A[s,a][0][:,:,4]>0).mean()),'last line %d'%A[s,a][1].mean(),'form breaks',B.breaks(f))
def on(s,N):
    e=np.min([A[s,a][1] for a in N],0);return {a:np.array([[100*(A[s,a][0][i,:k,4]>0).mean(),100*(A[s,a][0][i,:k,:4]>0).any(-1).mean()] if k else [0.,0.] for i,k in enumerate(e)]) for a in N}
def st(D,j=0): b=sum(W[k]@d[:,j] for k,d in enumerate(D))/len(D);return np.mean([d[:,j].mean() for d in D]),*np.percentile(b,[2.5,97.5])
sh=lambda t:'%+.2f [%.2f, %.2f]'%t
four=('EE','E8','Z4','C8');R={s:on(s,four) for s in('318','344')};K={}
for n,a,b in(('starting codes EE - C8','EE','C8'),('state alone EE - E8','EE','E8'),('KV alone EE - Z4','EE','Z4'),('repair state Z4 - C8','Z4','C8'),('repair KV E8 - C8','E8','C8')):
    D=[R[s][a]-R[s][b] for s in('318','344')];K[a+b]=st(D);print(n,'| 318',sh(st(D[:1])),'| 344',sh(st(D[1:])),'| pooled',sh(K[a+b]),'| fresh errors',sh(st(D,1)))
D=[R[s]['EE']-R[s]['E8']-R[s]['Z4']+R[s]['C8'] for s in('318','344')];print('interaction pooled',sh(st(D)))
def pr(s,a,b): r=on(s,(a,b));return r[a]-r[b]
C=[pr('305b','C8b','G'),pr('318','C8b','G'),pr('344','C8','G')];print('CUTS C8 - G: 305b',sh(st(C[:1])),'318',sh(st(C[1:2])),'344',sh(st(C[2:])),'pooled 300',sh(st(C)),'fresh errors',sh(st(C,1)))
E=[pr(s,'EE','G') for s in('318','344')];al=[(100*((A[s,'EE'][0][:,:,4]>0).mean(1)-(A[s,'G'][0][:,:,4]>0).mean(1)))[:,None] for s in('318','344')];print('ALL that can be returned EE - G: both wrote',sh(st(E)),'fresh',sh(st(E,1)),'| all 720 lines',sh(st(al)))
d=K['EEC8'];v='LEVER' if d[0]>=1.9 and d[1]>0 else 'NO LEVER' if d[2]<1.9 else 'NOT SETTLED, no further texts';print('FROZEN (1)',v)
if v=='LEVER': w=[n for n,k in(('state','Z4C8'),('KV','E8C8')) if K[k][0]>=d[0]/2 and K[k][1]>0];print('FROZEN (2)',w or 'joint damage')
c=st(C);n=st(C[2:]);print('FROZEN (3) cuts, new set alone:','cost' if n[1]>0 else 'less than M' if n[2]<1.9 else 'open','| pooled:','cost content' if c[1]>0 else 'not shown',', upper end under 1.9' if c[2]<1.9 else ', upper end not under 1.9')
