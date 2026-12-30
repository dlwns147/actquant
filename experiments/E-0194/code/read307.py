"""read307.py NAME (host): LongGenBench numbers of judge307_NAME.json: ends, completion (CR), STIC-1 (yes / checks whose block is there), STIC-2 (yes / all checks), by scenario; the gate of ref307.py for arm U; every other arm against U and X, paired by item, bootstrap 95 %"""
import json,sys,numpy as np,collections
R=json.load(open(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/judge307_{sys.argv[1]}.json'));A=collections.defaultdict(dict)
for q in R: A[q['arm']][q['id']]=q
rng=np.random.default_rng(307)
def m(L): c=[k for q in L for k in q['checks']];return dict(n=len(L),ends=100*np.mean([q['stopped'] for q in L]),CR=100*np.mean([q['done']/q['number'] for q in L]),STIC1=100*sum(k[3] for k in c)/max(1,sum(k[2] for k in c)),STIC2=100*sum(k[3] for k in c)/len(c),**{k0:100*np.mean([k[3] for k in c if k[0]==k0]) for k0 in('once','range','periodic')},tok=np.median([q['n'] for q in L]),tok90=np.percentile([q['n'] for q in L],90),words=np.mean([q['words'] for q in L]))
sh=lambda d:' '.join(f'{k} {v:.1f}' if k not in('n','tok','tok90','words') else f'{k} {v:.0f}' for k,v in d.items())
for a,Q in A.items():
    d=m(list(Q.values()));print(a,sh(d))
    if a=='U': print('  GATE',{'ends':d['ends']>=85,'CR':d['CR']>=85,'STIC2':10<=d['STIC2']<=85})
    for t in sorted({q['type'] for q in Q.values()}): print('   ',t,sh(m([q for q in Q.values() if q['type']==t])))
def pair(a,b):
    """AMENDED 12-30 19:0x before any output (p154): the criterion = pooled STIC-2 (yes of ALL checks), texts resampled; split into checks whose block BOTH arms wrote (content kept) and checks one arm alone wrote (reach, form). Room for the SCORE needs the both-wrote part above 0; a gap from missing blocks alone is reach / form"""
    I=sorted(set(A[a])&set(A[b]));Z=[]
    for i in I:
        x,y=A[a][i]['checks'],A[b][i]['checks'];assert [k[:2] for k in x]==[k[:2] for k in y];b2=[(p[3],q[3]) for p,q in zip(x,y) if p[2] and q[2]]
        Z.append([len(x),sum(p[3] for p in x)-sum(q[3] for q in y),sum(p-q for p,q in b2),len(b2),A[a][i]['done']/A[a][i]['number']-A[b][i]['done']/A[b][i]['number']])
    Z=np.array(Z,float);S=Z[rng.integers(0,len(Z),(10000,len(Z)))].sum(1);z=Z.sum(0);g=lambda n,d:f'{100*z[n]/z[d]:+.1f} [{np.percentile(100*S[:,n]/S[:,d],2.5):.1f}, {np.percentile(100*S[:,n]/S[:,d],97.5):.1f}]'
    print(f'{a} - {b} ({len(I)} texts): STIC-2 pooled {g(1,0)} | of it from checks both wrote {100*z[2]/z[0]:+.1f}, from checks one alone wrote {100*(z[1]-z[2])/z[0]:+.1f} | rate on checks both wrote {g(2,3)} | completion {100*z[4]/len(Z):+.1f} | mean of texts {100*np.mean(Z[:,1]/Z[:,0]):+.1f}')
for a in A:
    for b in('U','X'):
        if a!=b and b in A and a!='U': pair(a,b)
