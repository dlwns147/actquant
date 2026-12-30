"""read322d.py KEY (host): step 322 c, rules in mk322d.py"""
import json,sys,numpy as np,sol322b as S
key=sys.argv[1];R=json.load(open(f'../plan322_{key}.json'));T=list(R);K={}
for i,t in enumerate(T): z=np.load(S.D+f'E-0194/b/rq322_{key}_{i}.jsonl.kl.npz');K[t]=dict(zip(json.loads(str(z['names'][0])),z['kl'][0].astype(float)))
W=np.random.default_rng(0).multinomial(len(T),[1/len(T)]*len(T),4000);su=lambda t,a,n:np.nansum(K[t][a][:n])
def ratio(a,b,mn=0):
    X=[(su(t,a,n),su(t,b,n)) for t in T for n in [min(R[t][a]['reach'],R[t][b]['reach'])] if n>=max(mn,1)]
    if len(X)<3: return None
    x,y=np.array(X).T;w=np.random.default_rng(0).multinomial(len(x),[1/len(x)]*len(x),4000);r=(w@x)/(w@y);return x.sum()/y.sum(),*np.percentile(r,[2.5,97.5]),len(x)
f=lambda r:'no text' if r is None else '%.3f [%.3f, %.3f] on %d texts'%r
j,s,k=(np.array([su(t,a,R[t]['J']['reach']) for t in T]) for a in 'JSK');it=(W@(j-s-k))/(W@j);v=(j-s-k).sum()/j.sum();print(f'J KL a token {j.sum()/sum(R[t]["J"]["reach"] for t in T):.4f}; state cuts alone {s.sum()/j.sum():.3f}, KV alone {k.sum()/j.sum():.3f}, interaction {v:+.3f} [{np.percentile(it,2.5):.3f}, {np.percentile(it,97.5):.3f}]','RULE 1','PASS' if abs(v)<=.1 else 'FAIL')
P={}
for a in('P8','P4','P5','P6'): P[a]=ratio('J',a,512);print(f'J / {a}:',f(P[a]),'| mean reach',round(np.mean([R[t][a]['reach'] for t in T])),'of J',round(np.mean([R[t]['J']['reach'] for t in T])))
for a in('PF','GS'):
    r=ratio('J',a);print(f'J / {a}:',f(r),'RULE 2 '+('PASS' if r[0]<=.9 and r[2]<1 else 'FAIL') if a=='PF' else 'static');print('   by text',[(t[:5],round(su(t,'J',R[t]['J']['reach'])/su(t,a,R[t]['J']['reach']),2)) for t in T])
for a in('J4','Jq','H'): r=ratio(a,'J');print(f'{a} / J:',f(r),('WRONG RATE' if a!='H' and r[0]<=.9 and r[2]<1 else ''))
for t in T: print(t,{a:round(su(t,a,R[t][a]['reach']),1) for a in K[t]},{a:q['reach'] for a,q in R[t].items() if a in('J','PF','P8','P4','P5','P6')})
