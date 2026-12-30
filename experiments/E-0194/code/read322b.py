"""read322b.py KEY MODEL_DIR (host): step 322 b, rules (a) and (b, whole state) as frozen in plan.md round i19 / mk322a.py; written before the outputs were read
(a) once in 9 writes / every write: ratio of KL summed over texts and tokens; interval = bootstrap over the 8 texts
(b) measured whole state once in 9 on set A / forecast (rates of sol322b, summed over heads, mean over texts and draws): from set B (held-out texts) = the rule; from set A = beside"""
import json,sys,numpy as np,sol322b as S
D=S.D;key,d=sys.argv[1:3];I=json.load(open(f'../info322_{key}.json'));K=[];ref=[];R=[]
for i in range(4): z=np.load(D+f'E-0194/b/hy322a_{key}_{i}.jsonl.kl.npz');K.append(z['kl']);arms=[tuple(a) for a in z['arms']];R+=[str(r) for r in z['rids']];ref+=list(np.nanmean(z['ref'],1))
K=np.concatenate(K).astype(float);assert R==I['A'];M=np.nansum(K,-1);n=K.shape[-1];w=np.random.default_rng(0).multinomial(8,[1/8]*8,4000);print(key,'own path against the whole forward, KL a token',np.round(ref,5).tolist());ok={}
s,k,_=S.rates([f'pr322b_{key}_{i}' for i in range(4)],I['B']);sA,_,_=S.rates([f'pr322b_{key}_{i}' for i in range(4)],I['A']);tot=s.sum((1,2));nd=8;t=tot.reshape(8,nd,5)
for j,b in enumerate(S.SW):
    a,e=M[:,arms.index((b,9))],M[:,arms.index((b,1))];r=(w@a)/(w@e);f=tot[:,j].mean();fA=sA.sum((1,2))[:,j].mean();m=a.mean()/n
    print(f'{b} bit: KL a token every write {e.mean()/n:.5f}, once in 9 {m:.5f}: ratio {a.sum()/e.sum():.3f} [{np.percentile(r,2.5):.3f}, {np.percentile(r,97.5):.3f}] | forecast set B {f:.5f}, measured / forecast {m/f:.2f}; with set A prices {m/fA:.2f} | by text {np.round(a/e,2).tolist()} measured {np.round(a/n,4).tolist()} set A forecast {np.round(sA.sum((1,2)).reshape(8,nd,5)[:,:,j].mean(1),4).tolist()}');ok[b]=(a.sum()/e.sum(),m/f)
print('(a)','PASS' if max(ok[6][0],ok[4][0])<=.7 else 'FAIL','(b, whole state)','PASS' if all(.5<=ok[b][1]<=2 for b in(6,4,3)) else 'FAIL')
