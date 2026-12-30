"""read322e.py KEY (host): step 322 d, rule in the log entry of 12-31 (frozen before output)"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';key=sys.argv[1];K=[];rid=[]
for i in range(4): z=np.load(D+f'hy322e_{key}_{i}.jsonl.kl.npz');K.append(np.nansum(z['kl'].astype(float),-1));A=[tuple(json.loads(str(a))) for a in z['arms']];rid+=[str(r)[:5] for r in z['rids']]
M=np.concatenate(K);w=np.random.default_rng(0).multinomial(len(M),[1/len(M)]*len(M),4000);S={}
for b in(4,3,2):
    e=M[:,A.index((b,9,'rc'))];print(b,'bit rc KL a token %.4f'%(e.mean()/3072))
    for c in('cm','rcH','cmH','rcHH'):
        a=M[:,A.index((b,9,c))];r=(w@a)/(w@e);S.setdefault(c,[]).append((a.sum()/e.sum(),np.percentile(r,97.5)));print('  ',c,'/ rc %.3f [%.3f, %.3f]'%(a.sum()/e.sum(),*np.percentile(r,[2.5,97.5])),(a/e).round(2).tolist())
ok={c:np.mean([x[0] for x in v]) for c,v in S.items() if any(r<=.75 and h<1 for r,h in v[1:]) and max(r for r,_ in v)<=1.05};print(rid,'PASS' if ok else 'NONE',ok)
