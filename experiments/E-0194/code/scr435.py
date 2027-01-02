"""scr435.py (host): owed 104 b, FILES ONLY, post hoc. Falcon-H1R-7B, 109 ZebraLogic puzzles, .50: four uncompressed samples (gate322, gate335 1-3; vLLM) counted right only if they end inside the method's reach, minus step 375's forked answers (DS, CS: queue under stochastic rounding, K = 2; items whose trunk ended first use the trunk's own grade). Differs: state and KV codes, cuts, engine, sampling draws"""
import json,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';ld=lambda p:(json.loads(l) for l in open(p) if l.endswith('\n'));rg=np.random.default_rng(0)
F={r['id']:r['plan']['DS']['reach'] for f in sorted(glob.glob(D+'E-0191/specs/an375_pilot_*.json')) for r in json.load(open(f))['rows']};I=sorted(F);n=len(I);W=rg.multinomial(n,[1/n]*n,20000)
b=D+'E-0194/b/';sc=lambda f:{k.split('#')[0]:float(v>0) for k,v in json.load(open(b+f)).items()}
U=[]
for i in range(4):
    s=sc(f'an328_U{i}.score.json' if i else 'gate322_h1r7.score.json');q={r['rid'].split('#')[0]:(len(r['gen']),bool(r['stopped'])) for r in ld(b+(f'gate335_h1r7_{i}' if i else 'gate322_h1r7')+'.jsonl')}
    U.append([(s[k],q[k][1] and q[k][0]<=F[k],q[k][1],q[k][0]) for k in I])
U=np.array(U,float);tr=sc('an328_375pilot_trunk.score.json');T={};B={}
for p in(0,1):
    for r in ld(b+f'an375_pilot_{p}.jsonl'):
        if r.get('arm')=='trunk': T[r['id']]=r['reason']
        elif r.get('arm') and r.get('couple',-1)>=0: B[r['id'],r['couple'],r['arm']]=(float(r['ended']),r['reason'])
g=lambda d:'%+.2f [%.2f, %.2f]'%(100*d.mean(),*(100*np.percentile(W@d/n,[2.5,97.5])))
print(n,'puzzles; reach',sorted(set(F.values()))[:1],sorted(set(F.values()))[-1:],'| trunks ended before the fork',sum(v!='fork' for v in T.values()))
ur=(U[:,:,0]*U[:,:,1]).mean(0);ue=U[:,:,1].mean(0);print('uncompressed: right, no limit %.1f; right inside the reach %.1f by sample %s; ended inside %.1f'%(100*(U[:,:,0]*U[:,:,2]).mean(),100*ur.mean(),(100*(U[:,:,0]*U[:,:,1]).mean(1)).round(1).tolist(),100*ue.mean()))
for a,f in(('DS','DS'),('CS','CS')):
    s=[sc(f'an328_375pilot_{f}_{c}.score.json') for c in(0,1)];r=np.array([np.mean([x[k] if k in x else tr[k] for x in s]) for k in I]);e=np.array([np.mean([B[k,c,a][0] if (k,c,a) in B else 1. for c in(0,1)]) for k in I])
    print(a,'right %.1f ended %.1f | uncompressed inside the reach - it: right %s, ended %s'%(100*r.mean(),100*e.mean(),g(ur-r),g(ue-e)))
