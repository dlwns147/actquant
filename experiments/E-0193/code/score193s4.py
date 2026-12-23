"""score193s4.py SPEC: step 4 (plan.md). Relative read error of a layer at a step = sqrt(sum over heads err^2) / sqrt(sum over heads read^2); text value = mean over its sampled steps (fixed before any output)"""
import json, sys, numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop';E=f'{B}/E-0193';s=sys.argv[1];z=np.load(f'{E}/out/{s}.jsonl.att.npz',allow_pickle=True);A=z['arr'].astype(float);c=list(z['cols']);rid=z['rid'];g=lambda n:A[...,c.index(n)]
ck=g('check');print('n',A.shape,'CHECK rebuilt read vs kernel: median',np.nanmedian(ck),'by layer',np.nanmedian(ck,(0,2)).round(4),'p99',np.nanpercentile(ck,99),'nan',np.isnan(A).sum())
q=lambda n:np.sqrt((g(n)**2).sum(2)/(g('norm')**2).sum(2));I=sorted(set(rid));V={k:np.array([v[rid==i].mean(0) for i in I]) for k,v in dict(K=q('err_K'),V=q('err_V'),KV=q('err_KV'),tvK=g('tv_K').mean(2),top1=g('top1_moved').mean(2),dent=g('dent_K').mean(2),ent=g('ent').mean(2),win=g('mass_window').mean(2)).items()}
for k,v in V.items(): print(f'{k:5}',v.mean(0).round(4))
if s!='attb': sys.exit()
R={r['rid']:r for r in json.load(open(f'{E}/specs/fork.json'))['rows']};tk=np.array([R[i]['meta']['task'] for i in I]);G=np.array([str(R[i]['meta']['task'])+str(R[i]['meta']['idx']) for i in I])
rd=lambda a:{u['id']:float(u['value'])>0 for t in('math','zebra') for u in map(json.loads,open(f'{E}/res/pu_{a}_{t}.jsonl'))};F,W=rd('FWD'),rd('BWD');f=np.array([F[i] for i in I]);b=np.array([W[i] for i in I]);w=np.array([4608,3200,1920,640]);rng=np.random.default_rng(0)
for k in('KV','K','V'):
    v=V[k];late=v[:,4:].mean(1)>v[:,:4].mean(1);S=(w*(v[:,::-1][:,:4]-v[:,:4])).sum(1)
    for t in('all','math','zebra'):
        m=(tk==t)|(t=='all');x,y=m&f&~b,m&b&~f;auc=lambda p,n:(p[:,None]>n[None]).mean();u=sorted(set(G[x|y]));L=[]
        for _ in range(4000):
            h=rng.choice(u,len(u));p=np.concatenate([S[x&(G==j)] for j in h]);n=np.concatenate([S[y&(G==j)] for j in h]);len(p) and len(n) and L.append(auc(p,n))
        print(k,t,'n',m.sum(),'late > early',late[m].mean().round(3),'| S > 0',(S[m]>0).mean().round(3),'| only FWD right',x.sum(),'only BWD',y.sum(),'AUC',round(auc(S[x],S[y]),3) if x.any() and y.any() else None,np.percentile(L,[2.5,97.5]).round(3) if L else '')
