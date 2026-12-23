"""mk194.py: inputs of steps 1-3. Coefficients (exact model + old-content loss only): LDs / LDo (written already), LP0 / LP1 = LUa's a permuted inside each layer among heads of like native change per write, ZERO = no loss.
Specs: fLP0_0, fLP1_1 (one permutation per seed set), g_EX, g_LUa, g_LDa = saved maths texts still thinking at 14,336 cached tokens, forced there, then </think>, then free to 16,384."""
import json, numpy as np
R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/';D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=D+'E-0191/out/coef/';S=D+'E-0191/specs/'
u=np.load(C+'LUa_lin.npz')['a'];g=np.load(R+'E-0191/calls/law_out/HX1017_ou.jsonl.gain.npz')['gram'].astype(float).sum(0);r=np.sqrt(g[...,1,1]/g[...,0,0]);z=np.zeros_like(u);np.savez(C+'ZERO_lin.npz',a=z,b=z,c=z)
print('native change per write by forgetting / other heads of LUa: medians',np.median(r[u<-.01]).round(3),np.median(r[u>=-.01]).round(3))
for s in(0,1):
    rng=np.random.default_rng(194+s);p=np.empty_like(u)
    for l in range(24):
        o=np.argsort(r[l])
        for q in range(0,32,8):
            i=o[q:q+8]
            for _ in range(200):
                j=rng.permutation(8)
                if (j!=np.arange(8)).all(): break
            p[l,i]=u[l,i[j]]
    assert np.allclose(np.sort(p,1),np.sort(u,1));f,h=u<-.01,p<-.01;print('perm',s,'heads forgetting',f.sum(),'still the same heads',(f&h).sum(),'corr a',np.corrcoef(u.ravel(),p.ravel())[0,1].round(3),'mean native change of forgetting heads',r[f].mean().round(3),'->',r[h].mean().round(3));np.savez(C+f'LP{s}_lin.npz',a=p,b=z,c=z);open(S+f'fLP{s}_{s}.json','w').write(open(S+f'fLH_{s}.json').read())
for a,f in dict(EX=D+'E-0190/out/d/EE_%d.jsonl',LUa=D+'E-0191/out/f/fLUa_%d.jsonl',LDa=D+'E-0191/out/f/fLDa_%d.jsonl').items():
    W=[];n=0
    for k in(0,1):
        J=json.load(open(S+f'fLH_{k}.json'));X={x['group']:x for x in J['rows']}
        for l in open(f%k):
            o=json.loads(l);x=X[o['group']]
            if x['meta']['kind']!='math': continue
            n+=1;m=14336-len(x['prompt_ids'])-2;t=o['gen']
            if len(t)<=m or 248069 in t[:m]: continue
            hst=t[:m]+[248069,271];W.append(dict(x,rid=len(W)+10,hist=hst,t_b=len(hst),actions=[],sched=[[1,x['actions']]],meta=dict(x['meta'],arm=a,rep=k)))
    J['rows']=W;json.dump(J,open(S+f'g_{a}.json','w'));print(a,'maths texts',n,'forced',len(W))

d=np.load(C+'LDa_lin.npz')['a'];h=np.load(C+'LHa_lin.npz')['a'];od=(d<-.01)&~(h<-.01);np.savez(C+'LDp_lin.npz',a=np.where(od,0,d),b=z,c=z);print('LDp: heads protected',od.sum(),'sum left',d[~od].sum().round(2),'LDo + LDp = LDa',np.allclose(np.load(C+'LDo_lin.npz')['a']+np.where(od,0,d),d))
for k in(0,1): open(S+f'fLDp_{k}.json','w').write(open(S+f'fLH_{k}.json').read())
